"""③ 时频物理质量对比 (Block bte = 1888 窗)
=============================================

三项指标, 均在**同一批 block_test 窗口**上计算:

  (a) 全带复谱反演相对 RMS 误差 —— 质量守恒/可逆性
      SAST: 守恒重排算子 (行归一, 不除 W_main) 的单边反演 + DC 泄漏修正
            (与 scripts/analysis/reconstruct_modes.py 同一实现)
      STFT: torch.istft (Hann 1024 / hop 1 / center), 理论上精确
      WSST: ssqueezepy issq_cwt (若可用)

  (b) LOW_FREQ (0-10 Hz) 带宽保持率 —— 验证压不撕裂涡带
      带宽 = 0-10 Hz 内时间平均功率谱的能量加权标准差 (Hz)
      保持率 = BW(表示) / BW(原始零填充 FFT)
      >1 表示被展宽, <1 表示被压窄

  (c) 空转 2xBPF (90-105 Hz) 虚假脊线抑制
      · 带内时间撕裂 ΔTV = 逐频行按时间归一后相邻帧 L1 差的均值
      · 带内集中度 conc = 能量最高 10% bin 的占比
      空转没有真实的 100 Hz 分量, 理想表示应给低 conc、低 TV。

用法
----
  python -m scripts.analysis.physical_quality_block --arms sast stft \
      --out results/physical_quality_block.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch                                                  # noqa: E402

from models.sast_v4 import SASTv4                             # noqa: E402
from models.sast_nodes import PUMP_TURBINE_REGIONS            # noqa: E402
from scripts.data.block_split import load_all_pools, load_block_split  # noqa: E402
from scripts.data.build_cnn_tfr_dataset import CLASS_NAMES    # noqa: E402

FS = 1000.0
REG = {r.name: r for r in PUMP_TURBINE_REGIONS}


def entropy_bw(freqs, spec, lo, hi):
    """0-10 Hz 内的能量加权带宽 (Hz)。"""
    m = (freqs >= lo) & (freqs < hi)
    p = np.clip(spec[m], 0, None)
    s = p.sum()
    if s <= 0:
        return np.nan
    f = freqs[m]
    c = (f * p).sum() / s
    return float(np.sqrt(((f - c) ** 2 * p).sum() / s))


def band_metrics(freqs, mag, lo, hi, stride=50):
    """带内 ΔTV 与集中度 (在时间平均之前, 先按频行做时间归一)。"""
    m = (freqs >= lo) & (freqs < hi)
    t = np.clip(np.asarray(mag)[m], 0, None).astype(np.float64)
    if t.size == 0 or t.sum() <= 0:
        return np.nan, np.nan
    p = t / np.maximum(t.sum(axis=0, keepdims=True), 1e-12)
    tv = np.abs(p[:, stride:] - p[:, :-stride]).sum(axis=0).mean()
    e = t.mean(axis=1)
    k = max(1, int(np.ceil(0.1 * len(e))))
    conc = np.sort(e)[-k:].sum() / max(e.sum(), 1e-12)
    return float(tv), float(conc)


def build_sast(path: Path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    a = ck.get('args', {}) or {}
    if not isinstance(a, dict):
        a = vars(a)
    m = SASTv4(use_gat=True, gat_kwargs=dict(
        use_absence_gate=bool(a.get('use_absence_gate', True)),
        use_delta_omega=not bool(a.get('no_delta_omega', False)),
        feat_norm=a.get('feat_norm', 'cross_node'))).to(device).eval()
    missing, unexpected = m.load_state_dict(ck.get('state_dict', ck), strict=False)
    extra = set(missing) - {'gat.loge_mu', 'gat.loge_std'}
    if extra or unexpected:
        raise RuntimeError(f'SAST 权重不匹配: {missing} {unexpected}')
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, default=ROOT / '5_dataset.npz')
    ap.add_argument('--condition_file', type=Path,
                    default=Path(r'D:/aifile/new_ts2vec0/condition_split.npz'))
    ap.add_argument('--sast_ckpt', type=Path,
                    default=ROOT / 'sast_checkpoints' / 'v4_gat_block' / 'best.pt')
    ap.add_argument('--arms', nargs='+', default=['sast', 'stft'],
                    choices=['sast', 'stft', 'wsst'])
    ap.add_argument('--limit', type=int, default=0, help='0 = 全部 1888')
    ap.add_argument('--wsst_limit', type=int, default=200,
                    help='WSST 反演较慢, 默认只取前 N 条')
    ap.add_argument('--out', type=Path,
                    default=ROOT / 'results' / 'physical_quality_block.json')
    args = ap.parse_args()

    from scripts.analysis.reconstruct_modes import reconstruct
    from models.dual_stft import LONG_HLENGTH, stft_complex

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    X, y = load_all_pools(args.data)
    spl = load_block_split(args.condition_file, data_path=args.data)
    te = spl['test'] if not args.limit else spl['test'][:args.limit]
    ytrue = np.asarray(y)[te]
    print(f'Block test: {len(te)} 窗')

    sast = (build_sast(args.sast_ckpt, device)
            if 'sast' in args.arms else None)
    win = torch.hann_window(1024, periodic=False)

    def tfr_stft(x):
        Xc = torch.stft(torch.from_numpy(np.asarray(x, np.float32)),
                        n_fft=1024, hop_length=1, window=win,
                        center=True, return_complex=True)
        return Xc.abs().numpy(), np.arange(Xc.shape[0]) * (FS / 1024.0), Xc

    res = {a: {'inv_err': [], 'bw': [], 'tv2x': [], 'conc2x': []}
           for a in args.arms}
    wsst_fn = None
    if 'wsst' in args.arms:
        from scripts.plot.tfr_common import method_wsst1
        wsst_fn = method_wsst1

    for n, gi in enumerate(te):
        x = np.asarray(X[gi], np.float32).reshape(-1)
        # (b) 参考带宽: 零填充 FFT
        F = np.abs(np.fft.rfft(x.astype(np.float64), n=16384))
        fr = np.fft.rfftfreq(16384, 1 / FS)
        bw_ref = entropy_bw(fr, F ** 2, 0.0, 10.0)

        if 'sast' in args.arms:
            xt = torch.from_numpy(x).unsqueeze(0).to(device)
            with torch.no_grad():
                T, d = sast(xt, return_detail=True, detach_frontend=True)
                V = stft_complex(xt.cpu(), LONG_HLENGTH).to(device)
                x_full, _, _, _ = reconstruct(V, d['omega'], d['sigma'], d['freqs'])
            Tn = T[0].cpu().numpy()
            f = d['freqs'].cpu().numpy()
            xn = x.astype(np.float64)
            res['sast']['inv_err'].append(
                float(np.linalg.norm(x_full[:len(xn)] - xn) / np.linalg.norm(xn)))
            res['sast']['bw'].append(
                entropy_bw(f, Tn.mean(axis=1), 0, 10) / max(bw_ref, 1e-9))
            tv, cc = band_metrics(f, Tn, 90, 105)
            res['sast']['tv2x'].append(tv); res['sast']['conc2x'].append(cc)

        if 'stft' in args.arms:
            mag, f, Xc = tfr_stft(x)
            xr = torch.istft(Xc, n_fft=1024, hop_length=1, window=win,
                             center=True, length=len(x)).numpy().astype(np.float64)
            xn = x.astype(np.float64)
            res['stft']['inv_err'].append(
                float(np.linalg.norm(xr - xn) / np.linalg.norm(xn)))
            res['stft']['bw'].append(
                entropy_bw(f, mag.mean(axis=1) ** 2, 0, 10) / max(bw_ref, 1e-9))
            tv, cc = band_metrics(f, mag, 90, 105)
            res['stft']['tv2x'].append(tv); res['stft']['conc2x'].append(cc)

        if 'wsst' in args.arms and n < args.wsst_limit:
            import ssqueezepy as _ssq
            from ssqueezepy import issq_cwt as _issq
            xd = x.astype(np.float64)
            Tx, _, fq, _ = _ssq.ssq_cwt(xd, fs=FS)
            Tx = np.asarray(Tx)
            mag = np.abs(Tx)
            # ssq_cwt 的频率轴通常是降序, 重排成升序以便带内统计
            f = np.asarray(fq).ravel()
            order = np.argsort(f)
            f = f[order]; mag = mag[order]
            res['wsst']['bw'].append(
                entropy_bw(f, mag.mean(axis=1) ** 2, 0, 10) / max(bw_ref, 1e-9))
            tv, cc = band_metrics(f, mag, 90, 105)
            res['wsst']['tv2x'].append(tv); res['wsst']['conc2x'].append(cc)
            # 反演 (近似): issq_cwt 用默认 wavelet gmw
            try:
                xr = np.asarray(_issq(Tx, wavelet='gmw')).ravel()
                nn = min(len(xr), len(xd))
                res['wsst']['inv_err'].append(
                    float(np.linalg.norm(xr[:nn] - xd[:nn]) / np.linalg.norm(xd[:nn])))
            except Exception as exc:            # 反演失败不影响其它指标
                print(f'  WSST 反演失败 @{n}: {exc}', flush=True)

        if (n + 1) % 200 == 0:
            print(f'  {n + 1}/{len(te)}', flush=True)

    print('\n=== ③ 物理质量 (Block test) ===')
    print(f'{"表示":6s}{"反演 RMS":>12s}{"低带带宽保持":>14s}{"空转/全部 ΔTV(2x)":>20s}{"空转/全部 conc(2x)":>20s}')
    summary = {}
    for a in args.arms:
        r = res[a]
        inv = float(np.mean(r['inv_err'])) if r['inv_err'] else float('nan')
        bw = float(np.nanmean(r['bw']))
        # 空转子集
        idle_mask = ytrue[:len(r['tv2x'])] == 0
        tv_all = float(np.nanmean(r['tv2x']))
        tv_idle = float(np.nanmean(np.asarray(r['tv2x'])[idle_mask])) if idle_mask.any() else float('nan')
        cc_all = float(np.nanmean(r['conc2x']))
        cc_idle = float(np.nanmean(np.asarray(r['conc2x'])[idle_mask])) if idle_mask.any() else float('nan')
        print(f'{a:6s}{inv:12.3e}{bw:14.3f}{tv_idle:9.4f}/{tv_all:<9.4f}{cc_idle:9.3f}/{cc_all:<9.3f}')
        summary[a] = {'inv_rms_rel': inv, 'lowfreq_bw_ratio': bw,
                      'tv2x_idle': tv_idle, 'tv2x_all': tv_all,
                      'conc2x_idle': cc_idle, 'conc2x_all': cc_all,
                      'n': len(r['tv2x'])}
    # 逐类带宽
    print('\n逐类低带带宽保持率:')
    for a in args.arms:
        bw = np.asarray(res[a]['bw'])
        print(f'  {a:5s} ' + '  '.join(
            f'{CLASS_NAMES[c]}={np.nanmean(bw[ytrue[:len(bw)] == c]):.2f}' for c in range(5)))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(summary, open(args.out, 'w', encoding='utf-8'),
              ensure_ascii=False, indent=1)
    print(f'\n-> {args.out}')


if __name__ == '__main__':
    main()
