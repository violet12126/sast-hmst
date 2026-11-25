"""③ 物理质量对比 v2 —— 统一栅格 + 补加载态谐波锐度 + 公共低频带
=====================================================================

相对 v1 的四项修正/补充:

  1. **统一 0.5 Hz 栅格**: STFT (0.977 Hz) / WSST (对数栅格) / SAST (0.5 Hz)
     的频率轴不同, 直接算 conc/TV 会把"栅格粗细"混进指标。这里把三者都
     线性插值到 ``arange(0, 250.5, 0.5)`` 后再复算 conc 与 TV。
  2. **补加载态谐波锐度**: 加载四类的 2xBPF / BPF 带内集中度 + 100 Hz
     半高宽 (Hz), 用于 Pareto 权衡证据。
  3. **公共低频带 [0.5, 10)**: WSST 的 ssq_cwt 频率轴最低只到 0.488 Hz,
     0-0.5 Hz 缺失会独立压低它的带宽保持率; 改在公共带上比较。
  4. **WSST 反演分层抽样**: 5 类 × 40 条, 而不是"前 200 条"。

指标口径:
  * ``conc`` = 时间平均后, 带内能量最高 10% bin 的占比 (0.5 Hz 栅格)
  * ``fwhm`` = 95-105 Hz 内峰值行的半高全宽 (Hz, 线性插值)
  * ``tv``   = 带内逐频行按时间归一后, 相隔 50 ms 的 L1 差均值 —— 这是
    **TV 本身**, 不是相对 S_base 的 ΔTV; SAST 另给 ΔTV = TV(T) − TV(S_base)
  * ``bw_ratio`` = 带宽(表示)/带宽(原始零填充 FFT), 均在 [0.5, 10) Hz 内

用法
----
  python -m scripts.analysis.physical_quality_block_v2 --out results/pq_block_v2.json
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

from scripts.analysis.gradient_shap_block import build_sast   # noqa: E402
from scripts.data.block_split import load_all_pools, load_block_split  # noqa: E402
from scripts.data.build_cnn_tfr_dataset import CLASS_NAMES    # noqa: E402

FS = 1000.0
GRID = np.arange(0.0, 250.5, 0.5)
LOADED = (1, 2, 3, 4)


def resample(mag, freqs, grid=GRID):
    """沿频率轴线性插值到统一栅格 [F_grid, T]。"""
    mag = np.asarray(mag, dtype=np.float64)
    out = np.empty((len(grid), mag.shape[1]), dtype=np.float64)
    for j in range(mag.shape[1]):
        out[:, j] = np.interp(grid, freqs, mag[:, j], left=0.0, right=0.0)
    return out


def conc_band(mag, grid, lo, hi, frac=0.1):
    m = (grid >= lo) & (grid < hi)
    e = mag[m].mean(axis=1)
    if e.sum() <= 0:
        return np.nan
    k = max(1, int(np.ceil(frac * len(e))))
    return float(np.sort(e)[-k:].sum() / e.sum())


def tv_band(mag, grid, lo, hi, stride=50):
    m = (grid >= lo) & (grid < hi)
    t = np.clip(mag[m], 0, None)
    s = t.sum(axis=0, keepdims=True)
    p = t / np.maximum(s, 1e-12)
    return float(np.abs(p[:, stride:] - p[:, :-stride]).sum(axis=0).mean())


def fwhm_peak(mag, grid, lo=95.0, hi=105.0):
    """[lo,hi) 内峰值的半高全宽 (Hz), 线性插值求半高点。"""
    m = (grid >= lo) & (grid < hi)
    e = mag[m].mean(axis=1)
    f = grid[m]
    if e.size < 3 or e.max() <= 0:
        return np.nan
    k = int(np.argmax(e)); half = e[k] / 2.0
    # 向左
    l = k
    while l > 0 and e[l] > half:
        l -= 1
    # 向右
    r = k
    while r < len(e) - 1 and e[r] > half:
        r += 1
    def interp(i0, i1):
        if i1 == i0:
            return f[i0]
        return f[i0] + (half - e[i0]) / (e[i1] - e[i0]) * (f[i1] - f[i0])
    fl = interp(l, l + 1) if l + 1 < len(e) else f[0]
    fr = interp(r - 1, r) if r - 1 >= 0 else f[-1]
    return float(fr - fl)


def entropy_bw(freqs, spec, lo, hi):
    m = (freqs >= lo) & (freqs < hi)
    p = np.clip(spec[m], 0, None); s = p.sum()
    if s <= 0:
        return np.nan
    f = freqs[m]; c = (f * p).sum() / s
    return float(np.sqrt(((f - c) ** 2 * p).sum() / s))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, default=ROOT / '5_dataset.npz')
    ap.add_argument('--condition_file', type=Path,
                    default=Path('D:/aifile/new_ts2vec0/condition_split.npz'))
    ap.add_argument('--sast_ckpt', type=Path,
                    default=ROOT / 'sast_checkpoints' / 'v4_gat_block' / 'best.pt')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--wsst_per_class', type=int, default=40)
    ap.add_argument('--out', type=Path,
                    default=ROOT / 'results' / 'physical_quality_block_v2.json')
    args = ap.parse_args()

    from scripts.analysis.reconstruct_modes import reconstruct
    from models.dual_stft import LONG_HLENGTH, stft_complex
    import ssqueezepy as ssq
    from ssqueezepy import issq_cwt

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    X, y = load_all_pools(args.data)
    spl = load_block_split(args.condition_file, data_path=args.data)
    te = spl['test'] if not args.limit else spl['test'][:args.limit]
    yt = np.asarray(y)[te]
    sast = build_sast(args.sast_ckpt, device)
    win = torch.hann_window(1024, periodic=False)

    # WSST 分层取样 (5 类 × N)
    wsst_idx, cnt = [], {}
    for i in te:
        c = int(y[i])
        if cnt.get(c, 0) < args.wsst_per_class:
            wsst_idx.append(int(i)); cnt[c] = cnt.get(c, 0) + 1
    wsst_set = set(wsst_idx)
    print(f'{len(te)} 窗; WSST 分层 {len(wsst_idx)} 条')

    rec = {a: {k: [] for k in ('inv', 'bw', 'conc2x', 'tv2x', 'conc_bpf',
                               'fwhm100', 'conc2x_loaded', 'conc_bpf_loaded')}
           for a in ('sast', 'stft', 'wsst')}
    ys = []
    for n, i in enumerate(te):
        x = np.asarray(X[i], np.float32).ravel()
        c = int(y[i]); ys.append(c)
        # 原始 FFT 参考 (公共带 0.5-10 Hz)
        F = np.abs(np.fft.rfft(x.astype(np.float64), n=16384))
        fr = np.fft.rfftfreq(16384, 1 / FS)
        bw_ref = entropy_bw(fr, F ** 2, 0.5, 10.0)

        # ── SAST ──
        xt = torch.from_numpy(x).unsqueeze(0).to(device)
        with torch.no_grad():
            T, d = sast(xt, return_detail=True, detach_frontend=True)
            V = stft_complex(xt.cpu(), LONG_HLENGTH).to(device)
            x_full, _, _, _ = reconstruct(V, d['omega'], d['sigma'], d['freqs'])
        mag_s = resample(T[0].cpu().numpy(), d['freqs'].cpu().numpy())
        xn = x.astype(np.float64)
        rec['sast']['inv'].append(float(np.linalg.norm(x_full[:len(xn)] - xn)
                                        / np.linalg.norm(xn)))
        rec['sast']['bw'].append(entropy_bw(GRID, mag_s.mean(1) ** 2, 0.5, 10.0)
                                 / max(bw_ref, 1e-9))
        rec['sast']['conc2x'].append(conc_band(mag_s, GRID, 90, 105))
        rec['sast']['tv2x'].append(tv_band(mag_s, GRID, 90, 105))
        rec['sast']['conc_bpf'].append(conc_band(mag_s, GRID, 36, 53))
        rec['sast']['fwhm100'].append(fwhm_peak(mag_s, GRID))

        # ── STFT ──
        Xc = torch.stft(torch.from_numpy(x), n_fft=1024, hop_length=1,
                        window=win, center=True, return_complex=True)
        mag_t = resample(Xc.abs().numpy(), np.arange(Xc.shape[0]) * (FS / 1024.0))
        xr = torch.istft(Xc, n_fft=1024, hop_length=1, window=win,
                         center=True, length=len(x)).numpy().astype(np.float64)
        rec['stft']['inv'].append(float(np.linalg.norm(xr - xn) / np.linalg.norm(xn)))
        rec['stft']['bw'].append(entropy_bw(GRID, mag_t.mean(1) ** 2, 0.5, 10.0)
                                 / max(bw_ref, 1e-9))
        rec['stft']['conc2x'].append(conc_band(mag_t, GRID, 90, 105))
        rec['stft']['tv2x'].append(tv_band(mag_t, GRID, 90, 105))
        rec['stft']['conc_bpf'].append(conc_band(mag_t, GRID, 36, 53))
        rec['stft']['fwhm100'].append(fwhm_peak(mag_t, GRID))

        # ── WSST (分层子集) ──
        if i in wsst_set:
            xd = x.astype(np.float64)
            Tx, _, fq, _ = ssq.ssq_cwt(xd, fs=FS)
            Tx = np.asarray(Tx); f = np.asarray(fq).ravel()
            o = np.argsort(f)
            mag_w = resample(np.abs(Tx)[o], f[o])
            try:
                xwi = np.asarray(issq_cwt(Tx, wavelet='gmw')).ravel()
                nn = min(len(xwi), len(xd))
                rec['wsst']['inv'].append(float(np.linalg.norm(xwi[:nn] - xd[:nn])
                                                / np.linalg.norm(xd[:nn])))
            except Exception:
                pass
            rec['wsst']['bw'].append(entropy_bw(GRID, mag_w.mean(1) ** 2, 0.5, 10.0)
                                     / max(bw_ref, 1e-9))
            rec['wsst']['conc2x'].append(conc_band(mag_w, GRID, 90, 105))
            rec['wsst']['tv2x'].append(tv_band(mag_w, GRID, 90, 105))
            rec['wsst']['conc_bpf'].append(conc_band(mag_w, GRID, 36, 53))
            rec['wsst']['fwhm100'].append(fwhm_peak(mag_w, GRID))
        if (n + 1) % 200 == 0:
            print(f'  {n + 1}/{len(te)}', flush=True)

    ys = np.array(ys)
    out = {}
    print('\n=== ③ v2 汇总 (统一 0.5 Hz 栅格, 公共低频带 0.5-10 Hz) ===')
    print(f'{"表示":6s}{"反演 RMS":>11s}{"低带BW保持":>11s}{"空转conc":>10s}{"空转TV":>9s}'
          f'{"加载conc(2x)":>13s}{"加载conc(BPF)":>13s}{"100Hz FWHM":>12s}')
    for a in ('sast', 'stft', 'wsst'):
        r = rec[a]
        n_a = len(r['tv2x'])
        idle = np.array(ys[:n_a]) == 0
        loaded = np.isin(np.array(ys[:n_a]), LOADED)
        row = {
            'inv_rms_rel': float(np.nanmean(r['inv'])) if r['inv'] else np.nan,
            'bw_ratio_common': float(np.nanmean(r['bw'])),
            'conc2x_idle': float(np.nanmean(np.array(r['conc2x'])[idle])),
            'tv2x_idle': float(np.nanmean(np.array(r['tv2x'])[idle])),
            'conc2x_loaded': float(np.nanmean(np.array(r['conc2x'])[loaded])),
            'conc_bpf_loaded': float(np.nanmean(np.array(r['conc_bpf'])[loaded])),
            'fwhm100_loaded': float(np.nanmean(np.array(r['fwhm100'])[loaded])),
            'n': n_a,
        }
        out[a] = row
        print(f'{a:6s}{row["inv_rms_rel"]:11.2e}{row["bw_ratio_common"]:11.3f}'
              f'{row["conc2x_idle"]:10.3f}{row["tv2x_idle"]:9.4f}'
              f'{row["conc2x_loaded"]:13.3f}{row["conc_bpf_loaded"]:13.3f}'
              f'{row["fwhm100_loaded"]:12.2f}')

    args.out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(args.out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(f'\n-> {args.out}')


if __name__ == '__main__':
    main()
