"""SAST v4 模态分离重建：原始波形 -> 低频涡带 / BPF / 2xBPF 三条时域波形
==========================================================================

回答"SAST 还是不是正统 SST"的那张图。做法与 `docs/SAST_v4_数学性质.md`
§5 逐条对应：

  1. 取长窗**复数** STFT  V(k,t) = Σ_τ x[t+τ]h[τ]e^{-i2πkτ/N}（与训练同一个
     `stft_complex`，同一套窗参数）；
  2. 把模型实际使用的重排核（同一个 ω̂ = ω + Δω、同一张 σ(f,t)）施加到复谱上：
     `conserved_reassign(V, ω̂, σ, w_main=None)` —— **行归一但除以 W_main**，
     即未标定的纯重排算子 K_σ（引理 1a：1ᵀK_σ = 1ᵀ）；
  3. 三个频带内沿频率轴求和取实部（单边谱：DC 项 1 倍、交流项 2 倍）：
         x_B(t) = (Σh/N)·[ 1_{0∈B}·Re(O(0,t) − δ(t)) + 2·Re Σ_{k∈B,k≥1} O(k,t) ]
     全带求和时该式恒等于 x(t)（严格到 Nyquist bin，见 §5.1）。
     **δ(t) = Σ_{k≥1}O(k,t) − Σ_{k≥1}V(k,t) 是 DC 边界泄漏修正**（2026-11-15
     加入）。DC bin 的瞬时频率无定义，ω̂(0) 是噪声，重排会把 k=0 的质量散射到
     k≥1；而单边公式对 k≥1 是 2 倍计权，这批泄漏会被算两次。算子本身质量守恒
     （Σ_k O ≡ Σ_k V，实测 1e-16），扣掉 δ 后恒等式恢复：全带相对 RMS 误差从
     0.7%–8.8% 降到 0.06%–0.34%。只在含 DC 的带（k_lo=0）里扣；若泄漏被
     ω̂(0) 送进 BPF/2xBPF 带，那部分无法在此分离，仍残留（实测 <0.4%）。
  4. 出图：原始混叠波形 + 三条分离重建波形。

**为什么用未标定的算子**：渲染路径的 ÷W_main 是显示标定（保峰）。重建若也
除掉，波形幅度会整体缩小 6.109 倍。模态形状不受影响，但为了让纵轴回到原始
物理标尺（与 x(t) 可比），这里用 w_main=None，再在外面对齐。

**子带求和恢复的是什么**：窗平滑的带通模态 (x_B ⋆ h)(t)，不是理想带通后的
精确波形；跨带泄漏来自 Dirichlet 旁瓣，实测 ≤ −38 dB（§5.4）。

用法
----
  python -m scripts.analysis.reconstruct_modes --class 3
  python -m scripts.analysis.reconstruct_modes --sample 1234 --t0 0.4 --t1 1.2
  python -m scripts.analysis.reconstruct_modes --checkpoint ""      # 未训练 GAT

输出
----
  infer_out_recon/recon_{class}_{idx}.png
  infer_out_recon/recon_{class}_{idx}.json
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

import torch                                                    # noqa: E402

import matplotlib                                               # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                 # noqa: E402

from models.dual_stft import (                                  # noqa: E402
    LONG_HLENGTH,
    gaussian_window,
    stft_complex,
)
from models.reassign_v4 import conserved_reassign               # noqa: E402
from models.sast_nodes import PUMP_TURBINE_REGIONS as _REGIONS  # noqa: E402
from models.sast_v4 import SASTv4                               # noqa: E402

_R = {r.name: r for r in _REGIONS}
from scripts.data.build_cnn_tfr_dataset import (                # noqa: E402
    CLASS_NAMES,
    build_split,
    load_pools,
)

# 与 SAST v4 的物理节点带一致 (从 PUMP_TURBINE_REGIONS 导出, 避免边界再次过期:
# LOW_FREQ 上界 2026-11-14 已由 18 收到 10 Hz)。
BANDS = [(_R['LOW_FREQ'].f_min, _R['LOW_FREQ'].f_max, 'LOW_FREQ',
          'vortex / runner'),
         (_R['BPF'].f_min, _R['BPF'].f_max, 'BPF', 'blade passing'),
         (_R['2xBPF'].f_min, _R['2xBPF'].f_max, '2xBPF', 'second harmonic')]

EN_NAMES = ['c0 idle', 'c1 low', 'c2 mid', 'c3 high', 'c4 pump']
FS = 1000.0


def reconstruct(V: torch.Tensor, omega: torch.Tensor, sigma: torch.Tensor,
                freqs: torch.Tensor, bands=BANDS):
    """复数 STFT -> (全带重建, {带名: 时域波形})。

    Args:
        V:     [1, F, T] complex 长窗 STFT (已按 Σh 归一)
        omega: [1, F, T] 连续落点 (bin, 含 Δω)
        sigma: [1, F, T] 核宽 (bin)
    Returns:
        (x_full [T] numpy, dict name -> [T] numpy, Σh/N 标度)
    """
    # 行归一的纯重排算子 (不除 W_main —— 那是显示标定)
    O = conserved_reassign(V, omega, sigma, w_main=None)        # complex
    N = 2 * V.shape[1]                       # N_F = N/2
    hl = LONG_HLENGTH + 1 - (LONG_HLENGTH % 2)
    scale = float(gaussian_window(hl).sum()) / N                 # Σh / N

    # ── DC 边界泄漏修正 (2026-11-15) ─────────────────────────────
    # DC bin 的瞬时频率没有定义, ω̂(0) 是噪声, 重排会把 k=0 的质量散射到 k≥1。
    # 单边反演对 k≥1 是 2 倍计权, 这批泄漏于是被算两次 —— 实测它占全带误差的
    # 96–99% (c0 8.8e-2 → 3.4e-3)。算子本身质量守恒 (Σ_k O ≡ Σ_k V, 实测 1e-16),
    # 所以正确的修正只是把这批越界质量从 DC 项里扣掉:
    #   Re O(0) + 2Σ_{k≥1}Re O(k) − Re δ  ≡  Re V(0) + 2Σ_{k≥1}Re V(k)
    # 即精确还原成直接用 V 的单边反演。只在含 DC 的带 (k_lo==0) 里扣除。
    # ⚠ 泄漏质量若被 ω̂(0) 送到 BPF/2xBPF 带内, 那部分无法在此分离, 仍然残留。
    leak = (O[0, 1:].sum(0) - V[0, 1:].sum(0))                  # complex [T]

    def _sum_bins(k_lo: int, k_hi: int) -> torch.Tensor:
        """频带 [k_lo, k_hi) 的单边反演 (DC 项 1 倍, 交流项 2 倍)。"""
        acc = torch.zeros(O.shape[-1], dtype=torch.float64, device=O.device)
        if k_lo == 0:
            acc = acc + (O[0, 0] - leak).real.to(torch.float64)
            k_lo = 1
        if k_hi > k_lo:
            acc = acc + 2.0 * O[0, k_lo:k_hi].real.sum(0).to(torch.float64)
        return acc * scale

    x_full = _sum_bins(0, V.shape[1]).cpu().numpy()   # 全带 (缺 Nyquist bin)
    out = {}
    for lo, hi, name, _ in bands:
        k_lo = int(round(lo / (FS / N)))
        k_hi = int(round(hi / (FS / N)))
        out[name] = _sum_bins(k_lo, k_hi).cpu().numpy()
    return x_full, out, scale, leak


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, default=ROOT / '5_dataset.npz')
    ap.add_argument('--sast_ckpt', type=Path,
                    default=ROOT / 'sast_checkpoints' / 'v4_gat2' / 'best.pt')
    ap.add_argument('--class', dest='cls', type=int, default=None,
                    help='取该类的第一个测试样本')
    ap.add_argument('--sample', type=int, default=None,
                    help='训练池下标 (优先于 --class)')
    ap.add_argument('--split', default='test', choices=['train', 'val', 'test'])
    ap.add_argument('--t0', type=float, default=0.0, help='绘图起始时间 (s)')
    ap.add_argument('--t1', type=float, default=None, help='绘图结束时间 (s)')
    ap.add_argument('--out', type=Path, default=ROOT / 'infer_out_recon')
    ap.add_argument('--split_protocol', default='random',
                    choices=['random', 'block'],
                    help='block=第 2 章 32 工况链无重叠切分')
    ap.add_argument('--condition_file', type=Path,
                    default=Path('D:/aifile/new_ts2vec0/condition_split.npz'))
    args = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if args.split_protocol == 'block':
        from scripts.data.block_split import load_all_pools, load_block_split
        X_tr, y_tr = load_all_pools(args.data)
        _spl = load_block_split(args.condition_file, data_path=args.data)
        splits = {k: [(int(y_tr[i]), int(i)) for i in _spl[k]]
                  for k in ('train', 'val', 'test')}
        X_te = X_tr
    else:
        X_tr, y_tr, X_te, y_te = load_pools(args.data)
        splits = build_split(y_tr, y_te)

    # ── 选样本 ────────────────────────────────────────────
    if args.sample is not None:
        idx, cls = args.sample, int(y_tr[args.sample])
        x_np = X_tr[idx]
    else:
        cls = 3 if args.cls is None else args.cls
        cand = [i for c, i in splits[args.split] if c == cls]
        if not cand:
            raise SystemExit(f'{args.split} 里没有 class {cls} 的样本')
        idx = cand[0]
        x_np = X_tr[idx] if args.split != 'test' else X_te[idx]
    x_np = np.asarray(x_np, np.float32)
    if x_np.ndim > 1:
        x_np = x_np[:, 0]

    # ── 模型 ──────────────────────────────────────────────
    ck = (torch.load(args.sast_ckpt, map_location=device, weights_only=False)
          if args.sast_ckpt and Path(args.sast_ckpt).exists() else None)
    _a = (ck or {}).get('args', {}) or {}
    if not isinstance(_a, dict):
        _a = vars(_a)
    model = SASTv4(use_gat=True, gat_kwargs=dict(
        use_absence_gate=bool(_a.get('use_absence_gate', True)),
        use_delta_omega=not bool(_a.get('no_delta_omega', False)),
        feat_norm=_a.get('feat_norm', 'cross_node'))).to(device).eval()
    loaded = False
    if ck is not None:
        missing, unexpected = model.load_state_dict(ck.get('state_dict', ck),
                                                   strict=False)
        extra = set(missing) - {'gat.loge_mu', 'gat.loge_std'}
        if extra or unexpected:
            raise RuntimeError(f'权重不匹配: {missing} {unexpected}')
        loaded = True
    print(f'SAST v4 权重={args.sast_ckpt}  已加载={loaded}')

    xt = torch.from_numpy(x_np).unsqueeze(0).to(device)
    with torch.no_grad():
        T, d = model(xt, return_detail=True, detach_frontend=True)
        V = stft_complex(xt.cpu(), LONG_HLENGTH).to(device)      # complex128
        x_full, parts, scale, leak = reconstruct(V, d['omega'], d['sigma'],
                                                 d['freqs'])

    x_ref = x_np.astype(np.float64)
    rel = np.linalg.norm(x_full[:len(x_ref)] - x_ref) / np.linalg.norm(x_ref)
    print(f'全带反演 vs 原始: 相对 RMS 误差 {rel:.2e}  (受限于未返回的 Nyquist bin)')

    # ── 出图 ──────────────────────────────────────────────
    t = np.arange(len(x_ref)) / FS
    sel = (t >= args.t0) & (t <= (args.t1 if args.t1 else t[-1]))
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(4, 1, figsize=(11, 9), sharex=True)
    axes[0].plot(t[sel], x_ref[sel], color='0.25', lw=0.6)
    axes[0].set_ylabel('x(t)')
    axes[0].set_title(f'{EN_NAMES[cls]}  sample {idx}  —  original mixed waveform',
                      fontsize=10)
    for ax, (lo, hi, name, desc) in zip(axes[1:], BANDS):
        y = parts[name]
        ax.plot(t[sel], y[sel], lw=0.8)
        extra = '  (incl. DC)' if lo == 0 else ''
        ax.set_ylabel('amp')
        ax.set_title(f'{name}  [{lo:g}, {hi:g}) Hz{extra}  —  {desc}',
                     fontsize=9)
    axes[-1].set_xlabel('t (s)')
    fig.suptitle('SAST v4 modal separation by complex single-sided inversion', y=0.995)
    fig.tight_layout()
    png = out / f'recon_c{cls}_p{idx:05d}.png'
    fig.savefig(png, dpi=140)
    plt.close(fig)

    rms = {k: float(np.sqrt(np.mean(v**2))) for k, v in parts.items()}
    rec = {
        'class': cls, 'class_name': CLASS_NAMES[cls], 'pool_index': int(idx),
        'split': args.split, 'loaded_checkpoint': loaded,
        'w_main': float(d['w_main']), 'scale_sigma_h_over_N': scale,
        'full_band_rel_rms_err': float(rel),
        'dc_leak_rms': float(leak.abs().mean().item()),
        'band_rms': rms,
        'beta_mean_by_band': {
            name: float(d['beta'][0, int(round(lo / 0.5)):int(round(hi / 0.5))].mean())
            for lo, hi, name, _ in BANDS},
        'w_node_mean': {r.name: float(d['w_node'][0, i].mean())
                        for i, r in enumerate(model.regions)},
    }
    with open(out / f'recon_c{cls}_p{idx:05d}.json', 'w', encoding='utf-8') as fh:
        json.dump(rec, fh, ensure_ascii=False, indent=2)
    print(f'带内 RMS: ' + '  '.join(f'{k}={v:.4f}' for k, v in rms.items()))
    print(f'输出 -> {png}')


if __name__ == '__main__':
    main()
