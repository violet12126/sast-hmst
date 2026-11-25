"""GradientSHAP (Block 索引) —— 连续的像素/频带归因, 与路线一A 的精确 Shapley 互补
================================================================================

定义 (Sundararajan 的 integrated gradients 期望形式):

    GS(x) = E_{α~U(0,1)} [ ∂ f_c(x_base + α(x − x_base)) / ∂ x · (x − x_base) ]

  * ``x``      渲染后的 CNN 输入 [3,H,W]; ``x_base`` 为背景谱渲染出的基线
  * 采样 α 为 ``n_steps`` 个等距点 (中点法则)
  * 输出按频率行汇总 → 每条频率行的归因; 再按 B1–B5 五带聚合, 与路线一A
    的精确 Shapley 对照 (两者量纲同为 centered-logit)

不依赖 captum, 直接用 autograd —— 本仓库的渲染链路是自定义的
(JPEG 往返 + 中央裁), captum 的 noise-tunnel 包装反而更绕。

用法
----
  python -m scripts.analysis.gradient_shap_block --per_class 59 \
      --out results/gradshap_block.npz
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

from explain_sast import BANDS, image_peak, render_tensor     # noqa: E402
from models.tf_specnet import TFSpecNet                       # noqa: E402
from scripts.data.block_split import load_all_pools, load_block_split  # noqa: E402
from scripts.data.build_cnn_tfr_dataset import CLASS_NAMES    # noqa: E402

FS = 1000.0


def build_cnn(path, device, zones=32):
    m = TFSpecNet(num_classes=5, widths=(16, 24, 32, 32),
                  freq_bins_pool=zones, use_embed=False).to(device).eval()
    ck = torch.load(path, map_location=device, weights_only=False)
    m.load_state_dict(ck.get('state_dict', ck))
    return m


def build_sast(path, device):
    from models.sast_v4 import SASTv4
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
                    default=Path('D:/aifile/new_ts2vec0/condition_split.npz'))
    ap.add_argument('--checkpoint', type=Path,
                    default=ROOT / 'cnn_checkpoints_block' / 'arch' / 'sast' / 'best.pt')
    ap.add_argument('--sast_checkpoint', type=Path,
                    default=ROOT / 'sast_checkpoints' / 'v4_gat_block' / 'best.pt')
    ap.add_argument('--per_class', type=int, default=59)
    ap.add_argument('--n_steps', type=int, default=20)
    ap.add_argument('--out', type=Path,
                    default=ROOT / 'results' / 'gradshap_block.npz')
    args = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    X, y = load_all_pools(args.data)
    spl = load_block_split(args.condition_file, data_path=args.data)
    items, cnt = [], {}
    for i in spl['test']:
        c = int(y[i])
        if cnt.get(c, 0) < args.per_class:
            items.append((c, int(i))); cnt[c] = cnt.get(c, 0) + 1
    print(f'{len(items)} 条, 每类 ' + ' '.join(
        f'{CLASS_NAMES[c]}={sum(1 for cc, _ in items if cc == c)}' for c in range(5)))

    cnn = build_cnn(args.checkpoint, device)
    sast = build_sast(args.sast_checkpoint, device)

    # 背景基线: 训练集前 40 条 T 的 15% 分位谱 (与路线一A 同口径)
    tr = spl['train'][:40]
    acc = []
    with torch.no_grad():
        for i in tr:
            xt = torch.from_numpy(np.asarray(X[i], np.float32)).unsqueeze(0).to(device)
            T = sast(xt)[0].cpu().numpy()
            acc.append(T[:, ::10])
    bg = np.percentile(np.stack(acc, 0), 15, axis=(0, 2)).astype(np.float32)

    rows = []          # 每条频率行的归因 (原始 656 行 -> 对应 Hz)
    band_phi = {c: np.zeros(len(BANDS)) for c in range(5)}
    counts = np.zeros(5, dtype=int)
    for n, (c, i) in enumerate(items):
        x = np.asarray(X[i], np.float32).reshape(-1)
        xt = torch.from_numpy(x).unsqueeze(0).to(device)
        with torch.no_grad():
            T, d = sast(xt, return_detail=True)
            freqs = d['freqs'].cpu().numpy()
            mag = T[0].cpu().numpy()
        vmax = image_peak(mag, freqs)
        t = np.arange(mag.shape[1], dtype=np.float64) / FS
        xin = render_tensor(mag, freqs, t, vmax).unsqueeze(0).to(device)
        xbase = render_tensor(np.tile(bg[:, None], (1, mag.shape[1])),
                              freqs, t, vmax).unsqueeze(0).to(device)
        diff = xin - xbase
        grads = torch.zeros_like(xin)
        for k in range(args.n_steps):
            a = (k + 0.5) / args.n_steps
            xi = (xbase + a * diff).clone().requires_grad_(True)
            lg = cnn(xi)[0]
            z = lg - lg.mean()
            cnn.zero_grad(set_to_none=True)
            z[c].backward()
            grads += xi.grad.detach()
        attr = (grads / args.n_steps * diff).sum(dim=1)[0]      # [H, W]
        # 每条频率行的归因 = 该行所有时刻之和 (用 sum 不用 mean:
        # mean 会额外除以 W=656, 把量纲压到 1e-3, 无法与路线一A 的
        # logit 单位 Shapley 对照)
        rows.append(attr.sum(dim=1).cpu().numpy())
        # 按带聚合 (H 行 -> 0..F_MAX)
        # ⚠ 渲染缓冲区的第 0 行是**最高频**(tfr_to_rgb 用 origin='upper'),
        # 因此行索引 -> Hz 必须降序映射。用升序会把 B1/B5 对调 —— 2026-11-25
        # 初版就是这个错, 空转的归因被算到 B3/B4 上, 与路线一A 完全对不上。
        hz = np.linspace(250.0, 0.0, attr.shape[0])
        for bi, (lo, hi, _) in enumerate(BANDS):
            m = (hz >= lo) & (hz < hi)
            band_phi[c][bi] += float(rows[-1][m].sum())
        counts[c] += 1
        if (n + 1) % 25 == 0:
            print(f'  {n + 1}/{len(items)}', flush=True)

    names = [b[2] for b in BANDS]
    print('\n=== GradientSHAP 频带归因 (真类, 均值) ===')
    print(f'{"class":8s}' + ''.join(f'{nm:>14s}' for nm in names))
    for c in range(5):
        if counts[c]:
            v = band_phi[c] / counts[c]
            print(f'{CLASS_NAMES[c]:8s}' + ''.join(f'{x:14.4f}' for x in v))
    print('\n=== 与路线一A 的 90-105 Hz 归因比 (B5 / 其余四带均值) ===')
    for c in range(5):
        if counts[c]:
            v = band_phi[c] / counts[c]
            print(f'  {CLASS_NAMES[c]:6s} ratio={v[4] / max(np.mean(np.delete(v, 4)), 1e-9):6.2f}')

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out,
             band_phi=np.array([band_phi[c] / max(counts[c], 1) for c in range(5)]),
             counts=counts, bands=np.array(names))
    print(f'\n-> {args.out}')


if __name__ == '__main__':
    main()
