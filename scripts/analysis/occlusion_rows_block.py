"""逐频率行遮挡 (Block 索引) —— 非参数化的局部因果检验
========================================================

对每条 1 Hz 频率带: 把该带在 TFR 上替换成背景谱, 重新渲染, 记录真类
centered-logit 的变化 Δ = z(x) − z(x_occluded)。

  正值 = 该行对真类有证据贡献; 负值 = 该行的存在反而在反对该类别。

与 Shapley/GradientSHAP 的关系: 遮挡是"单行独立移除"的边际效应, 不满足
可加完备性, 但对**局部性**(90-105 Hz 的归因是否集中在空转)更直观, 且
不依赖梯度。三者互相校验。

用法
----
  python -m scripts.analysis.occlusion_rows_block --classes 0 --per_class 59 \
      --out results/occlusion_rows_block.npz
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch                                                  # noqa: E402

from explain_sast import image_peak, render_tensor            # noqa: E402
from scripts.analysis.gradient_shap_block import build_cnn, build_sast  # noqa: E402
from scripts.data.block_split import load_all_pools, load_block_split   # noqa: E402
from scripts.data.build_cnn_tfr_dataset import CLASS_NAMES    # noqa: E402

FS = 1000.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, default=ROOT / '5_dataset.npz')
    ap.add_argument('--condition_file', type=Path,
                    default=Path('D:/aifile/new_ts2vec0/condition_split.npz'))
    ap.add_argument('--checkpoint', type=Path,
                    default=ROOT / 'cnn_checkpoints_block' / 'arch' / 'sast' / 'best.pt')
    ap.add_argument('--sast_checkpoint', type=Path,
                    default=ROOT / 'sast_checkpoints' / 'v4_gat_block' / 'best.pt')
    ap.add_argument('--classes', default='0')
    ap.add_argument('--per_class', type=int, default=59)
    ap.add_argument('--row_hz', type=float, default=1.0)
    ap.add_argument('--out', type=Path,
                    default=ROOT / 'results' / 'occlusion_rows_block.npz')
    args = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    X, y = load_all_pools(args.data)
    spl = load_block_split(args.condition_file, data_path=args.data)
    classes = [int(t) for t in args.classes.split(',') if t.strip()]

    cnn = build_cnn(args.checkpoint, device)
    sast = build_sast(args.sast_checkpoint, device)
    acc = []
    with torch.no_grad():
        for i in spl['train'][:40]:
            xt = torch.from_numpy(np.asarray(X[i], np.float32)).unsqueeze(0).to(device)
            acc.append(sast(xt)[0].cpu().numpy()[:, ::10])
    bg = np.percentile(np.stack(acc, 0), 15, axis=(0, 2)).astype(np.float32)

    grid = np.arange(0.0, 250.0, args.row_hz)
    res = {}
    for c in classes:
        items = [int(i) for i in spl['test'] if int(y[i]) == c][:args.per_class]
        prof = np.zeros(len(grid))
        for n, i in enumerate(items):
            x = np.asarray(X[i], np.float32).ravel()
            xt = torch.from_numpy(x).unsqueeze(0).to(device)
            with torch.no_grad():
                T, d = sast(xt, return_detail=True)
                freqs = d['freqs'].cpu().numpy()
                mag = T[0].cpu().numpy()
                vmax = image_peak(mag, freqs)
                t = np.arange(mag.shape[1], dtype=np.float64) / FS
                xin = render_tensor(mag, freqs, t, vmax).unsqueeze(0).to(device)
                lg = cnn(xin)[0]
                z0 = float(lg[c] - lg.mean())
                for k, f0 in enumerate(grid):
                    m = (freqs >= f0) & (freqs < f0 + args.row_hz)
                    if not m.any():
                        continue
                    mm = mag.copy()
                    mm[m] = bg[m][:, None]
                    xi = render_tensor(mm, freqs, t, vmax).unsqueeze(0).to(device)
                    lg2 = cnn(xi)[0]
                    prof[k] += z0 - float(lg2[c] - lg2.mean())
            if (n + 1) % 20 == 0:
                print(f'  class {c}: {n + 1}/{len(items)}', flush=True)
        prof /= max(len(items), 1)
        res[c] = prof
        m5 = (grid >= 90) & (grid < 105)
        mrest = ~m5
        print(f'class {c} {CLASS_NAMES[c]}: 90-105 平均 Δ={prof[m5].mean():+.3f}  '
              f'其余平均={prof[mrest].mean():+.3f}  比值={prof[m5].mean()/max(abs(prof[mrest].mean()),1e-9):.2f}')
        top = np.argsort(-prof)[:5]
        print('  Top-5 行: ' + ', '.join(f'{grid[k]:.0f}Hz({prof[k]:+.2f})' for k in top))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, grid=grid,
             **{f'class_{c}': res[c] for c in res})
    print(f'\n-> {args.out}')


if __name__ == '__main__':
    main()
