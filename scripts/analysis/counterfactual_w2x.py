"""路线一B 算子反事实: 强制 w_2xBPF = 0.90, 区分两类捷径
=========================================================

背景: 空转 c0 的 90-105 Hz 频带 Shapley 很高 (+5.75)。这可能是

  * 类型 I  (带间对比度) —— 分类器看"[90,105) 比邻带亮 3.13 倍"
  * 类型 II (带内底噪)   —— 分类器看"90-105 分区内的弥散底噪没被压暗"
  * 真实物理             —— 分类器看"90-105 里没有锐利脊线"

`S_base` 对照只能排除类型 I: 对空转而言, T 在 B5 保留了 78% 的 S_base,
两者在该分区内的像素亮度接近, 所以类型 II 在 S_base 上同样会被触发。

本实验只改**算子**: 保持输入波形与其余频带不变, 仅在生成 T 时把
``w_node[:, 2xBPF, :]`` 强制为 0.90 (与加载类同量级), 于是:

  * 类型 I 的带间台阶 —— 仍然存在 (90-105 依然比 105+ 亮)
  * 类型 II 的带内底噪 —— **被消除** (压暗到 ~0.24)
  * "有没有 100 Hz 脊线" —— 完全不变

判读:
  B5 Shapley 不跌 + 召回不崩  → 分类器看的是"没有脊线"(真实物理)
  B5 Shapley 暴跌 / 召回崩    → 分类器利用了 SAST 放松挤压留下的底噪特征
                                 (也是合法证据, 但论文措辞必须改)

用法
----
  python -m scripts.analysis.counterfactual_w2x \
      --checkpoint cnn_checkpoints_r1/arch/sast/best.pt \
      --sast_checkpoint sast_checkpoints/v4_gat_r1/best.pt \
      --classes 0 --per_class 59
"""
from __future__ import annotations

import argparse
import json
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch                                                  # noqa: E402

from explain_sast import BANDS, build_background, image_peak, run_shapley  # noqa: E402
from scripts.analysis.shapley_band_population import (        # noqa: E402
    build_cnn, build_sast,
)
from scripts.data.build_cnn_tfr_dataset import (              # noqa: E402
    CLASS_NAMES, build_split, load_pools,
)

FS = 1000.0


@contextmanager
def forced_w(sast, node_idx: int, value: float):
    """临时把某节点的 w 钉在常数上 (只改 GAT 输出, 不改模型参数)。"""
    orig = sast.gat.forward

    def patched(feat, presence=None, absence=None):
        out = orig(feat, presence, absence)
        w = out['w_node'].clone()
        w[:, node_idx, :] = value
        out = dict(out)
        out['w_node'] = w
        return out

    sast.gat.forward = patched
    try:
        yield
    finally:
        sast.gat.forward = orig


@torch.no_grad()
def evaluate(sast, cnn, X, idx, cls, bg, device, source='T'):
    """返回 (recall, mean centered logit of true class, B5 phi mean, phi_all)."""
    phi_acc = np.zeros(len(BANDS)); n = 0
    ok = 0; lg = []
    for i in idx:
        x = torch.from_numpy(np.asarray(X[i], np.float32)).unsqueeze(0).to(device)
        T, d = sast(x, return_detail=True)
        freqs = d['freqs'].cpu().numpy()
        mag = (T if source == 'T' else d[source])[0].cpu().numpy()
        t = np.arange(mag.shape[1], dtype=np.float64) / FS
        vmax = image_peak(mag, freqs)
        # 分类
        from explain_sast import render_tensor
        xc = render_tensor(mag, freqs, t, vmax).unsqueeze(0).to(device)
        logit = cnn(xc)[0].cpu().numpy().astype(np.float64)
        z = logit - logit.mean()
        ok += int(logit.argmax() == cls)
        lg.append(z[cls])
        # Shapley
        phi, _ = run_shapley(cnn, mag, freqs, t, bg, vmax, device,
                             mode='centered_logit')
        phi_acc += phi[:, cls]
        n += 1
    return {'recall': ok / max(n, 1), 'clogit_true': float(np.mean(lg)),
            'phi': (phi_acc / max(n, 1)).tolist(), 'n': n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, default=ROOT / '5_dataset.npz')
    ap.add_argument('--checkpoint', type=Path, required=True)
    ap.add_argument('--sast_checkpoint', type=Path,
                    default=ROOT / 'sast_checkpoints' / 'v4_gat_r1' / 'best.pt')
    ap.add_argument('--arch', default='tfspecnet_lite')
    ap.add_argument('--freq_zones', type=int, default=32)
    ap.add_argument('--classes', default='0')
    ap.add_argument('--split_protocol', default='random',
                    choices=['random', 'block'])
    ap.add_argument('--condition_file', type=Path,
                                        default=Path(r'D:/aifile/new_ts2vec0/condition_split.npz'))
    ap.add_argument('--per_class', type=int, default=59)
    ap.add_argument('--force_value', type=float, default=0.90)
    ap.add_argument('--bg_pct', type=float, default=15.0)
    ap.add_argument('--bg_samples', type=int, default=40)
    ap.add_argument('--out', type=Path,
                    default=ROOT / 'results' / 'counterfactual_w2x.json')
    args = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if args.split_protocol == 'block':
        from scripts.data.block_split import load_all_pools, load_block_split
        X, y = load_all_pools(args.data)
        _spl = load_block_split(args.condition_file, data_path=args.data)
        splits = {k: [(int(y[i]), int(i)) for i in _spl[k]]
                  for k in ('train', 'val', 'test')}
        Xte = X
    else:
        X, y, Xte, yte = load_pools(args.data)
        splits = build_split(y, yte)
    cnn = build_cnn(args, device)
    sast = build_sast(args.sast_checkpoint, device)
    train_idx = [i for _, i in splits['train']]
    bg = build_background(sast, X, train_idx, args.bg_pct, args.bg_samples)
    print(f'CNN={args.checkpoint}\nSAST={args.sast_checkpoint}\n背景 {len(bg)} bin')

    classes = [int(t) for t in args.classes.split(',') if t.strip()]
    res = {}
    for c in classes:
        idx = [i for cc, i in splits['test'] if cc == c][:args.per_class]
        print(f'\n===== class {c} {CLASS_NAMES[c]}  n={len(idx)} =====', flush=True)
        base = evaluate(sast, cnn, Xte, idx, c, bg, device)
        print(f'  原始 T        : recall={base["recall"]:.3f} '
              f'clogit={base["clogit_true"]:+.3f} '
              f'B5={base["phi"][4]:+.3f}')
        with forced_w(sast, 2, args.force_value):
            cf = evaluate(sast, cnn, Xte, idx, c, bg, device)
        print(f'  w_2x={args.force_value:.2f} 反事实: recall={cf["recall"]:.3f} '
              f'clogit={cf["clogit_true"]:+.3f} B5={cf["phi"][4]:+.3f}')
        print('  逐带 phi: ' + '  '.join(f'{b[2]}={v:+.2f}'
                                        for b, v in zip(BANDS, cf['phi'])))
        res[c] = {'base': base, 'cf': cf, 'force_value': args.force_value,
                  'bands': [b[2] for b in BANDS]}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(args.out, 'w', encoding='utf-8'),
              ensure_ascii=False, indent=1)
    print(f'\n-> {args.out}')


if __name__ == '__main__':
    main()
