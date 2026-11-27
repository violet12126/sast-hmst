"""路线一A 的**群体口径**: 逐样本精确频带 Shapley, 按类聚合
================================================================

`explain_sast.py` 的路线一A 只对每类 1 个样本出图 (2^5 次前向)。要回答
"空转 c0 的 90-105 Hz 归因是否异常抬升" 这种群体问题, 需要把 Shapley
搬到整个测试集上, 再按类求均值。

产物 (JSON + 终端表):

  * ``phi[class, band]``      —— 真类中心的 logit Shapley 均值 (signed)
  * ``absphi[class, band]``   —— |phi| 均值 (证据强度)
  * ``ratio_B5 = phi_B5 / mean(phi_B1..B4)``  —— 直接对照带间保留率 3.13×

一切渲染/遮挡/价值函数都与 ``explain_sast.run_shapley`` 完全一致 (同一个
``render_tensor`` / ``image_peak`` / 15% 分位背景 / centered_logit), 因此
与路线一A 的单样本图同口径。

用法
----
  python -m scripts.analysis.shapley_band_population \
      --checkpoint cnn_checkpoints_r1/arch/<run>/best.pt \
      --sast_checkpoint sast_checkpoints/v4_gat_r1/best.pt \
      --arch tfspecnet_lite --freq_zones 32 \
      --out results/shapley_band_population.json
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

from explain_sast import (
    render_tensor,                                    # noqa: E402
    BANDS, build_background, image_peak, run_shapley,
)
from models.sast_v4 import SASTv4                             # noqa: E402
from models.tf_specnet import TFSpecNet                       # noqa: E402
from models.cnn_tfr import SmallResCNN, load_small_res_cnn    # noqa: E402
from scripts.data.build_cnn_tfr_dataset import (              # noqa: E402
    CLASS_NAMES, build_split, load_pools,
)

FS = 1000.0


def build_cnn(args, device):
    if args.arch == 'tfspecnet_lite':
        m = TFSpecNet(num_classes=5, widths=(16, 24, 32, 32),
                      freq_bins_pool=args.freq_zones, use_embed=False).to(device)
        ck = torch.load(args.checkpoint, map_location=device, weights_only=False)
        m.load_state_dict(ck.get('state_dict', ck))
        return m.eval()
    return load_small_res_cnn(args.checkpoint, device,
                              freq_bins=args.freq_bins)[0]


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
    ap.add_argument('--checkpoint', type=Path, required=True,
                    help='下游 CNN 权重')
    ap.add_argument('--sast_checkpoint', type=Path,
                    default=ROOT / 'sast_checkpoints' / 'v4_gat_r1' / 'best.pt')
    ap.add_argument('--arch', default='tfspecnet_lite',
                    choices=['smallres', 'tfspecnet_lite'])
    ap.add_argument('--freq_zones', type=int, default=32)
    ap.add_argument('--freq_bins', type=int, default=64)
    ap.add_argument('--split', default='test', choices=['test', 'val'])
    ap.add_argument('--split_protocol', default='random',
                    choices=['random', 'block'],
                    help='block=第 2 章 32 工况链无重叠切分 (用 --split test 即 bte)')
    ap.add_argument('--condition_file', type=Path,
                                        default=Path(r'D:/aifile/new_ts2vec0/condition_split.npz'))
    ap.add_argument('--source', default='T', choices=['T', 'S_base'],
                    help='对哪一路时频图做 Shapley; S_base 用于排除分段 β 的背景台阶')
    ap.add_argument('--classes', default='',
                    help='只跑这些类, 逗号分隔 (缺省全部)')
    ap.add_argument('--per_class', type=int, default=0, help='0 = 全取')
    ap.add_argument('--bg_pct', type=float, default=15.0)
    ap.add_argument('--bg_samples', type=int, default=40)
    ap.add_argument('--mode', default='centered_logit',
                    choices=['centered_logit', 'prob'])
    ap.add_argument('--save_per_sample', action='store_true',
                    help='额外保存逐样本 phi 与预测类, 便于按"判对/判错"分组')
    ap.add_argument('--out', type=Path,
                    default=ROOT / 'results' / 'shapley_band_population.json')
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
    print(f'CNN   = {args.checkpoint}  arch={args.arch}')
    print(f'SAST  = {args.sast_checkpoint}')

    train_idx = [i for _, i in splits['train']]
    if args.source == 'T':
        bg = build_background(sast, X, train_idx, args.bg_pct, args.bg_samples)
    else:
        # S_base 路: 背景也要在同一路上统计, 否则掩蔽基准与被解释图不同源
        pick = train_idx
        if len(pick) > args.bg_samples:
            import numpy as _np
            sel = _np.linspace(0, len(pick) - 1, args.bg_samples).astype(int)
            pick = [pick[i] for i in sel]
        acc = []
        with torch.no_grad():
            for i in pick:
                xx = torch.from_numpy(np.asarray(X[i], np.float32)).unsqueeze(0).to(device)
                _, dd = sast(xx, return_detail=True)
                acc.append(dd['S_base'][0].cpu().numpy()[:, ::10])
        import numpy as _np
        bg = _np.percentile(_np.stack(acc, 0), args.bg_pct, axis=(0, 2)).astype(_np.float32)
    print(f'背景谱: {len(bg)} bin ({args.bg_pct:.0f}% 分位, {args.bg_samples} 样本)')

    items = splits[args.split]
    if args.classes:
        keep_cls = {int(t) for t in args.classes.split(',') if t.strip()}
        items = [(c, i) for c, i in items if c in keep_cls]
    if args.per_class:
        keep, cnt = [], {}
        for c, i in items:
            if cnt.get(c, 0) < args.per_class:
                keep.append((c, i)); cnt[c] = cnt.get(c, 0) + 1
        items = keep
    src = Xte if args.split == 'test' else X
    print(f'{args.split}: {len(items)} 条, 每类 '
          + ' '.join(f'{CLASS_NAMES[c]}={sum(1 for cc, _ in items if cc == c)}'
                     for c in range(5)))

    M = len(BANDS)
    phi_sum = np.zeros((5, M)); abs_sum = np.zeros((5, M))
    cnt = np.zeros(5, dtype=int)
    per_sample = []          # (class, pool_idx, pred, phi[:, class])
    for n, (c, i) in enumerate(items):
        x = torch.from_numpy(np.asarray(src[i], np.float32)).unsqueeze(0).to(device)
        with torch.no_grad():
            T, d = sast(x, return_detail=True)
            freqs = d['freqs'].cpu().numpy()
            mag = (T if args.source == 'T' else d[args.source])[0].cpu().numpy()
        t = np.arange(mag.shape[1], dtype=np.float64) / FS
        vmax = image_peak(mag, freqs)
        phi, _ = run_shapley(cnn, mag, freqs, t, bg, vmax, device,
                             mode=args.mode)
        with torch.no_grad():
            lg = cnn(render_tensor(mag, freqs, t, vmax).unsqueeze(0).to(device))[0]
        pred = int(lg.argmax())
        per_sample.append((c, int(i), pred, phi[:, c].copy()))
        phi_sum[c] += phi[:, c]
        abs_sum[c] += np.abs(phi[:, c])
        cnt[c] += 1
        if (n + 1) % 25 == 0 or n + 1 == len(items):
            print(f'  {n + 1}/{len(items)}', flush=True)

    names = [b[2] for b in BANDS]
    phi_mean = phi_sum / np.maximum(cnt, 1)[:, None]
    abs_mean = abs_sum / np.maximum(cnt, 1)[:, None]
    print('\n=== 真类 logit 的频带 Shapley 均值 (signed) ===')
    print(f'{"class":8s}' + ''.join(f'{nm:>14s}' for nm in names))
    for c in range(5):
        print(f'{CLASS_NAMES[c]:8s}' + ''.join(f'{phi_mean[c, m]:14.4f}' for m in range(M)))
    print('\n=== |Shapley| 均值 (证据强度) ===')
    print(f'{"class":8s}' + ''.join(f'{nm:>14s}' for nm in names))
    for c in range(5):
        print(f'{CLASS_NAMES[c]:8s}' + ''.join(f'{abs_mean[c, m]:14.4f}' for m in range(M)))

    i5 = [m for m, b in enumerate(BANDS) if abs(b[0] - 90.0) < 1e-6][0]
    others = [m for m in range(M) if m != i5]
    print('\n=== 90-105 Hz 相对其余四带的归因比 ===')
    for c in range(5):
        r = phi_mean[c, i5] / max(np.mean(phi_mean[c, others]), 1e-9)
        ra = abs_mean[c, i5] / max(np.mean(abs_mean[c, others]), 1e-9)
        print(f'  {CLASS_NAMES[c]:6s}  signed 比={r:6.2f}   |phi| 比={ra:6.2f}')

    if args.save_per_sample:
        np.savez(str(args.out).replace('.json', '_per_sample.npz'),
                 cls=np.array([t[0] for t in per_sample]),
                 idx=np.array([t[1] for t in per_sample]),
                 pred=np.array([t[2] for t in per_sample]),
                 phi=np.stack([t[3] for t in per_sample]))
        print('per-sample ->', str(args.out).replace('.json', '_per_sample.npz'))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    json.dump({'bands': [list(b) for b in BANDS], 'source': args.source,
               'n_per_class': cnt.tolist(),
               'phi_mean': phi_mean.tolist(), 'abs_mean': abs_mean.tolist()},
              open(args.out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(f'\n-> {args.out}')


if __name__ == '__main__':
    main()
