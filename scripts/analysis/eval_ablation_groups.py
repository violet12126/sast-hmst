"""SAST v4 结构消融评估: Group A / B / C 在干净集与零样本加噪集上的对比
=====================================================================

三组定义 (见 models/sast_gat_v4.py 的 ``feat_norm``):

    C  完整 GAT                     (no_edges=False, feat_norm=cross_node)
    A  去消息传递, 保留跨节点 logE   (no_edges=True,  feat_norm=cross_node)
    B  去消息传递, 训练集逐节点固定  (no_edges=True,  feat_norm=fixed_node)

报告口径 (每个 checkpoint × 每个 SNR 档):

  * ``loss`` / ``re_2d`` / ``tear`` —— 与训练同口径的物理损失 (越低越好)
  * ``w_2xBPF`` 逐类均值±标准差
  * 空转 vs 加载四类的**分离度**: 均值差 / 合并标准差, 以及阈值命中率
  * ``var_t(w)`` —— 时间平稳性

加噪是**零样本**的: 用干净数据训练好的权重, 只在评估时注入 AWGN
(``scripts/data/awgn.py``, 逐样本功率 + 逐样本确定性种子)。

用法
----
  python -m scripts.analysis.eval_ablation_groups \
      --ckpt sast_checkpoints/v4_gat_r1/best.pt \
      --ckpt sast_checkpoints/v4_ablate_A/best.pt \
      --ckpt sast_checkpoints/v4_ablate_B/best.pt \
      --snr -inf --snr 0 --out results/ablation_groups.json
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
from models.sast_v4_losses import sast_v4_loss                # noqa: E402
from scripts.data.awgn import add_awgn                        # noqa: E402
from scripts.data.build_cnn_tfr_dataset import (              # noqa: E402
    CLASS_NAMES, build_split, dedup_train_pool, load_pools,
)

DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def build_from_ckpt(ckpt_path: Path):
    ck = torch.load(ckpt_path, map_location=DEV, weights_only=False)
    a = ck.get('args', {}) or {}
    if not isinstance(a, dict):                      # 兼容 Namespace
        a = vars(a)
    model = SASTv4(
        use_gat=True,
        gat_kwargs=dict(
            use_absence_gate=bool(a.get('use_absence_gate', False)),
            no_edges=bool(a.get('no_edges', False)),
            use_delta_omega=not bool(a.get('no_delta_omega', True)),
            feat_norm=a.get('feat_norm', 'cross_node'),
        )).to(DEV).eval()
    sd = ck['state_dict']
    # 2026-11-23 之前训练的 checkpoint 没有 loge_mu/loge_std (cross_node 用不到)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    extra = set(missing) - {'gat.loge_mu', 'gat.loge_std'}
    if extra or unexpected:
        raise RuntimeError(f'权重不匹配: missing={missing} unexpected={unexpected}')
    return model, ck


@torch.no_grad()
def evaluate(model, X, idx, snr_db: float, base_seed: int = 2026,
             batch: int = 16) -> dict:
    """在一个样本子集上评估。snr_db=±inf 表示干净。"""
    rows = []
    loss_sum = {'total': 0.0, 're_2d': 0.0, 'tear_bpf': 0.0, 'tear_2x': 0.0}
    n = 0
    for s in range(0, len(idx), batch):
        ii = idx[s:s + batch]
        if np.isfinite(snr_db):
            xs = np.stack([add_awgn(np.asarray(X[i], np.float32).reshape(-1),
                                    int(i), snr_db, base_seed) for i in ii])
        else:
            xs = np.stack([np.asarray(X[i], np.float32).reshape(-1) for i in ii])
        xb = torch.from_numpy(xs.astype(np.float32)).to(DEV)
        T, d = model(xb, return_detail=True, detach_frontend=True)
        loss, parts = sast_v4_loss(T, d['S_base'], d['w_node'], d['freqs'],
                                   z_w=d.get('z_w'))
        b = len(ii)
        for k in loss_sum:
            loss_sum[k] += parts[k] * b
        w = d['w_node'].cpu().numpy()                 # [B,N,T]
        v = w[:, 1:, :].var(axis=-1)                  # [B,2]
        rows.append(np.concatenate([w.mean(axis=-1), v], axis=1))
        n += b
    M = np.concatenate(rows)                          # [n, 5] = w0,w1,w2,v1,v2
    return {'loss': {k: v / max(n, 1) for k, v in loss_sum.items()},
            'w': M[:, :3], 'var_w': M[:, 3:], 'n': n}


def separability(w2_cls: dict) -> dict:
    """空转 vs 加载四类的分离度。"""
    idle = w2_cls[0]
    loaded = np.concatenate([w2_cls[c] for c in range(1, 5)])
    pooled = np.sqrt(0.5 * (idle.var() + loaded.var())) + 1e-12
    # AUC (Mann-Whitney U), idle 应显著更低
    allv = np.concatenate([idle, loaded])
    order = allv.argsort().argsort()          # 0-based 秩
    n1, n2 = len(idle), len(loaded)
    # Mann-Whitney U (0-based 秩的修正项是 n1(n1-1)/2, 不是 n1(n1+1)/2)
    u_idle = order[:n1].sum() - n1 * (n1 - 1) / 2
    auc = 1.0 - u_idle / (n1 * n2)
    return {'idle_mean': float(idle.mean()), 'loaded_mean': float(loaded.mean()),
            'gap_sigma': float((loaded.mean() - idle.mean()) / pooled),
            'auc': float(auc),
            'idle_below_0.5': float((idle < 0.5).mean()),
            'loaded_above_0.6': float((loaded > 0.6).mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, default=ROOT / '5_dataset.npz')
    ap.add_argument('--ckpt', type=Path, action='append', required=True)
    ap.add_argument('--snr', type=float, action='append', default=None,
                    help='dB; 可多次给。-inf 表示干净')
    ap.add_argument('--base_seed', type=int, default=2026)
    ap.add_argument('--out', type=Path, default=ROOT / 'results' / 'ablation_groups.json')
    args = ap.parse_args()
    snrs = args.snr if args.snr else [float('-inf')]

    X, y, _, _ = load_pools(args.data)
    X, y, nd = dedup_train_pool(X, y)          # 与训练完全同一套切分
    splits = build_split(np.asarray(y), np.asarray(y))
    val = splits['val']
    by = {c: np.array([i for cc, i in val if cc == c]) for c in range(5)}
    print(f'去重剔除 {nd}; 验证集 {len(val)} 条 '
          + ' '.join(f'{CLASS_NAMES[c]}={len(by[c])}' for c in range(5)))

    out = {}
    for ck in args.ckpt:
        model, meta = build_from_ckpt(ck)
        a = meta.get('args', {})
        tag = ck.parent.name
        grp = ('C' if not a.get('no_edges') else
               ('B' if a.get('feat_norm') == 'fixed_node' else 'A'))
        print(f'\n===== {tag}  (Group {grp}, best ep={meta.get("epoch")}, '
              f'val={meta.get("val_loss"):.4f}) =====')
        rec = {'group': grp, 'ckpt': str(ck), 'epoch': meta.get('epoch'),
               'clean_val_loss': meta.get('val_loss'), 'snr': {}}
        for snr in snrs:
            res = evaluate(model, X, np.concatenate([by[c] for c in range(5)]),
                           snr, args.base_seed)
            off = 0
            w_cls, v_cls = {}, {}
            for c in range(5):
                k = len(by[c])
                w_cls[c] = res['w'][off:off + k, 2]
                v_cls[c] = res['var_w'][off:off + k]
                off += k
            sep = separability(w_cls)
            key = 'clean' if not np.isfinite(snr) else f'snr{snr:+.0f}'
            rec['snr'][key] = {
                'loss': res['loss'], 'sep': sep,
                'w2_mean_by_class': {CLASS_NAMES[c]: float(w_cls[c].mean())
                                     for c in range(5)},
                'w2_std_by_class': {CLASS_NAMES[c]: float(w_cls[c].std())
                                    for c in range(5)},
                'var_w_bpf': float(np.concatenate([v_cls[c][:, 0] for c in range(5)]).mean()),
                'var_w_2x': float(np.concatenate([v_cls[c][:, 1] for c in range(5)]).mean()),
            }
            r = rec['snr'][key]
            print(f'  [{key:6s}] loss={r["loss"]["total"]:.4f} '
                  f're={r["loss"]["re_2d"]:.4f} tearB={r["loss"]["tear_bpf"]:.4f} '
                  f'tear2x={r["loss"]["tear_2x"]:.4f}')
            print(f'           w2 idle={sep["idle_mean"]:.3f} '
                  f'loaded={sep["loaded_mean"]:.3f} gap={sep["gap_sigma"]:.2f}σ '
                  f'AUC={sep["auc"]:.3f} idle<0.5={sep["idle_below_0.5"]:.2%} '
                  f'loaded>0.6={sep["loaded_above_0.6"]:.2%}')
            print('           w2 by class: ' + '  '.join(
                f'{CLASS_NAMES[c]}={r["w2_mean_by_class"][CLASS_NAMES[c]]:.3f}'
                for c in range(5)))
        out[tag] = rec

    args.out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(args.out, 'w', encoding='utf-8'),
              ensure_ascii=False, indent=1)
    print(f'\n-> {args.out}')


if __name__ == '__main__':
    main()
