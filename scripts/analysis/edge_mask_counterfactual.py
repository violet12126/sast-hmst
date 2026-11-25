"""推理期边屏蔽反事实 (0 dB) —— 确认跨带因果份额
====================================================

做法: 不改权重, 只在推理时把指定边的 attention **屏蔽掉** (softmax 前把该边
的 logit 置 -inf, 其余入边自动重归一化), 然后测 w_2xBPF 的空转/加载分离度。

屏蔽的对象 (7 条边中的三条, 都是指向 2xBPF 的):
  [2] BPF → 2x   INTEGER_HARMONIC   (倍频边)
  [3] LOW → 2x   ENERGY_COMPETITION (低频竞争边)
  [5] BPF → 2x   ENERGY_COMPETITION (同源竞争边)

对照: 不屏蔽 (baseline)。每组的指标: AUC、gap/σ、逐类 w_2xBPF 均值。

用法
----
  python -m scripts.analysis.edge_mask_counterfactual --seeds 42 43 \
      --out results/edge_mask_0db.json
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
import torch.nn.functional as F                               # noqa: E402

import models.sast as sast_mod                                # noqa: E402
from models.sast_gat_v4 import PHYSICS_EDGES_MIN              # noqa: E402
from scripts.data.awgn import add_awgn                        # noqa: E402
from scripts.data.build_cnn_tfr_dataset import (              # noqa: E402
    CLASS_NAMES, build_split, dedup_train_pool, load_pools,
)

DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
CKPT = {
    42: ROOT / 'sast_checkpoints' / 'v4_gat_r1' / 'best.pt',
    43: ROOT / 'sast_checkpoints' / 'v4_gat_r1_s43' / 'best.pt',
}
MASK_EDGES = {
    'BPF→2x harmonic': 2,
    'LOW→2x competition': 3,
    'BPF→2x competition': 5,
}

# 当前生效的屏蔽集合 (由 main 设置)
_ACTIVE_MASK: set[int] = set()


def _patched_forward(self, h, edge_feats, edge_src, edge_dst):
    """与 EdgeConditionedGATLayer.forward 完全一致, 只在 softmax 前屏蔽指定边。"""
    B, N, _ = h.shape
    M = edge_feats.shape[1]
    Q = self.W_q(h).view(B, N, self.n_heads, self.d_head)
    K = self.W_k(h).view(B, N, self.n_heads, self.d_head)
    V = self.W_v(h).view(B, N, self.n_heads, self.d_head)
    E = self.W_e(edge_feats).view(B, M, self.n_heads, self.d_head)

    cat = torch.cat([Q[:, edge_dst], K[:, edge_src], E], dim=-1)
    logits = (cat * self.attn_a.view(1, 1, self.n_heads, -1)).sum(dim=-1)
    scores = F.leaky_relu(logits, negative_slope=0.2)
    if _ACTIVE_MASK:
        mask = torch.zeros(M, dtype=torch.bool, device=h.device)
        for k in _ACTIVE_MASK:
            mask[k] = True
        scores = scores.masked_fill(mask.view(1, M, 1), float('-inf'))
    attn = sast_mod.scatter_softmax(scores, edge_dst, N)

    msg = attn.unsqueeze(-1) * V[:, edge_src]
    dst_exp = edge_dst.view(1, M, 1, 1).expand(B, -1, self.n_heads, self.d_head)
    h_new = torch.zeros(B, N, self.n_heads, self.d_head, device=h.device)
    h_new = h_new.scatter_add(1, dst_exp, msg).reshape(B, N, self.d_h)

    out = self.dropout(F.relu(self.out_proj(h_new)))
    return out, attn


def build_model(path, device):
    from models.sast_v4 import SASTv4
    ck = torch.load(path, map_location=device, weights_only=False)
    a = ck.get('args', {}) or {}
    if not isinstance(a, dict):
        a = vars(a)
    m = SASTv4(use_gat=True, gat_kwargs=dict(
        use_absence_gate=bool(a.get('use_absence_gate', True)),
        use_delta_omega=not bool(a.get('no_delta_omega', False)),
        feat_norm=a.get('feat_norm', 'cross_node'))).to(device).eval()
    miss, unexp = m.load_state_dict(ck.get('state_dict', ck), strict=False)
    extra = set(miss) - {'gat.loge_mu', 'gat.loge_std'}
    if extra or unexp:
        raise RuntimeError(f'权重不匹配: {miss} {unexp}')
    return m


def auc_idle_vs_loaded(w, cls):
    idle = w[cls == 0]; loaded = w[(cls > 0)]
    allv = np.concatenate([idle, loaded])
    order = allv.argsort().argsort()
    n1, n2 = len(idle), len(loaded)
    u = order[:n1].sum() - n1 * (n1 - 1) / 2
    pooled = np.sqrt(0.5 * (idle.var() + loaded.var())) + 1e-12
    return {'auc': float(1 - u / (n1 * n2)),
            'gap_sigma': float((loaded.mean() - idle.mean()) / pooled),
            'idle_mean': float(idle.mean()), 'loaded_mean': float(loaded.mean()),
            'by_class': {CLASS_NAMES[c]: float(w[cls == c].mean()) for c in range(5)}}


@torch.no_grad()
def run(model, X, idx, cls, snr, seed):
    W = []
    for s in range(0, len(idx), 24):
        ii = idx[s:s + 24]
        xs = np.stack([add_awgn(np.asarray(X[i], np.float32).reshape(-1), int(i), snr, seed)
                       for i in ii])
        _, d = model(torch.from_numpy(xs.astype(np.float32)).to(DEV),
                     return_detail=True, detach_frontend=True)
        W.append(d['w_node'][:, 2, :].mean(-1).cpu().numpy())
    return np.concatenate(W)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, default=ROOT / '5_dataset.npz')
    ap.add_argument('--seeds', nargs='+', type=int, default=[42, 43])
    ap.add_argument('--snr', type=float, default=0.0)
    ap.add_argument('--seed_noise', type=int, default=2026)
    ap.add_argument('--out', type=Path, default=ROOT / 'results' / 'edge_mask_0db.json')
    args = ap.parse_args()

    # 全局替换 GAT 层 forward
    sast_mod.EdgeConditionedGATLayer.forward = _patched_forward

    X, y, _, _ = load_pools(args.data)
    X, y, nd = dedup_train_pool(X, y); y = np.asarray(y)
    val = build_split(y, y)['val']
    idx = np.array([i for _, i in val]); cls = np.array([c for c, _ in val])
    print(f'验证集 {len(idx)} 条, SNR={args.snr} dB')
    print('边表:', {k: f'{PHYSICS_EDGES_MIN[k].src}->{PHYSICS_EDGES_MIN[k].dst}'
                    for k in MASK_EDGES.values()})

    out = {}
    for seed in args.seeds:
        model = build_model(CKPT[seed], DEV)
        out[seed] = {}
        for name, k in [('baseline', -1)] + list(MASK_EDGES.items()):
            _ACTIVE_MASK.clear()
            if k >= 0:
                _ACTIVE_MASK.add(k)
            w = run(model, X, idx, cls, args.snr, args.seed_noise)
            r = auc_idle_vs_loaded(w, cls)
            out[seed][name] = r
            print(f'  seed{seed} {name:22s} AUC={r["auc"]:.3f} gap={r["gap_sigma"]:+.2f} '
                  f'idle={r["idle_mean"]:.3f} loaded={r["loaded_mean"]:.3f} '
                  f'low={r["by_class"]["低负荷"]:.3f}')
        _ACTIVE_MASK.clear()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    json.dump({str(k): v for k, v in out.items()},
              open(args.out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(f'\n-> {args.out}')


if __name__ == '__main__':
    main()
