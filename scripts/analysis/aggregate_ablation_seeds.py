"""把 eval_ablation_groups.py 的多种子结果聚合成 mean ± std (ddof=1)。

输出:
  * 终端 markdown 表 (可直接贴进论文/讨论)
  * 同名 .md 文件

用法:
  python -m scripts.analysis.aggregate_ablation_seeds \
      --json results/ablation_groups_3seed.json \
      --out results/ablation_groups_3seed.md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

GROUPS = ['C', 'A', 'B']
GROUP_DESC = {'C': '完整 GAT', 'A': '无边+跨节点 logE', 'B': '无边+逐节点固定标定'}

# 需要聚合的 (显示名, 取值路径)
FIELDS = [
    ('loss', lambda r: r['loss']['total']),
    ('re_2d', lambda r: r['loss']['re_2d']),
    ('tear_BPF', lambda r: r['loss']['tear_bpf']),
    ('tear_2x', lambda r: r['loss']['tear_2x']),
    ('w2 空转', lambda r: r['sep']['idle_mean']),
    ('w2 加载', lambda r: r['sep']['loaded_mean']),
    ('gap/σ', lambda r: r['sep']['gap_sigma']),
    ('AUC', lambda r: r['sep']['auc']),
    ('空转<0.5', lambda r: r['sep']['idle_below_0.5']),
    ('加载>0.6', lambda r: r['sep']['loaded_above_0.6']),
    ('var w_BPF', lambda r: r['var_w_bpf']),
    ('var w_2x', lambda r: r['var_w_2x']),
]

COND_ORDER = ['clean', 'snr+5', 'snr+0', 'snr-5']


def fmt(vals, pct=False) -> str:
    vals = np.asarray(vals, dtype=np.float64)
    m = vals.mean()
    s = vals.std(ddof=1) if len(vals) > 1 else 0.0
    if pct:
        return f'{100*m:.2f} ± {100*s:.2f}%'
    if abs(m) >= 100:
        return f'{m:.1f} ± {s:.1f}'
    return f'{m:.4f} ± {s:.4f}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--json', type=Path,
                    default=ROOT / 'results' / 'ablation_groups_3seed.json')
    ap.add_argument('--out', type=Path, default=None)
    args = ap.parse_args()

    data = json.load(open(args.json, encoding='utf-8'))
    by = {g: {c: [] for c in COND_ORDER} for g in GROUPS}
    for tag, rec in data.items():
        g = rec['group']
        if g not in by:
            continue
        for cond, r in rec['snr'].items():
            if cond in by[g]:
                by[g][cond].append(r)
    for g in GROUPS:
        n = {c: len(by[g][c]) for c in COND_ORDER}
        print(f'Group {g} ({GROUP_DESC[g]}): seeds per condition = {n}')

    lines = []
    for cond in COND_ORDER:
        lines.append(f'\n### {cond}\n')
        head = '| 指标 | ' + ' | '.join(f'{g} ({GROUP_DESC[g]})' for g in GROUPS) + ' |'
        lines.append(head)
        lines.append('|---|' + '---|' * len(GROUPS))
        for name, getter in FIELDS:
            cells = []
            for g in GROUPS:
                vals = [getter(r) for r in by[g][cond]]
                pct = name in ('空转<0.5', '加载>0.6')
                cells.append(fmt(vals, pct) if vals else '—')
            lines.append(f'| {name} | ' + ' | '.join(cells) + ' |')
        # 逐类 w_2x
        for c in range(5):
            cells = []
            for g in GROUPS:
                key = list(by[g][cond][0]['w2_mean_by_class'].keys())[c] \
                    if by[g][cond] else None
                vals = [r['w2_mean_by_class'][key] for r in by[g][cond]] if key else []
                cells.append(fmt(vals) if vals else '—')
            lines.append(f'| w2 {c} | ' + ' | '.join(cells) + ' |')

    text = '\n'.join(lines)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding='utf-8')
        print(f'\n-> {args.out}')


if __name__ == '__main__':
    main()
