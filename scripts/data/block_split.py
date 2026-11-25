"""第 2 章 Block 无滑窗重叠切分 —— 第 3 章复用同一口径
=========================================================

来源: ``D:\\aifile\\new_ts2vec0\\condition_split.npz``
(第 2 章 ``rebuild_conditions.py`` 生成, 见其 ``docs/eval_protocol.md``)

数据集由 T=2000 / step=200 的滑窗构成, 相邻窗共享 1800 点 (90%),
随机划分会让训练窗与测试窗成为同一段信号的近邻 (相关 >0.9999)。Block
协议把 32 条**工况链**按链内位置切成三段:

    位置 0..224   block_train  (225 窗/链, 共 7200)
    位置 225..233 隔离带        (9 窗/链,   共 288, 不参与)
    位置 234..292 block_test   (59 窗/链,  共 1888)

并且只使用 ``unique_mask`` 内的窗口 —— 有一条工况被逐字节复制了一份
(293 窗), 副本剔除后 9376 窗 / 32 链。

本模块在第 3 章做的事:

  * 把 ``condition_split.npz`` 的全局下标映射到 ``concat(X, Xte)`` 上
    (32 条链全部跨越原 npz 的 train/test 边界, 不能分开索引)
  * 在 ``block_train`` 内再切出验证集: 位置 0..195 训练、196..204 隔离、
    205..224 验证 —— 与测试段同样保留 9 窗隔离带, 避免验证窗与训练窗相邻
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

DEFAULT_CONDITION_FILE = Path(r'D:\aifile\new_ts2vec0\condition_split.npz')

# 链内位置分段 (0-based, 左闭右开)
POS_TRAIN = (0, 196)
POS_VAL = (205, 225)      # 与训练段之间留 196..204 共 9 窗隔离
POS_TEST = (234, 293)     # 第 2 章定义, 与训练段之间是 225..233


def load_all_pools(data_path: Path | str
                   ) -> Tuple[np.ndarray, np.ndarray]:
    """把 X 与 Xte 拼成一个**统一的 9669 窗数组**。

    32 条工况链全部跨越原 npz 的 train/test 边界, 因此 Block 协议必须
    在拼接后的数组上索引。
    """
    from scripts.data.build_cnn_tfr_dataset import load_pools
    X, y, Xte, yte = load_pools(Path(data_path))
    return (np.concatenate([np.asarray(X), np.asarray(Xte)], axis=0),
            np.concatenate([np.asarray(y), np.asarray(yte)], axis=0))


def load_block_split(condition_file: Path | str = DEFAULT_CONDITION_FILE,
                     data_path: Optional[Path | str] = None
                     ) -> Dict[str, np.ndarray]:
    """返回 {'train','val','test'} -> 全局窗口下标 (索引 load_all_pools 的数组)。

    只使用 unique_mask 内的窗口; train/val 在 block_train 内按链内位置再切。
    """
    d = np.load(Path(condition_file), allow_pickle=True)
    bt = d['block_train'].astype(bool)
    bs = d['block_test'].astype(bool)
    pos = d['position']
    cid = d['condition_id']
    uniq = d['unique_mask'].astype(bool)

    if data_path is not None:
        _, yall = load_all_pools(data_path)
        if len(yall) != len(bt):
            raise RuntimeError(f'窗口数不一致: {len(yall)} vs {len(bt)}')
        if not np.array_equal(yall, d['labels']):
            raise RuntimeError('condition_split 的标签顺序与数据集不一致, '
                               '拒绝使用（否则会静默错位）')

    tr = np.where(bt & uniq & (pos >= POS_TRAIN[0]) & (pos < POS_TRAIN[1]))[0]
    va = np.where(bt & uniq & (pos >= POS_VAL[0]) & (pos < POS_VAL[1]))[0]
    te = np.where(bs & uniq & (pos >= POS_TEST[0]) & (pos < POS_TEST[1]))[0]
    return {'train': tr, 'val': va, 'test': te, 'cid': cid, 'pos': pos}


def summarize(spl: Dict[str, np.ndarray], yall: np.ndarray) -> str:
    lines = ['Block 切分 (32 条工况链, 9 窗隔离带):']
    for k in ('train', 'val', 'test'):
        idx = spl[k]
        per = np.bincount(yall[idx], minlength=5).tolist()
        lines.append(f'  {k:5s} n={len(idx):5d}  per-class={per}')
    # 泄漏自检: 训练与验证/测试的位置区间是否重叠
    ci, po = spl['cid'], spl['pos']
    for a, b in (('train', 'val'), ('train', 'test'), ('val', 'test')):
        for c in np.unique(ci[spl[a]]):
            pa = po[spl[a]][ci[spl[a]] == c]
            pb = po[spl[b]][ci[spl[b]] == c]
            if len(pa) and len(pb) and min(pb) - max(pa) <= 0:
                lines.append(f'  ⚠ {a}/{b} 在工况 {c} 上位置重叠')
                break
        else:
            lines.append(f'  ✓ {a}/{b} 位置区间不重叠')
    return '\n'.join(lines)


if __name__ == '__main__':
    Xall, yall = load_all_pools(Path(__file__).resolve().parents[2] / '5_dataset.npz')
    spl = load_block_split(data_path=Path(__file__).resolve().parents[2] / '5_dataset.npz')
    print(summarize(spl, yall))
