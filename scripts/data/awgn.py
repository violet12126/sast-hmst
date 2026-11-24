"""确定性、逐样本功率标定的高斯白噪声 (AWGN) —— 只用于**评估阶段**加噪
=========================================================================

设计约束 (2026-11-23):

1. **逐样本功率**: 数据集体是全局归一化的, 类间 RMS 差 5.6 倍 (0.310-1.722)。
   用全局功率加噪会让低 RMS 的空转承受远高于低负荷的有效信噪比。故

       P_sig   = mean(x²)
       P_noise = P_sig / 10^(SNR_dB/10)

2. **逐样本确定性种子**: 噪声由 ``(base_seed, sample_idx, snr_db)`` 唯一决定。
   STFT / WSST / SAST / 无边 MLP 在同一档位拿到**逐采样点完全相同**的波形,
   McNemar 等配对检验才成立。同一 sample_idx 在不同 SNR 下的噪声互相独立
   (否则不同档位之间也不独立)。

3. **单一入口**: 必须在数据加载出口、任何前端之前施加。若某个基线内部还
   做归一化, 必须保证它作用在**已加噪**的波形上, 否则同一个 SNR_dB 实际
   注入的功率不同, 配对失效。

4. **零样本**: 本模块只加噪, 不参与训练。主口径为"干净训练 + 评估加噪"。

用法
----
    from scripts.data.awgn import add_awgn, noise_rms

    x_noisy = add_awgn(x, idx=1234, snr_db=0.0, base_seed=2026)
    # x: [T] 或 [B,T]; idx 为样本在**原始数组**里的行号 (不是 batch 内序号)

命令行自检
----------
    python -m scripts.data.awgn
"""
from __future__ import annotations

from typing import Optional, Sequence, Union

import numpy as np

_SEED_MOD = 2 ** 32 - 5          # 取一个与 SeedSequence 兼容的模数


def _seed_seq(base_seed: int, sample_idx: int, snr_db: float
              ) -> np.random.SeedSequence:
    """(base_seed, sample_idx, snr_db) -> 独立可复现的种子序列。

    snr_db 先映射成整数 (×100 后取整), 避免浮点表示在不同平台上不一致。
    """
    return np.random.SeedSequence([int(base_seed) % _SEED_MOD,
                                   int(sample_idx) % _SEED_MOD,
                                   int(round(float(snr_db) * 100)) % _SEED_MOD])


def signal_power(x: np.ndarray) -> float:
    """单样本信号功率 = mean(x²)。"""
    x = np.asarray(x, dtype=np.float64)
    return float(np.mean(x ** 2))


def noise_rms(x: np.ndarray, snr_db: float) -> float:
    """给定样本与目标 SNR, 返回应注入噪声的 RMS。"""
    p = signal_power(x)
    return float(np.sqrt(max(p, 0.0) / (10.0 ** (snr_db / 10.0))))


def add_awgn(x: Union[np.ndarray, Sequence[np.ndarray]], idx: int,
             snr_db: float, base_seed: int = 2026,
             rng_out: Optional[np.ndarray] = None) -> np.ndarray:
    """对单个样本加确定性 AWGN。

    Args:
        x:        [T] 或 [B,T] 波形 (float)
        idx:      该样本在原始数据数组中的行号 (决定噪声种子)
        snr_db:   目标信噪比 (dB); None 或 +inf 表示不加噪
        base_seed: 全局基数种子
        rng_out:  若给出, 用于写回噪声实际 RMS (调试/记录)

    Returns:
        与 x 同形状的加噪波形 (float64)。x 本身不被修改。
    """
    x = np.asarray(x, dtype=np.float64)
    if snr_db is None or not np.isfinite(snr_db):
        if rng_out is not None:
            rng_out[...] = 0.0
        return x.copy()
    ss = _seed_seq(base_seed, idx, snr_db)
    rng = np.random.default_rng(ss)
    w = rng.standard_normal(x.shape)
    if x.ndim == 2:
        # [B,T]: 每行是一个样本 -> 逐行按各自功率标定, 噪声按行独立
        rms = np.sqrt(np.maximum(np.mean(x ** 2, axis=1), 0.0)
                      / (10.0 ** (snr_db / 10.0)))
        wn = w / np.maximum(w.std(axis=1, keepdims=True), 1e-12) * rms[:, None]
    else:
        rms = noise_rms(x, snr_db)
        wn = w / max(float(w.std()), 1e-12) * rms
    if rng_out is not None:
        rng_out[...] = rms
    return x + wn


def make_noisy_view(X: np.ndarray, idx: np.ndarray, snr_db: float,
                    base_seed: int = 2026) -> np.ndarray:
    """批量: 对 X[idx] 的每一行按其**全局行号**加噪, 返回新数组。"""
    idx = np.asarray(idx)
    out = np.empty((len(idx),) + X.shape[1:], dtype=np.float64)
    for j, i in enumerate(idx):
        out[j] = add_awgn(np.asarray(X[i]), int(i), snr_db, base_seed)
    return out


if __name__ == '__main__':
    rng = np.random.default_rng(0)
    t = np.arange(2000) / 1000.0
    x = np.sin(2 * np.pi * 50 * t) + 0.1 * rng.standard_normal(2000)

    for snr in (5.0, 0.0, -5.0):
        y = add_awgn(x, idx=7, snr_db=snr)
        y2 = add_awgn(x, idx=7, snr_db=snr)
        y_other = add_awgn(x, idx=8, snr_db=snr)
        e = y - x
        got = 10 * np.log10(signal_power(x) / max(float(np.mean(e ** 2)), 1e-30))
        print(f'SNR={snr:+5.1f} dB  实测={got:+6.2f} dB  '
              f'可复现={np.array_equal(y, y2)}  换样本独立={not np.array_equal(y, y_other)}')
    # 不同 SNR 档之间的噪声不相关
    e0 = add_awgn(x, 7, 0.0) - x
    e5 = add_awgn(x, 7, 5.0) - x
    print('SNR 0 vs 5 dB 噪声相关系数 = %+.4f (应接近 0)' % np.corrcoef(e0, e5)[0, 1])
