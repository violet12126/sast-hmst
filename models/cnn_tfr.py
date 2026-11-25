"""
第 6 章下游 CNN：时频图分类网络
================================

结构按 `papers/毕业论文_第6章_CNN工况识别验证.md` §6.2.3 的规格实现:

    base_channels = 55, kernel_size = 5, 残差连接, dropout = 0.377,
    输出端池化到固定尺寸 —— 因此参数量与输入分辨率无关。

实际通道安排 (文档未给出的层序细节):

    stem    Conv(3 -> 55, k=5)  + BN + ReLU  + MaxPool2
    reduce  Conv(55 -> 15, k=5) + BN + ReLU  + MaxPool2
    res     Conv(15 -> 15, k=5) + BN + ReLU
            Conv(15 -> 15, k=5) + BN        (恒等捷径)
            ReLU, MaxPool2
    head    FreqAwareHead(freq_bins=64)  (freq_bins=0 时退回旧版全局平均头)

头部分两版:

  * FreqAwareHead (默认, 2026-11-13): 沿时间轴池化为 1、沿频率轴保留 K 个
    桶, avg 支路抓宽带能量 (0-10 Hz 涡带), max 支路抓单行锐线峰值
    (41 / 50 / 100 Hz)。依据是稳态工况在 2 s 窗口内时间平移不变, 而频率轴
    严格位置敏感。K=64 是能同时分开 41 / 46.8 / 50 Hz 的最小取值
    (K=16/32 会把 46.8 与 50 Hz 并进同一桶, 抹掉 c3 的判别特征)。
    该头同时是**内生可加**结构: logit_c = b_c + Σ_f φ_c(f), 见
    `freq_evidence()` / `evidence_map()`。
  * legacy: AdaptiveAvgPool2d(1) -> Linear(15, 5), 参数量 36,280。
    加载 2026-11-13 之前训出的检查点时须传 `freq_bins=0`。

频率轴分辨率约定: 输入 656 行覆盖 0..250 Hz (0.381 Hz/行), 骨干 3 次
MaxPool2d(2) 后 head 之前只剩 82 行 = 3.05 Hz/特征行。因此 K 个桶的
物理宽度是 250/K Hz (K=16 -> 15.6 Hz, K=32 -> 7.8 Hz)。注意 46.875 Hz
正好是 250 Hz 的 3/16 与 6/32, 即 K=16/32 的桶边界都落在 41 Hz 与
46.8 Hz 之间偏右的位置 —— 需要更细的 K 或物理对齐分桶才能把
41 / 46.8 / 50 Hz 三条线分开 (见 bucket_freq_ranges)。
"""
from __future__ import annotations

import torch
import torch.nn as nn

N_CLASS = 5


class ResUnit(nn.Module):
    """两层 5x5 卷积 + 恒等捷径 (通道不变)。"""

    def __init__(self, c: int, k: int = 5):
        super().__init__()
        p = k // 2
        self.body = nn.Sequential(
            nn.Conv2d(c, c, k, padding=p, bias=False),
            nn.BatchNorm2d(c),
            nn.ReLU(inplace=True),
            nn.Conv2d(c, c, k, padding=p, bias=False),
            nn.BatchNorm2d(c),
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(x + self.body(x))


class FreqAwareHead(nn.Module):
    """沿时间轴池化为 1、沿频率轴保留 K 个桶的分类头。

    稳态工况在 2 s 窗口内时间平移不变, 但频率轴严格位置敏感
    (0-5 Hz 涡带 / 41 Hz 流动峰 / 50 Hz 锁频线 / 100 Hz 二倍频各占固定行)。

    * avg 支路 (`AdaptiveAvgPool2d`) 保留宽带能量 —— 涡带这类展宽分量;
    * max 支路 (`AdaptiveMaxPool2d`) 保留单行锐利峰值 —— 41/50/100 Hz 窄线。

    两路在**通道维**拼接 (不是最后一维), 因此输出是 K 个频率桶上的
    线性读出: `fc.weight.view(n_class, 2, C, K)` 直接就是"类别 × 频率桶"
    的权重图。这让解释性不必依赖训练后处理 —— 见 `bucket_weights()`。

    频率方向约定: 输入行 0 = 图像顶部 = f_max。`tfr_render.tfr_to_rgb`
    用 `imshow(origin='lower')` 出图, 再经 `buffer_rgba()` 翻成显示顺序,
    所以保存的 PNG 里 0 Hz 在最底部、f_max 在最顶部。
    """

    def __init__(self, in_channels: int = 15, freq_bins: int = 64,
                 dropout: float = 0.377, n_class: int = N_CLASS):
        super().__init__()
        if freq_bins <= 0:
            raise ValueError(f'freq_bins 必须为正, 收到 {freq_bins}')
        self.in_channels = in_channels
        self.freq_bins = freq_bins
        self.avg_pool = nn.AdaptiveAvgPool2d((freq_bins, 1))  # 宽带能量
        self.max_pool = nn.AdaptiveMaxPool2d((freq_bins, 1))  # 锐线峰值
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(in_channels * freq_bins * 2, n_class),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, C, H_freq, W_time] -> [B, n_class]。"""
        feat = torch.cat([self.avg_pool(x), self.max_pool(x)], dim=1)
        return self.head(feat)

    # ── 解释性辅助 (无需额外训练) ──────────────────────────
    @torch.no_grad()
    def bucket_weights(self) -> torch.Tensor:
        """[n_class, 2, K] 的桶权重, 2 = (avg, max), 对通道取 L2 范数。

        `out[c, b, k]` 就是"类别 c 的判定有多依赖第 k 个频率桶的第 b 条
        支路"。因为它是线性读出, 这个权重就是模型本身, 不是事后归因。
        """
        fc = self.head[-1]
        w = fc.weight.detach().reshape(fc.out_features, 2,
                                       self.in_channels, self.freq_bins)
        return w.pow(2).sum(dim=2).sqrt()

    # ── 路线二: 内生可加频率证据谱 ─────────────────────────
    def _pool_features(self, x: torch.Tensor):
        """[B,C,H,W] -> (z_avg [B,C,K], z_max [B,C,K])。"""
        return (self.avg_pool(x).squeeze(-1),
                self.max_pool(x).squeeze(-1))

    @torch.no_grad()
    def freq_evidence(self, x: torch.Tensor):
        """路线二: 频率行 f 对类别 c 的**精确**证据贡献 φ_c(f)。

        因为分类头是线性读出,
            logit_c = b_c + Σ_f φ_c(f),   φ_c(f) = Σ_k W[c,k,f]·z[k,f]
        恒成立 (无近似)。返回 (phi [B,n_class,K], logit [B,n_class])。

        注意: 必须在 `model.eval()` 下调用 —— dropout 在训练模式下会破坏
        这条恒等式 (本方法内部不切模式, 由调用方保证)。

        行组划分与 `nn.AdaptiveAvgPool2d` 一致: K < H 时相邻桶**共享**
        边界行 (82 行分 64 桶, 有 18 行被两个桶同时用到)。因此若需要
        严格逐行的干净谱, 用 `freq_bins=H` (即 82) 让池化退化为恒等。
        """
        z_avg, z_max = self._pool_features(x)
        z = torch.cat([z_avg, z_max], dim=1)                 # [B, 2C, K]
        fc = self.head[-1]
        W = fc.weight.reshape(fc.out_features, 2 * self.in_channels,
                              self.freq_bins)                # [n_class, 2C, K]
        phi = torch.einsum('nkf,bkf->bnf', W, z)             # [B, n_class, K]
        logit = phi.sum(-1) + fc.bias.view(1, -1)
        return phi, logit

    @torch.no_grad()
    def evidence_map(self, x: torch.Tensor) -> torch.Tensor:
        """路线二: 精确 2D 证据图 M_c(k,row,t), 形状 [B,n_class,K,H,W]。

        对 (K,H,W) 求和恒等于 `logit_c - b_c`。avg 支路把权重均摊到组内
        每行每列, max 支路只落在组内 argmax 的那一个格子上 —— 因此这张
        图不是 Grad-CAM 那类近似, 而是严格加和等于输出的分解。

        **行级重复**: K < H 时相邻桶共享边界行, 同一行会在两个桶里各出现
        一次。要在图上消除这个现象, 用 `freq_bins=H`。
        """
        B, C, H, Wd = x.shape
        fc = self.head[-1]
        Wm = fc.weight.reshape(fc.out_features, 2, C, self.freq_bins)
        M = x.new_zeros(B, fc.out_features, self.freq_bins, H, Wd)

        for k in range(self.freq_bins):
            s = (k * H) // self.freq_bins
            e = -((-(k + 1) * H) // self.freq_bins)
            nr = e - s
            blk = x[:, :, s:e, :]                                   # [B,C,nr,W]
            # avg 支路: z_avg = 组内全部 (row,t) 的均值
            coef_avg = Wm[:, 0, :, k] / (nr * Wd)                    # [n_class,C]
            M[:, :, k, s:e, :] = torch.einsum('kc,bcot->bkot',
                                              coef_avg, blk)
            # max 支路: 只取组内 (row,t) 的 argmax 那一个格子
            flat = blk.reshape(B, C, nr * Wd)
            idx = flat.argmax(-1)                                    # [B,C]
            peak = flat.gather(2, idx.unsqueeze(-1))                 # [B,C,1]
            onehot = torch.zeros_like(flat)
            onehot.scatter_(2, idx.unsqueeze(-1), 1.0)
            onehot = onehot * peak          # argmax 处放 z_max 的值, 其余为 0
            coef_max = Wm[:, 1, :, k]                                # [n_class,C]
            M[:, :, k, s:e, :] += torch.einsum(
                'kc,bcot->bkot', coef_max, onehot.reshape(B, C, nr, Wd))
        return M

    def bucket_centers(self, h_in: int, f_max: float = 250.0):
        """K 个桶的中心频率 (Hz), 便于把 φ_c(f) 贴到频率轴上。"""
        return [(lo + hi) / 2.0 for lo, hi in
                self.bucket_freq_ranges(h_in, f_max)]

    def bucket_freq_ranges(self, h_in: int, f_max: float = 250.0):
        """K 个桶对应的 (f_lo, f_hi), 行 0 = f_max。用于给权重图贴频率刻度。

        行组边界与 `nn.AdaptiveAvgPool2d` 的实际划分一致:
        `start = k*H//K`, `end = ceil((k+1)*H/K)` (见 aten 的
        `start_index` / `end_index`), 因此 H 不能被 K 整除时各桶宽度
        会相差一行 —— 这里如实返回, 不假设均匀。
        """
        h, K = int(h_in), self.freq_bins
        out = []
        for k in range(K):
            start = (k * h) // K
            end = -((-(k + 1) * h) // K)          # ceil((k+1)*h/K)
            f_top = f_max * (1.0 - start / h)     # 行索引小 = 频率高
            f_bot = f_max * (1.0 - end / h)
            out.append((f_bot, f_top))
        return out


class SmallResCNN(nn.Module):
    def __init__(self, base_channels: int = 55, body_channels: int = 15,
                 kernel_size: int = 5, dropout: float = 0.377,
                 n_class: int = N_CLASS, freq_bins: int = 64):
        """freq_bins: 频率桶数; 0 表示退回旧版 AdaptiveAvgPool2d(1) 全局平均头
        (加载 2026-11-13 之前的检查点时用)。"""
        super().__init__()
        p = kernel_size // 2
        self.stem = nn.Sequential(
            nn.Conv2d(3, base_channels, kernel_size, padding=p, bias=False),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.reduce = nn.Sequential(
            nn.Conv2d(base_channels, body_channels, kernel_size,
                      padding=p, bias=False),
            nn.BatchNorm2d(body_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.res = nn.Sequential(ResUnit(body_channels, kernel_size),
                                 nn.MaxPool2d(2))
        if freq_bins and freq_bins > 0:
            self.head = FreqAwareHead(body_channels, freq_bins, dropout, n_class)
        else:
            self.head = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Dropout(dropout),
                nn.Linear(body_channels, n_class),
            )

    def forward(self, x):
        return self.head(self.res(self.reduce(self.stem(x))))


def build_cnn(**kw) -> SmallResCNN:
    return SmallResCNN(**kw)


# ═══════════════════════════════════════════════════════════════
# 检查点加载 (自动判定分类头版本)
# ═══════════════════════════════════════════════════════════════
def load_small_res_cnn(path, device='cpu', freq_bins: int | None = None):
    """从检查点构造 ``SmallResCNN`` 并加载, **自动判定分类头版本**。

    2026-11-13 之前训出的检查点用 legacy 全局平均头 (``freq_bins=0``,
    36,280 参数, 键名 ``head.3.*``), 之后的是 ``FreqAwareHead``
    (键名 ``head.head.2.*``, 频率桶数由权重形状反推)。这里按 state_dict
    的键自动选版本, 避免"传错 ``freq_bins`` → load_state_dict 抛错 →
    调用方 except 掉 → 拿随机权重继续算"这种静默错误。

    Args:
        path:      检查点路径 (含 ``state_dict`` 或 ``model`` 键, 也接受裸 dict)
        device:    目标设备
        freq_bins: None = 由检查点决定; 显式给出且与检查点不符则报错

    Returns:
        (model, info) —— info 含 ``freq_bins`` / ``head`` / ``epoch`` /
        ``val_acc`` / ``params``

    Raises:
        ValueError: 认不出分类头, 或 ``freq_bins`` 与检查点不符
    """
    import torch

    ck = torch.load(path, map_location='cpu', weights_only=False)
    if not isinstance(ck, dict):
        raise ValueError(f'{path}: 检查点不是 dict')
    sd = ck.get('state_dict', ck.get('model', ck))
    sd = {k: v for k, v in sd.items() if not k.startswith('_')}

    base_c = sd['stem.0.weight'].shape[0]
    body_c = sd['reduce.0.weight'].shape[0]

    if 'head.head.2.weight' in sd:                       # FreqAwareHead
        flat = sd['head.head.2.weight'].shape[1]
        if flat % (2 * body_c):
            raise ValueError(f'{path}: head 展平维度 {flat} 不是 2×{body_c} 的整数倍')
        k_ck = flat // (2 * body_c)
        head_kind = 'freq_aware'
    elif 'head.3.weight' in sd:                          # legacy 全局平均头
        if sd['head.3.weight'].shape[1] != body_c:
            raise ValueError(f'{path}: legacy head 维度 {sd["head.3.weight"].shape} '
                             f'与 body_channels={body_c} 不符')
        k_ck = 0
        head_kind = 'legacy'
    else:
        raise ValueError(f'{path}: 认不出分类头, 键 = {sorted(sd)[-6:]}')

    if freq_bins is not None and freq_bins != k_ck:
        raise ValueError(
            f'{path}: 检查点是 {head_kind} (freq_bins={k_ck}), '
            f'但调用方要求 freq_bins={freq_bins}')

    model = SmallResCNN(base_channels=base_c, body_channels=body_c,
                        freq_bins=k_ck).to(device)
    model.load_state_dict(sd)
    model.eval()
    info = {
        'freq_bins': k_ck,
        'head': head_kind,
        'epoch': ck.get('epoch'),
        'val_acc': ck.get('val_acc', ck.get('val_loss')),
        'params': sum(p.numel() for p in model.parameters()),
    }
    return model, info


if __name__ == '__main__':
    for k in (64, 32, 0):
        m = SmallResCNN(freq_bins=k)
        n = sum(p.numel() for p in m.parameters() if p.requires_grad)
        tag = f'freq_bins={k}' if k else 'legacy (全局平均头)'
        print(f'[{tag}] params = {n:,}')
        for hw in (224, 384, 656):
            y = m(torch.zeros(2, 3, hw, hw))
            print(f'  input {hw}x{hw} -> {tuple(y.shape)}')
        if k:
            head = m.head
            h_feat = 656 // 8
            rngs = head.bucket_freq_ranges(h_feat)
            probe = [f for f in (8.33, 41.0, 46.8, 50.0, 100.0)]
            print(f'  特征行数 {h_feat} (3.05 Hz/行), K={k} 桶宽 ≈ {250 / k:.2f} Hz')
            for f in probe:
                idx = next((i for i, (lo, hi) in enumerate(rngs) if lo <= f < hi),
                           None)
                print(f'    {f:6.2f} Hz -> 桶 {idx} {rngs[idx] if idx is not None else ""}')
            print(f'  bucket_weights(): {tuple(head.bucket_weights().shape)}')
            # 路线二自检: 线性可加分解必须严格等于模型输出
            m.eval()
            x = torch.randn(2, 3, 656, 656)
            with torch.no_grad():
                out = m(x)
                phi, logit = head.freq_evidence(
                    m.res(m.reduce(m.stem(x))))
                M = head.evidence_map(m.res(m.reduce(m.stem(x))))
            b = head.head[-1].bias.view(1, -1)
            e1 = (phi.sum(-1) + b - out).abs().max().item()
            e2 = (M.sum(dim=(2, 3, 4)) + b - out).abs().max().item()
            print(f'  可加性误差: |Σφ+b − logit| = {e1:.2e}   '
                  f'|ΣM(k,h,w)+b − logit| = {e2:.2e}')
        print()