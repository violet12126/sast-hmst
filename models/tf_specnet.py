"""
TFSpecNet —— 面向时频图的卷积网络 (用户提供的改进版结构)
=========================================================

相对 SmallResCNN 的三处结构性改动:

  1. **CoordConv**: 额外拼一路归一化频率坐标通道 [-1, 1], 让网络在任意
     深度都能拿到"我现在在第几行 Hz"的绝对信息。
  2. **正交双分支 Stem**: 水平窄带脊线核 (3×9 —— 频率方向 3、时间方向 9,
     对应时频图里恒频分量画出来是**水平长条**) + 纵向宽带云团核 (7×3)。
     原 SmallResCNN 只有各向同性的 5×5, 对"横线"没有归纳偏置。
  3. **频率保留的分带双池化**: 分类前不做全局平均, 而是把频率轴压成
     `freq_bins_pool` 个区间, 每个区间同时取均值 (宽带能量) 与最大值
     (窄带峰值)。原 SmallResCNN 的 AdaptiveAvgPool2d(1) 把频率位置整个
     平均掉, 只剩"总亮度"。

输入约定: [B, 3, H, W] 的 RGB, 取值 [0, 1] (对应 torchvision ToTensor),
H 为频率轴 (向上 = 高频, 与 tfr_render 输出的缓冲区一致), W 为时间轴。
"""

from __future__ import annotations

import torch
import torch.nn as nn


class TFCoordinateAttention(nn.Module):
    """时频坐标注意力: 沿时间轴与频率轴分别聚合, 得到两条注意力曲线。"""

    def __init__(self, channels, reduction=4):
        super().__init__()
        mid_c = max(8, channels // reduction)
        self.conv_shared = nn.Sequential(
            nn.Conv2d(channels, mid_c, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid_c),
            nn.SiLU(inplace=True),
        )
        self.conv_f = nn.Conv2d(mid_c, channels, kernel_size=1)
        self.conv_t = nn.Conv2d(mid_c, channels, kernel_size=1)

    def forward(self, x):
        b, c, h, w = x.shape
        # 沿时间轴求平均 -> 频率轴画像 [B, C, H, 1]
        x_f = x.mean(dim=3, keepdim=True)
        # 沿频率轴求平均 -> 时间轴画像 [B, C, 1, W] -> 转置成 [B, C, W, 1]
        x_t = x.mean(dim=2, keepdim=True).permute(0, 1, 3, 2)

        y = torch.cat([x_f, x_t], dim=2)          # [B, C, H + W, 1]
        y = self.conv_shared(y)
        y_f, y_t = torch.split(y, [h, w], dim=2)
        y_t = y_t.permute(0, 1, 3, 2)             # [B, C, 1, W]

        attn_f = torch.sigmoid(self.conv_f(y_f))
        attn_t = torch.sigmoid(self.conv_t(y_t))
        return x * attn_f * attn_t


class TFResBlock(nn.Module):
    """带残差连接与时频坐标注意力的特征提取块。"""

    def __init__(self, in_c, out_c, stride=(2, 2)):
        super().__init__()
        self.conv_path = nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=3, stride=stride, padding=1,
                      bias=False),
            nn.BatchNorm2d(out_c),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_c, out_c, kernel_size=3, stride=1, padding=1,
                      bias=False),
            nn.BatchNorm2d(out_c),
        )
        self.shortcut = nn.Sequential()
        if stride != (1, 1) or in_c != out_c:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_c, out_c, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_c),
            )
        self.act = nn.SiLU(inplace=True)
        self.tf_attn = TFCoordinateAttention(out_c)

    def forward(self, x):
        out = self.conv_path(x)
        out = self.tf_attn(out)
        out = self.act(out + self.shortcut(x))
        return out


class TFSpecNet(nn.Module):
    """时频图专用网络: CoordConv + 正交双分支 Stem + 分带均值/峰值双池化。"""

    def __init__(self, num_classes=6, base_channels=32, freq_bins_pool=4,
                 dropout_rate=0.3, widths=None, use_embed=True):
        """widths: 四个阶段的通道数 (stem, stage1, stage2, stage3)。
        缺省按 base_channels 推; 传入 (16,24,32,32) + use_embed=False 即
        52,373 参数的轻量版, 与 SmallResCNN(45,805) 同量级。
        use_embed=False 时去掉 256 维嵌入层, 直接线性读出 —— 既省参数,
        又使分类头与 FreqAwareHead 一样满足 logit = b + Σφ 的可加分解。
        """
        super().__init__()
        in_channels = 4            # RGB (3) + 频率坐标通道 (1)
        if widths is None:
            widths = (base_channels, base_channels * 2,
                      base_channels * 4, base_channels * 4)
        w_stem, w1, w2, w3 = widths
        half_c = w_stem // 2

        self.stem_ridge = nn.Sequential(
            nn.Conv2d(in_channels, half_c, kernel_size=(3, 9),
                      padding=(1, 4), bias=False),
            nn.BatchNorm2d(half_c),
            nn.SiLU(inplace=True),
        )
        self.stem_band = nn.Sequential(
            nn.Conv2d(in_channels, half_c, kernel_size=(7, 3),
                      padding=(3, 1), bias=False),
            nn.BatchNorm2d(half_c),
            nn.SiLU(inplace=True),
        )
        # 第一层池化只压时间轴, 保住频率分辨率
        self.stem_pool = nn.MaxPool2d(kernel_size=(1, 2), stride=(1, 2))

        self.stage1 = TFResBlock(w_stem, w1, stride=(2, 2))
        self.stage2 = TFResBlock(w1, w2, stride=(2, 2))
        self.stage3 = TFResBlock(w2, w3, stride=(2, 2))

        self.freq_avg_pool = nn.AdaptiveAvgPool2d((freq_bins_pool, 1))
        self.freq_max_pool = nn.AdaptiveMaxPool2d((freq_bins_pool, 1))

        feat_dim = w3 * freq_bins_pool * 2
        self.use_embed = use_embed
        if use_embed:
            self.embedding = nn.Sequential(
                nn.Flatten(),
                nn.Linear(feat_dim, 256),
                nn.LayerNorm(256),
                nn.SiLU(inplace=True),
            )
            self.classifier = nn.Sequential(
                nn.Dropout(dropout_rate),
                nn.Linear(256, num_classes),
            )
        else:
            # 轻量版: 去掉嵌入层, 直接线性读出 (与 FreqAwareHead 同构)
            self.embedding = nn.Sequential(nn.Flatten(), nn.Dropout(dropout_rate))
            self.classifier = nn.Linear(feat_dim, num_classes)

    def _append_freq_coord(self, x):
        b, _, h, w = x.shape
        freq_coord = torch.linspace(-1.0, 1.0, steps=h,
                                    device=x.device, dtype=x.dtype)
        freq_coord = freq_coord.view(1, 1, h, 1).expand(b, 1, h, w)
        return torch.cat([x, freq_coord], dim=1)

    def get_features(self, x):
        x = self._append_freq_coord(x)
        x = torch.cat([self.stem_ridge(x), self.stem_band(x)], dim=1)
        x = self.stem_pool(x)

        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)

        x_avg = self.freq_avg_pool(x)
        x_max = self.freq_max_pool(x)
        x_pool = torch.cat([x_avg, x_max], dim=1)
        return self.embedding(x_pool)

    def forward(self, x):
        return self.classifier(self.get_features(x))