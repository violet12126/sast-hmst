"""原方案 CNN —— 复刻 ``muti_train.py`` 的基线结构
================================================

用途：与 TFSpecNet-lite、SmallResCNN 做**同数据、同输入管线**的架构对比。

结构（``muti_train.py`` 中 ``CNN``，取 Optuna 选出的配置）::

    features   Conv2d(3 → 94, k=5, p=2)
               BatchNorm + LeakyReLU(0.1) + MaxPool2d(2, 2)
    attention  use_res=False ⇒ 不启用 1×1 通道注意力
    classifier AdaptiveAvgPool2d(1) → Flatten
               Linear(94 → 512) → LeakyReLU(0.1) → Dropout(0.137)
               Linear(512 → n_class)

关键差别：分类前把频率轴**全局平均成一个标量**。这正是本轮各改进的出发点。

参数量 58,537（n_class=5），与 TFSpecNet-lite 的 60,053 同量级。
"""
from __future__ import annotations

import torch
import torch.nn as nn

N_CLASS = 5


class OriginalCNN(nn.Module):
    """muti_train.py 的基线 CNN（全局平均池化头）。"""

    def __init__(self, num_classes: int = N_CLASS, base_channels: int = 94,
                 kernel_size: int = 5, dropout: float = 0.137):
        super().__init__()
        p = kernel_size // 2
        self.features = nn.Sequential(
            nn.Conv2d(3, base_channels, kernel_size, padding=p),
            nn.BatchNorm2d(base_channels),
            nn.LeakyReLU(0.1),
            nn.MaxPool2d(2, 2),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(base_channels, 512),
            nn.LeakyReLU(0.1),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


if __name__ == '__main__':
    m = OriginalCNN()
    print('OriginalCNN params =',
          f'{sum(p.numel() for p in m.parameters()):,}')
    print('output', tuple(m(torch.zeros(1, 3, 656, 656)).shape))
