"""STFT vs SAST 对照图: 空转 / 中负荷各一张 (Block 测试窗)

用于核实 ② 中 STFT 表示空转召回只有 0.119 的原因: 固定窗 STFT 在 0-5 Hz
涡带上给出的是弥散宽带, 与中负荷的低频成分难以区分; SAST 的双窗 + 低频
不挤压保留了涡带的边界。

输出 infer_out_block/stft_contrast_{class}.png (2 列: STFT | SAST)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch                                                  # noqa: E402
import matplotlib                                             # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt                               # noqa: E402

from scripts.analysis.gradient_shap_block import build_sast   # noqa: E402
from scripts.data.block_split import load_all_pools, load_block_split  # noqa: E402
from scripts.data.build_cnn_tfr_dataset import CLASS_NAMES    # noqa: E402
from scripts.plot.tfr_render import F_MAX, tfr_to_rgb         # noqa: E402

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

FS = 1000.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--classes', default='0,2')
    ap.add_argument('--out', type=Path, default=ROOT / 'infer_out_block')
    args = ap.parse_args()
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    X, y = load_all_pools(ROOT / '5_dataset.npz')
    spl = load_block_split(data_path=ROOT / '5_dataset.npz')
    sast = build_sast(ROOT / 'sast_checkpoints' / 'v4_gat_block' / 'best.pt', dev)
    win = torch.hann_window(1024, periodic=False)
    rows = 2 * int(round(F_MAX)) + 1
    args.out.mkdir(parents=True, exist_ok=True)

    for c in [int(t) for t in args.classes.split(',')]:
        i = [k for k in spl['test'] if int(y[k]) == c][0]
        x = np.asarray(X[i], np.float32).ravel()
        Xc = torch.stft(torch.from_numpy(x), n_fft=1024, hop_length=1,
                        window=win, center=True, return_complex=True)
        mag_s = Xc.abs().numpy()
        f_s = np.arange(mag_s.shape[0]) * (FS / 1024.0)
        t_s = np.arange(mag_s.shape[1]) / FS
        xt = torch.from_numpy(x).unsqueeze(0).to(dev)
        with torch.no_grad():
            T = sast(xt)[0].cpu().numpy()
            f_a = np.arange(T.shape[0]) / 2000.0 * FS
            t_a = np.arange(T.shape[1]) / FS
        panels = [(mag_s, f_s, t_s, 'STFT (Hann 1024, hop 1)'),
                  (T, f_a, t_a, 'SAST v4 (Block 权重)')]
        fig, axs = plt.subplots(1, 2, figsize=(13, 4.6))
        for ax, (m, f, t, title) in zip(axs, panels):
            rgb, peak = tfr_to_rgb(m, f, t, fmax=F_MAX, n_rows=rows,
                                   width=875, height=rows, return_peak=True)
            ax.imshow(rgb, extent=[0, t[-1], 0, F_MAX], aspect='auto',
                      origin='upper', interpolation='nearest')
            ax.set_xlabel('Time [s]'); ax.set_ylabel('Frequency [Hz]')
            ax.set_title(f'{title}  (peak={peak:.2e})', fontsize=10)
        fig.suptitle(f'class {c} — {CLASS_NAMES[c]}  (Block test #{i})', fontsize=12)
        fig.tight_layout()
        out = args.out / f'stft_contrast_c{c}.png'
        fig.savefig(out, dpi=130); plt.close(fig)
        print('->', out)


if __name__ == '__main__':
    main()
