"""② 表示压力测试: STFT / WSST / SAST × 干净 / 逐样本归一化 / SNR 5,0,−5 dB
==============================================================================

口径 (**必须写进论文**):

  * 每个表示只在**干净训练集**上训一个 TFSpecNet-lite；下面五种条件都是
    **零样本输入变换**，不重训。理由: 加噪重训回答的是"数据增强的收益",
    与"表示本身在噪声下是否更鲁棒"是两个问题；且只有零样本才能用同一批
    权重做配对检验。
  * 逐样本归一化 = 每个样本除以自身 std（数据集文档 §1 的定义），用于
    抹掉类间 RMS 差 5.6 倍的幅值线索。
  * SNR 用 ``scripts/data/awgn.py``: 逐样本功率 + (base_seed, 全局下标, snr)
    确定性种子 —— 三个表示、五个条件处理的是**逐采样点相同**的波形，
    McNemar 配对才成立。
  * 划分: 第 2 章 Block 协议 (32 工况链, 只评 block_test 的 1888 窗)。

用法
----
  python -m scripts.analysis.stress_test_representations \
      --arm sast --arm stft --arm wsst \
      --out results/stress_block.json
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
from sklearn.metrics import f1_score, confusion_matrix        # noqa: E402

from explain_sast import image_peak, render_tensor            # noqa: E402
from models.sast_v4 import SASTv4                             # noqa: E402
from models.tf_specnet import TFSpecNet                       # noqa: E402
from scripts.data.awgn import add_awgn                        # noqa: E402
from scripts.data.block_split import load_all_pools, load_block_split  # noqa: E402
from scripts.data.build_cnn_tfr_dataset import CLASS_NAMES    # noqa: E402

FS = 1000.0
CKPT = {
    'sast': ROOT / 'cnn_checkpoints_block' / 'arch' / 'sast' / 'best.pt',
    'stft': ROOT / 'cnn_checkpoints_block' / 'stft_lite' / 'stft' / 'best.pt',
    'wsst': ROOT / 'cnn_checkpoints_block' / 'wsst_lite' / 'wsst' / 'best.pt',
}
CONDITIONS = ['clean', 'per_sample_norm', 'snr+5', 'snr+0', 'snr-5']


def build_cnn(path: Path, device, zones: int = 32):
    m = TFSpecNet(num_classes=5, widths=(16, 24, 32, 32),
                  freq_bins_pool=zones, use_embed=False).to(device).eval()
    ck = torch.load(path, map_location=device, weights_only=False)
    m.load_state_dict(ck.get('state_dict', ck))
    return m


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


def make_tfr_fn(arm: str, device):
    if arm == 'sast':
        sast = build_sast(ROOT / 'sast_checkpoints' / 'v4_gat_block' / 'best.pt', device)

        @torch.no_grad()
        def fn(x):
            xt = torch.from_numpy(np.asarray(x, np.float32)).unsqueeze(0).to(device)
            T = sast(xt)[0].cpu().numpy()
            freqs = np.arange(T.shape[0]) / 2000.0 * FS
            return T, freqs, np.arange(T.shape[1]) / FS
        return fn
    if arm == 'stft':
        win = torch.hann_window(1024, periodic=False)

        def fn(x):
            X = torch.stft(torch.from_numpy(np.asarray(x, np.float32)),
                           n_fft=1024, hop_length=1, window=win,
                           center=True, return_complex=True)
            mag = X.abs().numpy()
            return mag, np.arange(mag.shape[0]) * (FS / 1024.0), \
                np.arange(mag.shape[1]) / FS
        return fn
    if arm == 'wsst':
        from scripts.plot.tfr_common import method_wsst1

        def fn(x):
            r = method_wsst1(np.asarray(x, np.float64))
            return (np.asarray(r['mag']), np.asarray(r['freqs']).ravel(),
                    np.asarray(r['t']))
        return fn
    raise ValueError(arm)


def apply_condition(x: np.ndarray, cond: str, idx: int, seed: int) -> np.ndarray:
    if cond == 'clean':
        return x
    if cond == 'per_sample_norm':
        s = float(np.std(x))
        return x / (s if s > 1e-12 else 1.0)
    return add_awgn(x, idx, float(cond[3:]), seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, default=ROOT / '5_dataset.npz')
    ap.add_argument('--condition_file', type=Path,
                    default=Path(r'D:/aifile/new_ts2vec0/condition_split.npz'))
    ap.add_argument('--arm', action='append', default=None,
                    choices=['sast', 'stft', 'wsst'])
    ap.add_argument('--conditions', default=','.join(CONDITIONS))
    ap.add_argument('--base_seed', type=int, default=2026)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--out', type=Path,
                    default=ROOT / 'results' / 'stress_block.json')
    args = ap.parse_args()
    arms = args.arm or ['sast', 'stft', 'wsst']
    conds = [c.strip() for c in args.conditions.split(',') if c.strip()]

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    X, y = load_all_pools(args.data)
    spl = load_block_split(args.condition_file, data_path=args.data)
    te = spl['test']
    if args.limit:
        te = te[:args.limit]
    ytrue = np.asarray(y)[te]
    print(f'Block test: {len(te)} 窗, 逐类 '
          + ' '.join(f'{CLASS_NAMES[c]}={int((ytrue == c).sum())}' for c in range(5)))

    out = {}
    for arm in arms:
        cnn = build_cnn(CKPT[arm], device)
        fn = make_tfr_fn(arm, device)
        out[arm] = {}
        for cond in conds:
            preds = []
            for n, gi in enumerate(te):
                x = np.asarray(X[gi], np.float32).reshape(-1)
                x = apply_condition(x, cond, int(gi), args.base_seed)
                mag, freqs, t = fn(x)
                vmax = image_peak(mag, freqs)
                xi = render_tensor(mag, freqs, t, vmax).unsqueeze(0).to(device)
                with torch.no_grad():
                    preds.append(int(cnn(xi)[0].argmax()))
                if (n + 1) % 200 == 0:
                    print(f'  [{arm}/{cond}] {n + 1}/{len(te)}', flush=True)
            p = np.array(preds)
            acc = float((p == ytrue).mean())
            f1 = float(f1_score(ytrue, p, average='macro'))
            cm = confusion_matrix(ytrue, p, labels=range(5)).tolist()
            rec = [float(cm[c][c] / max(sum(cm[c]), 1)) for c in range(5)]
            out[arm][cond] = {'acc': acc, 'macro_f1': f1, 'recall': rec,
                              'cm': cm, 'pred': p.tolist()}
            print(f'  {arm:5s} {cond:16s} acc={acc:.4f} macroF1={f1:.4f} '
                  f'recall={[round(r, 3) for r in rec]}')

    args.out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(args.out, 'w', encoding='utf-8'), ensure_ascii=False)
    print(f'\n-> {args.out}')


if __name__ == '__main__':
    main()
