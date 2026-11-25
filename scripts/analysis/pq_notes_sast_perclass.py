"""表 ③ 注释补充: SAST 在 Block bte 上的逐类复谱反演 RMS 与 ΔTV
=================================================================

  * 反演 RMS: 守恒重排算子单边反演 vs 原始波形, ‖x̂−x‖/‖x‖, 逐类 mean±std
  * TV(90–105): 带内逐频行按时间归一后, 相隔 50 ms 的 L1 差均值 (统一 0.5 Hz 栅格)
  * ΔTV = TV(T) − TV(S_base): 重排**额外制造**的时间抖动
  * 100 Hz FWHM 同时给出 "Hz" 与 "bin 数" (除以网格间距), 便于跨表示比较

用法
----
  python -m scripts.analysis.pq_notes_sast_perclass --out results/pq_notes_sast.json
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

from scripts.analysis.gradient_shap_block import build_sast   # noqa: E402
from scripts.analysis.physical_quality_block_v2 import (      # noqa: E402
    GRID, fwhm_peak, resample, tv_band,
)
from scripts.data.block_split import load_all_pools, load_block_split  # noqa: E402
from scripts.data.build_cnn_tfr_dataset import CLASS_NAMES    # noqa: E402

DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, default=ROOT / '5_dataset.npz')
    ap.add_argument('--condition_file', type=Path,
                    default=Path('D:/aifile/new_ts2vec0/condition_split.npz'))
    ap.add_argument('--sast_ckpt', type=Path,
                    default=ROOT / 'sast_checkpoints' / 'v4_gat_block' / 'best.pt')
    ap.add_argument('--per_class', type=int, default=0, help='0 = 全部 1888')
    ap.add_argument('--out', type=Path,
                    default=ROOT / 'results' / 'pq_notes_sast.json')
    args = ap.parse_args()

    from scripts.analysis.reconstruct_modes import reconstruct
    from models.dual_stft import LONG_HLENGTH, stft_complex

    X, y = load_all_pools(args.data)
    spl = load_block_split(args.condition_file, data_path=args.data)
    te = spl['test']
    if args.per_class:
        keep, cnt = [], {}
        for i in te:
            c = int(y[i])
            if cnt.get(c, 0) < args.per_class:
                keep.append(i); cnt[c] = cnt.get(c, 0) + 1
        te = keep
    model = build_sast(args.sast_ckpt, DEV)

    acc = {c: {'inv': [], 'tv': [], 'd_tv': []} for c in range(5)}
    for n, i in enumerate(te):
        c = int(y[i])
        x = np.asarray(X[i], np.float32).ravel()
        xt = torch.from_numpy(x).unsqueeze(0).to(DEV)
        with torch.no_grad():
            T, d = model(xt, return_detail=True, detach_frontend=True)
            V = stft_complex(xt.cpu(), LONG_HLENGTH).to(DEV)
            x_full, _, _, _ = reconstruct(V, d['omega'], d['sigma'], d['freqs'])
            mag = resample(T[0].cpu().numpy(), d['freqs'].cpu().numpy())
            base = resample(d['S_base'][0].cpu().numpy(), d['freqs'].cpu().numpy())
        xn = x.astype(np.float64)
        acc[c]['inv'].append(float(np.linalg.norm(x_full[:len(xn)] - xn)
                                   / np.linalg.norm(xn)))
        tv_t = tv_band(mag, GRID, 90, 105)
        tv_b = tv_band(base, GRID, 90, 105)
        acc[c]['tv'].append(tv_t)
        acc[c]['d_tv'].append(tv_t - tv_b)
        if (n + 1) % 200 == 0:
            print(f'  {n + 1}/{len(te)}', flush=True)

    out = {}
    print('\n=== SAST 逐类 (Block bte) ===')
    print(f'{"class":8s}{"n":>6s}{"反演 RMS":>16s}{"TV(T)":>10s}{"ΔTV(90-105)":>14s}')
    for c in range(5):
        inv = np.array(acc[c]['inv']); tv = np.array(acc[c]['tv']); dtv = np.array(acc[c]['d_tv'])
        if not len(inv):
            continue
        out[CLASS_NAMES[c]] = {'n': int(len(inv)),
                               'inv_rms_mean': float(inv.mean()),
                               'inv_rms_std': float(inv.std()),
                               'tv_T': float(tv.mean()),
                               'd_tv': float(dtv.mean())}
        print(f'{CLASS_NAMES[c]:8s}{len(inv):6d}'
              f'{inv.mean():10.2e}±{inv.std():.1e}{tv.mean():10.4f}{dtv.mean():+14.4f}')
    allinv = np.concatenate([acc[c]['inv'] for c in range(5)])
    alldtv = np.concatenate([acc[c]['d_tv'] for c in range(5)])
    print(f'{"全部":8s}{len(allinv):6d}{allinv.mean():10.2e}±{allinv.std():.1e}'
          f'{"":10s}{alldtv.mean():+14.4f}')

    args.out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(args.out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(f'\n-> {args.out}')


if __name__ == '__main__':
    main()
