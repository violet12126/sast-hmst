"""SAST 可解释性: 路线二 (内生频率证据) + 路线一 (精确 Shapley + 算子干预)
======================================================================

三条输出, 共用同一个冻结的 SmallResCNN:

  路线二  内生可加频率证据谱
          phi_c(f)   [n_class, K]   —— 精确满足 logit_c = b_c + Σ_f phi_c(f)
          M_c(f,t)   [K, H, W]      —— 精确满足 Σ M + b_c = logit_c
          因为分类头是线性读出, 这是**分解**而不是事后归因。

  路线1A 物理频带精确 Shapley
          M=5 个物理频带作为博弈参与者, 2^5 = 32 种联盟组合,
          零蒙特卡洛采样, 数学上精确。
          遮挡基线 = 训练集各频率行的低分位数背景 (默认 15%)。

  路线1B 算子反事实干预
          固定 CNN 权重, 对比 S_base (β=0 不挤压) 与 T (SAST 挤压后)
          对分类置信度 ΔP、证据谱 Δphi、Shapley ΔΦ 的净贡献。

**两个必须守住的实现约束 (2026-11-13 定稿)**
  1. 遍历 32 种联盟时 **绝不重新计算单图 vmax**。遮挡在 TFR 域完成, 渲染时
     `vmax` 锁死为未遮挡原图的峰值。否则遮掉主峰频带后, 剩余频带会被
     被动拉亮 3~5 倍, Shapley 边际贡献全错。
  2. 路线1B 中 S_base 与 T **各自逐图归一** (与 CNN 训练时的输入分布一致),
     纯粹度量时频结构锐化带来的增益, 不混入整体亮度缩放。

用法
----
  python explain_sast.py --checkpoint cnn_checkpoints/sast/best.pt
  python explain_sast.py --checkpoint ... --samples 30,4876 --out infer_out_explain
"""
from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations
from math import factorial
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib                                            # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt                               # noqa: E402
from PIL import Image                                         # noqa: E402

from models.cnn_tfr import SmallResCNN, load_small_res_cnn    # noqa: E402
from models.tf_specnet import TFSpecNet                       # noqa: E402
from models.sast_v4 import SASTv4                             # noqa: E402
from scripts.data.build_cnn_tfr_dataset import (              # noqa: E402
    CLASS_NAMES, N_CLASS, build_split, load_pools,
)
# 绘图用英文名 (matplotlib 默认字体无中文字形)
EN_NAMES = ['c0 idle', 'c1 low', 'c2 mid', 'c3 high', 'c4 pump']
from scripts.plot.tfr_render import (                          # noqa: E402
    F_MAX, IMG_H, IMG_W, JPEG_Q, _to_rows, tfr_to_rgb,
)

CROP = 656
MEAN, STD = 0.5, 0.5

# 5 个物理频带联盟 (Hz)。区间外 ([53,90) 与 [105,250)) 始终保留、不参与博弈。
BANDS = [
    (0.0,   5.0,   'B1 vortex'),
    (5.0,  18.0,   'B2 runner'),
    (18.0, 36.0,   'B3 transition'),
    (36.0, 53.0,   'B4 BPF'),
    (90.0, 105.0,  'B5 2xBPF'),
]


# ═══════════════════════════════════════════════════════════════
# 渲染: TFR -> CNN 输入张量 (与训练口径一致)
# ═══════════════════════════════════════════════════════════════
def image_peak(mag: np.ndarray, freqs: np.ndarray) -> float:
    """渲染图的真实峰值 = ``_to_rows`` 重采样**之后**的最大值。

    ⚠ 不能直接用 ``mag.max()``。``_to_rows`` 只保留 0–250 Hz (F_MAX),
    而 SAST 的 mag 覆盖 0–500 Hz。若某个样本的全局峰落在 250 Hz 以上,
    ``mag.max()`` 会远大于可见区的峰值, 传给 vmax 后整张图被压暗 ——
    而 CNN 是在"按可见区峰值归一"的图集上训练的。实测这会让测试集
    准确率从 0.9973 掉到 0.9827 (752 例里差 11 例, 全是 c2/c3 边界样本)。
    """
    return float(_to_rows(mag, freqs, F_MAX, IMG_H).max())


def render_tensor(mag: np.ndarray, freqs: np.ndarray, t: np.ndarray,
                  vmax: float, jpeg: bool = True) -> torch.Tensor:
    """渲染 -> 中央裁 656x656 -> /255 -> (x-0.5)/0.5 -> [3,H,W]。

    ``jpeg=True`` (默认) 会先做一次 q95 JPEG 往返, **与生成 CNN 图集的
    ``save_tfr_jpg`` 完全一致**。这不是可省的装饰: 实测同一批 752 例测试样本,
    内存直传 q95-JPEG 之间有 **13 例预测不同**, 全部落在 c2/c3 边界上
    (扫描口径 Acc=0.9827, 数据集口径 Acc=0.9973)。模型在 c2/c3 上离决策面
    太近, JPEG 量化足以翻掉 1.7% 的样本。要让这里的数字与训练报告可比,
    必须走同一条管线。
    """
    rgb = tfr_to_rgb(mag, freqs, t, fmax=F_MAX, n_rows=IMG_H,
                     width=IMG_W, height=IMG_H, vmax=vmax)
    img = Image.fromarray(rgb)
    if jpeg:
        import io
        buf = io.BytesIO()
        img.save(buf, format='JPEG', quality=JPEG_Q)
        buf.seek(0)
        img = Image.open(buf).convert('RGB')
    w, h = img.size
    cw, ch = min(CROP, w), min(CROP, h)
    left, top = (w - cw) // 2, (h - ch) // 2
    img = img.crop((left, top, left + cw, top + ch))
    x = np.asarray(img, dtype=np.float32) / 255.0
    x = (x - MEAN) / STD
    return torch.from_numpy(x).permute(2, 0, 1).contiguous()


# ═══════════════════════════════════════════════════════════════
# 训练集背景: 每个频率行的低分位数
# ═══════════════════════════════════════════════════════════════
def build_background(model: SASTv4, X, train_idx, q: float = 15.0,
                     n_samples: int = 40, t_stride: int = 10) -> np.ndarray:
    """返回 [F] 的背景谱: 对训练样本与时间取 q 百分位。"""
    if len(train_idx) > n_samples:
        pick = np.linspace(0, len(train_idx) - 1, n_samples).astype(int)
        train_idx = [train_idx[i] for i in pick]
    # 输入必须跟模型同设备: 模型在 CUDA 时留在 CPU 会在 GAT 的 Linear 处报
    # "Expected all tensors to be on the same device" (只在 GPU 上暴露)。
    dev = next(model.parameters()).device
    acc = []
    with torch.no_grad():
        for i in train_idx:
            x = torch.from_numpy(np.asarray(X[i], np.float32)).unsqueeze(0).to(dev)
            T = model(x)[0].cpu().numpy()
            acc.append(T[:, ::t_stride])
    # acc: [N, F, T'] -> 沿 (样本, 时间) 取分位, 保留频率轴 -> [F]
    bg = np.percentile(np.stack(acc, 0), q, axis=(0, 2))
    return bg.astype(np.float32)


# ═══════════════════════════════════════════════════════════════
# 路线1A: 精确 Shapley (2^M 次前向, 无采样近似)
# ═══════════════════════════════════════════════════════════════
def exact_shapley(value, M: int) -> np.ndarray:
    """value(S: frozenset) -> [n_class] 向量。返回 phi [M, n_class]。"""
    cache = {}

    def v(S):
        key = tuple(sorted(S))
        if key not in cache:
            cache[key] = value(set(key))
        return cache[key]

    phi = np.zeros((M, len(v(frozenset()))), dtype=np.float64)
    for m in range(M):
        others = [i for i in range(M) if i != m]
        for r in range(M):
            w = factorial(r) * factorial(M - r - 1) / factorial(M)
            for S in combinations(others, r):
                phi[m] += w * (v(set(S) | {m}) - v(set(S)))
    return phi


def run_shapley(model, mag, freqs, t, bg, vmax, device,
                mode: str = 'centered_logit'):
    """对单样本做 2^M 次前向, 返回 (phi [M,n_class], v(∅) [n_class])。

    ``mode`` 决定博弈价值函数 v(S):

      'centered_logit' (默认, 2026-11-15): v(S) = logit_c(x_S) − mean_k logit_k(x_S)。
        **不用 softmax 概率**。原因: 遮挡基线是训练集各频率行的 15% 分位背景,
        把五个频带全换成背景后整张图没有任何 50/100 Hz 谱线, 模型直接判成
        空转 c0 —— 实测空联盟 v(∅) = [1,0,0,0,0], 于是 c0 的 32 个联盟概率
        全部饱和在 1.0, 差分为 0, Shapley 图整列是 -0.0000 (不是"没有证据",
        是分辨力耗尽)。中心化 logit 无上界, 且与路线二 phi_c(f) 同为 logit
        量纲, 两条线可以直接叠在同一纵轴上比较。
      'prob': 旧的 softmax 概率口径, 仅供复现旧图。
    """
    if mode not in ('centered_logit', 'prob'):
        raise ValueError(f'未知 mode={mode}')
    M = len(BANDS)
    masks = [((freqs >= lo) & (freqs < hi)) for lo, hi, _ in BANDS]

    def value(S):
        mag_m = mag.copy()
        for m in range(M):
            if m not in S:
                mag_m[masks[m]] = bg[masks[m]][:, None]
        x = render_tensor(mag_m, freqs, t, vmax).unsqueeze(0).to(device)
        with torch.no_grad():
            raw = model(x)
            if mode == 'prob':
                out = torch.softmax(raw, dim=-1)[0]
            else:
                lg = raw[0].to(torch.float64)
                out = lg - lg.mean()
        return out.detach().cpu().numpy().astype(np.float64)

    phi = exact_shapley(value, M)
    return phi, value(frozenset())


# ═══════════════════════════════════════════════════════════════
# 全测试集扫描: Acc(T) vs Acc(S_base), 以及按类的 ΔP / Δlogit
# ═══════════════════════════════════════════════════════════════
def _softmax_np(z: np.ndarray) -> np.ndarray:
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def centered_logit(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    return z - z.mean()


def scan_test(sast, cnn, Xte, splits, device, fs: float = 1000.0):
    """遍历测试池, 记录 T / S_base 两路的预测与真实类证据。

    单样本 ΔP 无论怎么挑都是轶事, 论文里必须给全集口径 —— 这个函数就是
    那个口径的唯一来源。
    """
    rows = []
    items = splits['test']
    for n, (c, i) in enumerate(items):
        x = torch.from_numpy(np.asarray(Xte[i], np.float32)).unsqueeze(0).to(device)
        with torch.no_grad():
            T, d = sast(x, return_detail=True)
            freqs = d['freqs'].cpu().numpy()
            magT = T[0].cpu().numpy()
            magS = d['S_base'][0].cpu().numpy()
        t = np.arange(magT.shape[1], dtype=np.float64) / fs
        xT = render_tensor(magT, freqs, t, image_peak(magT, freqs))
        xS = render_tensor(magS, freqs, t, image_peak(magS, freqs))
        xT = xT.unsqueeze(0).to(device)
        xS = xS.unsqueeze(0).to(device)
        with torch.no_grad():
            lT = cnn(xT)[0].cpu().numpy()
            lS = cnn(xS)[0].cpu().numpy()
        pT, pS = _softmax_np(lT), _softmax_np(lS)
        rows.append({
            'class': int(c), 'pool_index': int(i),
            'pred_T': int(pT.argmax()), 'pred_S': int(pS.argmax()),
            'P_true_T': float(pT[c]), 'P_true_S': float(pS[c]),
            'clogit_true_T': float(centered_logit(lT)[c]),
            'clogit_true_S': float(centered_logit(lS)[c]),
        })
        if (n + 1) % 100 == 0 or n + 1 == len(items):
            print(f'  扫描测试集 {n + 1}/{len(items)}', flush=True)
    return rows


def summarize_scan(rows):
    """返回 (总表 dict, 按类表 list)。"""
    y = np.array([r['class'] for r in rows])
    pT = np.array([r['pred_T'] for r in rows])
    pS = np.array([r['pred_S'] for r in rows])
    dp = np.array([r['P_true_T'] - r['P_true_S'] for r in rows])
    dl = np.array([r['clogit_true_T'] - r['clogit_true_S'] for r in rows])
    overall = {
        'n': int(len(rows)),
        'acc_T': float((pT == y).mean()),
        'acc_S': float((pS == y).mean()),
        'mean_dP_true': float(dp.mean()),
        'mean_dclogit_true': float(dl.mean()),
        'n_flip_fix': int(((pS != y) & (pT == y)).sum()),
        'n_flip_break': int(((pS == y) & (pT != y)).sum()),
    }
    per_class = []
    for c in range(N_CLASS):
        m = y == c
        per_class.append({
            'class': c, 'n': int(m.sum()),
            'acc_T': float((pT[m] == c).mean()),
            'acc_S': float((pS[m] == c).mean()),
            'mean_dP_true': float(dp[m].mean()),
            'mean_dclogit_true': float(dl[m].mean()),
        })
    return overall, per_class


# ═══════════════════════════════════════════════════════════════
# 主流程
# ═══════════════════════════════════════════════════════════════
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, default=ROOT / '5_dataset.npz')
    ap.add_argument('--arch', default='smallres',
                    choices=['smallres', 'tfspecnet_lite'],
                    help='下游 CNN 架构; tfspecnet_lite 时 --freq_bins 不生效, '
                         '分区数由 --freq_zones 给出')
    ap.add_argument('--freq_zones', type=int, default=32,
                    help='TFSpecNet 的频率分区数 (决定分类头 feat_dim)')
    ap.add_argument('--checkpoint', type=Path, default=None,
                    help='训练好的 SmallResCNN; 缺省则用随机权重 (仅验证管线)')
    ap.add_argument('--sast_checkpoint', type=Path,
                    default=ROOT / 'sast_checkpoints' / 'v4_gat2' / 'best.pt',
                    help='训练好的 SAST v4 GAT 权重; 缺省则用未训练的 GAT')
    ap.add_argument('--out', type=Path, default=ROOT / 'infer_out_explain')
    ap.add_argument('--freq_bins', type=int, default=None,
                    help='频率桶数; 缺省 = 由检查点自动判定 (无检查点时用 64)')
    ap.add_argument('--samples', default='',
                    help='训练池下标, 逗号分隔; 缺省每类取测试集第一个')
    ap.add_argument('--bg_pct', type=float, default=15.0)
    ap.add_argument('--bg_samples', type=int, default=40)
    ap.add_argument('--skip_shapley', action='store_true')
    ap.add_argument('--skip_1b', action='store_true')
    ap.add_argument('--target', default='ytrue', choices=['ytrue', 'pred'],
                    help="归因与 ΔP 针对哪个类别: ytrue=真实标签 (默认, 论文口径), "
                         "pred=模型预测类 (解释模型实际决策; 误判样本会解释错类)")
    ap.add_argument('--select', default='correct',
                    choices=['correct', 'flip', 'first'],
                    help="代表样本选样: correct=pred_T==y_true (默认), "
                         "flip=S_base 分错而 T 分对的边界反转样本, first=测试集首个")
    ap.add_argument('--shapley_mode', default='centered_logit',
                    choices=['centered_logit', 'prob'],
                    help='路线1A 的博弈价值函数 (默认中心化 logit, 不饱和)')
    ap.add_argument('--skip_test_stats', action='store_true',
                    help='跳过全测试集扫描 (Acc(T)/Acc(S_base)/ΔP/Δlogit)')
    args = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    X, y, Xte, yte = load_pools(args.data)
    splits = build_split(y, yte)

    # ── 模型 ──────────────────────────────────────────────
    # 检查点的分类头版本由权重形状自动判定; 不匹配直接报错, 绝不静默回退到
    # 随机权重 —— 否则下面所有 Shapley / 证据谱数字都是随机模型算出来的。
    if args.arch == 'tfspecnet_lite':
        # TFSpecNet-lite: widths=(16,24,32,32) + use_embed=False, 32 分区时
        # 60,053 参数 (2026-11-24 接入, 与 train_cnn_tfr.py 的 arch 名一致)
        model = TFSpecNet(num_classes=5, widths=(16, 24, 32, 32),
                          freq_bins_pool=args.freq_zones,
                          use_embed=False).to(device).eval()
        info = {'freq_bins': args.freq_zones, 'head': 'freq_zone',
                'epoch': None, 'val_acc': None,
                'params': sum(p.numel() for p in model.parameters())}
        if args.checkpoint and args.checkpoint.exists():
            ck = torch.load(args.checkpoint, map_location=device,
                            weights_only=False)
            model.load_state_dict(ck.get('state_dict', ck))
            info.update({'epoch': ck.get('epoch'), 'val_acc': ck.get('val_acc')})
    elif args.checkpoint and args.checkpoint.exists():
        model, info = load_small_res_cnn(args.checkpoint, device,
                                         freq_bins=args.freq_bins)
    else:
        model = SmallResCNN(freq_bins=args.freq_bins or 64).to(device).eval()
        info = {'freq_bins': args.freq_bins or 64, 'head': 'random-init',
                'epoch': None, 'val_acc': None,
                'params': sum(p.numel() for p in model.parameters())}
    if info['head'] == 'legacy':
        raise SystemExit(
            f'{args.checkpoint}: 这是 legacy 全局平均头 (freq_bins=0), '
            '没有频率桶, 无法做内生可加分解。\n'
            '请用 freq_bins>0 重新训练 CNN 后再跑本脚本 '
            '(train_cnn_tfr.py 默认 --freq_bins 64)。')
    print(f'checkpoint = {args.checkpoint}  头={info["head"]} '
          f'K={info["freq_bins"]}  epoch={info["epoch"]} '
          f'val_acc={info["val_acc"]}  params={info["params"]:,}')

    # SAST 结构按 checkpoint 的 args 复原 (v4_gat_r1 起默认无缺席门控/无 Δω 头)
    _ck = (torch.load(args.sast_checkpoint, map_location=device,
                      weights_only=False)
           if args.sast_checkpoint and args.sast_checkpoint.exists() else None)
    _a = (_ck or {}).get('args', {}) or {}
    if not isinstance(_a, dict):
        _a = vars(_a)
    sast = SASTv4(use_gat=True, gat_kwargs=dict(
        use_absence_gate=bool(_a.get('use_absence_gate', True)),
        use_delta_omega=not bool(_a.get('no_delta_omega', False)),
        feat_norm=_a.get('feat_norm', 'cross_node'))).to(device).eval()
    sast_loaded = False
    if _ck is not None:
        missing, unexpected = sast.load_state_dict(_ck.get('state_dict', _ck),
                                                   strict=False)
        extra = set(missing) - {'gat.loge_mu', 'gat.loge_std'}
        if extra or unexpected:
            raise RuntimeError(f'SAST 权重不匹配: {missing} {unexpected}')
        sast_loaded = True
    print(f'SAST v4 = {args.sast_checkpoint}  已加载={sast_loaded}')

    # ── 背景 ──────────────────────────────────────────────
    train_idx = [i for _, i in splits['train']]
    bg = None
    if not args.skip_shapley:
        bg = build_background(sast, X, train_idx, args.bg_pct, args.bg_samples)
        print(f'背景谱: {len(bg)} bin, 由 {min(args.bg_samples, len(train_idx))} '
              f'个训练样本的 {args.bg_pct:.0f}% 分位构成')

    # ── 全测试集扫描: 既用于选样, 也是论文里的全集口径 ────
    scan, scan_overall, scan_per_class = None, None, None
    if args.samples or (args.select == 'first' and args.skip_test_stats):
        pass
    else:
        print('扫描测试集 (T 与 S_base 两路) ...')
        scan = scan_test(sast, model, Xte, splits, device)
        scan_overall, scan_per_class = summarize_scan(scan)
        print(f"\n全集口径  n={scan_overall['n']}  "
              f"Acc(T)={scan_overall['acc_T']:.4f}  "
              f"Acc(S_base)={scan_overall['acc_S']:.4f}")
        print(f"  S_base错→T对 {scan_overall['n_flip_fix']} 例, "
              f"S_base对→T错 {scan_overall['n_flip_break']} 例")
        print(f"  ΔP(y_true) 均值 {scan_overall['mean_dP_true']:+.4f}  "
              f"Δclogit(y_true) 均值 {scan_overall['mean_dclogit_true']:+.4f}")

    # ── 待解释样本 ────────────────────────────────────────
    # picks 元素为 (class, 池内下标, 是否来自测试池)。
    # ⚠ build_split 给的 test 下标是**测试池** Xte 的下标, 不能用它索引训练池 X
    #   —— 早先的写法混用了两个池, 于是"每类取测试集第一个"实际取到的是训练池
    #   里同位置的无关样本, 五类里有四类被判成同一类 (pred=3)。
    if args.samples:
        picks = [(int(y[i]), i, False)
                 for i in (int(s) for s in args.samples.split(',') if s.strip())]
    else:
        by_cls = {}
        for r in (scan or []):
            by_cls.setdefault(r['class'], []).append(r)
        picks = []
        for c in range(N_CLASS):
            cand = by_cls.get(c, [])
            first = [i for cc, i in splits['test'] if cc == c]
            if not first:
                continue
            if args.select == 'first' or not cand:
                picks.append((c, first[0], True))
                continue
            if args.select == 'correct':
                ok = [r for r in cand if r['pred_T'] == c]
            else:                                   # flip
                ok = [r for r in cand if r['pred_T'] == c and r['pred_S'] != c]
                if not ok:      # 该类没有反转样本 → 退到 T 判对的典型样本
                    ok = [r for r in cand if r['pred_T'] == c]
            picks.append((c, (ok[0] if ok else cand[0])['pool_index'], True))
        if args.select == 'flip':
            n_ok = sum(1 for r in (scan or []) if r['pred_T'] == r['class']
                       and r['pred_S'] != r['class'])
            print(f'选样=flip: 全集共有 {n_ok} 例 S_base 分错而 T 分对')

    summary = []
    for cls, idx, is_test in picks:
        name = EN_NAMES[cls]
        src = Xte if is_test else X
        x = torch.from_numpy(np.asarray(src[idx], np.float32)).unsqueeze(0).to(device)
        with torch.no_grad():
            T, detail = sast(x, return_detail=True)
            S_base = detail['S_base']
            freqs = detail['freqs'].cpu().numpy()
            w_main = float(detail['w_main'])

        mag_T = T[0].cpu().numpy()
        mag_S = S_base[0].cpu().numpy()
        t = np.arange(mag_T.shape[1], dtype=np.float64) / 1000.0

        # vmax 锁死: 用未遮挡原图的峰值 (按可见区重采样, 见 image_peak)
        vmax_T = image_peak(mag_T, freqs)
        vmax_S = image_peak(mag_S, freqs)

        # ── 路线二 ────────────────────────────────────────
        xT = render_tensor(mag_T, freqs, t, vmax_T).unsqueeze(0).to(device)
        with torch.no_grad():
            feat = model.res(model.reduce(model.stem(xT)))
            raw = model(xT)
            prob = torch.softmax(raw, dim=-1)[0].cpu().numpy()
            phi, logit = model.head.freq_evidence(feat)
            Mmap = model.head.evidence_map(feat)
        phi = phi[0].cpu().numpy()                       # [5, K]
        Mmap = Mmap[0].cpu().numpy()                     # [5, K, H, W]
        pred = int(prob.argmax())
        logit_T = raw[0].cpu().numpy().astype(np.float64)
        # 归因目标类。默认 ytrue: 误判样本若解释 pred, 解释的是错误类别,
        # 图上会呈现"该类特征", 读者会误以为模型判对了。
        tgt = cls if args.target == 'ytrue' else pred
        h_feat = feat.shape[-2]
        centers = model.head.bucket_centers(h_feat, F_MAX)
        phi_add = float(np.abs(logit[0].cpu().numpy()
                               - raw[0].cpu().numpy()).max())

        # ── 路线1A ────────────────────────────────────────
        phi_sh = None
        if bg is not None:
            phi_sh, base_v = run_shapley(model, mag_T, freqs, t, bg,
                                         vmax_T, device, mode=args.shapley_mode)

        # ── 路线1B ────────────────────────────────────────
        if not args.skip_1b:
            xS = render_tensor(mag_S, freqs, t, vmax_S).unsqueeze(0).to(device)
            with torch.no_grad():
                raw_S = model(xS)
                prob_S = torch.softmax(raw_S, dim=-1)[0].cpu().numpy()
                feat_S = model.res(model.reduce(model.stem(xS)))
                phi_S, _ = model.head.freq_evidence(feat_S)
            phi_S = phi_S[0].cpu().numpy()
            logit_S = raw_S[0].cpu().numpy().astype(np.float64)
            phi_sh_S = None
            if bg is not None:
                phi_sh_S, _ = run_shapley(model, mag_S, freqs, t, bg,
                                          vmax_S, device,
                                          mode=args.shapley_mode)

        # ── 出图 ──────────────────────────────────────────
        fig = plt.figure(figsize=(16, 5))
        ax1 = fig.add_subplot(1, 3, 1)
        ax1.imshow(mag_T, origin='lower', aspect='auto', cmap='magma',
                   extent=[t[0], t[-1], freqs[0], freqs[-1]], vmax=vmax_T * 0.35)
        ax1.set_ylim(0, 120); ax1.set_xlabel('t (s)'); ax1.set_ylabel('f (Hz)')
        ax1.set_title(f'{name}  sample {idx}  (T)')

        ax2 = fig.add_subplot(1, 3, 2)
        cols = ['C0', 'C1', 'C2', 'C3', 'C4']
        ax2.plot(phi[tgt], centers, color=cols[tgt], lw=1.6,
                 label=f'class {tgt}' + (' (true)' if tgt == cls else ''))
        if pred != tgt:
            ax2.plot(phi[pred], centers, color='k', lw=1.0, ls='--',
                     label=f'pred {pred}')
        ax2.axhline(0, color='gray', lw=0.5)
        ax2.set_xlabel('evidence  phi_c(f)'); ax2.set_ylabel('f (Hz)')
        ax2.set_ylim(0, 120); ax2.legend(fontsize=7)
        ax2.set_title('route 2: additive freq evidence')

        ax3 = fig.add_subplot(1, 3, 3)
        Mc = Mmap[tgt].sum(0)
        ax3.imshow(Mc, origin='lower', aspect='auto', cmap='RdBu_r',
                   extent=[0, Mc.shape[1], 0, Mc.shape[0]])
        ax3.set_title(f'route 2: 2D evidence M_c(f,t)  class {tgt}')
        fig.suptitle(f'{name}  pred={pred}  P(pred)={prob[pred]:.3f}  '
                     f'P(true)={prob[cls]:.3f}  additivity_err={phi_add:.1e}')
        fig.tight_layout()
        fig.savefig(out / f'route2_{cls}_{name}.png', dpi=110)
        plt.close(fig)

        rec = {'class': cls, 'name': name, 'index': int(idx),
               'split': 'test' if is_test else 'train',
               'pred': pred, 'target_class': int(tgt),
               'prob': prob.tolist(),
               'additivity_err': phi_add, 'w_main': w_main,
               'P_true_T': float(prob[cls])}
        if phi_sh is not None:
            rec['shapley'] = phi_sh.tolist()
            rec['shapley_mode'] = args.shapley_mode
            rec['shapley_base_value'] = base_v.tolist()
        if not args.skip_1b:
            rec['prob_Sbase'] = prob_S.tolist()
            rec['pred_Sbase'] = int(prob_S.argmax())
            rec['delta_prob'] = (prob - prob_S).tolist()
            # 中心化 logit 的增益: 概率饱和时 ΔP 会趋零, Δlogit 仍有分辨率
            rec['delta_clogit'] = (centered_logit(logit_T)
                                   - centered_logit(logit_S)).tolist()
            rec['delta_clogit_true'] = float(
                centered_logit(logit_T)[cls] - centered_logit(logit_S)[cls])
            rec['delta_prob_true'] = float(prob[cls] - prob_S[cls])
            rec['dphi'] = (phi - phi_S).tolist()
            if phi_sh_S is not None:
                rec['delta_shapley'] = (phi_sh - phi_sh_S).tolist()
        summary.append(rec)

        # 路线1A / 1B 的条形图
        if phi_sh is not None or not args.skip_1b:
            fig, axes = plt.subplots(1, 2, figsize=(13, 4))
            if phi_sh is not None:
                xs = np.arange(len(BANDS))
                axes[0].bar(xs, phi_sh[:, tgt], color='steelblue')
                axes[0].set_xticks(xs)
                axes[0].set_xticklabels([b[2] for b in BANDS], rotation=20,
                                        fontsize=8)
                axes[0].axhline(0, color='k', lw=0.5)
                axes[0].set_ylabel(f'dPhi  (class {tgt})')
                axes[0].set_title(f'route 1A: exact band Shapley '
                                  f'({args.shapley_mode}, class {tgt})')
            if not args.skip_1b:
                axes[1].bar(np.arange(N_CLASS), prob - prob_S, color='coral',
                            label='dP')
                axes[1].set_xticks(np.arange(N_CLASS))
                axes[1].set_xticklabels(EN_NAMES, fontsize=8)
                axes[1].axhline(0, color='k', lw=0.5)
                axes[1].set_ylabel('dP  (T - S_base)')
                axes[1].set_title('route 1B: operator intervention '
                                  f'(P_true: {prob[cls]:.3f} <- '
                                  f'{prob_S[cls]:.3f}, '
                                  f'dlogit_true='
                                  f'{rec["delta_clogit_true"]:+.2f})')
            fig.tight_layout()
            fig.savefig(out / f'route1_{cls}_{name}.png', dpi=110)
            plt.close(fig)

        print(f'[{cls}] {name} idx={idx} pred={pred} '
              f'P(pred)={prob[pred]:.3f} P(true)={prob[cls]:.3f} '
              f'additivity_err={phi_add:.1e}')

    payload = {'bands': [list(b) for b in BANDS],
               'shapley_mode': args.shapley_mode,
               'target': args.target, 'select': args.select,
               'records': summary}
    if scan_overall is not None:
        payload['test_overall'] = scan_overall
        payload['test_per_class'] = scan_per_class
        payload['test_rows'] = scan
    with open(out / 'summary.json', 'w', encoding='utf-8') as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)

    if scan_per_class:
        print('\n全集按类 (Acc 与真实类证据增益):')
        print(f'{"cls":>3} {"n":>5} {"Acc(T)":>8} {"Acc(S)":>8} '
              f'{"dP_true":>9} {"dlogit_true":>12}')
        for r in scan_per_class:
            print(f'{r["class"]:>3} {r["n"]:>5} {r["acc_T"]:>8.4f} '
                  f'{r["acc_S"]:>8.4f} {r["mean_dP_true"]:>+9.4f} '
                  f'{r["mean_dclogit_true"]:>+12.3f}')
    print(f'\n输出已写入 {out}')


if __name__ == '__main__':
    main()
