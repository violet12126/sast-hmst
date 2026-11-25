"""
第 6 章下游 CNN 训练：SAST 图 vs WSST 图
=========================================

协议按 `papers/毕业论文_第6章_CNN工况识别验证.md` §6.2.3:

    网络      models/cnn_tfr.SmallResCNN (36,280 参数, 与分辨率无关)
    优化器    AdamW  lr = 2.42e-4,  weight_decay = 3e-6
    batch     8
    scheduler StepLR, 每 15 epoch x0.1
    轮数      最多 60, 按验证精度早停 patience = 15
    输入      875x656 JPEG 中央裁 656x656, /255, 按 0.5/0.5 归一化
    数据增强  无

两臂共用同一网络、同一超参、同一随机种子, 只换输入图集,
因此两臂之间的差异只来自时频表示本身。

用法
----
  # 两臂依次训练 + 测试
  python train_cnn_tfr.py --manifest cnn_tfr_dataset/manifest_full.csv

  # 单臂
  python train_cnn_tfr.py --arm sast

输出
----
  cnn_checkpoints/{arm}/best.pt
  cnn_checkpoints/{arm}/metrics.json
  cnn_checkpoints/summary.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch                                          # noqa: E402
import torch.nn as nn                                 # noqa: E402
from PIL import Image                                 # noqa: E402
from torch.utils.data import DataLoader, Dataset      # noqa: E402

from models.cnn_tfr import SmallResCNN, N_CLASS      # noqa: E402
from models.original_cnn import OriginalCNN           # noqa: E402
from models.tf_specnet import TFSpecNet               # noqa: E402

CROP = 656
MEAN = 0.5
STD = 0.5


# ═══════════════════════════════════════════════════════════════
# 数据
# ═══════════════════════════════════════════════════════════════
class TfrDataset(Dataset):
    """读 manifest 里的 JPEG，中央裁成 CROP x CROP。"""

    def __init__(self, rows, root: Path, crop: int = CROP):
        self.rows = rows
        self.root = root
        self.crop = crop

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img = Image.open(self.root / r['img_path']).convert('RGB')
        w, h = img.size
        cw = min(self.crop, w)
        ch = min(self.crop, h)
        left, top = (w - cw) // 2, (h - ch) // 2
        img = img.crop((left, top, left + cw, top + ch))
        x = np.asarray(img, dtype=np.float32) / 255.0
        x = (x - MEAN) / STD
        x = torch.from_numpy(x).permute(2, 0, 1).contiguous()
        return x, int(r['class'])


def load_manifest(path: Path):
    import csv
    with open(path, newline='', encoding='utf-8') as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r['class'] = int(r['class'])
    return rows


def split_by_arm(rows, arm):
    return {s: [r for r in rows if r['arm'] == arm and r['split'] == s]
            for s in ('train', 'val', 'test')}


# ═══════════════════════════════════════════════════════════════
# 指标
# ═══════════════════════════════════════════════════════════════
def macro_f1(y_true, y_pred, n_class=N_CLASS):
    f1s = []
    for c in range(n_class):
        tp = np.sum((y_pred == c) & (y_true == c))
        fp = np.sum((y_pred == c) & (y_true != c))
        fn = np.sum((y_pred != c) & (y_true == c))
        denom = 2 * tp + fp + fn
        f1s.append(0.0 if denom == 0 else 2 * tp / denom)
    return float(np.mean(f1s))


def per_class_acc(y_true, y_pred, n_class=N_CLASS):
    out = {}
    for c in range(n_class):
        m = y_true == c
        out[c] = float(np.mean(y_pred[m] == c)) if m.any() else float('nan')
    return out


def confusion(y_true, y_pred, n_class=N_CLASS):
    cm = np.zeros((n_class, n_class), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    return cm.tolist()


# ═══════════════════════════════════════════════════════════════
# 训练 / 评估
# ═══════════════════════════════════════════════════════════════
@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    preds, trues, loss_sum, n = [], [], 0.0, 0
    crit = nn.CrossEntropyLoss(reduction='sum')
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device)
        logits = model(x)
        loss_sum += crit(logits, y).item()
        preds.append(logits.argmax(1).cpu().numpy())
        trues.append(y.cpu().numpy())
        n += y.numel()
    y_pred = np.concatenate(preds)
    y_true = np.concatenate(trues)
    return {
        'loss': loss_sum / n,
        'acc': float((y_pred == y_true).mean()),
        'macro_f1': macro_f1(y_true, y_pred),
        'per_class_acc': per_class_acc(y_true, y_pred),
        'confusion': confusion(y_true, y_pred),
        'y_true': y_true, 'y_pred': y_pred,
    }


def train_one_arm(arm, rows, root, args, device):
    sp = split_by_arm(rows, arm)
    print(f'\n{"="*66}\n[{arm}]  train={len(sp["train"])}  '
          f'val={len(sp["val"])}  test={len(sp["test"])}\n{"="*66}')
    if not sp['train']:
        raise SystemExit(f'manifest 里没有 arm={arm} 的样本')

    tr = TfrDataset(sp['train'], root, args.crop)
    va = TfrDataset(sp['val'], root, args.crop)
    te = TfrDataset(sp['test'], root, args.crop)

    g = torch.Generator()
    g.manual_seed(args.seed)
    dl_tr = DataLoader(tr, batch_size=args.batch, shuffle=True, num_workers=args.workers,
                       pin_memory=True, drop_last=len(tr) % args.batch == 1,
                       generator=g, persistent_workers=args.workers > 0)
    dl_va = DataLoader(va, batch_size=args.batch, shuffle=False, num_workers=args.workers,
                       pin_memory=True, persistent_workers=args.workers > 0)
    dl_te = DataLoader(te, batch_size=args.batch, shuffle=False, num_workers=args.workers,
                       pin_memory=True, persistent_workers=args.workers > 0)

    torch.manual_seed(args.seed)
    if args.arch == 'smallres':
        model = SmallResCNN(dropout=args.dropout, freq_bins=args.freq_bins)
    elif args.arch == 'original':
        model = OriginalCNN(num_classes=N_CLASS)
    elif args.arch == 'tfspecnet_lite':
        model = TFSpecNet(num_classes=N_CLASS, widths=(16, 24, 32, 32),
                          freq_bins_pool=args.freq_zones, use_embed=False)
    else:
        raise SystemExit(f'未知 arch={args.arch}')
    model = model.to(device)
    n_par = sum(p.numel() for p in model.parameters())
    print(f'  params = {n_par:,}')

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=15, gamma=0.1)
    crit = nn.CrossEntropyLoss()

    out_dir = args.out / arm
    out_dir.mkdir(parents=True, exist_ok=True)

    best_acc, best_ep, hist = -1.0, -1, []
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        run_loss, n = 0.0, 0
        for x, y in dl_tr:
            x, y = x.to(device, non_blocking=True), y.to(device)
            opt.zero_grad(set_to_none=True)
            loss = crit(model(x), y)
            loss.backward()
            opt.step()
            run_loss += loss.item() * y.numel()
            n += y.numel()
        sched.step()

        ev = evaluate(model, dl_va, device)
        run_loss /= max(n, 1)
        hist.append({'epoch': ep, 'train_loss': run_loss,
                     'val_loss': ev['loss'], 'val_acc': ev['acc'],
                     'val_macro_f1': ev['macro_f1'],
                     'lr': sched.get_last_lr()[0]})
        star = ''
        if ev['acc'] > best_acc:
            best_acc, best_ep = ev['acc'], ep
            torch.save({'state_dict': model.state_dict(), 'epoch': ep,
                        'val_acc': best_acc, 'args': vars(args)}, out_dir / 'best.pt')
            star = '  *'
        print(f'  ep {ep:2d}/{args.epochs}  train_loss={run_loss:.4f}  '
              f'val_loss={ev["loss"]:.4f}  val_acc={ev["acc"]:.4f}  '
              f'f1={ev["macro_f1"]:.4f}  lr={sched.get_last_lr()[0]:.2e}  '
              f'({time.time()-t0:.0f}s){star}')
        if ep - best_ep >= args.patience:
            print(f'  早停: {args.patience} 轮验证精度未提升')
            break

    # 用最佳权重做测试
    ck = torch.load(out_dir / 'best.pt', map_location=device, weights_only=False)
    model.load_state_dict(ck['state_dict'])
    if len(te) == 0:
        print('  [测试] 空测试集 (--limit 冒烟模式), 跳过')
        tev = {'acc': float('nan'), 'macro_f1': float('nan'),
               'per_class_acc': {c: float('nan') for c in range(N_CLASS)},
               'confusion': [[0] * N_CLASS for _ in range(N_CLASS)]}
    else:
        tev = evaluate(model, dl_te, device)
        print(f'  [测试] acc={tev["acc"]:.4f}  macro_F1={tev["macro_f1"]:.4f}')
        print('         逐类精度 ' + '  '.join(
            f'{c}:{v:.3f}' for c, v in tev['per_class_acc'].items()))
        print('         混淆矩阵')
        for i, row in enumerate(tev['confusion']):
            print(f'           {i}  ' + '  '.join(f'{v:4d}' for v in row))

    metrics = {
        'arm': arm, 'params': n_par, 'best_epoch': best_ep,
        'best_val_acc': best_acc,
        'test_acc': tev['acc'], 'test_macro_f1': tev['macro_f1'],
        'test_per_class_acc': {str(k): v for k, v in tev['per_class_acc'].items()},
        'test_confusion': tev['confusion'],
        'split_sizes': {k: len(v) for k, v in sp.items()},
        'history': hist,
        'elapsed_s': time.time() - t0,
        'args': {k: str(v) if isinstance(v, Path) else v
                 for k, v in vars(args).items()},
    }
    with open(out_dir / 'metrics.json', 'w', encoding='utf-8') as fh:
        json.dump(metrics, fh, ensure_ascii=False, indent=2)
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', type=Path,
                    default=ROOT / 'cnn_tfr_dataset' / 'manifest_full.csv')
    ap.add_argument('--arm', default='both',
                    choices=['sast', 'wsst', 'stft', 'both'])
    ap.add_argument('--out', type=Path, default=ROOT / 'cnn_checkpoints')
    ap.add_argument('--epochs', type=int, default=60)
    ap.add_argument('--patience', type=int, default=15)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--lr', type=float, default=2.42e-4)
    ap.add_argument('--weight_decay', type=float, default=3e-6)
    ap.add_argument('--dropout', type=float, default=0.377)
    ap.add_argument('--arch', default='smallres',
                    choices=['smallres', 'original', 'tfspecnet_lite'],
                    help='smallres=本方法; original=muti_train 基线; '
                         'tfspecnet_lite=精简 TFSpecNet(60,053 参数)')
    ap.add_argument('--freq-zones', dest='freq_zones', type=int, default=32,
                    help='tfspecnet_lite 的频率分区数')
    ap.add_argument('--freq_bins', type=int, default=64,
                    help='频率分带池化的桶数; 0 = 旧版 AdaptiveAvgPool2d(1) 全局平均头')
    ap.add_argument('--crop', type=int, default=CROP)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--limit', type=int, default=0,
                    help='只取每个 split 前 N 条 (冒烟用)')
    args = ap.parse_args()

    root = args.manifest.parent
    rows = load_manifest(args.manifest)
    print(f'manifest {args.manifest}  {len(rows)} 行')
    from collections import Counter
    for arm in ('sast', 'wsst'):
        c = Counter((r['split']) for r in rows if r['arm'] == arm)
        print(f'  {arm}: ' + '  '.join(f'{k}={c[k]}' for k in ('train', 'val', 'test')))
    if args.limit:
        rows = [r for r in rows if r['split'] == 'train'][:args.limit] + \
               [r for r in rows if r['split'] == 'val'][:max(args.limit // 4, 4)]
        print(f'  [limit] 只保留 {len(rows)} 行')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    print(f'device = {device}')

    arms = ['sast', 'wsst'] if args.arm == 'both' else [args.arm]
    summary = {}
    for arm in arms:
        summary[arm] = train_one_arm(arm, rows, root, args, device)

    if len(summary) > 1:
        print(f'\n{"="*66}\n汇总\n{"="*66}')
        print(f'{"arm":>6}  {"test_acc":>9}  {"macro_F1":>9}  {"best_ep":>7}')
        for arm, m in summary.items():
            print(f'{arm:>6}  {m["test_acc"]:9.4f}  {m["test_macro_f1"]:9.4f}  '
                  f'{m["best_epoch"]:7d}')
        args.out.mkdir(parents=True, exist_ok=True)
        with open(args.out / 'summary.json', 'w', encoding='utf-8') as fh:
            json.dump({k: {kk: vv for kk, vv in v.items() if kk != 'history'}
                       for k, v in summary.items()}, fh,
                      ensure_ascii=False, indent=2)
        print(f'summary -> {args.out / "summary.json"}')


if __name__ == '__main__':
    main()