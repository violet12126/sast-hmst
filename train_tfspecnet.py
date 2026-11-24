"""
TFSpecNet 训练脚本 (第 6 章 CNN 对照实验)
=========================================

网络见 models/tf_specnet.py。超参与输入规格按用户给定:

    输入      时频图 resize 到 224x224, /255 (不做 mean/std 归一化)
    优化器    AdamW  lr = 5e-4,  weight_decay = 1e-4
    batch     32
    scheduler CosineAnnealingLR, T_max = epochs, eta_min = 1e-6
    轮数      最多 60, 按验证精度早停 patience = 12
    dropout   0.3, base_channels 32, freq_bins_pool 4

数据切分与 train_cnn_tfr.py 完全一致 (同一份 manifest, 同一 split),
因此两边的差异只来自 网络结构 + 超参 + 输入分辨率。注意这是**协议不同的
对照**, 不能直接当成单变量消融: 分辨率 224 下频率轴只有 224 行,
0-250 Hz 对应 1.12 Hz/行, 而 STFT 分辨率是 0.5 Hz —— 单 bin 脊线会被
重采样摊开。若要严格归因, 需再跑一版 656x656 的 TFSpecNet。

用法
----
  python train_tfspecnet.py --arm both
  python train_tfspecnet.py --arm sast --epochs 60

输出
----
  cnn_checkpoints/tfspecnet_{arm}/best.pt
  cnn_checkpoints/tfspecnet_{arm}/metrics.json
  cnn_checkpoints/tfspecnet_{arm}/tsne.png      (--tsne)
  cnn_checkpoints/tfspecnet_{arm}/confusion.png (--tsne)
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

from models.tf_specnet import TFSpecNet               # noqa: E402
from models.cnn_tfr import N_CLASS                    # noqa: E402
from train_cnn_tfr import (                            # noqa: E402
    evaluate, load_manifest, split_by_arm, confusion, macro_f1,
)


class ResizeDataset(Dataset):
    """读 manifest 里的 JPEG, resize 到 size x size, /255 (不做归一化)。"""

    def __init__(self, rows, root: Path, size: int = 224):
        self.rows = rows
        self.root = root
        self.size = size

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img = Image.open(self.root / r['img_path']).convert('RGB')
        img = img.resize((self.size, self.size), Image.BILINEAR)
        x = np.asarray(img, dtype=np.float32) / 255.0
        x = torch.from_numpy(x).permute(2, 0, 1).contiguous()
        return x, int(r['class'])


def plot_tsne_and_cm(model, loader, device, out_dir: Path, n_class=N_CLASS):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.manifold import TSNE
    from sklearn.metrics import ConfusionMatrixDisplay

    model.eval()
    feats, labels, preds = [], [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            f = model.get_features(x)
            feats.append(f.cpu().numpy())
            labels.extend(y.numpy())
            preds.extend(model.classifier(f).argmax(1).cpu().numpy())
    F = np.concatenate(feats, axis=0)
    yt = np.array(labels)
    yp = np.array(preds)

    z = TSNE(n_components=2, perplexity=min(30, len(yt) - 1),
             random_state=42).fit_transform(F)
    fig, ax = plt.subplots(figsize=(8, 7))
    sc = ax.scatter(z[:, 0], z[:, 1], c=yt, cmap='tab10', s=12, alpha=0.8)
    fig.colorbar(sc, ticks=range(n_class))
    ax.set_title('TFSpecNet embedding (t-SNE)')
    fig.tight_layout()
    fig.savefig(out_dir / 'tsne.png', dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5.5))
    cm = np.asarray(confusion(yt, yp, n_class))
    ConfusionMatrixDisplay(confusion_matrix=cm).plot(
        cmap='Blues', ax=ax, colorbar=False)
    ax.set_title('TFSpecNet confusion matrix (test)')
    fig.tight_layout()
    fig.savefig(out_dir / 'confusion.png', dpi=200)
    plt.close(fig)
    print(f'  t-SNE / 混淆矩阵 -> {out_dir}')


def train_one_arm(arm, rows, root, args, device):
    sp = split_by_arm(rows, arm)
    print(f'\n{"="*66}\n[{arm}]  train={len(sp["train"])}  '
          f'val={len(sp["val"])}  test={len(sp["test"])}\n{"="*66}')
    if not sp['train']:
        raise SystemExit(f'manifest 里没有 arm={arm} 的样本')

    tr = ResizeDataset(sp['train'], root, args.img_size)
    va = ResizeDataset(sp['val'], root, args.img_size)
    te = ResizeDataset(sp['test'], root, args.img_size)

    g = torch.Generator()
    g.manual_seed(args.seed)
    common = dict(num_workers=args.workers, pin_memory=True)
    dl_tr = DataLoader(tr, batch_size=args.batch, shuffle=True,
                       generator=g, drop_last=len(tr) % args.batch == 1,
                       persistent_workers=args.workers > 0, **common)
    dl_va = DataLoader(va, batch_size=args.batch, shuffle=False,
                       persistent_workers=args.workers > 0, **common)
    dl_te = DataLoader(te, batch_size=args.batch, shuffle=False,
                       persistent_workers=args.workers > 0, **common)

    torch.manual_seed(args.seed)
    model = TFSpecNet(num_classes=N_CLASS,
                      base_channels=args.base_channels,
                      freq_bins_pool=args.freq_bins_pool,
                      dropout_rate=args.dropout).to(device)
    n_par = sum(p.numel() for p in model.parameters())
    print(f'  params = {n_par:,}')

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.epochs, eta_min=1e-6)
    crit = nn.CrossEntropyLoss()

    out_dir = args.out / f'tfspecnet_{arm}'
    out_dir.mkdir(parents=True, exist_ok=True)

    best_acc, best_loss, best_ep, hist = -1.0, float('inf'), -1, []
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
        improved = (ev['acc'] > best_acc) or (
            ev['acc'] == best_acc and ev['loss'] < best_loss)
        if improved:
            best_acc, best_loss, best_ep = ev['acc'], ev['loss'], ep
            torch.save({'state_dict': model.state_dict(), 'epoch': ep,
                        'val_acc': best_acc, 'args': vars(args)},
                       out_dir / 'best.pt')
            star = '  *'
        print(f'  ep {ep:2d}/{args.epochs}  train_loss={run_loss:.4f}  '
              f'val_loss={ev["loss"]:.4f}  val_acc={ev["acc"]:.4f}  '
              f'f1={ev["macro_f1"]:.4f}  lr={sched.get_last_lr()[0]:.2e}  '
              f'({time.time()-t0:.0f}s){star}')
        if ep - best_ep >= args.patience:
            print(f'  早停: {args.patience} 轮验证精度未提升')
            break

    ck = torch.load(out_dir / 'best.pt', map_location=device, weights_only=False)
    model.load_state_dict(ck['state_dict'])
    if len(te) == 0:
        print('  [测试] 空测试集, 跳过')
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
        if args.tsne:
            plot_tsne_and_cm(model, dl_te, device, out_dir)

    metrics = {
        'arch': 'TFSpecNet', 'arm': arm, 'params': n_par,
        'img_size': args.img_size,
        'best_epoch': best_ep, 'best_val_acc': best_acc,
        'test_acc': tev['acc'], 'test_macro_f1': tev['macro_f1'],
        'test_per_class_acc': {str(k): v for k, v in tev['per_class_acc'].items()},
        'test_confusion': tev['confusion'],
        'split_sizes': {k: len(v) for k, v in sp.items()},
        'history': hist, 'elapsed_s': time.time() - t0,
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
    ap.add_argument('--arm', default='both', choices=['sast', 'wsst', 'both'])
    ap.add_argument('--out', type=Path, default=ROOT / 'cnn_checkpoints')
    ap.add_argument('--img-size', type=int, default=224)
    ap.add_argument('--base-channels', type=int, default=32)
    ap.add_argument('--freq-bins-pool', type=int, default=4)
    ap.add_argument('--epochs', type=int, default=60)
    ap.add_argument('--patience', type=int, default=12)
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--lr', type=float, default=5e-4)
    ap.add_argument('--weight-decay', type=float, default=1e-4)
    ap.add_argument('--dropout', type=float, default=0.3)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--limit', type=int, default=0, help='冒烟: 每个 split 前 N 条')
    ap.add_argument('--tsne', action='store_true', help='出 t-SNE 与混淆矩阵图')
    args = ap.parse_args()

    root = args.manifest.parent
    rows = load_manifest(args.manifest)
    print(f'manifest {args.manifest}  {len(rows)} 行')
    if args.limit:
        from collections import defaultdict
        keep, cnt = [], defaultdict(int)
        for r in rows:
            k = (r['arm'], r['split'])
            if cnt[k] < args.limit:
                keep.append(r)
                cnt[k] += 1
        rows = keep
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
        with open(args.out / 'summary_tfspecnet.json', 'w', encoding='utf-8') as fh:
            json.dump({k: {kk: vv for kk, vv in v.items() if kk != 'history'}
                       for k, v in summary.items()}, fh,
                      ensure_ascii=False, indent=2)


if __name__ == '__main__':
    main()