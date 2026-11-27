"""随机切分下的频带 Shapley: 群体均值 ± 标准差 + 图 8–12 式条形图 + docx

口径 (2026-11-27 定):
  * 切分: 与 ``infer_out_explain_v4`` 相同的随机切分 (test 752)
  * SAST: v4_gat_r1;  下游: cnn_checkpoints_r1/arch/sast (TFSpecNet-lite)
  * 每类 59 条, **只统计判对的样本** (与旧表单样本口径一致, 但用群体均值)
  * 条形 = 真类 centered-logit Shapley 均值; 误差棒 = 样本间标准差

同时读取 ``results/counterfactual_w2x_random.json`` (若存在), 把空转的 B5
拆成"脊线缺席(物理)"与"带内底噪未压暗(表示)"两部分。
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib                                            # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt                              # noqa: E402

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

BANDS = ['B1 涡带\n0–5 Hz', 'B2 转轮\n5–18 Hz', 'B3 过渡\n18–36 Hz',
         'B4 BPF\n36–53 Hz', 'B5 2xBPF\n90–105 Hz']
CN = ['空转', '低负荷', '中负荷', '高负荷', '抽水']
EN = ['idle', 'low', 'mid', 'high', 'pump']
OLD = {0: [1.53, -0.28, -0.73, -0.31, 0.68],
       1: [-1.13, 1.95, 0.83, 7.02, -0.06],
       2: [2.42, 0.98, 0.59, -0.60, 6.01],
       3: [0.12, 0.14, 0.35, 0.99, 7.69],
       4: [-0.67, -0.03, -1.39, 6.34, 2.90]}


def draw(mean, std, c, out_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7.4, 3.7))
    xs = np.arange(len(BANDS))
    colors = ['#3b6ea5' if v >= 0 else '#c0504d' for v in mean]
    ax.bar(xs, mean, yerr=std, color=colors, width=0.62, zorder=3,
           error_kw=dict(ecolor='#555555', lw=1.0, capsize=3.5))
    ax.axhline(0, color='#333333', lw=0.9, zorder=2)
    for x, v, s in zip(xs, mean, std):
        ax.text(x, v + (0.10 * (1 if v >= 0 else -1) + s * (1 if v >= 0 else -1)),
                f'{v:+.2f}', ha='center',
                va='bottom' if v >= 0 else 'top', fontsize=9)
    ax.set_xticks(xs)
    ax.set_xticklabels(BANDS, fontsize=9)
    ax.set_ylabel('Shapley 值（中心化 logit）', fontsize=10)
    ax.set_title(f'类别 c{c}（{CN[c]}）— 物理频带精确 Shapley'
                 f'（均值 ± 标准差，n 见正文）', fontsize=11)
    lim = max(float((np.abs(mean) + std).max()) * 1.22, 0.5)
    ax.set_ylim(-lim, lim)
    ax.grid(axis='y', ls=':', lw=0.6, color='#bbbbbb', zorder=0)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / f'route1A_c{c}_{EN[c]}.png'
    fig.savefig(p, dpi=200, facecolor='white')
    plt.close(fig)
    return p


def main():
    f = glob.glob(str(ROOT / 'results' / 'shapley_band_random_r1*per_sample.npz'))[0]
    d = np.load(f)
    cls, pred, phi = d['cls'], d['pred'], d['phi']

    out_dir = ROOT / 'infer_out_explain_random' / 'route1a'
    stats = {}
    pngs = []
    for c in range(5):
        m = (cls == c) & (pred == c)
        mu = phi[m].mean(0); sd = phi[m].std(0)
        stats[c] = {'n': int(m.sum()), 'mean': mu.tolist(), 'std': sd.tolist()}
        pngs.append(draw(mu, sd, c, out_dir))
        print(f'c{c} n={m.sum()}  ' + ' '.join(f'{v:+.2f}±{s:.2f}' for v, s in zip(mu, sd)))

    cf = None
    cf_path = ROOT / 'results' / 'counterfactual_w2x_random.json'
    if cf_path.exists():
        cfd = json.load(open(cf_path, encoding='utf-8'))
        cf = cfd['0']
        print('反事实:', {k: (round(v, 3) if isinstance(v, float) else v)
                         for k, v in cf['base'].items() if k != 'phi'},
              '->', {k: (round(v, 3) if isinstance(v, float) else v)
                     for k, v in cf['cf'].items() if k != 'phi'})

    # ── docx ──
    from docx import Document
    from docx.shared import Cm, Pt
    from docx.enum.text import WD_ALIGN_PARAGRAPH

    doc = Document()
    st = doc.styles['Normal']; st.font.name = 'Times New Roman'; st.font.size = Pt(10.5)
    doc.add_heading('SAST v4 — 物理频带 Shapley（随机切分，群体均值口径）', level=1)
    doc.add_paragraph(
        '本文件是简报图 8–12 的群体口径版本，切分与旧简报一致（随机切分，'
        'test 752），SAST 权重为 v4_gat_r1，下游为 TFSpecNet-lite。'
        '与旧表的唯一口径差别是：旧表每类只取 1 个判对的样本，本表取每类 '
        '59 条**判对**样本的均值，误差棒为样本间标准差。')
    doc.add_paragraph(
        '归因口径不变：5 个物理频带、2⁵ 联盟精确枚举、价值函数为中心化 logit、'
        '遮蔽基线为训练集各频率行的 15% 分位背景。')

    for c, p in enumerate(pngs):
        doc.add_picture(str(p), width=Cm(15.5))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap = doc.add_paragraph(
            f'图 {8 + c}  类别 c{c}（{CN[c]}）的物理频带 Shapley 值'
            f'（均值 ± 标准差，n = {stats[c]["n"]}）')
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap.runs[0].font.size = Pt(9)

    doc.add_heading('数值表（均值 ± 标准差）与旧表单样本对照', level=2)
    tbl = doc.add_table(rows=1, cols=7)
    tbl.style = 'Light Grid Accent 1'
    hdr = tbl.rows[0].cells
    for j, t in enumerate(['类别', 'n', 'B1', 'B2', 'B3', 'B4', 'B5']):
        hdr[j].text = t
    for c in range(5):
        row = tbl.add_row().cells
        row[0].text = f'c{c} {CN[c]}'
        row[1].text = str(stats[c]['n'])
        for b in range(5):
            row[b + 2].text = f'{stats[c]["mean"][b]:+.2f}±{stats[c]["std"][b]:.2f}'
    doc.add_paragraph()
    tbl2 = doc.add_table(rows=1, cols=5)
    tbl2.style = 'Light Grid Accent 1'
    for j, t in enumerate(['类别', '旧表（1 样本）B1/B4/B5', '新表 B1/B4/B5',
                           '主导带 旧 → 新', '是否一致']):
        tbl2.rows[0].cells[j].text = t
    for c in range(5):
        row = tbl2.add_row().cells
        o = OLD[c]; nw = stats[c]['mean']
        row[0].text = f'c{c} {CN[c]}'
        row[1].text = f'{o[0]:+.2f} / {o[3]:+.2f} / {o[4]:+.2f}'
        row[2].text = f'{nw[0]:+.2f} / {nw[3]:+.2f} / {nw[4]:+.2f}'
        od = int(np.argmax(np.abs(o))); nd = int(np.argmax(np.abs(nw)))
        row[3].text = f'B{od + 1} → B{nd + 1}'
        row[4].text = '是' if od == nd else '否'

    doc.add_heading('空转 c0 的证据分解', level=2)
    m0 = stats[0]['mean']
    if cf is not None:
        b5_t = cf['base']['phi'][4]; b5_cf = cf['cf']['phi'][4]
        frac = (b5_t - b5_cf) / b5_t if b5_t else float('nan')
        doc.add_paragraph(
            f'c0 的 B5 均值为 {m0[4]:+.2f}，是五带中最大的。但这一数值并非纯物理量，'
            f'它同时包含"90–105 Hz 没有锐利脊线"（物理事实）与"该带因 w_2xBPF 低'
            f'而未被压暗"（表示层面）两部分。用算子反事实拆开：把 w_2xBPF 钉在 0.90'
            f'（与加载类同量级，脊线结构不变）后，空转的 B5 从 {b5_t:+.2f} 降到 '
            f'{b5_cf:+.2f}，即约 {100 * frac:.0f}% 来自表示层面的未压暗底噪，'
            f'其余 {100 * (1 - frac):.0f}% 来自脊线缺席本身。')
        doc.add_paragraph(
            f'同时，反事实下空转的召回仍为 {cf["cf"]["recall"]:.0%}'
            f'（原始 T 也是 {cf["base"]["recall"]:.0%}），说明"未压暗底噪"这条线索'
            f'不是正确分类的必要条件，它只是 SAST 自适应保留挤压的结果。')
    doc.add_paragraph(
        f'另一方面，B1 涡带的 Shapley 为 {m0[0]:+.2f}，与 B5 同号且量级相当，'
        '对应空转在 0–5 Hz 的强涡带能量；逐频率行遮挡也显示 1–2 Hz 有一组独立的'
        '正贡献（+1.12 / +0.83）。因此论文中应把 **B1（涡带）与 B5（无脊线）'
        '并列为空转的两条主证据**，而不是把空转描述成"由 90–105 Hz 单点判定"。')
    doc.add_paragraph(
        '需要如实标注的另一点：B5 的绝对量级依赖表示版本——用旧 SAST（v4_gat2）'
        '在同一架构、同一切分下只有 +2.94，新 SAST 为 +5.75。差异来自 β 的改动'
        '（旧版把 105–250 Hz 也保持未压暗，未压暗窗口横跨两条带；新版压回 0.90 后'
        '窗口收敛到 90–105）。故 B5 的数值不宜与旧版直接比较，只宜在"物理/表示"'
        '分解之后使用。')

    # python-docx 不渲染 markdown, 把 **强调** 的星号去掉
    for para in doc.paragraphs:
        for run in para.runs:
            if '**' in run.text:
                run.text = run.text.replace('**', '')
        if '**' in para.text:
            for run in para.runs:
                pass
    out = ROOT / 'docs' / 'SAST_v4_频带Shapley_随机切分_群体口径_2026-11-27.docx'
    doc.save(out)
    print('->', out)
    json.dump({str(k): v for k, v in stats.items()},
              open(ROOT / 'results' / 'shapley_random_stats.json', 'w',
                   encoding='utf-8'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
