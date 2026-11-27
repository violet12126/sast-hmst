"""把 Block 协议的 5 类物理频带 Shapley 画成图 8–12 式条形图, 并汇总成 docx

数据: results/shapley_band_block.json 的 phi_mean [5 类 × 5 带]
输出:
  infer_out_block/route1a/route1A_c{c}_{en}.png
  docs/SAST_v4_Block频带Shapley图示_2026-11-26.docx
"""
from __future__ import annotations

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


def draw(phi, c, out_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    xs = np.arange(len(BANDS))
    colors = ['#3b6ea5' if v >= 0 else '#c0504d' for v in phi]
    ax.bar(xs, phi, color=colors, width=0.62, zorder=3)
    ax.axhline(0, color='#333333', lw=0.9, zorder=2)
    for x, v in zip(xs, phi):
        ax.text(x, v + (0.06 if v >= 0 else -0.10), f'{v:+.2f}',
                ha='center', va='bottom' if v >= 0 else 'top', fontsize=9)
    ax.set_xticks(xs)
    ax.set_xticklabels(BANDS, fontsize=9)
    ax.set_ylabel('Shapley 值（中心化 logit）', fontsize=10)
    ax.set_title(f'类别 c{c}（{CN[c]}）— 物理频带精确 Shapley（Block 切分）',
                 fontsize=11)
    lim = max(float(np.abs(phi).max()) * 1.28, 0.5)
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
    data = json.load(open(ROOT / 'results' / 'shapley_band_block.json',
                          encoding='utf-8'))
    phi = np.array(data['phi_mean'])          # [5 class, 5 band]
    n = data.get('n_per_class', [])
    out_dir = ROOT / 'infer_out_block' / 'route1a'
    pngs = [draw(phi[c], c, out_dir) for c in range(5)]
    for p in pngs:
        print('->', p)

    from docx import Document
    from docx.shared import Cm, Pt
    from docx.enum.text import WD_ALIGN_PARAGRAPH

    doc = Document()
    st = doc.styles['Normal']
    st.font.name = 'Times New Roman'
    st.font.size = Pt(10.5)

    h = doc.add_heading('SAST v4 — Block 切分下的物理频带 Shapley（对应简报图 8–12）',
                        level=1)
    doc.add_paragraph(
        '说明：本文件是 2026-11-21 版《SAST v4 可解释性分析简报》中图 8–12 的 '
        'Block 切分重算版。切分改用第 2 章的 32 条工况链无滑窗重叠协议 '
        '（bte = 1888 窗），下游由 SmallResCNN 换成 TFSpecNet-lite（60,053 参数、'
        '32 分区），SAST 权重为 v4_gat_block。除这两处外，归因口径不变：'
        '5 个物理频带的 2⁵ 联盟精确枚举、中心化 logit、遮蔽基线为训练集各频率行的 '
        '15% 分位背景。')
    doc.add_paragraph(
        f'每类样本数为 {n}（空转与其余类按测试集上限截取）。正值表示该频带支持'
        '真实类别，负值表示反对。')

    for c, p in enumerate(pngs):
        doc.add_picture(str(p), width=Cm(15.5))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap = doc.add_paragraph(
            f'图 {8 + c}  类别 c{c}（{CN[c]}）的物理频带 Shapley 值（Block 切分）')
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap.runs[0].font.size = Pt(9)

    doc.add_heading('与旧简报（随机切分）的数值对照', level=2)
    old = {0: [1.53, None, None, None, 0.68],
           1: [None, None, None, 7.02, None],
           2: [None, None, None, None, 6.01],
           3: [None, None, None, None, 7.69],
           4: [None, None, None, 6.34, None]}
    tbl = doc.add_table(rows=1, cols=5)
    tbl.style = 'Light Grid Accent 1'
    hdr = tbl.rows[0].cells
    for j, t in enumerate(['类别', '旧：主导带 (值)', '新：B1', '新：B4', '新：B5']):
        hdr[j].text = t
    for c in range(5):
        row = tbl.add_row().cells
        row[0].text = f'c{c} {CN[c]}'
        od = old[c]
        dom = [(i, v) for i, v in enumerate(od) if v is not None]
        if dom:
            i, v = max(dom, key=lambda t: t[1])
            row[1].text = f'B{i + 1} ({v:+.2f})'
        else:
            row[1].text = '—'
        row[2].text = f'{phi[c, 0]:+.2f}'
        row[3].text = f'{phi[c, 3]:+.2f}'
        row[4].text = f'{phi[c, 4]:+.2f}'

    doc.add_paragraph()
    doc.add_paragraph(
        '三点主要变化：(1) 空转的 B5 从旧版的 +0.68 升到 +5.26，成为该类的主导证据——'
        '旧版的分段 β 把 105–250 Hz 也保持未挤压，未压暗窗口横跨两条频带，归因被摊薄；'
        '新版把 105 Hz 以上压回背景常数后，"未压暗窗口"收敛到 B5 内。'
        '(2) 中负荷的 B5 从 +6.01 变为 −0.06，改由 B1 涡带（+2.10）主导，与它在 Block 下'
        '开始被误判为高负荷（41/177）一致。(3) 低负荷（B4 +7.87）、高负荷（B5 +4.99）、'
        '抽水（B4 +4.63）的主导带与旧版同向，数值同量级。')

    out = ROOT / 'docs' / 'SAST_v4_Block频带Shapley图示_2026-11-26.docx'
    doc.save(out)
    print('->', out)


if __name__ == '__main__':
    main()
