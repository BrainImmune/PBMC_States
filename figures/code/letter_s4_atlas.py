"""Figure S5 plasma atlas on US-letter pages: every state x assay estimate of every plasma screen.

usage: letter_s4_atlas.py            (also: letter_s4.py atlas)

Letter version of figure_s3.build_atlas: all 85 states (rows, population order) against the tested assays (columns,
protein-name order, 44 per page), one block per screen (pooled by platform, within COMBAT group, COVID-19 minus sepsis).
Output: figures/letter/Figure_S5_plasma_atlas.pdf (PDF only, as the old atlas; one PNG preview of page 2 goes to
/tmp/letter_s4_preview/). Inputs: figure3/results/plasma_{associations,within,between}.tsv.gz.
"""
# renumbered 2026-11-29 (scATAC = Figure 4)
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from figures import GRAY, NAVY
from figure3 import RES, heat, lineage_color, short
from figure_s3 import ALL
from letter_fig4 import hcolorbar, sep_rows, small_dots
from letter_s4 import class_legend, class_strip
from figstyle_letter import MARGIN, OUT_LETTER, TOP, LetterCanvas, apply_letter_rc, check_page

apply_letter_rc()
PER = 44


def blocks():
    plasma = pd.read_table(RES / 'plasma_associations.tsv.gz')
    within = pd.read_table(RES / 'plasma_within.tsv.gz')
    between = pd.read_table(RES / 'plasma_between.tsv.gz')
    out = []
    for pl in ('Sound Life · Olink', 'COMBAT · Luminex', 'COMBAT · timsTOF'):
        z = plasma[plasma.platform.eq(pl)]
        out.append(('Pooled screen', 'all paired donors', pl, z.assign(est=z.rho, qq=z.q_global), 1, 'partial ρ'))
    for (pl, grp), z in within.groupby(['platform', 'group']):
        out.append(('Within-group screen', grp, pl, z.assign(est=z.rho, qq=z.q), 1, 'partial ρ'))
    for (pl, ga, gb), z in between.groupby(['platform', 'group_a', 'group_b']):
        out.append(('Between-group screen', f'{ga} minus {gb}', pl, z.assign(est=z.delta_rho, qq=z.q), 2, 'difference in ρ'))
    return out


def cover(B, total):
    C = LetterCanvas()
    C.header(f'Figure S5 · plasma atlas · 1/{total}', 'Every state × assay estimate of every plasma screen')
    lines = ['All 85 states (rows, population order) against every tested assay (columns, protein-name order; 44 per page).',
             'Colour: partial ρ (pooled and within-group screens) or the COVID-19 − sepsis difference in ρ; gray: not tested.',
             'Dot: BH q < 0.05 within the screen family (pooled screen: over all platforms).']
    for i, t in enumerate(lines):
        C.text(MARGIN, TOP + i * .2, t, fontsize=6.5, color=GRAY)
    y = TOP + .85
    for x, t in ((MARGIN, 'Screen'), (MARGIN + 3.4, 'tests'), (MARGIN + 4.2, 'assays'), (MARGIN + 5.0, 'q < 0.05'),
                 (MARGIN + 5.9, 'pages')):
        C.text(x, y, t, fontsize=6.5, color=NAVY, weight='bold')
    page = 2
    for i, (name, ctx, pl, z, lim, lab) in enumerate(B):
        n_pages = -(-z.assay.nunique() // PER)
        yy = y + .25 + i * .2
        for x, t in ((MARGIN, f'{name} · {ctx} · {pl}'), (MARGIN + 3.4, f'{len(z):,}'), (MARGIN + 4.2, f'{z.assay.nunique():,}'),
                     (MARGIN + 5.0, f'{int((z.qq < .05).sum())}'),
                     (MARGIN + 5.9, f'{page}–{page + n_pages - 1}' if n_pages > 1 else f'{page}')):
            C.text(x, yy, t, fontsize=6.5, color=NAVY)
        page += n_pages
    return C


def atlas_page(k, total, name, ctx, pl, m, q, pname, keys, start, n_assays, lim, lab):
    C = LetterCanvas()
    C.header(f'Figure S5 · plasma atlas · {k}/{total}', f'{name} · {ctx} · {pl}')
    C.text(MARGIN, TOP, f'Assays {start + 1}–{start + len(keys)} of {n_assays:,}. Colour: {lab}; dot: BH q < 0.05; gray: not tested.',
           fontsize=6, color=GRAY)
    n = len(ALL)
    rh, cw = .09, .155   # 2026-11-29: rows .094 -> .09 to leave room for full one-line assay labels
    top = TOP + .3
    x0 = MARGIN + .78
    st = class_strip(C, x0 - .1, top, rh * n, ALL, w=.07)
    st.set_yticks(range(n), [short(f) for f in ALL], fontsize=5)
    for tl, f in zip(st.get_yticklabels(), ALL):
        tl.set_color(lineage_color(f))
    ax = C.ax(x0, top, cw * len(keys), rh * n)
    im = heat(ax, m.loc[:, keys].to_numpy(float), vmax=lim, grid=False)
    small_dots(ax, q.loc[:, keys].to_numpy(float) < .05, size=5)
    sep_rows(ax, ALL, lw=.6)
    # assay labels in full on one line (2026-11-29; was cut at 30 characters with '…')
    labels = [f'{pname[a]} · {a}' if pl.endswith('Olink') else str(a).split(' (')[0] for a in keys]
    ax.set_xticks(range(len(keys)), labels, rotation=62, ha='right', rotation_mode='anchor', fontsize=5)
    ax.set_yticks([])
    yk = top + rh * n + 1.42
    hcolorbar(C, im, MARGIN + .05, yk, .85, [-lim, 0, lim], [f'≤ −{lim}', '0', f'≥ {lim}'], lab)
    class_legend(C, MARGIN + 1.3, yk - .1)
    return C


FINISH = None      # optional function(fig) applied to every page before it is written (supp_single_pages: journal style)


def build_atlas(preview=Path('/tmp/letter_s4_preview')):
    B = blocks()
    total = 1 + sum(-(-b[3].assay.nunique() // PER) for b in B)
    bad = 0
    with PdfPages(OUT_LETTER / 'Figure_S5_plasma_atlas.pdf') as pdf:
        C = cover(B, total)
        probs = check_page(C)
        bad += bool(probs)
        print('atlas page 1:', probs or 'clean', flush=True)
        if FINISH:
            FINISH(C.fig)
        pdf.savefig(C.fig)
        plt.close(C.fig)
        k = 1
        for name, ctx, pl, z, lim, lab in B:
            m = z.pivot_table(index='state', columns='assay', values='est', aggfunc='first').reindex(index=ALL)
            q = z.pivot_table(index='state', columns='assay', values='qq', aggfunc='first').reindex(index=ALL, columns=m.columns)
            pname = z.drop_duplicates('assay').set_index('assay').protein
            assays = sorted(m.columns, key=lambda a: (str(pname[a]).casefold(), a))
            for start in range(0, len(assays), PER):
                k += 1
                C = atlas_page(k, total, name, ctx, pl, m, q, pname, assays[start:start + PER], start, len(assays), lim, lab)
                probs = check_page(C)
                bad += bool(probs)
                if probs:
                    print(f'atlas page {k}:', probs, flush=True)
                if k == 2 and preview:
                    preview.mkdir(exist_ok=True)
                    C.fig.savefig(preview / 'Figure_S5_plasma_atlas_p2.png', dpi=200)
                if FINISH:
                    FINISH(C.fig)
                pdf.savefig(C.fig)
                plt.close(C.fig)
    print(f'atlas: {k} pages, {bad} with check_page problems', flush=True)


if __name__ == '__main__':
    build_atlas()
