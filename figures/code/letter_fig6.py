"""Figure 6 on one US-letter page: cell-state resolution reveals genetic effects missed at the cell-type level.
(Figure 6 until 2026-11-29, when the old Figures 4 and 5 were merged into Figure 4 by letter_disease.py.)

Letter-size re-layout of figure_eqtl.py (which stays untouched). Panel code is copied from figure_eqtl.py and adapted to
the 8.5 x 11 in page (figstyle_letter.py); long in-figure captions are dropped (the legend carries them).
Panels (old 17.5-in letter -> new): A eGenes vs donors (A); B state x state heatmaps of eGenes not seen (D);
C eGenes against sibling states and all cells (E); D share not seen for eQTL and host / disease factors (F);
E differential eQTLs (G); F genotype examples (H). Old B, C and I-K are in Figure S6 (letter_s6.py).

usage: letter_fig6.py            (about 1 min: panel F reads PLINK genotypes)
       LETTER_FAST=1 letter_fig6.py   (layout drafts: panel F without genotypes)

Inputs as figure_eqtl.py; donor-level pseudobulks and genotypes are read only for aggregate box plots, nothing donor-level
is written. Output: figures/letter/Figure_6.{pdf,png}.
"""
# renumbered 2026-11-29 (scATAC = Figure 4)
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import PercentFormatter
from matplotlib.transforms import blended_transform_factory

from figures import DISPLAY, GRAY, LINEAGE, LINEAGE_COLOR, MUTED, NAVY
from figure3 import lineage_color, short
from figure_s6 import COLOR as KCOLOR, FACTORS as KFACTORS, NAME as KNAME
from figure_eqtl import (DOWN, EM, GROUPS, INTERP, NOTSEEN, RES, SHARE_LAYOUT, STATE_SHORT, UP, Plink,
                         expression_pair)
from figstyle_letter import CONTENT_W, FS, MARGIN, TOP, LetterCanvas, apply_letter_rc, check_page, save_pages

apply_letter_rc()
X0, X1 = MARGIN, MARGIN + CONTENT_W
FAST = os.environ.get('LETTER_FAST') == '1'


def spines(ax, keep=('left', 'bottom')):
    for sp in ('top', 'right', 'left', 'bottom'):
        ax.spines[sp].set_visible(sp in keep)


def axlabels(ax, xl=None, yl=None):
    if xl is not None:
        ax.set_xlabel(xl, fontsize=FS['label'], color=GRAY)
    if yl is not None:
        ax.set_ylabel(yl, fontsize=FS['label'], color=GRAY)


# ------------------------------------------------------------------------------------------- A: eGenes vs donors
POP_LABEL = {  # offset (points) and alignment of the all-cells labels
    'CD4_Naive': (-5, 0, 'right', 'center'), 'CD4_TCM': (-5, 0, 'right', 'center'),
    'CD8_memory': (-6.5, 0, 'right', 'center'), 'NK': (4, -3, 'left', 'top'), 'B_naive': (-5, 0, 'right', 'center'),
    'CD14_Mono': (-5, 0, 'right', 'center'), 'CD8_Naive': (300, 46, 'left', 'center')}  # data position: leader line


def panel_power(C, x, y, summ, L, w=1.75, h=1.55):
    C.panel(x, y, L, 'eGenes vs genotyped donors')
    ax = C.ax(x + .4, y + .32, w, h)
    for r in summ.itertuples():
        col = LINEAGE_COLOR[LINEAGE[r.group]]
        if r.state == 'ALL':
            ax.scatter(r.donors, r.egenes, s=22, marker='D', color=col, edgecolor='white', lw=.4, zorder=4)
            dx, dy, ha, va = POP_LABEL[r.group]
            lead = r.group == 'CD8_Naive'
            ax.annotate(DISPLAY[r.group].replace('CD14 ', 'CD14\n'), (r.donors, r.egenes), xytext=(dx, dy),
                        textcoords='data' if lead else 'offset points', fontsize=FS['small'], color=col, ha=ha, va=va,
                        linespacing=1.05, arrowprops=dict(arrowstyle='-', lw=.3, color=col, shrinkA=1, shrinkB=3)
                        if lead else None)
        else:
            tech = r.interpretation not in INTERP
            ax.scatter(r.donors, r.egenes, s=9, color='white' if tech else col, edgecolor=col, lw=.6, zorder=3)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlim(90, 1150)
    ax.set_ylim(22, 2600)
    ax.set_xticks([100, 200, 400, 800], ['100', '200', '400', '800'])
    ax.set_yticks([30, 100, 300, 1000], ['30', '100', '300', '1,000'])
    ax.minorticks_off()
    axlabels(ax, 'genotyped donors', 'eGenes')
    spines(ax)
    hs = [Patch(color=c, label=k) for k, c in LINEAGE_COLOR.items()]
    hs += [Line2D([], [], marker='D', ls='', color=GRAY, markeredgecolor='white', ms=3.6, label='all cells'),
           Line2D([], [], marker='o', ls='', color=GRAY, ms=3, label='state'),
           Line2D([], [], marker='o', ls='', color=GRAY, markerfacecolor='white', ms=3, label='technical state')]
    ax.legend(handles=hs, fontsize=FS['small'], frameon=False, loc='upper left', handlelength=.9, handletextpad=.4,
              labelspacing=.25, borderaxespad=.1)
    return y + .32 + h + .32


# ------------------------------------------------------------------------------------------- B: state x state heatmaps
def panel_sharing(C, x, y, pairs, L, cell=.12, lw=.84, colgap=.06, head=.27):
    C.panel(x, y, L, "eGenes of a state (row) not seen in a sibling state or in all cells (column)")
    gap = .35
    norm = plt.Normalize(0, .4)
    sts = {g: sorted(set(pairs.state_a[pairs.group.eq(g)]), key=lambda v: int(v[1:])) for g in pairs.group.unique()}
    xx, bottoms, xs = x + .02, [], []
    for col in SHARE_LAYOUT:
        col = [g for g in col if g in sts]
        width = max(len(sts[g]) for g in col) + 1 + gap
        yy = y + .3
        for g in col:
            st = sts[g]
            n = len(st)
            d = pairs[pairs.group.eq(g)].set_index(['state_a', 'state_b']).share_seen
            C.text(xx, yy + head - .13, DISPLAY[g], fontsize=FS['text'], color=LINEAGE_COLOR[LINEAGE[g]],
                   weight='bold')
            ax = C.ax(xx + lw, yy + head, (n + 1 + gap) * cell, n * cell)
            for i, a in enumerate(st):
                for j, b in enumerate(st + ['ALL']):
                    xj = j + (gap if b == 'ALL' else 0)
                    if a == b:
                        ax.add_patch(Rectangle((xj - .5, i - .5), 1, 1, facecolor='#e9edef', edgecolor='white', lw=.4))
                        continue
                    if (a, b) not in d.index:
                        continue
                    v = 1 - d[(a, b)]
                    ax.add_patch(Rectangle((xj - .5, i - .5), 1, 1, facecolor=NOTSEEN(norm(v)), edgecolor='white',
                                           lw=.4))
                    ax.text(xj, i, f'{100 * v:.0f}', ha='center', va='center', fontsize=FS['small'],
                            color='white' if v > .2 else NAVY)
            ax.set_xlim(-.5, n + gap + .5)
            ax.set_ylim(n - .5, -.5)
            ax.set_xticks([j + (gap if j == n else 0) for j in range(n + 1)], st + ['all'], fontsize=FS['small'])
            ax.xaxis.tick_top()
            ax.set_yticks(range(n), [f'{s}  {STATE_SHORT.get(f"{g}/{s}", "")}' for s in st], fontsize=FS['small'])
            ax.tick_params(length=0, pad=1.2, colors=NAVY)
            for sp in ax.spines.values():
                sp.set_visible(False)
            yy += head + n * cell + .1
        bottoms.append(yy)
        xs.append(xx)
        xx += lw + width * cell + colgap
    cb = C.ax(xs[-1] + lw, bottoms[-1] + .12, (6 + gap) * cell, .07)
    cb.imshow(np.linspace(0, .4, 200)[None, :], aspect='auto', cmap=NOTSEEN, extent=(0, 40, 0, 1))
    cb.set_yticks([])
    cb.set_xticks([0, 10, 20, 30, 40], ['0', '10', '20', '30', '40%'])
    cb.tick_params(labelsize=FS['small'], length=1.5, pad=1, colors=GRAY)
    C.text(xs[-1] + lw - .06, bottoms[-1] + .09, 'not seen', fontsize=FS['small'], color=GRAY, ha='right')
    C.text(X1, bottoms[-1] + .34, 'grey: the state itself', fontsize=FS['small'], color=GRAY, ha='right')
    for sp in cb.spines.values():
        sp.set_visible(False)
    return max(bottoms)


# ------------------------------------------------------------------------------------------- C: two references
def panel_two_refs(C, x, y, ec, eg, L, rowh=.23):
    C.panel(x, y, L, 'eGenes against sibling states and all cells')
    order = [g for g in GROUPS if g in set(ec.group)]
    e = ec.set_index('group')
    sib = [('in_2plus_states', '#127d76', 'eQTL in ≥ 2 states'), ('one_state_seen_in_sibling', '#8fcfc6', 'one state, seen in a sibling'),
           ('one_state_specific', '#d07a2e', 'specific to one state'), ('one_state_untested', '#e3e8ea', 'siblings not testable')]
    allc = [('#2b4c6f', 'also an all-cells eGene'), ('#a9bccd', 'seen in all cells, not an eGene'),
            ('#7a3410', 'not seen in all cells')]
    for k, (title, items) in enumerate((('vs sibling states', [(c, lab) for _, c, lab in sib]), ('vs all cells', allc))):
        lg = C.ax(x + .15 + k * 1.75, y + .27, 1.6, .4)
        lg.axis('off')
        leg = lg.legend(handles=[Patch(color=c, label=lab) for c, lab in items], title=title, fontsize=FS['small'],
                        title_fontsize=FS['small'], frameon=False, loc='upper left', handlelength=.9, handleheight=.8,
                        handletextpad=.4, labelspacing=.2, borderaxespad=0)
        leg._legend_box.align = 'left'
        leg.get_title().set_color(NAVY)
        leg.get_title().set_weight('bold')
    bx = x + 1.12
    top = y + .78
    ax = C.ax(bx, top, 1.45, rowh * len(order))
    tr = blended_transform_factory(ax.transAxes, ax.transData)
    for i, g in enumerate(order):
        tot = int(e.at[g, 'egenes_any_state'])
        left = 0
        for c, col, _ in sib:
            v = e.at[g, c] / tot
            ax.barh(i - .19, v, left=left, color=col, height=.34, lw=0)
            left += v
        q = eg[eg.group.eq(g)]
        n_all = int(q.cls.eq('both').sum())
        n_only = int(q.cls.eq('state only').sum())
        n_un = int((q.cls.eq('state only') & q.unseen_for_all_cells.astype(bool)).sum())
        left = 0
        for v, (col, _) in zip((n_all, n_only - n_un, n_un), allc):
            ax.barh(i + .19, v / tot, left=left, color=col, height=.34, lw=0)
            left += v / tot
        ax.text(-.02, i - .19, 'siblings', transform=tr, ha='right', va='center', fontsize=FS['small'], color=GRAY)
        ax.text(-.02, i + .19, 'all cells', transform=tr, ha='right', va='center', fontsize=FS['small'], color=GRAY)
        ax.text(-.27, i, f'{DISPLAY[g]}\n{tot:,} eGenes', transform=tr, ha='right', va='center', fontsize=FS['small'],
                color=NAVY, linespacing=1.15)
        ax.text(1.02, i - .19, f'{int(e.at[g, "one_state_specific"])} specific', transform=tr, va='center',
                fontsize=FS['small'], color='#b0611f')
        ax.text(1.02, i + .19, f'+{n_only} ({n_un} not seen)', transform=tr, va='center', fontsize=FS['small'],
                color='#7a3410')
    ax.set_xlim(0, 1)
    ax.set_ylim(len(order) - .5, -.55)
    ax.set_yticks([])
    ax.set_xticks([0, .25, .5, .75, 1], ['0', '25', '50', '75', '100%'])
    axlabels(ax, 'eGenes of ≥ 1 state of the population')
    spines(ax, ('bottom',))
    return top + rowh * len(order) + .3


# ------------------------------------------------------------------------------------------- D: not seen, eQTL vs factors
def panel_not_seen(C, x, y, ctx, L, w=3.25, h=1.55):
    C.panel(x, y, L, 'State-significant genes not seen in siblings or all cells')
    kinds = ['cis-eQTL'] + KFACTORS
    refs = [('state -> siblings: not seen', -.21, True), ('state -> all cells: not seen', .21, False)]
    d = ctx[ctx.metric.isin([m for m, *_ in refs])]
    ax = C.ax(x + .42, y + .32, w, h)
    rng = np.random.default_rng(5)
    for k, kind in enumerate(kinds):
        col = KCOLOR[kind]
        for met, off, filled in refs:
            v = d[d.kind.eq(kind) & d.metric.eq(met)].value.dropna()
            if not len(v):
                continue
            ax.scatter(k + off + rng.uniform(-.08, .08, len(v)), v, s=4, color=col if filled else 'white', edgecolor=col,
                       lw=.5, alpha=.9, zorder=3)
            ax.plot([k + off - .14, k + off + .14], [v.median()] * 2, color=col, lw=1.4, zorder=4)
            ax.text(k + off, v.max() + .015, f'{100 * v.median():.0f}%', ha='center', fontsize=FS['small'], color=NAVY)
    ax.set_xticks(range(len(kinds)), ['cis-eQTL' if k == 'cis-eQTL' else KNAME[k] for k in kinds], fontsize=FS['tick'],
                  rotation=30, ha='right', rotation_mode='anchor')
    for t, k in zip(ax.get_xticklabels(), kinds):
        t.set_color(KCOLOR[k])
    ax.set_xlim(-.6, len(kinds) - .4)
    ax.set_ylim(-.02, d.value.max() + .07)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axlabels(ax, yl='genes not seen')
    spines(ax)
    ax.legend(handles=[Line2D([], [], marker='o', ls='', color=GRAY, markersize=3, label='in any sibling state'),
                       Line2D([], [], marker='o', ls='', color=GRAY, markerfacecolor='white', markersize=3,
                              label='in all cells'),
                       Line2D([], [], color=GRAY, lw=1.4, label='median (number)')],
              fontsize=FS['small'], frameon=False, loc='upper right', handletextpad=.4, handlelength=1.2,
              labelspacing=.25, borderaxespad=.1)
    return y + .32 + h + .45


# ------------------------------------------------------------------------------------------- E: differential eQTLs
def panel_differential(C, x, y, dl, summ, L, s=1.85, bw=3.55):
    C.panel(x, y, L, 'eQTL effects that differ between a state and the rest of its population')
    d = dl[dl.interpretation.isin(INTERP)]
    ax = C.ax(x + .4, y + .32, s, s)
    ns = d[~d.differential]
    ax.scatter(ns.all_beta, ns.state_beta_at_all_lead, s=1.2, c='#d5dde1', lw=0, rasterized=True)
    for flag, col in (('stronger_in_state', UP), ('weaker_in_state', DOWN)):
        z = d[d[flag]]
        ax.scatter(z.all_beta, z.state_beta_at_all_lead, s=4, c=col, lw=0, alpha=.9)
    # strongest non-technical differential eQTLs (RPS26/RPS18 and HBA1/HBA2 follow technical axes), with leader lines;
    # stronger in the state: upper-left quadrant, weaker: lower-right quadrant
    labels = [('SCGB3A1', 'CD8_memory', 'S3', -.06, 1.62), ('HLA-DRB5', 'CD4_TCM', 'S7', -.06, 1.41),
              ('GNLY', 'CD8_memory', 'S5', -.06, 1.2), ('CPA5', 'CD8_memory', 'S3', -.06, .99),
              ('KRT1', 'CD8_memory', 'S3', -.06, .78), ('AK5', 'CD8_memory', 'S2', .3, -.42),
              ('CSGALNACT1', 'NK', 'S4', .3, -.63), ('TCF25', 'NK', 'S4', .3, -.84)]
    for gene, g, st_, tx, ty in labels:
        r = d[d.group.eq(g) & d.state.eq(st_) & d.gene_symbol.eq(gene)]
        if not len(r):
            continue
        r = r.iloc[0]
        ax.annotate(f'{gene} · {short(f"{g}/{st_}")}', (r.all_beta, r.state_beta_at_all_lead), xytext=(tx, ty),
                    textcoords='data', fontsize=FS['small'], color=NAVY, style='italic',
                    ha='right' if tx < 0 else 'left', va='center',
                    arrowprops=dict(arrowstyle='-', lw=.3, color=GRAY, shrinkA=1, shrinkB=1.2))
    lim = 1.8
    ax.plot([-lim, lim], [-lim, lim], color=MUTED, lw=.5, ls=(0, (3, 2)))
    ax.axhline(0, color=MUTED, lw=.4)
    ax.axvline(0, color=MUTED, lw=.4)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    tk = [-1.5, -1, -.5, 0, .5, 1, 1.5]
    tl = ['', '−1', '', '0', '', '1', '']
    ax.set_xticks(tk, tl)
    ax.set_yticks(tk, tl)
    axlabels(ax, 'effect for all cells (all-cells lead SNP)', 'effect in the state (same SNP)')
    spines(ax)
    ax.legend(handles=[Line2D([0], [0], marker='o', ls='', color=UP, ms=3, label='stronger in the state'),
                       Line2D([0], [0], marker='o', ls='', color=DOWN, ms=3, label='weaker in the state'),
                       Line2D([0], [0], marker='o', ls='', color='#c5cfd4', ms=3, label='no difference')],
              fontsize=FS['small'], frameon=False, loc='lower right', handletextpad=.2, labelspacing=.25,
              borderaxespad=.1)
    st = summ[~summ.state.eq('ALL') & summ.interpretation.isin(INTERP)].copy()
    st['feat'] = st.group + '/' + st.state
    st = st.sort_values(['group', 'state'], key=lambda c: c.map(lambda v: GROUPS.index(v) if v in GROUPS else int(v[1:])))
    bxx = x + .4 + s + .95
    bx = C.ax(bxx, y + .32, bw, s)
    for i, r in enumerate(st.itertuples()):
        bx.barh(i, r.stronger_in_state, color=UP, height=.66)
        bx.barh(i, -r.weaker_in_state, color=DOWN, height=.66)
        bx.text(max(r.stronger_in_state, 0) + .6, i, f'{r.differential}/{r.differential_tested}', fontsize=FS['small'],
                color=GRAY, va='center')
    bx.axvline(0, color=MUTED, lw=.5)
    bx.set_yticks(range(len(st)), [short(f) for f in st.feat], fontsize=FS['small'])
    for tl, f in zip(bx.get_yticklabels(), st.feat):
        tl.set_color(lineage_color(f))
    bx.set_ylim(len(st) - .5, -.5)
    bx.set_xlim(-36, 36)
    bx.set_xticks([-30, -20, -10, 0, 10, 20, 30], ['30', '20', '10', '0', '10', '20', '30'])
    axlabels(bx, 'weaker  ←  differential eQTLs (genes)  →  stronger')
    bx.text(1, 1.0, 'differential / tested', transform=bx.transAxes, ha='right', va='bottom', fontsize=FS['small'],
            color=GRAY)
    spines(bx, ('bottom',))
    bx.tick_params(axis='y', length=0)
    return y + .32 + s + .32


# ------------------------------------------------------------------------------------------- F: genotype examples
EXAMPLES = (('CD4_TCM', 'S7', 'HLA-DRB5', 'stronger in the state'), ('CD8_memory', 'S5', 'GNLY', 'stronger in the state'),
            ('CD8_memory', 'S2', 'AK5', 'weaker in the state'), ('CD4_TCM', 'S4', 'UBR5', 'state only'))


def panel_examples(C, x, y, dl, sl, L, w=1.42, h=1.1, step=1.9):
    C.panel(x, y, L, 'Examples: donor pseudobulks by genotype')
    lg = C.ax(X1 - 2.2, y + .02, 2.2, .14)
    lg.axis('off')
    lg.legend(handles=[Patch(color=lineage_color('CD4_TCM/S1'), label='the state'),
                       Patch(color='#9aa5ab', label='rest of the population')],
              fontsize=FS['small'], frameon=False, loc='upper right', ncol=2, handlelength=.9, handletextpad=.4,
              borderaxespad=0, columnspacing=1)
    plink = None if FAST else Plink()
    picks = []
    for g, st, gene, kind in EXAMPLES:
        if kind == 'state only':
            r = sl[sl.group.eq(g) & sl.state.eq(st) & sl.gene_symbol.eq(gene)]
            var = r.variant.iloc[0] if len(r) else None
        else:
            r = dl[dl.group.eq(g) & dl.state.eq(st) & dl.gene_symbol.eq(gene)]
            var = r.all_variant.iloc[0] if len(r) else None
        if var is not None:
            picks.append((g, st, gene, kind, var))
    for k, (g, st, gene, kind, var) in enumerate(picks):
        ax = C.ax(x + .4 + k * step, y + .54, w, h)
        col = lineage_color(f'{g}/{st}')
        ax.set_title(f'{gene} · {short(f"{g}/{st}")}\n{kind}', fontsize=FS['text'], color=NAVY, loc='left',
                     weight='bold', pad=3, linespacing=1.2)
        spines(ax)
        if k == 0:
            axlabels(ax, yl='log2 CPM')
        if plink is None:
            ax.set_xticks([0, 1, 2], ['00', '01', '11'])
            ax.set_xlabel(var, fontsize=FS['small'], color=GRAY, labelpad=1)
            continue
        donors, es, er = expression_pair(g, st, gene)
        keep = np.array([d_ in plink.donor_ix.index for d_ in donors])
        donors = [d_ for d_, k_ in zip(donors, keep) if k_]
        es, er = es[keep], er[keep]
        dose, a1, a2 = plink.dosage(var, donors)
        for gt in (0, 1, 2):
            m = dose == gt
            if m.sum() < 3:
                continue
            for off, vals, c in ((-.18, es[m], col), (.18, er[m], '#9aa5ab')):
                bp = ax.boxplot(vals, positions=[gt + off], widths=.3, showfliers=False, patch_artist=True,
                                medianprops=dict(color='white', lw=.8), whiskerprops=dict(color=c, lw=.5),
                                capprops=dict(color=c, lw=.5))
                bp['boxes'][0].set(facecolor=c, edgecolor='none', alpha=.9)
        ax.set_xticks([0, 1, 2], [f'{a2}{a2}', f'{a1}{a2}', f'{a1}{a1}'])
        ax.set_xlim(-.55, 2.55)
        ax.set_xlabel(var, fontsize=FS['small'], color=GRAY, labelpad=1)
    return y + .54 + h + .3


def draw(C):
    summ = pd.read_table(RES / 'summary.tsv')
    eg = pd.read_table(RES / 'egenes.tsv.gz')
    dl = pd.read_table(RES / 'differential.tsv.gz')
    sl = pd.read_table(RES / 'state_leads.tsv.gz')
    ctx = pd.read_table(EM / 'context_state.tsv')
    ec = pd.read_table(EM / 'egene_classes_state.tsv')
    pairs = pd.read_table(EM / 'egene_pairs_state.tsv')
    C.header('Figure 6', 'Cell-state resolution reveals disease-associated genetic effects missed at the cell-type level')
    y = TOP
    ya = panel_power(C, X0, y, summ, 'A')
    yb = panel_sharing(C, X0 + 2.3, y, pairs, 'B')
    y = max(ya, yb) + .12
    yc = panel_two_refs(C, X0, y, ec, eg, 'C')
    yd = panel_not_seen(C, X0 + 3.95, y, ctx, 'D')
    y = max(yc, yd) + .12
    y = panel_differential(C, X0, y, dl, summ, 'E') + .12
    y = panel_examples(C, X0, y, dl, sl, 'F')
    return y


def main():
    C = LetterCanvas()
    bottom = draw(C)
    probs = check_page(C)
    print(f'bottom of content: {bottom:.2f} in (limit {MARGIN + 10.1:.2f})')
    print('check_page:', probs if probs else 'clean')
    save_pages([C], 'Figure_6')
    print('Figure 6 (letter) written', flush=True)


if __name__ == '__main__':
    main()
