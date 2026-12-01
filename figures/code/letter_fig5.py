"""Panels of the old letter Figure 5 and Figure S5 (gene expression within cell states), and their helpers.

Retired as standalone figures on 2026-11-29: old Figures 4 and 5 were merged into one Figure 4 and one Figure S4, both
built by letter_disease.py. This module writes nothing any more (running it, or main(), prints a note); its panel
functions stay importable and draw as before (panel_pathways gained an rh keyword whose default keeps the old drawing):
  panel_overview            genes that change within each state         -> Figure 4B
  panel_state_specific      state genes against sibling states and all cells of the population (examples=False)
                                                                        -> Figure 4C
  panel_state_vs_celltype   one example state against all cells, and cell-type genes looked up in the states
                                                                        -> Figure 4D
  panel_controls            known sex-chromosome and interferon genes   -> Figure S4 page 13 A
  pick_examples / forest_example   the two state-specific examples      -> Figure S4 page 13 B
                                                                           (letter_disease.panel_forest_examples)
  panel_replication, panel_class_ora                                    -> Figure S4 page 14 A, B
  panel_sharing, panel_abundance, panel_examples, panel_scgt            -> Figure S4 page 15 A-D
  panel_pathways            camera pathways per state                   -> Figure S4 page 16 A
  figure5_page(R), figure_s5_pages(R): the retired page layouts (headers 'Figure 5', 'Figure S5'); they save nothing.
Panel code adapted from figure6.py (the 17.5-in Figure 5); inputs figure6/results/ as there. Explanatory captions are
left to the legends.
Two-reference inputs: figure6/results/two_refs_*.tsv and celltype_*.tsv (figure6/code/f6_two_refs.py), restricted here
to the states of R.feats and their populations.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import matplotlib.colors as mcolors  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from figures import DISPLAY, GRAY, LINEAGE, LINEAGE_COLOR, MUTED, NAVY, ORDER, STUDY_MARK, clean_term  # noqa: E402
from figure3 import CM, SHORT, heat, lineage_color, short  # noqa: E402
from figure6 import (CLASSES, COHORTS, FACTORS, FLABEL, MAIN, NEG, PAIRS, POS, RES, SEQ, SHORT_COHORT, SRC, SVP,  # noqa: E402
                     Results, pick_examples, redundant, rp_proxy, single, tested_genes, term)
from figstyle_letter import (CONTENT_W, FS, MARGIN, PAGE_H, LetterCanvas, apply_letter_rc, check_page,  # noqa: E402
                             save_pages, TOP)

apply_letter_rc()

X0 = MARGIN
W = CONTENT_W
BOTTOM = PAGE_H - MARGIN
GAP = .22          # vertical space between panel rows
TS = FS['tick']    # 5.5
SM = FS['small']   # 5
LINEAGE_LABEL = {'T': 'T', 'NK': 'NK', 'B': 'B', 'Myeloid': 'myeloid'}
# state genes (q < 0.05) against sibling states and all cells; order and colours as Figure 5C (letter_fig6.py; Figure 6C until 2026-11-29):
# teal = seen in a sibling, orange = in no sibling, dark brown = not seen in all cells, light grey = siblings not testable
TWO_REFS = [('both', 'both', '#127d76'), ('siblings only', 'siblings only', '#8fcfc6'),
            ('all cells only', 'all cells only', '#d07a2e'), ('neither', 'neither', '#7a3410'),
            ('no sibling', 'no sibling tested', '#e3e8ea')]
NOSIB_DOT = '#b9c3c8'   # 'no sibling tested' as scatter points (the bar grey is too light for dots)
# cell-type (all-cells) genes looked up in the states of the population
CELLTYPE = [('within a state', 'q < 0.05 in a state', '#2b4c6f'), ('nominal in a state', 'P < 0.05 in a state', '#a9bccd'),
            ('not seen in any state', 'in no state', '#e2d3b8'), ('comp', 'in no state, composition-led', '#8a6a2f')]
# example of panel D: state, factor and labelled genes with their label positions (data units, x = all cells, y = state)
EXAMPLE_2REF = ('CD4_TCM/S7', 'COVID', {'CCR7': (.75, -.72), 'CCR6': (.75, -1.02), 'CCR4': (.75, -1.32),
                                        'IFITM3': (-1.25, 1.35), 'IFI27': (1.0, 3.3)})


def full_term(name):
    """GO / Hallmark term as figure6.term writes it, but never cut (no '…'): 'HALLMARK_X' -> 'x (H)'."""
    return clean_term(name, 10 ** 4).replace('Hallmark: ', '') + (' (H)' if name.startswith('HALLMARK_') else '')


def spines(ax, keep=('bottom',)):
    for sp in ('top', 'right', 'left', 'bottom'):
        ax.spines[sp].set_visible(sp in keep)


def sub_title(ax, s, pad=2.5):
    ax.set_title(s, fontsize=FS['label'], color=NAVY, loc='left', weight='bold', pad=pad)


def swatch(C, x, y, color, label, edge=None, w=.1, dot=False):
    """A small square key with its label; (x, y) = top-left of the square."""
    sw = C.ax(x, y, w, w)
    sw.set_facecolor(color)
    sw.set_xticks([])
    sw.set_yticks([])
    for sp in sw.spines.values():
        sp.set_visible(edge is not None)
        if edge is not None:
            sp.set_color(edge)
            sp.set_linewidth(.4)
    if dot:
        sw.scatter([.5], [.5], s=1.5, c='white', lw=0)
        sw.set_xlim(0, 1)
        sw.set_ylim(0, 1)
    C.text(x + w + .04, y + w / 2, label, fontsize=SM, color=GRAY, va='center')


def dot_key(C, x, y, color, label, s=6, filled=True):
    k = C.ax(x, y, .1, .1)
    k.scatter([0], [0], s=s, c=color if filled else 'none', edgecolors=color, lw=.5)
    k.set_xlim(-1, 1)
    k.set_ylim(-1, 1)
    k.axis('off')
    C.text(x + .12, y + .05, label, fontsize=SM, color=GRAY, va='center')


def hcolorbar(C, im, x, y, w, ticks, labels, label, h=.06):
    """Horizontal colour bar with its label to the left; (x, y) = top-left of the bar."""
    cb = C.ax(x, y, w, h)
    bar = plt.colorbar(im, cax=cb, orientation='horizontal', ticks=ticks)
    bar.ax.set_xticklabels(labels, fontsize=SM)
    bar.ax.tick_params(length=1.5, pad=1)
    bar.outline.set_linewidth(.3)
    C.text(x - .06, y + h / 2, label, fontsize=SM, color=GRAY, va='center', ha='right')
    return cb


def lineage_key(C, x, y, step=.38):
    for k, lin in enumerate(LINEAGE_COLOR):
        dot_key(C, x + k * step, y, LINEAGE_COLOR[lin], LINEAGE_LABEL[lin])


# ======================================================================================= old 5A -> Figure 4B
def panel_overview(C, x, y, R, letter='A'):
    """Genes at q < 0.05 within each state (columns) for each factor (rows); bold columns: all cells."""
    C.panel(x, y, letter, 'Genes that change within each state')
    P = R.prim.set_index(['feature', 'factor'])
    cols = []
    for g in ORDER:
        own = [f for f in R.feats if f.split('/')[0] == g]
        if own:
            cols += [f'{g}/ALL'] + own
    M = np.full((len(FACTORS), len(cols)), np.nan)
    comb = np.zeros_like(M, bool)
    for j, f in enumerate(cols):
        for i, fa in enumerate(FACTORS):
            if (f, fa) in P.index:
                r = P.loc[(f, fa)]
                M[i, j] = r.de
                comb[i, j] = r.kind == 'combined'
    rh = .105
    cw = round((W - 1.2) / len(cols), 4)
    x0, y0 = x + W - cw * len(cols), y + .36
    ax = C.ax(x0, y0, cw * len(cols), rh * len(FACTORS))
    vmax = np.log10(1 + 5000)
    im = ax.imshow(np.ma.masked_invalid(np.log10(1 + M)), cmap=SEQ, vmin=0, vmax=vmax, aspect='auto',
                   interpolation='nearest')
    ax.set_xticks(np.arange(-.5, len(cols)), minor=True)
    ax.set_yticks(np.arange(-.5, len(FACTORS)), minor=True)
    ax.grid(which='minor', lw=.3, color='white')
    ax.tick_params(which='both', length=0, pad=1.5)
    for sp in ax.spines.values():
        sp.set_visible(False)
    yy, xx = np.where(comb)
    ax.scatter(xx, yy, s=1.2, c='white', lw=0, zorder=3)
    pops = [f.split('/')[0] for f in cols]
    for j in range(1, len(cols)):
        if pops[j] != pops[j - 1]:
            ax.axvline(j - .5, color='white', lw=1.6)
    ax.axhline(5.5, color='white', lw=2.2)
    ax.set_yticks([])
    labs = [f'{SHORT.get(DISPLAY[f.split("/")[0]], DISPLAY[f.split("/")[0]])} · all' if f.endswith('/ALL') else short(f)
            for f in cols]
    ax.set_xticks(range(len(cols)), labs, rotation=90, fontsize=SM)
    for tl, f in zip(ax.get_xticklabels(), cols):
        tl.set_color(lineage_color(f))
        if f.endswith('/ALL'):
            tl.set_weight('bold')
    srcs = R.prim.groupby('factor').sources.agg(lambda s: sorted(set(','.join(s).split(','))))
    for i, fa in enumerate(FACTORS):
        ss = srcs.get(fa, [])
        sub = f'{len(ss)} cohorts' if fa in ('age', 'sex') else ' + '.join(SRC.get(s, s) for s in ss)
        yc = y0 + rh * (i + .5)
        C.text(x, yc, FLABEL[fa], fontsize=SM + .5, color=NAVY, weight='bold', va='center')
        C.text(x + .5, yc, sub, fontsize=SM, color=GRAY, va='center')
    # keys in the title row
    kx = x + 3.25
    hcolorbar(C, im, kx, y + .06, 1.45, np.log10(1 + np.array([0, 10, 100, 1000, 5000])),
              ['0', '10', '100', '1,000', '≥5,000'], 'genes at q < 0.05')
    swatch(C, kx + 1.68, y + .04, '#e9eef0', 'not estimable')
    swatch(C, kx + 2.48, y + .04, '#1f8a80', 'studies / cohorts combined', dot=True)
    return y0 + rh * len(FACTORS) + .62


# ======================================================================================= old 5B -> Figure S4 p13 A
CONTROL_BLOCKS = [('sex', ['XIST', 'TSIX', 'RPS4Y1', 'DDX3Y', 'KDM5D', 'UTY', 'EIF1AY', 'USP9Y', 'ZFY'], (-10, 10),
                   'Female vs male · 6 cohorts'),
                  ('SLE', ['IFI27', 'IFI44L', 'RSAD2', 'ISG15', 'MX1', 'IFI6', 'IFIT3', 'OAS1', 'SIGLEC1'], (-1.5, 6),
                   'SLE · Perez'),
                  ('COVID', ['IFI27', 'IFI44L', 'RSAD2', 'ISG15', 'MX1', 'IFI6', 'IFIT3', 'OAS1', 'SIGLEC1'], (-1.5, 6),
                   'COVID-19 · COMBAT + Ren')]


def panel_controls(C, x, y, R, letter='B'):
    C.panel(x, y, letter, 'Known sex-chromosome and interferon genes are recovered')
    lineage_key(C, x + 4.15, y + .045)
    dot_key(C, x + 5.95, y + .045, GRAY, 'q < 0.05')
    dot_key(C, x + 6.62, y + .045, GRAY, 'q ≥ 0.05', filled=False)
    ctl = pd.read_table(RES / 'controls.tsv')
    ctl = ctl[ctl.feature.isin(R.feats)]
    rh, aw, step = .118, 1.55, 2.6
    y0 = y + .42
    rng = np.random.default_rng(1)
    for k, (factor, genes, (lo, hi), title) in enumerate(CONTROL_BLOCKS):
        xx = x + .4 + k * step
        ax = C.ax(xx, y0, aw, rh * len(genes))
        counts = []
        for i, gn in enumerate(genes):
            d = ctl[ctl.factor.eq(factor) & ctl.gene.eq(gn)]
            col = np.array([lineage_color(f) for f in d.feature])
            sig = d.q.to_numpy() < .05
            v = np.clip(d.logfc.to_numpy(), lo, hi)
            jit = i + rng.uniform(-.24, .24, len(v))
            ax.scatter(v[sig], jit[sig], s=3.2, c=col[sig], lw=0, alpha=.9)
            ax.scatter(v[~sig], jit[~sig], s=3.2, facecolors='none', edgecolors=col[~sig], lw=.35, alpha=.9)
            expect = -1 if (factor == 'sex' and gn not in ('XIST', 'TSIX')) else 1
            counts.append(f'{int((sig & (np.sign(d.logfc.to_numpy()) == expect)).sum())}/{len(d)}')
        ax.axvline(0, color=MUTED, lw=.5, ls=(0, (3, 2)))
        ax.set_ylim(len(genes) - .5, -.5)
        ax.set_xlim(lo, hi)
        ax.set_yticks(range(len(genes)), genes, fontsize=TS, style='italic')
        spines(ax, ('bottom',))
        ax.tick_params(axis='y', length=0)
        ax.set_xlabel('log2 FC', fontsize=FS['label'], color=GRAY, labelpad=1)
        sub_title(ax, title)
        C.text(xx + aw + .04, y0 - .03, 'states', fontsize=SM, color=GRAY, va='bottom')
        for i, c in enumerate(counts):
            C.text(xx + aw + .04, y0 + rh * (i + .5), c, fontsize=SM, color=GRAY, va='center')
    return y0 + rh * 9 + .3


# ======================================================================================= old 5C -> Figure 4C, S4 p13 B
def forest_example(C, x, y, R, feat, factor, gene, w=1.0, rh=.16):
    """The state (bold) and its sibling states (the other states of the population); all cells not shown."""
    g = feat.split('/')[0]
    vals = []
    for f in [f for f in R.feats if f.split('/')[0] == g]:
        d = R.gene_table(f, factor)
        if d is not None and gene in d.index:
            vals.append((f, d.at[gene, 'logfc'], d.at[gene, 'se'], d.at[gene, 'q']))
    n = len(vals)
    ax = C.ax(x, y, w, rh * n)
    for i, (f, e, se, q) in enumerate(vals):
        colr = lineage_color(f)
        ax.plot([e - 1.96 * se, e + 1.96 * se], [i, i], color=colr, lw=1.0 if f == feat else .6)
        ax.scatter(e, i, s=9 if f == feat else 7, marker='o', facecolors=colr if q < .05 else 'white', edgecolors=colr,
                   lw=.6, zorder=3)
    ax.axvline(0, color=MUTED, lw=.5, ls=(0, (3, 2)))
    ax.set_yticks(range(n), [f.split('/')[1] for f, *_ in vals], fontsize=TS)
    for tl, (f, *_) in zip(ax.get_yticklabels(), vals):
        tl.set_weight('bold' if f == feat else 'normal')
    ax.set_ylim(n - .5, -.5)
    spines(ax, ('bottom',))
    ax.tick_params(axis='y', length=0)
    ax.set_xlabel('log2 FC (95% CI)', fontsize=FS['label'], color=GRAY, labelpad=1)
    sub_title(ax, f'{gene} · {FLABEL[factor]} · {SHORT.get(DISPLAY[g], DISPLAY[g])}')
    return rh * n


def two_refs_states(R):
    """two_refs_state.tsv for the Figure 5 states and main factors."""
    st = pd.read_table(RES / 'two_refs_state.tsv')
    return st[st.feature.isin(R.feats) & st.factor.isin(MAIN)]


def panel_state_specific(C, x, y, R, letter='C', examples=True):
    """State genes (q < 0.05) against both references: sibling states (state-specificity) and all cells of the
    population (what a cell-type analysis sees). Left: pooled classes; middle: each state; right: two examples.
    examples=False (2026-11-29, letter_disease.py): no forest examples (panel_forest_examples draws them); the two blocks
    are wider and the class key stands in a column on the right."""
    C.panel(x, y, letter, 'State genes against sibling states and against all cells')
    st = two_refs_states(R)
    cls = [c for c, *_ in TWO_REFS]
    agg = st.groupby('factor')[cls].sum().reindex(MAIN)
    rh = .19
    y0 = y + .44
    h = rh * len(MAIN)
    # pooled classes
    bw = 1.3 if examples else 1.9
    ax = C.ax(x + .52, y0, bw, h)
    for i, fa in enumerate(MAIN):
        left, r = 0, agg.loc[fa]
        tot = max(r.sum(), 1)
        for c, _, colr in TWO_REFS:
            ax.barh(i, r[c] / tot, left=left, color=colr, height=.64, lw=0)
            left += r[c] / tot
    ax.set_yticks(range(len(MAIN)), [FLABEL[f] for f in MAIN], fontsize=TS)
    ax.set_ylim(len(MAIN) - .5, -.5)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, .5, 1], ['0', '0.5', '1'])
    spines(ax, ('bottom',))
    ax.tick_params(axis='y', length=0)
    ax.set_xlabel('share of the state genes', fontsize=FS['label'], color=GRAY, labelpad=1)
    sub_title(ax, 'All states')
    nx = x + .52 + bw
    cols = [(.34, 'genes', GRAY), (.68, 'not in\nall cells', TWO_REFS[3][2]), (.98, 'not in\nsiblings', '#b45f1c')]
    for dx, lab, colr in cols:
        C.text(nx + dx, y0 - .03, lab, fontsize=SM, color=GRAY, va='bottom', ha='right', linespacing=1.0)
    for i, fa in enumerate(MAIN):
        r = agg.loc[fa]
        n = max(r[cls[:4]].sum(), 1)
        vals = [f'{int(r.sum()):,}', f'{100 * (r["siblings only"] + r.neither) / n:.0f}%',
                f'{100 * (r["all cells only"] + r.neither) / n:.0f}%']
        for (dx, _, colr), v in zip(cols, vals):
            C.text(nx + dx, y0 + rh * (i + .5), v, fontsize=SM, color=colr, va='center', ha='right')
    if examples:
        ax.legend(handles=[Patch(color=colr, label=lab) for _, lab, colr in TWO_REFS], title='seen in',
                  title_fontsize=SM, fontsize=SM, frameon=False, loc='upper left', bbox_to_anchor=(-.4, -.27), ncol=3,
                  handlelength=.9, handleheight=.8, columnspacing=.8, handletextpad=.4, labelspacing=.3, borderaxespad=0,
                  borderpad=0)
        leg = ax.get_legend()
    else:
        lg = C.ax(x + 6.35, y0, 1.1, .8)
        lg.axis('off')
        leg = lg.legend(handles=[Patch(color=colr, label=lab) for _, lab, colr in TWO_REFS], title='seen in',
                        title_fontsize=SM, fontsize=SM, frameon=False, loc='upper left', ncol=1, handlelength=.9,
                        handleheight=.8, handletextpad=.4, labelspacing=.3, borderaxespad=0, borderpad=0)
    leg._legend_box.align = 'left'
    leg.get_title().set_color(GRAY)
    # each state: share not seen in any sibling (filled) and not seen in all cells (open)
    bxx, bww = (x + 3.08, 1.12) if examples else (x + 3.62, 1.7)
    bx = C.ax(bxx, y0, bww, h)
    rng = np.random.default_rng(6)
    big = st[st.testable.ge(20)]
    mx = bxx + bww + .07
    for i, fa in enumerate(MAIN):
        d = big[big.factor.eq(fa)]
        for k, (col, off, filled) in enumerate((('not_seen_siblings', -.19, True), ('not_seen_all', .19, False))):
            v = d[col].dropna()
            if not len(v):
                continue
            bx.scatter(v, i + off + rng.uniform(-.09, .09, len(v)), s=3.2, facecolor=GRAY if filled else 'white',
                       edgecolor=GRAY, lw=.4, alpha=.8, zorder=3)
            bx.plot([v.median()] * 2, [i + off - .17, i + off + .17], color=NAVY, lw=1.2, zorder=4)
            C.text(mx + .3 * k + .24, y0 + rh * (i + .5), f'{100 * v.median():.0f}%', fontsize=SM, color=NAVY,
                   va='center', ha='right')
    C.text(mx + .27, y0 - .14, 'median', fontsize=SM, color=GRAY, va='bottom', ha='center')
    for k, filled in enumerate((True, False)):
        mk_ = C.ax(mx + .3 * k + .1, y0 - .11, .08, .08)
        mk_.scatter([0], [0], s=5, facecolor=GRAY if filled else 'white', edgecolor=GRAY, lw=.5)
        mk_.set_xlim(-1, 1)
        mk_.set_ylim(-1, 1)
        mk_.axis('off')
    bx.set_yticks(range(len(MAIN)), [])
    bx.set_ylim(len(MAIN) - .5, -.5)
    bx.set_xlim(-.02, 1)
    bx.set_xticks([0, .5, 1], ['0', '0.5', '1'])
    spines(bx, ('bottom',))
    bx.tick_params(axis='y', length=0)
    bx.set_xlabel('share of its genes not seen', fontsize=FS['label'], color=GRAY, labelpad=1)
    sub_title(bx, 'Each state')
    if not examples:
        dot_key(C, bxx + .6, y0 - .17, GRAY, 'in any sibling')
        dot_key(C, bxx + 1.2, y0 - .17, GRAY, 'in all cells', filled=False)
        return y0 + h + .4
    ly = y0 + h + .31
    dot_key(C, bxx - .08, ly, GRAY, 'in any sibling')
    dot_key(C, bxx + .62, ly, GRAY, 'in all cells', filled=False)
    # two examples (against the sibling states)
    ex = pick_examples(R)[:2]
    hmax = 0
    for k, (feat, factor, gene) in enumerate(ex):
        hmax = max(hmax, forest_example(C, x + 5.0 + k * 1.46, y0, R, feat, factor, gene, w=1.12))
    ly = max(y0 + hmax + .4, ly)
    dot_key(C, x + 4.82, ly, GRAY, 'q < 0.05')
    dot_key(C, x + 5.46, ly, GRAY, 'q ≥ 0.05', filled=False)
    C.text(x + 6.12, ly + .05, 'bold: the state; others: its sibling states', fontsize=SM, color=GRAY, va='center')
    return y0 + h + .62


# ======================================================================================= old 5D -> Figure 4D
def state_celltype_scatter(C, x, y, R, feat, factor, genes=None, s=1.8):
    """The state's genes at q < 0.05: all-cells log2 FC (x) against the state's log2 FC (y), coloured by the
    two-reference class; genes: {gene: (x, y) of its label in data units}. (x, y) = top-left of the axes."""
    g = pd.read_table(RES / 'two_refs_genes.tsv.gz', usecols=['feature', 'factor', 'gene', 'logfc', 'population_logfc',
                                                               'two_refs'])
    d = g[g.feature.eq(feat) & g.factor.eq(factor)]
    lim = (-2, 3.6)
    ax = C.ax(x, y, s, s)
    ax.axhline(0, color=MUTED, lw=.4)
    ax.axvline(0, color=MUTED, lw=.4)
    ax.plot(lim, lim, color=MUTED, lw=.5, ls=(0, (3, 2)))
    handles = []
    for c, lab, colr in [TWO_REFS[4], TWO_REFS[0], TWO_REFS[2], TWO_REFS[1], TWO_REFS[3]]:
        q = d[d.two_refs.eq(c)]
        pc = NOSIB_DOT if c == 'no sibling' else colr
        ax.scatter(q.population_logfc.clip(*lim), q.logfc.clip(*lim), s=3, color=pc, lw=0, alpha=.85,
                   zorder=2 if c in ('both', 'no sibling') else 3)
    for c, lab, colr in TWO_REFS:
        n = int(d.two_refs.eq(c).sum())
        handles.append(Line2D([], [], marker='o', ls='', ms=2.6, mew=0, color=NOSIB_DOT if c == 'no sibling' else colr,
                              label=f'{lab}  {n:,}'))
    for gname, (tx, ty) in (genes or {}).items():
        r = d[d.gene.eq(gname)]
        if not len(r):
            continue
        gx, gy = float(r.population_logfc.iloc[0]), float(r.logfc.iloc[0])
        ax.annotate(gname, (gx, gy), xytext=(tx, ty), textcoords='data', fontsize=SM, color=NAVY, style='italic',
                    ha='left' if tx > gx else 'right', va='center', zorder=5,
                    arrowprops=dict(arrowstyle='-', lw=.35, color=GRAY, shrinkA=1, shrinkB=1.5))
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ax.set_xticks([-2, -1, 0, 1, 2, 3])
    ax.set_yticks([-2, -1, 0, 1, 2, 3])
    spines(ax, ('left', 'bottom'))
    g0, s0 = feat.split('/')
    pop = SHORT.get(DISPLAY[g0], DISPLAY[g0])
    ax.set_xlabel(f'log2 FC, all {pop} cells', fontsize=FS['label'], color=GRAY, labelpad=1)
    ax.set_ylabel(f'log2 FC, {short(feat)}', fontsize=FS['label'], color=GRAY, labelpad=1)
    sub_title(ax, f'{FLABEL[factor]} · {short(feat)} ({len(d):,} genes)')
    leg = ax.legend(handles=handles, title='seen in', title_fontsize=SM, fontsize=SM, frameon=False, loc='upper left',
                    bbox_to_anchor=(1.03, 1.0), handletextpad=.2, labelspacing=.35, borderaxespad=0, borderpad=0)
    leg._legend_box.align = 'left'
    leg.get_title().set_color(GRAY)
    return ax


def celltype_bars(C, x, y, R, w=2.0, rh=.2):
    """Genes at q < 0.05 in the all-cells model of a population, looked up in its states: same sign and q < 0.05 in
    >= 1 state, P < 0.05 only, or in no state; the dark part of 'in no state' is composition-led (the change predicted
    from the states' abundance shifts has the observed sign and exceeds the within-state prediction).
    (x, y) = top-left of the bars. Returns the bottom of the panel part."""
    cg = pd.read_table(RES / 'celltype_genes.tsv.gz', usecols=['group', 'factor', 'gene', 'class', 'comp_led'])
    cg = cg[cg.group.isin({f.split('/')[0] for f in R.feats}) & cg.factor.isin(MAIN)]
    ax = C.ax(x, y, w, rh * len(MAIN))
    rows = []
    for i, fa in enumerate(MAIN):
        d = cg[cg.factor.eq(fa)]
        n = max(len(d), 1)
        ns = d['class'].eq('not seen in any state')
        comp = int((ns & d.comp_led.astype(bool)).sum())
        parts = [d['class'].eq('within a state').sum(), d['class'].eq('nominal in a state').sum(), ns.sum() - comp, comp]
        left = 0
        for v, (_, _, colr) in zip(parts, CELLTYPE):
            ax.barh(i, v / n, left=left, color=colr, height=.64, lw=0)
            left += v / n
        rows.append((len(d), ns.sum(), comp))
    ax.set_yticks(range(len(MAIN)), [FLABEL[f] for f in MAIN], fontsize=TS)
    ax.set_ylim(len(MAIN) - .5, -.5)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, .5, 1], ['0', '0.5', '1'])
    spines(ax, ('bottom',))
    ax.tick_params(axis='y', length=0)
    ax.set_xlabel('share of the cell-type genes', fontsize=FS['label'], color=GRAY, labelpad=1)
    sub_title(ax, 'Cell-type genes, looked up in the states')
    nx = x + w
    cols = [(.36, 'genes', GRAY), (.98, 'in no state:\ncomposition-led', CELLTYPE[3][2])]
    for dx, lab, colr in cols:
        C.text(nx + dx, y - .03, lab, fontsize=SM, color=GRAY, va='bottom', ha='right', linespacing=1.0)
    for i, (n, ns, comp) in enumerate(rows):
        C.text(nx + .36, y + rh * (i + .5), f'{n:,}', fontsize=SM, color=GRAY, va='center', ha='right')
        C.text(nx + .98, y + rh * (i + .5), f'{100 * comp / max(ns, 1):.0f}%', fontsize=SM, color=CELLTYPE[3][2],
               va='center', ha='right', weight='bold' if comp / max(ns, 1) > .5 else 'normal')
    ax.legend(handles=[Patch(color=colr, label=lab) for _, lab, colr in CELLTYPE], fontsize=SM, frameon=False,
              loc='upper left', bbox_to_anchor=(-.25, -.25), ncol=2, handlelength=.9, handleheight=.8,
              columnspacing=.8, handletextpad=.4, labelspacing=.3, borderaxespad=0, borderpad=0)
    return y + rh * len(MAIN)


def panel_state_vs_celltype(C, x, y, R, letter='D', s=1.95, rh=.25):
    """Left: one state's genes against all cells of its population; right: the reverse direction for every factor.
    s: side of the scatter, rh: bar row height (in; keywords added 2026-11-29 for letter_disease.py)."""
    C.panel(x, y, letter, 'State effects vs cell-type effects')
    y0 = y + .45
    feat, factor, genes = EXAMPLE_2REF
    state_celltype_scatter(C, x + .42, y0, R, feat, factor, genes, s=s)
    celltype_bars(C, x + 4.3, y0, R, w=2.05, rh=rh)
    return y0 + s + .42


# ======================================================================================= old S5 G -> Figure S4 p16 A
def panel_pathways(C, x, y, R, letter='G', per_factor=4, rh=.095):
    """camera t of every state for the programs that change in the most states, per factor (Figure 5 D until
    2026-11-29). rh: row height (in; keyword added 2026-11-29 for letter_disease.py, the default draws as before)."""
    C.panel(x, y, letter, 'Which states change which functions (camera)')
    feats = R.feats
    cam = pd.read_csv(RES / 'camera.tsv.gz', sep='\t')
    cam = cam[cam.feature.isin(feats) & cam.factor.isin(MAIN)]
    has_model = set(zip(R.prim.feature, R.prim.factor))
    rows = []
    for fa in MAIN:
        g = cam[cam.factor.eq(fa)].groupby('set').t.agg(up=lambda t: int((t > 0).sum()), down=lambda t: int((t < 0).sum()))
        g = g.assign(score=(g.up - g.down).abs(), n=g.up + g.down).sort_values(['score', 'n'], ascending=False)
        kept = []
        for name, r in g.iterrows():
            if rp_proxy(name) or redundant(name, kept):
                continue
            kept.append(name)
            rows.append((fa, name, int(r.up), int(r.down)))
            if len(kept) == per_factor:
                break
    T = {(r.feature, r.factor, r.set): r.t for r in cam.itertuples(index=False)}
    M = np.full((len(rows), len(feats)), np.nan)
    avail = np.zeros(M.shape, bool)
    for i, (fa, name, _, _) in enumerate(rows):
        for j, f in enumerate(feats):
            avail[i, j] = (f, fa) in has_model
            M[i, j] = T.get((f, fa, name), np.nan)
    cw = .08
    x0, y0 = x + W - .34 - cw * len(feats), y + .36
    ax = C.ax(x0, y0, cw * len(feats), rh * len(rows))
    ax.imshow(np.where(avail[..., None], mcolors.to_rgb('#f2f5f6'), mcolors.to_rgb('#d9e0e3')), aspect='auto',
              interpolation='nearest')
    cmap = CM.copy()
    cmap.set_bad((0, 0, 0, 0))
    vmax = 6
    im = ax.imshow(np.ma.masked_invalid(M), cmap=cmap, vmin=-vmax, vmax=vmax, aspect='auto', interpolation='nearest')
    ax.set_xticks(np.arange(-.5, len(feats)), minor=True)
    ax.set_yticks(np.arange(-.5, len(rows)), minor=True)
    ax.grid(which='minor', lw=.25, color='white')
    ax.tick_params(which='both', length=0, pad=1.5)
    for sp_ in ax.spines.values():
        sp_.set_visible(False)
    pops = [f.split('/')[0] for f in feats]
    for j in range(1, len(feats)):
        if pops[j] != pops[j - 1]:
            ax.axvline(j - .5, color='white', lw=1.2)
    for i in range(1, len(rows)):
        if rows[i][0] != rows[i - 1][0]:
            ax.axhline(i - .5, color='white', lw=2.0)
    ax.set_yticks(range(len(rows)), [full_term(name) for _, name, _, _ in rows], fontsize=SM)
    ax.set_xticks(range(len(feats)), [short(f) for f in feats], rotation=90, fontsize=SM)
    for tl, f in zip(ax.get_xticklabels(), feats):
        tl.set_color(lineage_color(f))
    for fa in MAIN:
        ix = [i for i, r in enumerate(rows) if r[0] == fa]
        if ix:   # two-word factors on two lines ('Female\nsex'), clear of the full-length term labels
            C.text(x, y0 + rh * (np.mean(ix) + .5), FLABEL[fa].replace(' ', '\n'), fontsize=SM + .5, color=NAVY,
                   weight='bold', va='center', linespacing=1.0)
    xr = x0 + cw * len(feats) + .05
    C.text(xr, y0 - .03, 'up/down', fontsize=SM, color=GRAY, va='bottom')
    for i, (fa, _, u, d_) in enumerate(rows):
        C.text(xr, y0 + rh * (i + .5), f'{u}/{d_}', fontsize=SM, color=POS if u > d_ else NEG, va='center')
    kx = x + 3.95
    hcolorbar(C, im, kx, y + .06, 1.0, [-vmax, -3, 0, 3, vmax], ['≤−6', '−3', '0', '3', '≥6'], 'camera t (q < 0.05)')
    swatch(C, kx + 1.2, y + .04, '#f2f5f6', 'tested, q ≥ 0.05', edge='#c9d1d5')
    swatch(C, kx + 2.1, y + .04, '#d9e0e3', 'no model for that factor')
    return y0 + rh * len(rows) + .5


# ======================================================================================= old S5 A -> Figure S4 p14 A
def example_scatter(ax, a, b, label_genes, lim):
    from scipy.stats import spearmanr
    shared = a.index.intersection(b.index)
    A, B = a.loc[shared], b.loc[shared]
    both = (A.q < .05) & (B.q < .05)
    either = ((A.q < .05) | (B.q < .05)) & ~both
    ax.scatter(A.logfc[~both & ~either], B.logfc[~both & ~either], s=.8, c='#d5dde1', lw=0, rasterized=True)
    ax.scatter(A.logfc[either], B.logfc[either], s=1.1, c='#9aa5ab', lw=0, rasterized=True)
    same = both & (np.sign(A.logfc) == np.sign(B.logfc))
    ax.scatter(A.logfc[same], B.logfc[same], s=1.8, c='#1f8a80', lw=0)
    ax.scatter(A.logfc[both & ~same], B.logfc[both & ~same], s=1.8, c='#c0392b', lw=0)
    for gname in label_genes:
        if gname in shared:
            ga, gb = A.at[gname, 'logfc'], B.at[gname, 'logfc']
            left = -1.5 < ga < 0
            ax.annotate(gname, (ga, gb), fontsize=SM, color=NAVY, style='italic',
                        xytext=(-2.5 if left else 2.5, 1.5 if ga > -1.5 else -6), textcoords='offset points',
                        ha='right' if left else 'left')
    ax.axhline(0, color=MUTED, lw=.4)
    ax.axvline(0, color=MUTED, lw=.4)
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ax.plot(lim, lim, color=MUTED, lw=.4, ls=(0, (3, 2)))
    sel = both | either
    rho = spearmanr(A.logfc[sel], B.logfc[sel])[0]
    ax.text(.97, .03, f'q < 0.05 in both: {int(both.sum())}\n{100 * same.sum() / max(both.sum(), 1):.0f}% same sign\n'
            f'ρ = {rho:.2f}', transform=ax.transAxes, fontsize=SM, color=GRAY, va='bottom', ha='right')
    spines(ax, ('left', 'bottom'))


def cohort_matrix(C, x, y, rep, factor, title, cs=.2):
    cohorts = COHORTS[factor]
    d = rep[rep.factor.eq(factor)].groupby(['discovery', 'replication']).same_sign.median().unstack()
    M = d.reindex(index=cohorts, columns=cohorts).to_numpy()
    ax = C.ax(x, y, cs * len(cohorts), cs * len(cohorts))
    heat(ax, M - .5, vmax=.5)
    ax.grid(which='minor', lw=.4, color='white')
    for (i, j), v in np.ndenumerate(M):
        if np.isfinite(v):
            ax.text(j, i, f'{v:.2f}'.lstrip('0'), ha='center', va='center', fontsize=SM,
                    color='white' if abs(v - .5) > .32 else NAVY)
    labels = [SHORT_COHORT[c] for c in cohorts]
    ax.set_yticks(range(len(cohorts)), labels, fontsize=TS)
    ax.set_xticks(range(len(cohorts)), labels, fontsize=TS, rotation=45, ha='right', rotation_mode='anchor')
    sub_title(ax, title)
    return ax


def panel_replication(C, x, y, R, letter='A'):
    C.panel(x, y, letter, 'Disease and sex effects replicate; age effects depend on the cohort')
    rep = pd.read_table(RES / 'replication.tsv')
    rep = rep[rep.feature.isin(R.feats) & rep.discovery_de.ge(20)]
    y0 = y + .5
    hh = 1.65
    ax = C.ax(x + .4, y0, 1.45, hh)
    rng = np.random.default_rng(2)
    xs, labels, pos = [], [], 0
    for k, (fa, a, b) in enumerate(PAIRS):
        if k and PAIRS[k - 1][0] != fa:
            pos += .6
        d = rep[rep.factor.eq(fa) & rep.discovery.eq(a) & rep.replication.eq(b)]
        ax.scatter(pos + rng.uniform(-.18, .18, len(d)), d.same_sign, s=3.5, c=[lineage_color(f) for f in d.feature],
                   lw=0, alpha=.85)
        if len(d):
            ax.plot([pos - .28, pos + .28], [d.same_sign.median()] * 2, color=NAVY, lw=1.1)
            ax.text(pos, .02, f'n={len(d)}', fontsize=SM, color=GRAY, ha='center', va='bottom')
        xs.append(pos)
        labels.append(f'{SRC.get(a, a)}→{SRC.get(b, b)}')
        pos += 1
    ax.axhline(.5, color=MUTED, lw=.5, ls=(0, (3, 2)))
    ax.set_xticks(xs, labels, rotation=45, ha='right', rotation_mode='anchor', fontsize=SM)
    ax.set_ylim(0, 1.02)
    ax.set_xlim(-.6, pos - .4)
    ax.set_ylabel('same sign in the other study', fontsize=FS['label'], color=GRAY)
    spines(ax, ('left', 'bottom'))
    for k in range(0, len(PAIRS), 2):
        ax.text((xs[k] + xs[k + 1]) / 2, 1.04, FLABEL[PAIRS[k][0]], fontsize=FS['label'], color=NAVY, weight='bold',
                ha='center', va='bottom')
    cohort_matrix(C, x + 2.45, y0, rep, 'age', 'Age · healthy cohorts', cs=.24)
    cohort_matrix(C, x + 4.2, y0, rep, 'sex', 'Female sex · healthy cohorts', cs=.24)
    # colour key of the matrices, in the title row
    sm = plt.cm.ScalarMappable(cmap=CM, norm=mcolors.Normalize(0, 1))
    hcolorbar(C, sm, x + 5.25, y + .06, 1.0, [0, .5, 1], ['0', '0.5', '1'], 'cohort matrices: same sign')
    a = single('CD14_Mono/S1', 'COVID', 'COMBAT2022')
    b = single('CD14_Mono/S1', 'COVID', 'Ren2021')
    sw = 1.55
    s1 = C.ax(x + W - sw, y0, sw, sw)
    example_scatter(s1, a, b, ['NFKBIA', 'ID2', 'NAMPT', 'PIM3', 'ZNF217', 'CACNA2D3'], (-4, 4))
    s1.set_xlabel('log2 FC, COMBAT', fontsize=FS['label'], color=GRAY, labelpad=1)
    s1.set_ylabel('log2 FC, Ren', fontsize=FS['label'], color=GRAY, labelpad=1)
    sub_title(s1, f'COVID-19 · {short("CD14_Mono/S1")}')
    return y0 + hh + .55


# ======================================================================================= old S5 B -> Figure S4 p14 B
def panel_class_ora(C, x, y, letter='B', per_cell=2, max_rows=26):
    """Functions of the state-level genes also found in a sibling state and of the state-specific genes."""
    C.panel(x, y, letter, 'Functions of genes shared with sibling states vs state-specific genes (GO BP, Hallmark)')
    ora = pd.read_table(RES / 'class_ora_pooled.tsv')
    ora = ora[ora.factor.isin(MAIN) & ora.q.lt(.05)]
    cols = [(fa, c) for fa in MAIN for c, _ in CLASSES]
    picked = []
    for fa, c in cols:
        for direction in ('up', 'down'):
            d = ora[ora.factor.eq(fa) & ora['class'].eq(c) & ora.direction.eq(direction)].sort_values('p')
            k = 0
            for name in d.set:
                if k == per_cell:
                    break
                if rp_proxy(name):
                    continue
                if name in picked:
                    k += 1
                    continue
                if redundant(name, picked):
                    continue
                picked.append(name)
                k += 1
    best = {}
    for name in picked:
        d = ora[ora.set.eq(name)]
        best[name] = min((cols.index((r.factor, r['class'])), r.p) for _, r in d.iterrows() if (r.factor, r['class']) in cols)
    rows = sorted(picked, key=lambda n_: best[n_])[:max_rows]
    rh, cw = .2, .29
    x0, y0 = x + 2.08, y + .62      # label column wide enough for the full terms
    size = lambda q: 2.5 + 3.6 * min(-np.log10(q), 10)  # noqa: E731
    ax = C.ax(x0, y0, cw * len(cols), rh * len(rows))
    for i, name in enumerate(rows):
        for j, (fa, c) in enumerate(cols):
            d = ora[ora.set.eq(name) & ora.factor.eq(fa) & ora['class'].eq(c)]
            if not len(d):
                continue
            r = d.sort_values('p').iloc[0]
            ax.scatter(j, i, s=size(r.q), color=POS if r.direction == 'up' else NEG, lw=0, alpha=.9)
    for j in range(1, len(MAIN)):
        ax.axvline(2 * j - .5, color='#d5dde1', lw=.5)
    for i in range(len(rows)):
        ax.axhline(i, color='#f0f3f4', lw=.3, zorder=0)
    ax.set_xlim(-.5, len(cols) - .5)
    ax.set_ylim(len(rows) - .5, -.5)
    ax.set_yticks(range(len(rows)), [full_term(n_) for n_ in rows], fontsize=TS)
    ax.set_xticks(range(len(cols)), ['in a sibling' if c == 'shared' else 'state-specific' for _ in MAIN for c, _ in CLASSES],
                  rotation=50, ha='right', rotation_mode='anchor', fontsize=SM)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_color('#d5dde1')
        sp.set_linewidth(.5)
    for j, fa in enumerate(MAIN):
        ax.text(2 * j + .5, -.75, FLABEL[fa], ha='center', va='bottom', fontsize=FS['label'], color=NAVY, weight='bold',
                clip_on=False)
    # lineage composition of the hit (state, gene) pairs
    src = pd.read_table(RES / 'class_ora_sources.tsv')
    src = src[src.factor.isin(MAIN)].assign(lineage=lambda d: d.population.map(LINEAGE))
    lineages = list(LINEAGE_COLOR)
    bw, gap = .42, .1
    bx0 = x0 + cw * len(cols) + .2
    for k, (c, lab) in enumerate(CLASSES):
        bx = C.ax(bx0 + k * (bw + gap), y0, bw, rh * len(rows))
        for i, name in enumerate(rows):
            comp = src[src.set.eq(name) & src.gene_class.eq(c)].groupby('lineage').pairs.sum().reindex(lineages).fillna(0)
            tot = comp.sum()
            left = 0.
            for lin in lineages:
                if tot:
                    bx.barh(i, comp[lin] / tot, left=left, height=.62, color=LINEAGE_COLOR[lin], lw=0)
                    left += comp[lin] / tot
            if not tot:
                bx.plot([.1, .9], [i, i], color='#e3e9ec', lw=.5)
        bx.set_xlim(0, 1)
        bx.set_ylim(len(rows) - .5, -.5)
        bx.axis('off')
        bx.text(.5, len(rows) - .2, 'in a sibling' if c == 'shared' else 'state-\nspecific', ha='center', va='top',
                fontsize=SM, color=GRAY, clip_on=False)
    C.text(bx0 + bw + gap / 2, y0 - .06, 'hit genes\nby lineage', fontsize=SM, color=NAVY, weight='bold', ha='center',
           va='bottom')
    lx = bx0 + 2 * bw + gap + .2
    yk = y0 + .05
    for k, (lab, colr) in enumerate((('genes up', POS), ('genes down', NEG))):
        dot_key(C, lx, yk + .17 * k, colr, lab, s=size(1e-5))
    yk += .5
    C.text(lx, yk - .04, 'q', fontsize=SM, color=GRAY, va='bottom')
    for k, qv in enumerate((2, 5, 10)):
        dot_key(C, lx, yk + .02 + .19 * k, '#9aa5ab', f'1e−{qv}' + (' or less' if qv == 10 else ''), s=size(10 ** -qv))
    yk += .75
    for k, lin in enumerate(lineages):
        lg = C.ax(lx, yk + .17 * k + .02, .1, .06)
        lg.barh(0, 1, color=LINEAGE_COLOR[lin], height=1)
        lg.set_xlim(0, 1)
        lg.axis('off')
        C.text(lx + .14, yk + .17 * k + .05, LINEAGE_LABEL[lin], fontsize=SM, color=GRAY, va='center')
    return y0 + rh * len(rows) + .55


# ======================================================================================= old S5 C -> Figure S4 p15 A
def panel_sharing(C, x, y, R, w, letter='C'):
    C.panel(x, y, letter, 'Changes are shared within a population')
    sh = pd.read_table(RES / 'sharing.tsv')
    sh = sh[sh.a.isin(R.feats) & sh.b.isin(R.feats)]
    y0 = y + .55
    ax = C.ax(x + .38, y0, w - .45, 1.6)
    for k, fa in enumerate(MAIN):
        for j, same in enumerate([True, False]):
            v = sh[sh.factor.eq(fa) & sh.same_population.eq(same)].rho.dropna().to_numpy()
            if not len(v):
                continue
            bp = ax.boxplot(v, positions=[k + (j - .5) * .36], widths=.3, showfliers=False, patch_artist=True,
                            medianprops=dict(color='white' if same else NAVY, lw=.9),
                            whiskerprops=dict(color=GRAY, lw=.5), capprops=dict(color=GRAY, lw=.5))
            bp['boxes'][0].set(facecolor='#1f8a80' if same else '#d3ebe7', edgecolor='#1f8a80', lw=.5)
    ax.axhline(0, color=MUTED, lw=.5, ls=(0, (3, 2)))
    ax.set_xticks(range(len(MAIN)), [FLABEL[f] for f in MAIN], fontsize=TS)
    ax.set_xlim(-.6, len(MAIN) - .4)
    ax.set_ylim(-.3, 1)
    ax.set_ylabel('Spearman ρ between two states', fontsize=FS['label'], color=GRAY)
    spines(ax, ('left', 'bottom'))
    ax.legend(handles=[Patch(facecolor='#1f8a80', edgecolor='#1f8a80', label='same population'),
                       Patch(facecolor='#d3ebe7', edgecolor='#1f8a80', label='different populations')],
              fontsize=SM, frameon=False, loc='lower left', bbox_to_anchor=(0, 1.0), ncol=2, handlelength=1,
              handleheight=.8, borderaxespad=.2)
    return y0 + 1.6 + .32


# ======================================================================================= old S5 D -> Figure S4 p15 B
def panel_abundance(C, x, y, R, w, letter='D'):
    C.panel(x, y, letter, 'Expression vs abundance changes')
    ab = pd.read_table(RES / 'abundance_expression.tsv')
    ab = ab[ab.feature.isin(R.feats) & ab.factor.isin(MAIN)]
    y0 = y + .55
    ax = C.ax(x + .42, y0, w - .45, 1.6)
    rng = np.random.default_rng(3)
    for k, fa in enumerate(MAIN):
        d = ab[ab.factor.eq(fa)]
        tested = d.abundance_q.notna()
        sig = d.abundance_q.lt(.05)
        col = np.where(sig & d.abundance_effect.gt(0), POS, np.where(sig & d.abundance_effect.lt(0), NEG, '#b9c3c8'))
        yv = np.log10(1 + d.expr_de.to_numpy())
        jit = k + rng.uniform(-.25, .25, len(d))
        t = tested.to_numpy()
        ax.scatter(jit[t], yv[t], s=3.5, c=col[t], lw=0, alpha=.9)
        ax.scatter(jit[~t], yv[~t], s=3.5, facecolors='none', edgecolors='#b9c3c8', lw=.4)
        ax.text(k, -.42, f'{int(sig.sum())}/{int(tested.sum())}', fontsize=SM, color=GRAY, ha='center')
    ax.set_yticks(np.log10(1 + np.array([0, 10, 100, 1000, 5000])), ['0', '10', '100', '1,000', '5,000'])
    ax.set_ylim(-.55, np.log10(1 + 7000))
    ax.set_xticks(range(len(MAIN)), [FLABEL[f] for f in MAIN], fontsize=TS)
    ax.set_xlim(-.6, len(MAIN) - .4)
    ax.set_ylabel('genes at q < 0.05 in the state', fontsize=FS['label'], color=GRAY)
    spines(ax, ('left', 'bottom'))
    ax.legend(handles=[Line2D([0], [0], marker='o', ls='', color=POS, ms=2.5, label='abundance up'),
                       Line2D([0], [0], marker='o', ls='', color=NEG, ms=2.5, label='down'),
                       Line2D([0], [0], marker='o', ls='', color='#b9c3c8', ms=2.5, label='no change'),
                       Line2D([0], [0], marker='o', ls='', mfc='none', mec='#b9c3c8', ms=2.5, label='not tested')],
              fontsize=SM, frameon=False, loc='lower left', ncol=4, bbox_to_anchor=(0, 1.0), handletextpad=.1,
              columnspacing=.7, borderaxespad=.2)
    return y0 + 1.6 + .32


# ======================================================================================= old S5 E -> Figure S4 p15 C
def gene_heat(C, x, y, R, feats, factor, genes, title, vmax, cw=.27, rh=.18):
    M = np.full((len(genes), len(feats)), np.nan)
    S = np.zeros_like(M, bool)
    for j, f in enumerate(feats):
        d = R.gene_table(f, factor)
        if d is None:
            continue
        for i, gname in enumerate(genes):
            if gname in d.index:
                M[i, j] = d.at[gname, 'logfc']
                S[i, j] = d.at[gname, 'q'] < .05
    ax = C.ax(x, y, cw * len(feats), rh * len(genes))
    heat(ax, M, vmax=vmax)
    ax.grid(which='minor', lw=.4, color='white')
    yy, xx = np.where(S)
    dark = np.abs(M[yy, xx]) / vmax > .6            # white dots on the darkest cells
    ax.scatter(xx, yy, s=2, c=np.where(dark, 'white', '#132c37'), lw=0, zorder=3)
    ax.set_yticks(range(len(genes)), genes, fontsize=TS, style='italic')
    ax.set_xticks(range(len(feats)), [short(f) for f in feats], rotation=50, ha='right', rotation_mode='anchor',
                  fontsize=SM)
    for tl, f in zip(ax.get_xticklabels(), feats):
        tl.set_color(lineage_color(f))
    sub_title(ax, title)
    return ax


def panel_examples(C, x, y, R, letter='E'):
    C.panel(x, y, letter, 'Examples: thymic output with age, CMV and sepsis')
    y0 = y + .5
    # age: thymic-output genes in Naive CD4 S3, cohort by cohort and combined
    feat = 'CD4_Naive/S3'
    cohorts = ['OneK1K', 'CIMA', 'Allen_Sound_Life', 'Perez_SLE', 'Terekhova2023']
    per = {c: single(feat, 'age', c) for c in cohorts}
    cands = ['SOX4', 'IKZF2', 'TOX', 'CACHD1', 'CR2', 'LRRN3', 'SATB1', 'EDA']
    genes = [gn for gn in cands if sum(d is not None and gn in d.index for d in per.values()) >= 2][:9]
    rh = .26
    ax = C.ax(x + .4, y0, 1.45, rh * len(genes))
    comb = R.gene_table(feat, 'age')
    for k, c in enumerate(cohorts):
        d = per[c]
        if d is None:
            continue
        for i, gname in enumerate(genes):
            if gname in d.index:
                ax.scatter(d.at[gname, 'logfc'], i - .28 + .1 * k, s=4.5, marker=STUDY_MARK.get(c, 'o'),
                           facecolors='none', edgecolors=GRAY, lw=.45)
    for i, gname in enumerate(genes):
        if comb is not None and gname in comb.index:
            e, se = comb.at[gname, 'logfc'], comb.at[gname, 'se']
            col = NEG if e < 0 else POS
            ax.plot([e - 1.96 * se, e + 1.96 * se], [i + .22] * 2, color=col, lw=.9)
            ax.scatter(e, i + .22, s=8, marker='D', color=col, zorder=3, lw=0)
    ax.axvline(0, color=MUTED, lw=.5, ls=(0, (3, 2)))
    ax.set_yticks(range(len(genes)), genes, fontsize=TS, style='italic')
    ax.set_ylim(len(genes) - .4, -.6)
    ax.set_xlabel('log2 FC per decade', fontsize=FS['label'], color=GRAY, labelpad=1)
    spines(ax, ('bottom',))
    ax.tick_params(axis='y', length=0)
    sub_title(ax, f'Age · {short(feat)}')
    ax.legend(handles=[Line2D([0], [0], marker=STUDY_MARK.get(c, 'o'), ls='', mfc='none', mec=GRAY, ms=2.6, mew=.5,
                              label=SRC.get(c, c)) for c in cohorts] +
              [Line2D([0], [0], marker='D', ls='', color=NEG, ms=2.6, label='combined')],
              fontsize=SM, frameon=False, loc='upper left', bbox_to_anchor=(1.02, 1.0), handletextpad=.2,
              labelspacing=.35, borderaxespad=0)
    hage = rh * len(genes)
    # CMV: late-differentiation genes in the 8 states with the most CMV genes
    P = R.prim[R.prim.factor.eq('CMV') & R.prim.feature.isin(R.feats)].sort_values('de', ascending=False)
    feats = sorted(P.feature.head(8), key=lambda f: R.feats.index(f))
    genes2 = tested_genes(R, feats, 'CMV', ['GZMH', 'GZMB', 'TBX21', 'FCRL6', 'LILRB1', 'KLRG1', 'CX3CR1', 'ITGB1',
                                             'ZEB2', 'CD27', 'CD28', 'LTB', 'CCR7', 'SELL'])
    gx = x + 2.98
    gene_heat(C, gx, y0, R, feats, 'CMV', genes2, 'CMV+ vs CMV− · Sound Life', vmax=1.5)
    # sepsis: emergency myelopoiesis and antigen presentation in monocyte states
    feats3 = [f for f in R.feats if f.startswith(('CD14_Mono', 'CD16_Mono', 'cDC2')) and R.gene_table(f, 'sepsis') is not None]
    genes3 = tested_genes(R, feats3, 'sepsis', ['PLAC8', 'MCEMP1', 'CLU', 'S100A8', 'S100A12', 'RNASE2', 'CD163', 'IL1R2',
                                                'RETN', 'ALOX5AP', 'HLA-DRA', 'HLA-DPB1', 'CD74', 'FCER1A', 'CD1C'], k=13)
    sx = x + W - .27 * len(feats3)
    gene_heat(C, sx, y0, R, feats3, 'sepsis', genes3, 'Sepsis vs healthy · COMBAT + Reyes', vmax=3)
    hh = .18 * max(len(genes2), len(genes3))
    # colour key, in the title row
    kx = x + 4.95
    sm = plt.cm.ScalarMappable(cmap=CM, norm=mcolors.Normalize(-1, 1))
    hcolorbar(C, sm, kx, y + .06, 1.0, [-1, 0, 1], ['down', '0', 'up'], 'log2 FC (CMV ±1.5, sepsis ±3)')
    C.text(kx + 1.15, y + .09, '•  q < 0.05', fontsize=SM, color=GRAY, va='center')
    return y0 + max(hage + .3, hh + .62)


# ======================================================================================= old S5 F -> Figure S4 p15 D
def panel_scgt(C, x, y, R, letter='F'):
    C.panel(x, y, letter, 'SCGT00: the six diseases share 8 controls')
    cc = pd.read_table(RES / 'cross_contrast.tsv')
    cc = cc[cc.feature.isin(R.feats)]
    kinds = [('both SCGT00', 'two SCGT00 diseases\n(shared controls)'),
             ('same disease, two studies', 'same disease,\ntwo studies'),
             ('same study', 'two diseases,\nsame study'),
             ('different disease and study', 'different disease\nand study')]
    y0 = y + .55
    hh = 1.85
    ax = C.ax(x + .38, y0, 3.5, hh)
    box = dict(showfliers=False, patch_artist=True, medianprops=dict(color='white', lw=.9),
               whiskerprops=dict(color=GRAY, lw=.5), capprops=dict(color=GRAY, lw=.5))
    for k, (kd, lab) in enumerate(kinds):
        v = cc[cc.kind.eq(kd)].rho.dropna().to_numpy()
        if kd == 'same disease, two studies':
            inv = cc.a.str.contains('SCGT00') | cc.b.str.contains('SCGT00')
            v_scgt = cc[cc.kind.eq(kd) & inv].rho.dropna().to_numpy()
            v_other = cc[cc.kind.eq(kd) & ~inv].rho.dropna().to_numpy()
            for j, (vv, colr) in enumerate([(v_other, '#1f8a80'), (v_scgt, '#d07a2e')]):
                if len(vv):
                    bp = ax.boxplot(vv, positions=[k + (j - .5) * .34], widths=.28, **box)
                    bp['boxes'][0].set(facecolor=colr, edgecolor=colr)
            continue
        if len(v):
            bp = ax.boxplot(v, positions=[k], widths=.45, **box)
            bp['boxes'][0].set(facecolor='#d07a2e' if kd == 'both SCGT00' else '#9aa5ab', edgecolor='none')
    ax.axhline(0, color=MUTED, lw=.5, ls=(0, (3, 2)))
    ax.set_xticks(range(len(kinds)), [k[1] for k in kinds], fontsize=SM)
    ax.set_xlim(-.6, len(kinds) - .4)
    ax.set_ylabel('Spearman ρ, same state', fontsize=FS['label'], color=GRAY)
    ax.set_ylim(-.45, 1)
    spines(ax, ('left', 'bottom'))
    ax.legend(handles=[Patch(color='#1f8a80', label='COVID-19 or sepsis, two studies'),
                       Patch(color='#d07a2e', label='involves SCGT00')], fontsize=SM, frameon=False, loc='lower left',
              bbox_to_anchor=(0, 1.0), ncol=2, handlelength=1, handleheight=.8, borderaxespad=.2)
    chk = pd.read_table(RES / 'annotation_check.tsv')
    chk = chk[chk.feature.isin(R.feats)]
    bx = C.ax(x + 4.7, y0, 1.5, hh)
    for k, gname in enumerate(['RPS10', 'RPS10-NUDT3']):
        for j, (lab, sel) in enumerate([('SCGT00', chk.source.eq('SCGT00')), ('other', ~chk.source.eq('SCGT00'))]):
            v = chk[sel & chk.gene.eq(gname)].logfc.to_numpy()
            if len(v):
                bp = bx.boxplot(v, positions=[k + (j - .5) * .36], widths=.3, **box)
                bp['boxes'][0].set(facecolor='#d07a2e' if lab == 'SCGT00' else '#9aa5ab', edgecolor='none')
    bx.axhline(0, color=MUTED, lw=.5, ls=(0, (3, 2)))
    bx.set_xticks([0, 1], ['RPS10', 'RPS10-\nNUDT3'], fontsize=TS, style='italic')
    bx.set_xlim(-.6, 1.6)
    bx.set_ylabel('log2 FC, case vs healthy', fontsize=FS['label'], color=GRAY)
    spines(bx, ('left', 'bottom'))
    sub_title(bx, 'Read-through swap')
    bx.legend(handles=[Patch(color='#d07a2e', label='SCGT00'), Patch(color='#9aa5ab', label='other studies')],
              fontsize=SM, frameon=False, loc='upper left', bbox_to_anchor=(1.02, 1.0), handlelength=1, handleheight=.8,
              borderaxespad=0)
    return y0 + hh + .45


# ======================================================================================= retired page layouts (save nothing)
def figure5_page(R):
    C = LetterCanvas()
    C.header('Figure 5', 'Disease, age, sex and CMV change gene expression within cell states')
    y = panel_overview(C, X0, TOP, R)
    y = panel_controls(C, X0, y + GAP, R)
    y = panel_state_specific(C, X0, y + GAP, R)
    y = panel_state_vs_celltype(C, X0, y + GAP, R)
    return C, y


def figure_s5_pages(R):
    p1 = LetterCanvas()
    p1.header('Figure S5', 'Within-state expression changes: replication and functions of state-specific genes')
    y = panel_replication(p1, X0, TOP, R)
    y1 = panel_class_ora(p1, X0, y + GAP)
    p2 = LetterCanvas()
    p2.header('Figure S5 (continued)', 'Sharing, abundance, examples and the SCGT00 shared-control artefact')
    half = (W - .35) / 2
    ya = panel_sharing(p2, X0, TOP, R, half)
    yb = panel_abundance(p2, X0 + half + .35, TOP, R, half)
    y = panel_examples(p2, X0, max(ya, yb) + GAP, R)
    y2 = panel_scgt(p2, X0, y + GAP, R)
    p3 = LetterCanvas()
    p3.header('Figure S5 (continued)', 'Pathways that change within each state')
    y3 = panel_pathways(p3, X0, TOP, R, letter='G')
    return [(p1, y1), (p2, y2), (p3, y3)]


def main():
    """Retired 2026-11-29: writing Figure_5 / Figure_S5 here would overwrite the renumbered Figures 5 and S5 (eQTL)."""
    print('letter_fig5.py writes nothing: its panels are in Figure 4 and Figure S4, built by letter_disease.py.', flush=True)


if __name__ == '__main__':
    main()
