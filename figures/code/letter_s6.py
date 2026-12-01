"""Figure S6 on three US-letter pages: state eQTL power and replication, and eGenes vs host- and disease-associated
genes (mGenes) within cell states. (Figure S6 until 2026-11-29, when the old Figures 4 and 5 were merged; it
supplements Figure 5, letter_fig6.py.)

Letter-size re-layout (figstyle_letter.py) of the two old 17.5-in pages of figure_s6.py plus panels B and C of the old
Figure 6 (figure_eqtl.py); both scripts stay untouched. Panel code is copied from them and adapted; long in-figure captions
are dropped (the legend carries them). Old panel -> new panel:
  page 1: old Fig 6 B -> A (downsampling), old Fig 6 C -> B (OneK1K agreement), S6 p1 A -> C (overlap),
          S6 p1 B -> D (variance explained), S6 p1 C -> E (gene features), S6 p1 F -> F (state markers),
          S6 p1 E -> G (sibling states vs all cells), S6 p1 H -> H (genes that are both);
  page 2: S6 p1 D -> I (functions), S6 p1 G -> J (GWAS nearest genes), S6 p2 B -> K (functions state by state);
  page 3: S6 p2 A -> L (each state), S6 p2 C -> M (agreement between cohorts), S6 p2 D -> N (features by cell type).

usage: letter_s6.py
Inputs: egene_vs_meta/results/ (as figure_s6.py), eqtl/results/sharing.tsv and onek1k.tsv.
Output: figures/letter/Figure_S6.pdf (3 pages) and Figure_S6_p1.png .. Figure_S6_p3.png.
"""
# renumbered 2026-11-29 (scATAC = Figure 4)
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.transforms import blended_transform_factory

from figures import DISPLAY, GRAY, LINEAGE, LINEAGE_COLOR, MUTED, NAVY
from figure3 import lineage_color, names, short
from figure_s6 import (BREAKS, CMAP, COLOR, FACTORS, NAME, POPS, RIBO, TERMS, fmt_n, load, order_units, state_table,
                       unit_label)
from figure_eqtl import GROUPS, MATCH, RES as EQ
from figstyle_letter import CONTENT_W, FS, MARGIN, TOP, LetterCanvas, apply_letter_rc, check_page, save_pages

apply_letter_rc()
X0, X1 = MARGIN, MARGIN + CONTENT_W
BOTTOM = MARGIN + 10.1


def spines(ax, keep=('left', 'bottom')):
    for sp in ('top', 'right', 'left', 'bottom'):
        ax.spines[sp].set_visible(sp in keep)


def axlabels(ax, xl=None, yl=None):
    if xl is not None:
        ax.set_xlabel(xl, fontsize=FS['label'], color=GRAY)
    if yl is not None:
        ax.set_ylabel(yl, fontsize=FS['label'], color=GRAY)


def forest(ax, rows, xlim, ticks, xlabel):
    ax.axvline(1, color=MUTED, lw=.5, ls='--')
    ax.set_xscale('log')
    ax.set_xlim(*xlim)
    ax.set_xticks(ticks, [f'{t:g}' for t in ticks])
    ax.minorticks_off()
    ax.set_ylim(rows - .5, -.6)
    if xlabel:
        axlabels(ax, xlabel)
    spines(ax, ('bottom',))
    ax.tick_params(axis='y', length=0)


def small_legend(ax, handles, **kw):
    kw = {**dict(fontsize=FS['small'], frameon=False, handletextpad=.3, handlelength=1, labelspacing=.25,
                 borderaxespad=0, columnspacing=.8), **kw}
    return ax.legend(handles=handles, **kw)


def mk(marker, color, filled=True, ms=3.2, label=''):
    return Line2D([], [], marker=marker, ls='', color=color, markerfacecolor=color if filled else 'white',
                  markeredgecolor=color, ms=ms, label=label)


# ===================================================================================================== page 1
def panel_downsample(C, x, y, sh, L, s=1.75):
    C.panel(x, y, L, 'Why states have fewer eGenes')
    ax = C.ax(x + .42, y + .32, s, s)
    for r in sh.itertuples():
        col = lineage_color(f'{r.group}/{r.state}')
        yv = max(r.state_egenes_per_set_bh, 1)
        ax.plot([r.egenes_all_cells_same_donors, r.egenes_all_cells_same_donors_and_depth], [yv, yv], color=col, lw=.4,
                alpha=.6)
        ax.scatter(r.egenes_all_cells_same_donors, yv, s=8, facecolor='white', edgecolor=col, lw=.6, zorder=3)
        ax.scatter(max(r.egenes_all_cells_same_donors_and_depth, 1), yv, s=9, color=col, lw=0, zorder=4)
    ax.plot([15, 3000], [15, 3000], color=MUTED, lw=.5, ls=(0, (3, 2)))
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlim(15, 3000)
    ax.set_ylim(15, 3000)
    ax.set_xticks([30, 100, 300, 1000], ['30', '100', '300', '1,000'])
    ax.set_yticks([30, 100, 300, 1000], ['30', '100', '300', '1,000'])
    ax.minorticks_off()
    axlabels(ax, 'eGenes, all cells of the same donors', 'eGenes in the state')
    spines(ax)
    med = sh.state_over_downsampled.median()
    ax.text(.03, .98, f'state / thinned all cells: median {med:.2f}\n({sh.state_over_downsampled.min():.2f}–'
            f'{sh.state_over_downsampled.max():.2f})', transform=ax.transAxes, fontsize=FS['small'], color=NAVY,
            va='top', linespacing=1.15)
    small_legend(ax, [mk('o', GRAY, False, label='same donors'), mk('o', GRAY, label='same donors and UMIs'),
                      Line2D([], [], color=MUTED, lw=.6, ls=(0, (3, 2)), label='equal')],
                 loc='lower right', borderaxespad=.2)
    return y + .32 + s + .32


def panel_onek1k(C, x, y, ok, L, w=2.15, h=1.4):
    C.panel(x, y, L, 'Agreement with OneK1K cell-type eQTLs')
    order = [g for g in GROUPS if g in set(ok.group)]
    ax = C.ax(x + .48, y + .32, w, h)
    rng = np.random.default_rng(4)
    for k, g in enumerate(order):
        d = ok[ok.group.eq(g)]
        col = LINEAGE_COLOR[LINEAGE[g]]
        a = d[d.state.eq('ALL')]
        s = d[~d.state.eq('ALL')]
        ax.scatter(k + rng.uniform(-.15, .15, len(s)), s.share_matched, s=7, color=col, alpha=.8, lw=0)
        ax.scatter([k], a.share_matched, s=20, marker='D', color=col, edgecolor='white', lw=.4, zorder=3)
        ax.text(k, .708, f'{100 * d.sign_agreement.min():.0f}–{100 * d.sign_agreement.max():.0f}', fontsize=FS['small'],
                color=GRAY, ha='center')
    ax.set_ylim(.7, 1.0)
    ax.set_xlim(-.55, len(order) - .45)
    ax.set_yticks([.7, .8, .9, 1], ['70%', '80%', '90%', '100%'])
    ax.set_xticks(range(len(order)), [f'{DISPLAY[g]}\n({MATCH[g]})' for g in order], fontsize=FS['small'], rotation=45,
                  ha='right', rotation_mode='anchor', linespacing=1.1)
    axlabels(ax, yl='eGenes that are eGenes of\nthe matched OneK1K type')
    spines(ax)
    small_legend(ax, [mk('D', GRAY, label='all cells'), mk('o', GRAY, ms=2.6, label='state')], loc='upper right',
                 ncol=2, borderaxespad=.1)
    ax.text(.0, 1.0, 'numbers: sign agreement (%)', transform=ax.transAxes, fontsize=FS['small'], color=GRAY,
            va='bottom')
    return y + .32 + h + .62


def panel_overlap(C, x, y, ov, L, rowh=.21):
    C.panel(x, y, L, 'eGenes and mGenes of the same state')
    d = ov[ov.unit.eq('pooled')].set_index('factor')
    rows = FACTORS + ['any']
    top = y + .5
    ax = C.ax(x + .78, top, 1.15, rowh * len(rows))
    tr = blended_transform_factory(ax.transAxes, ax.transData)
    for i, f in enumerate(rows):
        r = d.loc[f]
        col = COLOR[f]
        ax.plot([r.mh_lo, r.mh_hi], [i, i], color=col, lw=1)
        ax.scatter(r.mh_or, i, s=13, color=col, zorder=3, lw=0)
        ax.scatter(r.fisher_or, i, s=10, facecolor='white', edgecolor=col, lw=.6, zorder=3)
        ax.text(1.04, i, f'{fmt_n(r.both)} ({fmt_n(r.expected_both)})', transform=tr, fontsize=FS['small'], color=GRAY,
                va='center')
    ax.text(1.04, -.75, 'both (expected)', transform=tr, fontsize=FS['small'], color=NAVY, va='bottom')
    ax.set_yticks(range(len(rows)), [f'{NAME[f]}\n{fmt_n(d.loc[f].mgenes)} mGenes' for f in rows], fontsize=FS['small'],
                  linespacing=1.1)
    for t, f in zip(ax.get_yticklabels(), rows):
        t.set_color(COLOR[f])
    forest(ax, len(rows), (.6, 3), [.6, 1, 2, 3], 'OR, eGene × mGene')
    lg = C.ax(x + .05, y + .27, 2.4, .12)
    lg.axis('off')
    small_legend(lg, [mk('o', GRAY, label='matched on expression'), mk('o', GRAY, False, label='unadjusted')],
                 loc='upper left', ncol=2)
    C.text(x + .05, y + .39 + .02, f'{fmt_n(d.loc["any"].egenes)} state × eGene pairs; OR with 95% CI',
           fontsize=FS['small'], color=GRAY)
    return top + rowh * len(rows) + .32


def panel_variance(C, x, y, er, L, rowh=.1, w=1.35):
    C.panel(x, y, L, 'Variance explained within a state')
    er = er.set_index('unit').loc[order_units(er.unit)].reset_index()
    top = y + .45
    ax = C.ax(x + .62, top, w, rowh * len(er))
    for i, r in enumerate(er.itertuples()):
        for col, v, m in ((COLOR['cis-eQTL'], r.egenes_r2_ge_0_05, 's'), (COLOR['age'], r.age_r2_ge_0_05, 'o'),
                          (COLOR['sex'], r.sex_r2_ge_0_05, 'o')):
            ax.scatter(max(v, .7), i, s=7, marker=m, color=col, zorder=3, lw=0)
    ax.set_yticks(range(len(er)), [unit_label(u) for u in er.unit], fontsize=FS['small'])
    for t, u in zip(ax.get_yticklabels(), er.unit):
        t.set_color(lineage_color(u))
    ax.set_xscale('log')
    ax.set_xlim(.6, 2000)
    ax.set_xticks([1, 10, 100, 1000], ['≤1', '10', '100', '1,000'])
    ax.minorticks_off()
    ax.set_ylim(len(er) - .5, -.5)
    ax.grid(axis='x', color='#eef1f3', lw=.5)
    axlabels(ax, 'genes with R² ≥ 0.05')
    spines(ax, ('bottom',))
    ax.tick_params(axis='y', length=0)
    lg = C.ax(x + .05, y + .27, 2.0, .12)
    lg.axis('off')
    small_legend(lg, [mk('s', COLOR['cis-eQTL'], label='cis lead SNP'), mk('o', COLOR['age'], label='age (decade)'),
                      mk('o', COLOR['sex'], label='sex')], loc='upper left', ncol=3)
    return top + rowh * len(er) + .32


FEAT_SHORT = {'loeuf': 'LOEUF (LoF tolerance)', 'log_ppi_degree': 'protein partners', 'tf': 'transcription factor',
              'tau': 'cell-type specificity (τ)', 'state_lfc': 'state marker score', 'log_gene_length': 'gene length',
              'log_transcripts': 'annotated transcripts', 'log_intergenic_span': 'intergenic span at TSS'}


def panel_features(C, x, y, fm, L, rowh=.27, w=1.35):
    C.panel(x, y, L, 'Which genes: constraint, regulators, specificity')
    outs = [('eGene (state)', 'cis-eQTL', 's', True), ('state-specific eGene', 'cis-eQTL', 's', False)]
    outs += [(f'{f} (state)', f, 'o', True) for f in FACTORS]
    outs += [('state-specific mGene (any factor)', 'any', 'o', False)]
    feats = list(FEAT_SHORT)
    top = y + .7
    ax = C.ax(x + .95, top, w, rowh * len(feats))
    off = np.linspace(-.36, .36, len(outs))
    for i, ft in enumerate(feats):
        if i % 2:
            ax.axhspan(i - .5, i + .5, color='#f3f6f7', lw=0, zorder=0)
        for k, (o, kind, m, filled) in enumerate(outs):
            r = fm[fm.outcome.eq(o) & fm.feature.eq(ft)]
            if not len(r):
                continue
            r = r.iloc[0]
            col = COLOR[kind]
            ax.plot([r.lo, r.hi], [i + off[k]] * 2, color=col, lw=.8 if kind == 'cis-eQTL' else .55)
            ax.scatter(r.odds_ratio, i + off[k], s=10 if kind == 'cis-eQTL' else 5, marker=m, zorder=3,
                       color=col if filled else 'white', edgecolor=col, lw=.5)
    ax.set_yticks(range(len(feats)), [FEAT_SHORT[f] for f in feats], fontsize=FS['small'])
    forest(ax, len(feats), (.45, 2.6), [.5, 1, 2], 'OR per SD (95% CI)')
    ax.set_ylim(len(feats) - .5, -.5)
    lg = C.ax(x + .05, y + .27, 2.3, .3)
    lg.axis('off')
    hs = [mk(m, COLOR[k], fl, label=('eGene' if fl else 'state-specific eGene') if k == 'cis-eQTL'
             else (NAME[k] if fl else 'state-specific mGene')) for _, k, m, fl in outs]
    small_legend(lg, hs, loc='upper left', ncol=3)
    return top + rowh * len(feats) + .32


def panel_markers(C, x, y, mkt, so, L, rowh=.2, w=1.1):
    C.panel(x, y, L, 'State markers and state-specific genes')
    p = so[so.unit.eq('pooled')].iloc[0]
    d = mkt[mkt.unit.eq('pooled')].set_index('list')
    rows = [('eGene', 'cis-eQTL', True), ('state-specific eGene', 'cis-eQTL', False), ('mGene any', 'any', True),
            ('state-specific mGene any', 'any', False)] + [(f'mGene {f}', f, True) for f in FACTORS]
    top = y + .45
    ax = C.ax(x + .95, top, w, rowh * len(rows))
    tr = blended_transform_factory(ax.transAxes, ax.transData)
    for i, (lst, kind, filled) in enumerate(rows):
        if lst not in d.index:
            continue
        r = d.loc[lst]
        col = COLOR[kind]
        ax.plot([r.lo, r.hi], [i, i], color=col, lw=.8)
        ax.scatter(r.mh_or, i, s=10, marker='s' if kind == 'cis-eQTL' else 'o', color=col if filled else 'white',
                   edgecolor=col, lw=.6, zorder=3)
        ax.text(1.04, i, fmt_n(r.genes), transform=tr, fontsize=FS['small'], color=GRAY, va='center')
    ax.text(1.04, -.75, 'genes', transform=tr, fontsize=FS['small'], color=NAVY, va='bottom')
    labels = {'eGene': 'eGenes', 'state-specific eGene': 'state-specific eGenes', 'mGene any': 'mGenes (any)',
              'state-specific mGene any': 'state-specific mGenes'}
    ax.set_yticks(range(len(rows)), [labels.get(lst, f'mGenes · {NAME[k]}') for lst, k, _ in rows], fontsize=FS['small'])
    forest(ax, len(rows), (.5, 5), [.5, 1, 2, 4], 'OR of being a state marker')
    C.text(x + .05, y + .27, 'OR (95% CI), matched on expression', fontsize=FS['small'], color=GRAY)
    yb = top + rowh * len(rows) + .32
    C.text(x + .05, yb, f'State-specific eGenes ({fmt_n(p.specific_egenes)}) and mGenes\n'
           f'({fmt_n(p.specific_mgenes)}) share {int(p.both_specific)} genes (OR {p.mh_or:.2f}, {p.lo:.2f}–{p.hi:.2f})',
           fontsize=FS['small'], color=NAVY, linespacing=1.2)
    return yb + .25


def panel_context(C, x, y, ctx, L, w=1.45, h=1.0, step=1.92):
    C.panel(x, y, L, 'States against sibling states and against all cells, with the same definitions')
    lg = C.ax(X1 - 3.2, y + .02, 3.2, .14)
    lg.axis('off')
    small_legend(lg, [mk('o', GRAY, label='each state vs its sibling states'), mk('o', GRAY, False, label='vs all cells'),
                      Line2D([], [], color=GRAY, lw=1.3, label='median')], loc='upper right', ncol=3)
    kinds = ['cis-eQTL'] + FACTORS
    mets = [('state -> sibling: same sign', 'state -> all cells: same sign', 'same sign in the reference'),
            ('state -> sibling: pi1', 'state -> all cells: pi1', 'π1 in the reference'),
            ('state -> siblings: not seen', 'state -> all cells: not seen', 'not seen (any sibling: state-specific)'),
            ('state pair: Spearman of effects', 'state vs all cells: Spearman of effects', 'ρ of effects')]
    rng = np.random.default_rng(3)
    for m, (ms, ma, lab) in enumerate(mets):
        ax = C.ax(x + .38 + m * step, y + .45, w, h)
        for k, kind in enumerate(kinds):
            for met, off, filled in ((ms, -.2, True), (ma, .2, False)):
                v = ctx[ctx.kind.eq(kind) & ctx.metric.eq(met)].value.dropna()
                if not len(v):
                    continue
                ax.scatter(k + off + rng.uniform(-.08, .08, len(v)), v, s=2.5, facecolor=COLOR[kind] if filled else 'white',
                           edgecolor=COLOR[kind], lw=.35, alpha=.75)
                ax.plot([k + off - .15, k + off + .15], [v.median()] * 2, color=COLOR[kind], lw=1.2)
        ax.set_xticks(range(len(kinds)), [NAME[k] for k in kinds], fontsize=FS['small'], rotation=40, ha='right',
                      rotation_mode='anchor')
        for t, k in zip(ax.get_xticklabels(), kinds):
            t.set_color(COLOR[k])
        ax.set_xlim(-.6, len(kinds) - .4)
        ax.set_title(lab, fontsize=FS['small'] + .5, color=NAVY, loc='left', pad=3)
        ax.set_ylim(*((.6, 1.01) if 'same sign' in ms else (-.02, .62) if 'not seen' in ms else (.2, 1.02)))
        spines(ax)
    return y + .45 + h + .5


def panel_both(C, x, y, bg, L):
    C.panel(x, y, L, 'Genes that are both an eGene and an mGene of the same state')
    C.text(x + .05, y + .27, 'gene (state; eQTL R²; log2 FC with the factor), best-ranked by both q values; '
           '*e / *m: state-specific eQTL / association; ribosomal and mitochondrial genes left out',
           fontsize=FS['small'], color=GRAY)
    yy = y + .45
    for f in FACTORS:
        d = bg[bg.factor.eq(f) & ~bg.gene.str.match(RIBO)].sort_values('rank_score').drop_duplicates('gene').head(4)
        items = []
        for r in d.itertuples():
            star = ('*e' if r.specific_egene else '') + ('*m' if r.specific_mgene else '')
            items.append(f'{r.gene}{star} ({unit_label(r.unit)}; {r.eqtl_r2:.2f}; {r.logfc:+.2f})'.replace('-', '−')
                         .replace('HLA−', 'HLA-'))
        C.text(x + .05, yy, NAME[f], fontsize=FS['text'], color=COLOR[f], weight='bold')
        C.text(x + .85, yy + .005, ';   '.join(items), fontsize=FS['small'] + .5, color=NAVY)
        yy += .155
    return yy + .05


def page1(C, data, sh, ok):
    C.header('Figure S6', 'Power and replication of state eQTLs, and eGenes compared with host- and disease-associated '
             'genes (mGenes)')
    y = TOP
    ya = panel_downsample(C, X0, y, sh, 'A')
    yb = panel_onek1k(C, X0 + 2.5, y, ok, 'B')
    yc = panel_overlap(C, X0 + 5.15, y, data['ov_s'], 'C')
    y = max(ya, yb, yc) + .12
    yd = panel_variance(C, X0, y, data['er'], 'D')
    ye = panel_features(C, X0 + 2.25, y, data['fm_s'], 'E')
    yf = panel_markers(C, X0 + 5.15, y, data['mk'], data['so'], 'F')
    y = max(yd, ye, yf) + .12
    y = panel_context(C, X0, y, data['ctx'], 'G') + .1
    return panel_both(C, X0, y, data['bg_s'], 'H')


# ===================================================================================================== page 2
def dotsize(q):
    return 3 + 6 * min(-np.log10(max(q, 1e-12)), 8)


def dotgrid(ax, cells, terms=TERMS, breaks=BREAKS, sep=None):
    """cells: list of (x position, DataFrame indexed by gene set with mh_or, z, q)."""
    for xx, sub in cells:
        for i, (s, _) in enumerate(terms):
            if s not in sub.index:
                continue
            r = sub.loc[s]
            lo = np.log2(r.mh_or) if np.isfinite(r.mh_or) and r.mh_or > 0 else (-3 if r.z < 0 else 3)
            ax.scatter(xx, i, s=dotsize(r.q), color=CMAP(.5 + np.clip(lo, -2.5, 2.5) / 5),
                       edgecolor=NAVY if r.q < .05 else 'none', lw=.45, zorder=3)
    for b in breaks:
        ax.axhline(b - .5, color='#d5dde1', lw=.5)
    if sep is not None:
        ax.axvline(sep, color='#d5dde1', lw=.6)
    ax.set_yticks(range(len(terms)), [lab for _, lab in terms], fontsize=FS['small'])
    ax.set_ylim(len(terms) - .5, -.5)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)


def dot_key(C, x, y):
    """Vertical key: colour bar (log2 OR) and dot sizes (q), ring = q < 0.05."""
    cax = C.ax(x, y, .07, .85)
    cb = C.fig.colorbar(plt.cm.ScalarMappable(cmap=CMAP, norm=plt.Normalize(-2.5, 2.5)), cax=cax)
    cb.set_label('log2 OR', fontsize=FS['small'], color=GRAY, labelpad=2)
    cb.ax.tick_params(labelsize=FS['small'], length=1.5, pad=1)
    cb.outline.set_linewidth(.3)
    lax = C.ax(x - .05, y + 1.05, .6, .62)
    for k, qv in enumerate([1e-2, 1e-4, 1e-8]):
        lax.scatter(0, k, s=dotsize(qv), color='#9aa5ab', edgecolor=NAVY, lw=.45)
        lax.text(.45, k, f'q 1e−{-int(np.log10(qv))}', fontsize=FS['small'], va='center', color=GRAY)
    lax.set_xlim(-.4, 2.6)
    lax.set_ylim(2.6, -.6)
    lax.axis('off')
    C.text(x - .05, y + 1.72, 'ring: q < 0.05', fontsize=FS['small'], color=GRAY)


def panel_function(C, x, y, fo, L, cw=.19, rowh=.155):
    C.panel(x, y, L, 'What the genes do (pooled over states)')
    P = fo[fo.population.eq('pooled')]
    left = [('eGene', 'any', 'eGenes'), ('mGene', 'any', 'mGenes (any)')] + [('mGene', f, NAME[f]) for f in FACTORS]
    right = [('eGene only vs mGene only', 'any', 'any factor')] + [('eGene only vs mGene only', f, NAME[f]) for f in FACTORS]
    ncol = len(left) + len(right)
    gx = x + 1.38
    top = y + .5
    ax = C.ax(gx, top, cw * (ncol + .8 + .9), rowh * len(TERMS))
    cells = [(j + (.8 if j >= len(left) else 0), P[P.list.eq(lst) & P.factor.eq(f)].set_index('set'))
             for j, (lst, f, _) in enumerate(left + right)]
    dotgrid(ax, cells, sep=len(left) - .5 + .4)
    ticks = [j + (.8 if j >= len(left) else 0) for j in range(ncol)]
    ax.set_xticks(ticks, [lab for *_, lab in left + right], fontsize=FS['small'], rotation=50, ha='right',
                  rotation_mode='anchor')
    for t, (_, f, _) in zip(ax.get_xticklabels(), left + right):
        if f != 'any':
            t.set_color(COLOR[f])
    ax.set_xlim(-.6, ticks[-1] + .6)
    ax.text((len(left) - 1) / 2, -1.1, 'enrichment vs tested genes', ha='center', fontsize=FS['small'], color=NAVY)
    ax.text(len(left) + .8 + (len(right) - 1) / 2, -1.1, 'eGene-only vs mGene-only', ha='center', fontsize=FS['small'],
            color=NAVY)
    dot_key(C, gx + cw * (ncol + 1.7) + .15, top + .1)
    return top + rowh * len(TERMS) + .62


def panel_gwas(C, x, y, gw, ntraits, L, rowh=.33, w=1.3):
    C.panel(x, y, L, 'Nearest genes of GWAS loci')
    rows = [(f, 'immune', NAME[f]) for f in FACTORS + ['any']]
    rows += [('SLE', 'SLE only', 'SLE GWAS × SLE'), ('COVID', 'COVID-19', 'COVID-19 GWAS × COVID-19')]
    sets = [('eGene', 's', 'eGenes'), ('mGene', 'o', 'mGenes'), ('both', 'D', 'both')]
    off = {'eGene': -.24, 'mGene': 0, 'both': .24}
    d = gw[gw.unit.eq('pooled')]
    top = y + .72
    ax = C.ax(x + 1.0, top, w, rowh * len(rows))
    for i, (f, g, _) in enumerate(rows):
        for s, m, _ in sets:
            r = d[d.factor.eq(f) & d.gwas.eq(g) & d.gene_set.eq(s)]
            if not len(r) or not np.isfinite(r.mh_or.iloc[0]) or r.mh_or.iloc[0] <= 0:
                continue
            r = r.iloc[0]
            col = COLOR['cis-eQTL'] if s == 'eGene' else COLOR[f]
            ax.plot([max(r.lo, .06), min(r.hi, 8)], [i + off[s]] * 2, color=col, lw=.6)
            ax.scatter(r.mh_or, i + off[s], marker=m, s=8, color=col if s != 'both' else 'white', edgecolor=col, lw=.6,
                       zorder=3)
    ax.axhline(len(FACTORS) + .5, color='#d5dde1', lw=.6)
    ax.set_yticks(range(len(rows)), [lab for *_, lab in rows], fontsize=FS['small'])
    for t, (f, *_) in zip(ax.get_yticklabels(), rows):
        t.set_color(COLOR[f])
    forest(ax, len(rows), (.1, 6), [.1, .25, .5, 1, 2, 4], 'OR of being a GWAS nearest gene')
    tr = blended_transform_factory(ax.transAxes, ax.transData)
    ax.text(-.02, -.75, f'any of {ntraits} immune diseases', transform=tr, ha='right', fontsize=FS['small'], color=NAVY,
            va='bottom')
    ax.text(.98, len(FACTORS) + .56, 'same disease', transform=tr, ha='right', fontsize=FS['small'], color=NAVY,
            va='top')
    lg = C.ax(x + .05, y + .27, 2.4, .12)
    lg.axis('off')
    small_legend(lg, [mk(m, GRAY, s != 'both', label=lab) for s, m, lab in sets], loc='upper left', ncol=3)
    C.text(x + .05, y + .42, 'MHC excluded; pooled over states, 95% CI', fontsize=FS['small'], color=GRAY)
    return top + rowh * len(rows) + .32


def panel_state_function(C, x, y, fo_s, fo_p, L, cw=.205, rowh=.16):
    C.panel(x, y, L, 'eGene-only vs mGene-only genes, state by state (any factor)')
    units = order_units([u for u in fo_s.population.unique() if u != 'pooled'])
    lst = 'eGene only vs mGene only'
    sel = fo_s.factor.eq('any') & fo_s.list.eq(lst)
    cells = [(j, fo_s[sel & fo_s.population.eq(u)].set_index('set')) for j, u in enumerate(units)]
    cells.append((len(units) + .6, fo_s[sel & fo_s.population.eq('pooled')].set_index('set')))
    cells.append((len(units) + 1.6, fo_p[fo_p.factor.eq('any') & fo_p.list.eq(lst) &
                                         fo_p.population.eq('pooled')].set_index('set')))
    gx = x + 1.38
    top = y + .32
    ax = C.ax(gx, top, cw * (len(units) + 3.2), rowh * len(TERMS))
    dotgrid(ax, cells, sep=len(units) + .05)
    ticks = list(range(len(units))) + [len(units) + .6, len(units) + 1.6]
    ax.set_xticks(ticks, [unit_label(u) for u in units] + ['pooled states', 'pooled cell types'], fontsize=FS['small'],
                  rotation=60, ha='right', rotation_mode='anchor')
    for tl, u in zip(ax.get_xticklabels(), units):
        tl.set_color(lineage_color(u))
    ax.set_xlim(-.6, ticks[-1] + .6)
    C.text(gx + cw * (len(units) + 3.2) + .12, top + .05, 'colour and size\nas in I; red: more\namong eGene-only\ngenes',
           fontsize=FS['small'], color=GRAY, linespacing=1.2)
    return top + rowh * len(TERMS) + .62


def page2(C, data):
    C.header('Figure S6 (continued)', 'What eGenes and mGenes do, and their links to disease GWAS')
    y = TOP
    yi = panel_function(C, X0, y, data['fo_s'], 'I')
    yj = panel_gwas(C, X0 + 5.15, y, data['gw_s'], data['ntraits'], 'J')
    y = max(yi, yj) + .12
    return panel_state_function(C, X0, y, data['fo_s'], data['fo_p'], 'K')


# ===================================================================================================== page 3
def state_label(u):
    """'<code>  <full suggested name>' for a state, never shortened; '<Population> · all cells' for <population>/ALL."""
    return unit_label(u) if u.endswith('/ALL') else f'{short(u)}  {names.at[u, "suggested_name"]}'


def panel_state_table(C, x, y, data, L, rowh=.17, cw=.285):
    C.panel(x, y, L, 'Each state: Mantel–Haenszel OR over the expression deciles of the state')
    t = state_table(data)
    cols = [(f'ov_{f}', f'ovq_{f}', NAME[f]) for f in FACTORS + ['any']]
    cols += [('mk_e', 'mk_e_q', 'eGene'), ('mk_m', 'mk_m_q', 'mGene')]
    cols += [('gw_e', 'gw_e_q', 'eGene'), ('gw_m', 'gw_m_q', 'mGene')]
    xpos = [j + (.4 if j >= 7 else 0) + (.4 if j >= 9 else 0) for j in range(len(cols))]
    top = y + .95
    gx = x + 2.42  # label column: full state names (widest about 2.36 in at 5 pt)
    ax = C.ax(gx, top, cw * (xpos[-1] + 1), rowh * len(t))
    for i, r in enumerate(t.to_dict('records')):
        for (c, qc, _), xj in zip(cols, xpos):
            v = r[c]
            if not np.isfinite(v) or v <= 0:
                ax.add_patch(Rectangle((xj - .5, i - .5), 1, 1, color='#eef1f3', lw=0))
                continue
            ax.add_patch(Rectangle((xj - .5, i - .5), 1, 1, color=CMAP(.5 + np.clip(np.log2(v), -1.5, 1.5) / 3), lw=0))
            q = r.get(qc, np.nan)
            ax.text(xj, i, f'{v:.2f}', ha='center', va='center', fontsize=FS['small'],
                    color='white' if abs(np.log2(v)) > 1 else NAVY, weight='bold' if np.isfinite(q) and q < .05 else 'normal')
    n_states = int((~t.unit.str.endswith('/ALL')).sum())
    ax.axhline(n_states - .5, color=NAVY, lw=.6, xmin=-.02)
    ax.set_xlim(-.5, xpos[-1] + .5)
    ax.set_ylim(len(t) - .5, -.5)
    ax.set_yticks(range(len(t)), [state_label(u) for u in t.unit], fontsize=FS['small'])
    for tl, u in zip(ax.get_yticklabels(), t.unit):
        tl.set_color(lineage_color(u))
    ax.set_xticks(xpos, [lab for *_, lab in cols], fontsize=FS['small'], rotation=45, ha='left', rotation_mode='anchor')
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=2)
    for sp in ax.spines.values():
        sp.set_visible(False)
    for xm, lab in ((3, 'overlap with mGenes of'), (7.9, 'state marker'), (10.3, 'immune GWAS')):
        ax.text(xm, -4.1, lab, ha='center', fontsize=FS['small'] + .5, color=NAVY, weight='bold')
    # counts column
    cx = gx + cw * (xpos[-1] + 1) + .12
    tr = blended_transform_factory(C.fig.transFigure, ax.transData)
    for i, r in enumerate(t.to_dict('records')):
        cnt = ' / '.join(fmt_n(r[k]) if np.isfinite(r[k]) else '–' for k in ('egenes', 'mgenes', 'both'))
        ax.text(cx / C.w, i, cnt, transform=tr, fontsize=FS['small'], color=GRAY, va='center', ha='left')
    ax.text(cx / C.w, -4.1, 'eGenes / mGenes / both', transform=tr, ha='left', fontsize=FS['small'] + .5, color=NAVY,
            weight='bold')
    # key
    kx = gx
    ky = top + rowh * len(t) + .1
    cb = C.ax(kx, ky, 1.0, .07)
    C.fig.colorbar(plt.cm.ScalarMappable(cmap=CMAP, norm=plt.Normalize(-1.5, 1.5)), cax=cb, orientation='horizontal')
    cb.tick_params(labelsize=FS['small'], length=1.5, pad=1)
    for sp in cb.spines.values():
        sp.set_linewidth(.3)
    C.text(kx - .08, ky - .015, 'log2 OR', fontsize=FS['small'], color=GRAY, ha='right')
    C.text(kx + 1.15, ky - .015, 'bold: BH q < 0.05 within the column;  grey: not estimable;  below the line: all cells '
           'of each population', fontsize=FS['small'], color=GRAY)
    return ky + .25


def panel_reproducibility(C, x, y, rr, L, w=1.95, h=1.55):
    C.panel(x, y, L, 'Agreement between cohorts (all cells)')
    d = rr[rr.level.eq('population')].copy()
    d['kind'] = np.where(d.factor.str.startswith('cis-eQTL'), 'cis-eQTL', d.factor)
    order = ['cis-eQTL'] + [f for f in FACTORS if f in set(d.kind)]
    ax = C.ax(x + .42, y + .45, w, h)
    for k, kind in enumerate(order):
        r = d[d.kind.eq(kind)].iloc[0]
        col = COLOR[kind]
        ax.bar(k, r.same_sign, color=col, alpha=.35, width=.65, hatch='////' if kind == 'cis-eQTL' else None,
               edgecolor=col if kind == 'cis-eQTL' else 'none', lw=0)
        if kind != 'cis-eQTL':
            ax.bar(k, r.replicated, color=col, width=.65)
        note = '' if kind == 'cis-eQTL' else f'\n{int(r.pairs)} pairs'
        ax.text(k, r.same_sign + .02, f'{100 * r.same_sign:.0f}%{note}', ha='center', fontsize=FS['small'], color=GRAY,
                linespacing=1.1)
    ax.axhline(.5, color=MUTED, lw=.5, ls='--')
    ax.set_xticks(range(len(order)), ['cis-eQTL*' if k == 'cis-eQTL' else NAME[k].replace(' (', '\n(') for k in order],
                  fontsize=FS['small'])
    ax.set_ylim(0, 1.22)
    ax.set_yticks([0, .25, .5, .75, 1], ['0', '25', '50', '75', '100%'])
    axlabels(ax, yl='share of genes')
    spines(ax)
    lg = C.ax(x + .05, y + .27, 3.0, .12)
    lg.axis('off')
    small_legend(lg, [Patch(color='#c8cfd3', label='same sign'), Patch(color='#5c6f7a', label='same sign, P < 0.05')],
                 loc='upper left', ncol=2)
    C.text(x + .42, y + .45 + h + .22, '*vs published OneK1K eQTL (same donors)',
           fontsize=FS['small'], color=GRAY)
    return y + .45 + h + .45


def panel_celltype_features(C, x, y, fm_p, L, w=.85, rowh=.19, step=1.05):
    C.panel(x, y, L, 'Gene features by cell type (all cells; joint model of E)')
    feats = ['loeuf', 'tf', 'log_ppi_degree', 'tau']
    labs = {'loeuf': 'LOEUF', 'tf': 'transcription factor', 'log_ppi_degree': 'protein partners',
            'tau': 'τ (cell-type specificity)'}
    pops = POPS + ['pooled']
    d = fm_p[fm_p.model.eq('joint')]
    for k, ft in enumerate(feats):
        ax = C.ax(x + .82 + k * step, y + .6, w, rowh * len(pops))
        for i, p in enumerate(pops):
            for o, m, col, dy in (('eGene (all cells)', 's', COLOR['cis-eQTL'], -.15),
                                  ('any factor (population)', 'o', COLOR['any'], .15)):
                r = d[d.population.eq(p) & d.outcome.eq(o) & d.feature.eq(ft)]
                if not len(r):
                    continue
                r = r.iloc[0]
                ax.plot([r.lo, r.hi], [i + dy] * 2, color=col, lw=.55)
                ax.scatter(r.odds_ratio, i + dy, marker=m, s=6, color=col, zorder=3, lw=0)
        ax.set_title(labs[ft], fontsize=FS['small'] + .5, color=NAVY, pad=3)
        forest(ax, len(pops), (.35, 3), [.5, 1, 2], '')
        ax.set_yticks(range(len(pops)), [DISPLAY.get(p, 'pooled') for p in pops] if k == 0 else [''] * len(pops),
                      fontsize=FS['small'])
        if k == 0:
            for t, p in zip(ax.get_yticklabels(), pops):
                if p in LINEAGE:
                    t.set_color(LINEAGE_COLOR[LINEAGE[p]])
    C.text(x + .82 + (3 * step + w) / 2, y + .6 + rowh * len(pops) + .17, 'OR per SD (95% CI)', fontsize=FS['label'],
           color=GRAY, ha='center')
    lg = C.ax(x + .05, y + .27, 3.5, .12)
    lg.axis('off')
    small_legend(lg, [mk('s', COLOR['cis-eQTL'], label='eGenes (all cells)'), mk('o', COLOR['any'], label='mGenes (any factor)')],
                 loc='upper left', ncol=2)
    return y + .6 + rowh * len(pops) + .45


def page3(C, data):
    C.header('Figure S6 (continued)', 'Each state, and the cell-type (all cells) level for reference')
    y = TOP
    y = panel_state_table(C, X0, y, data, 'L') + .15
    ym = panel_reproducibility(C, X0, y, data['rr'], 'M')
    yn = panel_celltype_features(C, X0 + 2.65, y, data['fm_p'], 'N')
    return max(ym, yn)


def main():
    data = load()
    sh = pd.read_table(EQ / 'sharing.tsv')
    ok = pd.read_table(EQ / 'onek1k.tsv')
    pages = []
    for k, (draw, args) in enumerate(((page1, (data, sh, ok)), (page2, (data,)), (page3, (data,))), start=1):
        C = LetterCanvas()
        bottom = draw(C, *args)
        probs = check_page(C)
        print(f'page {k}: bottom {bottom:.2f} in (limit {BOTTOM:.2f}); check_page:', probs if probs else 'clean', flush=True)
        pages.append(C)
    save_pages(pages, 'Figure_S6')
    print('Figure S6 (letter, 3 pages) written', flush=True)


if __name__ == '__main__':
    main()
