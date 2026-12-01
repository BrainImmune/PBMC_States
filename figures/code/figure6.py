"""Figure 5 (formerly 6): within-state expression changes with disease, age, sex and CMV.

usage: figure6.py

Inputs: figure6/results/ (f6_models.py, f6_summary.py). Main panels show the 65 interpretable states
(Plasmablast states had no estimable model); every statistic was computed for all 83 states with a model.
Output: figures/Figure_5.{pdf,png}.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from figures import BASE, DISPLAY, GRAY, LINEAGE, LINEAGE_COLOR, MUTED, NAVY, ORDER, OUT, STUDY_MARK, TEAL, Canvas, clean_term
from figure3 import CM, FEATURES, group_rows, heat, lineage_color, mn, names, short

RES = BASE / 'figure6' / 'results'
FACTORS = ['COVID', 'sepsis', 'SLE', 'asthma', 'COPD', 'HNSCC', 'age', 'sex', 'CMV']
MAIN = ['COVID', 'sepsis', 'SLE', 'age', 'sex', 'CMV']
FLABEL = {'COVID': 'COVID-19', 'sepsis': 'Sepsis', 'SLE': 'SLE', 'asthma': 'Asthma', 'COPD': 'COPD', 'HNSCC': 'HNSCC',
          'age': 'Age', 'sex': 'Female sex', 'CMV': 'CMV+'}
SRC = {'COMBAT2022': 'COMBAT', 'Ren2021': 'Ren', 'Reyes2020': 'Reyes', 'Perez_SLE': 'Perez', 'Cillo2020': 'Cillo',
       'Allen_Sound_Life': 'Sound Life', 'Terekhova2023': 'Terekhova'}
POS, NEG = '#a04b3e', '#287b89'
SEQ = mcolors.LinearSegmentedColormap.from_list('de', ['#ffffff', '#d3ebe7', '#7cc3b8', '#1f8a80', '#0d4f4a', '#08302d'])
SEQ.set_bad('#e9eef0')


def src(s):
    return ' + '.join(SRC.get(x, x) for x in s.split(','))


def spines(ax, keep=('bottom',)):
    for sp in ('top', 'right', 'left', 'bottom'):
        ax.spines[sp].set_visible(sp in keep)
    ax.tick_params(labelsize=6)



class Results:
    def __init__(self):
        self.prim = pd.read_table(RES / 'primary.tsv')
        self.z = np.load(RES / 'primary.npz')
        self.feats = [f for f in FEATURES]
        self.have = set(self.prim.feature)

    def gene_table(self, feat, factor):
        tag = f'{feat}|{factor}'
        if tag + '|genes' not in self.z:
            return None
        return pd.DataFrame({c: self.z[f'{tag}|{c}'] for c in ['logfc', 'se', 'stat', 'p', 'q', 'k']},
                            index=self.z[tag + '|genes'])


def single(feat, factor, source):
    g, s = feat.split('/')
    m = np.load(RES / 'models' / f'{g}.npz')
    host = factor in ('age', 'sex', 'CMV')
    term = {'age': 'age_per_decade', 'sex': 'female', 'CMV': 'cmv_positive'}.get(factor, 'case')
    tag = f'{s}|{"host" if host else factor}|{source}|{term}'
    if tag + '|genes' not in m:
        return None
    d = pd.DataFrame({k: m[f'{tag}|{k}'] for k in ['logfc', 'se', 't', 'p']}, index=m['genes'][m[tag + '|genes']])
    o = np.argsort(d.p.to_numpy())
    q = np.minimum.accumulate((d.p.to_numpy()[o] * len(d) / np.arange(1, len(d) + 1))[::-1])[::-1]
    d['q'] = 0.
    d.iloc[o, d.columns.get_loc('q')] = np.minimum(q, 1)
    return d


# ------------------------------------------------------------------------------------------- panel A
def panel_overview(C, x, y, R):
    C.panel(x, y, 'A', 'Genes that change within each state')
    C.text(x, y + .42, 'Genes at BH q < 0.05 in the donor × state pseudobulk model of that state; bold rows: all cells of the\n'
           'population (usual cell-type analysis). • = combined over two studies or several cohorts (random effects).',
           fontsize=6.8, color=GRAY)
    P = R.prim.set_index(['feature', 'factor'])
    feats = []
    for g in ORDER:
        own = [f for f in R.feats if f.split('/')[0] == g]
        if own:
            feats += [f'{g}/ALL'] + own
    M = np.full((len(feats), len(FACTORS)), np.nan)
    comb = np.zeros_like(M, bool)
    for i, f in enumerate(feats):
        for j, fa in enumerate(FACTORS):
            if (f, fa) in P.index:
                r = P.loc[(f, fa)]
                M[i, j] = r.de
                comb[i, j] = r.kind == 'combined'
    rh, cw = .142, .41
    x0, y0 = x + 2.65, y + 2.0
    ax = C.ax(x0, y0, cw * len(FACTORS), rh * len(feats))
    im = ax.imshow(np.ma.masked_invalid(np.log10(1 + M)), cmap=SEQ, vmin=0, vmax=np.log10(1 + 5000), aspect='auto',
                   interpolation='nearest')
    ax.set_xticks(np.arange(-.5, len(FACTORS)), minor=True)
    ax.set_yticks(np.arange(-.5, len(feats)), minor=True)
    ax.grid(which='minor', lw=.4, color='white')
    ax.tick_params(which='both', length=0, pad=2)
    for sp in ax.spines.values():
        sp.set_visible(False)
    yy, xx = np.where(comb)
    ax.scatter(xx, yy, s=2.2, c='white', lw=0, zorder=3)
    group_rows(ax, feats)
    ax.axvline(5.5, color='white', lw=3)
    ax.set_yticks(range(len(feats)), [f'{DISPLAY[f.split("/")[0]]} · all cells' if f.endswith('/ALL') else short(f, 30)
                                      for f in feats], fontsize=5.2)
    for tl, f in zip(ax.get_yticklabels(), feats):
        tl.set_color(lineage_color(f))
        if f.endswith('/ALL'):
            tl.set_weight('bold')
    ax.set_xticks([])
    srcs = R.prim.groupby('factor').sources.agg(lambda s: sorted(set(','.join(s).split(','))))
    for j, fa in enumerate(FACTORS):
        ss = srcs.get(fa, [])
        sub = (f'{len(ss)} cohorts' if fa in ('age', 'sex') else ' + '.join(SRC.get(s, s) for s in ss))
        C.text(x0 + cw * (j + .5), y0 - .1, FLABEL[fa], fontsize=6.4, color=NAVY, weight='bold', rotation=55,
               ha='left', va='bottom', rotation_mode='anchor')
        C.text(x0 + cw * (j + .5) + .1, y0 - .1 + .07, sub, fontsize=5.2, color=GRAY, rotation=55, ha='left', va='bottom',
               rotation_mode='anchor')
    C.text(x0 + cw * 3, y + .9, 'within-study disease vs healthy', fontsize=6.2, color=GRAY, ha='center')
    C.text(x0 + cw * 7.5, y + .9, 'healthy donors', fontsize=6.2, color=GRAY, ha='center')
    yb = y0 + rh * len(feats) + .3
    cb = C.ax(x0, yb, 1.6, .09)
    bar = plt.colorbar(im, cax=cb, orientation='horizontal', ticks=np.log10(1 + np.array([0, 10, 100, 1000, 5000])))
    bar.ax.set_xticklabels(['0', '10', '100', '1,000', '≥5,000'], fontsize=5.8)
    cb.set_title('genes at q < 0.05', fontsize=6.2, color=GRAY, pad=2)
    sw = C.ax(x0 + 2.0, yb - .02, .14, .14)
    sw.set_facecolor('#e9eef0')
    sw.set_xticks([])
    sw.set_yticks([])
    for sp_ in sw.spines.values():
        sp_.set_visible(False)
    C.text(x0 + 2.2, yb - .02, 'not estimable (too few\ndonors with the state)', fontsize=5.8, color=GRAY)
    tot = R.prim[R.prim.feature.isin(R.feats) & R.prim.factor.isin(FACTORS)]
    est = tot.groupby('factor').size()
    with_de = tot[tot.de > 0].groupby('factor').size()
    line = '; '.join(f'{FLABEL[f]} {with_de.get(f, 0)}/{est.get(f, 0)}' for f in FACTORS)
    C.text(x, yb + .42, f'States with ≥ 1 gene at q < 0.05 / states estimable:\n{line}.', fontsize=6, color=GRAY, wrap=True)
    return yb + .85


# ------------------------------------------------------------------------------------------- panel B
def strip_genes(ax, rows, lo, hi):
    """rows: list of (gene, values, significant, colors)."""
    rng = np.random.default_rng(1)
    for i, (gene, v, s, col) in enumerate(rows):
        jit = rng.uniform(-.22, .22, len(v))
        v = np.clip(v, lo, hi)
        ax.scatter(v[s], i + jit[s], s=6, c=col[s], lw=0, alpha=.9)
        ax.scatter(v[~s], i + jit[~s], s=6, facecolors='none', edgecolors=col[~s], lw=.45, alpha=.9)
    ax.axvline(0, color=MUTED, lw=.6, ls=(0, (3, 2)))
    ax.set_ylim(len(rows) - .5, -.5)
    ax.set_xlim(lo, hi)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=6, style='italic')
    spines(ax, ('bottom',))
    ax.tick_params(axis='y', length=0)


def panel_controls(C, x, y, R):
    C.panel(x, y, 'B', 'Known sex-chromosome and interferon genes are recovered')
    C.text(x, y + .42, 'Each dot is one of the 65 states (filled: q < 0.05; colour: lineage). Numbers: states at q < 0.05 in the '
           'expected direction / states where the gene was tested.\nThe interferon response is uniform in SLE and weaker, '
           'more variable in COVID-19 (cases sampled at different stages).', fontsize=6.8, color=GRAY)
    ctl = pd.read_table(RES / 'controls.tsv')
    ctl = ctl[ctl.feature.isin(R.feats)]
    blocks = [('sex', ['XIST', 'TSIX', 'RPS4Y1', 'DDX3Y', 'KDM5D', 'UTY', 'EIF1AY', 'USP9Y', 'ZFY'], (-10, 10),
               'Female vs male · 6 healthy cohorts', 'log2 FC'),
              ('SLE', ['IFI27', 'IFI44L', 'RSAD2', 'ISG15', 'MX1', 'IFI6', 'IFIT3', 'OAS1', 'SIGLEC1'], (-1.5, 6),
               'SLE vs healthy · Perez', 'log2 FC'),
              ('COVID', ['IFI27', 'IFI44L', 'RSAD2', 'ISG15', 'MX1', 'IFI6', 'IFIT3', 'OAS1', 'SIGLEC1'], (-1.5, 6),
               'COVID-19 vs healthy · COMBAT + Ren', 'log2 FC')]
    for k, (factor, genes, (lo, hi), title, xl) in enumerate(blocks):
        xx = x + .55 + k * 3.3
        ax = C.ax(xx, y + 1.2, 2.15, .21 * len(genes))
        rows, counts = [], []
        for gn in genes:
            d = ctl[ctl.factor.eq(factor) & ctl.gene.eq(gn)]
            col = np.array([lineage_color(f) for f in d.feature])
            sig = d.q.to_numpy() < .05
            rows.append((gn, d.logfc.to_numpy(), sig, col))
            expect = -1 if (factor == 'sex' and gn not in ('XIST', 'TSIX')) else 1
            counts.append(f'{int((sig & (np.sign(d.logfc.to_numpy()) == expect)).sum())}/{len(d)}')
        strip_genes(ax, rows, lo, hi)
        ax.set_title(title, fontsize=6.6, color=NAVY, loc='left', weight='bold')
        ax.set_xlabel(xl, fontsize=6.2, color=GRAY, labelpad=1)
        for i, c in enumerate(counts):
            C.text(xx + 2.2, y + 1.2 + .21 * (i + .5) - .06, c, fontsize=5.8, color=GRAY)
    return y + 1.2 + .21 * 9 + .45


# ------------------------------------------------------------------------------------------- panel C
PAIRS = [('COVID', 'COMBAT2022', 'Ren2021'), ('COVID', 'Ren2021', 'COMBAT2022'), ('sepsis', 'COMBAT2022', 'Reyes2020'),
         ('sepsis', 'Reyes2020', 'COMBAT2022')]
COHORTS = {'age': ['OneK1K', 'CIMA', 'Allen_Sound_Life', 'Perez_SLE', 'Terekhova2023'],
           'sex': ['OneK1K', 'CIMA', 'AIDA', 'Allen_Sound_Life', 'Perez_SLE', 'Terekhova2023']}
SHORT_COHORT = {'OneK1K': 'OneK1K', 'CIMA': 'CIMA', 'AIDA': 'AIDA', 'Allen_Sound_Life': 'Sound Life', 'Perez_SLE': 'Perez',
                'Terekhova2023': 'Terekhova'}


def example_scatter(ax, a, b, label_genes, title, xl, yl, lim):
    from scipy.stats import spearmanr
    shared = a.index.intersection(b.index)
    A, B = a.loc[shared], b.loc[shared]
    both = (A.q < .05) & (B.q < .05)
    either = ((A.q < .05) | (B.q < .05)) & ~both
    ax.scatter(A.logfc[~both & ~either], B.logfc[~both & ~either], s=1.5, c='#d5dde1', lw=0, rasterized=True)
    ax.scatter(A.logfc[either], B.logfc[either], s=2, c='#9aa5ab', lw=0, rasterized=True)
    same = both & (np.sign(A.logfc) == np.sign(B.logfc))
    ax.scatter(A.logfc[same], B.logfc[same], s=3, c=TEAL, lw=0)
    ax.scatter(A.logfc[both & ~same], B.logfc[both & ~same], s=3, c='#c0392b', lw=0)
    for gname in label_genes:
        if gname in shared:
            ax.annotate(gname, (A.at[gname, 'logfc'], B.at[gname, 'logfc']), fontsize=5.4, color=NAVY, style='italic',
                        xytext=(2, 2), textcoords='offset points')
    ax.axhline(0, color=MUTED, lw=.5)
    ax.axvline(0, color=MUTED, lw=.5)
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ax.plot(lim, lim, color=MUTED, lw=.5, ls=(0, (3, 2)))
    sel = both | either
    rho = spearmanr(A.logfc[sel], B.logfc[sel])[0]
    ax.set_title(title, fontsize=6.4, color=NAVY, loc='left', weight='bold')
    ax.text(.03, .97, f'q < 0.05 in both: {int(both.sum())} genes,\n{100 * same.sum() / max(both.sum(), 1):.0f}% same sign\n'
            f'ρ (q < 0.05 in either) = {rho:.2f}', transform=ax.transAxes, fontsize=5.4, color=GRAY, va='top')
    ax.set_xlabel(xl, fontsize=6, color=GRAY, labelpad=1)
    ax.set_ylabel(yl, fontsize=6, color=GRAY, labelpad=1)
    spines(ax, ('left', 'bottom'))


def cohort_matrix(C, x, y, rep, factor, title):
    cohorts = COHORTS[factor]
    d = rep[rep.factor.eq(factor)].groupby(['discovery', 'replication']).same_sign.median().unstack()
    M = d.reindex(index=cohorts, columns=cohorts).to_numpy()
    cs = .29
    ax = C.ax(x, y, cs * len(cohorts), cs * len(cohorts))
    heat(ax, M - .5, vmax=.5)
    for (i, j), v in np.ndenumerate(M):
        if np.isfinite(v):
            ax.text(j, i, f'{v:.2f}'.lstrip('0'), ha='center', va='center', fontsize=5.2,
                    color='white' if abs(v - .5) > .32 else NAVY)
    labels = [SHORT_COHORT[c] for c in cohorts]
    ax.set_yticks(range(len(cohorts)), labels, fontsize=5.6)
    ax.set_xticks(range(len(cohorts)), labels, fontsize=5.6, rotation=45, ha='right')
    ax.set_title(title, fontsize=6.6, color=NAVY, loc='left', weight='bold')
    return ax


def panel_replication(C, x, y, R):
    C.panel(x, y, 'C', 'Disease and sex effects replicate; age effects depend on the cohort')
    C.text(x, y + .42, 'Share of the genes at q < 0.05 in one study (row / left) with the same sign in the other (column / right), '
           'median over states with ≥ 20 such genes; 0.5 = chance.', fontsize=6.8, color=GRAY)
    rep = pd.read_table(RES / 'replication.tsv')
    rep = rep[rep.feature.isin(R.feats) & rep.discovery_de.ge(20)]
    ax = C.ax(x + .45, y + 1.05, 1.75, 1.95)
    rng = np.random.default_rng(2)
    xs, labels, pos = [], [], 0
    for k, (fa, a, b) in enumerate(PAIRS):
        if k and PAIRS[k - 1][0] != fa:
            pos += .6
        d = rep[rep.factor.eq(fa) & rep.discovery.eq(a) & rep.replication.eq(b)]
        ax.scatter(pos + rng.uniform(-.18, .18, len(d)), d.same_sign, s=7, c=[lineage_color(f) for f in d.feature], lw=0,
                   alpha=.85)
        if len(d):
            ax.plot([pos - .28, pos + .28], [d.same_sign.median()] * 2, color=NAVY, lw=1.4)
            ax.text(pos, .02, f'n={len(d)}', fontsize=4.9, color=GRAY, ha='center', va='bottom')
        xs.append(pos)
        labels.append(f'{SRC.get(a, a)}→{SRC.get(b, b)}')
        pos += 1
    ax.axhline(.5, color=MUTED, lw=.6, ls=(0, (3, 2)))
    ax.set_xticks(xs, labels, rotation=45, ha='right', fontsize=5.6)
    ax.set_ylim(0, 1.02)
    ax.set_xlim(-.6, pos - .4)
    ax.set_ylabel('same sign in the other study', fontsize=6.2, color=GRAY)
    spines(ax, ('left', 'bottom'))
    for k in range(0, len(PAIRS), 2):
        ax.text((xs[k] + xs[k + 1]) / 2, 1.05, FLABEL[PAIRS[k][0]], fontsize=6.2, color=NAVY, weight='bold', ha='center')
    cohort_matrix(C, x + 3.05, y + 1.2, rep, 'age', 'Age · healthy cohorts')
    cohort_matrix(C, x + 5.15, y + 1.2, rep, 'sex', 'Female sex · healthy cohorts')
    a = single('CD14_Mono/S1', 'COVID', 'COMBAT2022')
    b = single('CD14_Mono/S1', 'COVID', 'Ren2021')
    s1 = C.ax(x + 7.6, y + 1.05, 1.95, 1.95)
    example_scatter(s1, a, b, ['NFKBIA', 'ID2', 'NAMPT', 'PIM3', 'ZNF217', 'CACNA2D3', 'GIMAP8'],
                    f'COVID-19 · {short("CD14_Mono/S1")}', 'log2 FC, COMBAT', 'log2 FC, Ren', (-4, 4))
    C.text(x + 3.05, y + 3.35, 'Age: OneK1K agrees with no other cohort and CIMA only weakly, so cohorts are combined by random\n'
           'effects; the thymic-output genes in H agree in every cohort where tested.', fontsize=5.8, color=GRAY)
    return y + 3.8


# ------------------------------------------------------------------------------------------- panel D
# A state is compared with its sibling states (the other states of its population), never with all cells, which mix
# the states (f6_siblings.py).
SVP = [('sibling_q05', 'also in a sibling state (q < 0.05)', TEAL), ('sibling_nominal', 'in a sibling at P < 0.05 only', '#8fcfc6'),
       ('state_specific', 'in no sibling state', '#d07a2e'), ('opposite', 'opposite in a sibling state', '#8e2c48'),
       ('no_sibling', 'no sibling state tested', '#e3e8ea')]


def stacked(ax, agg, cats, total_col):
    for i, fa in enumerate(agg.index):
        left = 0
        r = agg.loc[fa]
        for c, _, colr in cats:
            w = r[c] / max(r[total_col], 1)
            ax.barh(i, w, left=left, color=colr, height=.62)
            left += w
    ax.set_yticks(range(len(agg)), [FLABEL[f] for f in agg.index], fontsize=6.2)
    ax.set_ylim(len(agg) - .5, -.5)
    ax.set_xlim(0, 1)
    spines(ax, ('bottom',))
    ax.tick_params(axis='y', length=0)


def forest_example(C, x, y, R, feat, factor, gene, w=1.75):
    """The state and its sibling states (the other states of the population); all cells are not shown."""
    g = feat.split('/')[0]
    vals = []
    for f in [f for f in R.feats if f.split('/')[0] == g]:
        d = R.gene_table(f, factor)
        if d is not None and gene in d.index:
            vals.append((f, d.at[gene, 'logfc'], d.at[gene, 'se'], d.at[gene, 'q']))
    n = len(vals)
    ax = C.ax(x, y, w, .2 * n)
    for i, (f, e, se, q) in enumerate(vals):
        colr = lineage_color(f)
        ax.plot([e - 1.96 * se, e + 1.96 * se], [i, i], color=colr, lw=1.1 if f == feat else .7)
        ax.scatter(e, i, s=15 if f == feat else 12, marker='o', facecolors=colr if q < .05 else 'white', edgecolors=colr,
                   lw=.8, zorder=3)
    ax.axvline(0, color=MUTED, lw=.6, ls=(0, (3, 2)))
    ax.set_yticks(range(n), [f.split('/')[1] for f, *_ in vals], fontsize=5.8)
    for tl, (f, *_) in zip(ax.get_yticklabels(), vals):
        tl.set_weight('bold' if f == feat else 'normal')
    ax.set_ylim(n - .5, -.5)
    spines(ax, ('bottom',))
    ax.tick_params(axis='y', length=0)
    ax.set_xlabel('log2 FC (95% CI)', fontsize=5.8, color=GRAY, labelpad=1)
    ax.set_title(f'{gene} · {FLABEL[factor]} · {DISPLAY[g]}', fontsize=6.1, color=NAVY, loc='left', weight='bold',
                 style='normal')
    return .2 * n


def pick_examples(R):
    sp = pd.read_csv(RES / 'state_specific_genes.tsv.gz', sep='\t')
    sp = sp[sp.feature.isin(R.feats) & sp.factor.isin(MAIN) & sp.kind.eq('state-specific')]
    sp['z'] = (sp.logfc / sp.se).abs()
    # visibly flat, well-measured sibling states
    c = sp[sp.logfc.abs().ge(.5) & sp.best_sibling_p.gt(.2) & (sp.max_abs_sibling_logfc < .3 * sp.logfc.abs())
           & (sp.max_sibling_se < 1.5 * sp.se) & sp.siblings_tested.ge(2)]
    picks = []
    for factors in (['COVID', 'SLE', 'sepsis'], ['CMV', 'age', 'sex']):
        d = c[c.factor.isin(factors) & ~c.feature.isin([p_[0] for p_ in picks])]
        if len(d):
            r = d.sort_values('z', ascending=False).iloc[0]
            picks.append((r.feature, r.factor, r.gene))
    return picks


def panel_state_only(C, x, y, R):
    C.panel(x, y, 'D', 'Associations specific to one state')
    C.text(x, y + .42, 'Each state is compared with its sibling states (the other states of its population), not with all '
           'cells, which mix the states.\nLeft: genes at q < 0.05 within a state, by what its sibling states show. Middle: per '
           'state, the share of its genes seen in no sibling state.', fontsize=6.8, color=GRAY)
    sv = pd.read_table(RES / 'state_vs_siblings.tsv')
    sv = sv[sv.feature.isin(R.feats) & sv.factor.isin(MAIN)]
    agg = sv.groupby('factor')[['de'] + [c for c, *_ in SVP]].sum().reindex(MAIN)
    ax = C.ax(x + .85, y + 1.3, 1.9, 1.75)
    stacked(ax, agg, SVP, 'de')
    for i, fa in enumerate(MAIN):
        r = agg.loc[fa]
        frac = (r.state_specific + r.opposite) / max(r.de - r.no_sibling, 1)
        ax.text(1.02, i, f'{int(r.de):,}\n{100 * frac:.0f}% state-specific', fontsize=5.1, color=GRAY, va='center')
    ax.set_xlabel('share of state-level genes', fontsize=6, color=GRAY)
    ax.legend(handles=[Patch(color=colr, label=lab) for _, lab, colr in SVP], fontsize=5.4, frameon=False, loc='upper left',
              bbox_to_anchor=(-.45, -.22), ncol=2, handlelength=1, columnspacing=.8)
    bx = C.ax(x + 4.15, y + 1.3, 1.3, 1.75)
    rng = np.random.default_rng(6)
    for i, fa in enumerate(MAIN):
        v = sv[sv.factor.eq(fa) & (sv.de - sv.no_sibling).ge(20)].not_seen_in_any_sibling.dropna()
        if not len(v):
            continue
        bx.scatter(v, i + rng.uniform(-.2, .2, len(v)), s=6, color=GRAY, alpha=.7, lw=0)
        bx.plot([v.median()] * 2, [i - .3, i + .3], color=NAVY, lw=1.6)
        bx.text(1.02, i, f'{100 * v.median():.0f}%', fontsize=5.1, color=GRAY, va='center', transform=bx.get_yaxis_transform())
    bx.set_yticks(range(len(MAIN)), [])
    bx.set_ylim(len(MAIN) - .5, -.5)
    bx.set_xlim(-.02, 1)
    spines(bx, ('bottom',))
    bx.tick_params(axis='y', length=0)
    bx.set_xlabel('per state: share seen\nin no sibling state', fontsize=6, color=GRAY)
    hmax = 0
    for k, (feat, factor, gene) in enumerate(pick_examples(R)[:2]):
        hmax = max(hmax, forest_example(C, x + 6.55 + k * 1.95, y + 1.3, R, feat, factor, gene, w=1.4))
    C.text(x + 6.05, y + 1.3 + hmax + .45, 'Examples: the state (bold) and its sibling states;\nfilled = q < 0.05.',
           fontsize=5.6, color=GRAY)
    yt = y + 1.3 + max(1.75 + 1.15, hmax + .95)
    return class_dotplot(C, x, yt)


CLASSES = [('shared', 'seen in a sibling'), ('state-specific', 'state-specific')]


def class_dotplot(C, x, y, per_cell=2, max_rows=26):
    """Functions of the state-level genes also found in a sibling state and of the state-specific genes."""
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
    C.text(x, y, 'What the genes do: over-representation of GO BP and Hallmark (H) among the state-level genes also found '
           'in a sibling state (q < 0.05, same sign) or in no sibling state (state-specific)', fontsize=6.6, color=NAVY,
           weight='bold')
    C.text(x, y + .2, 'Genes pooled over the 65 states by factor and direction (sibling states: the other states of the population); universe = genes tested in those states; '
           'top 2 non-overlapping terms per column and direction.', fontsize=6, color=GRAY)
    rh, cw = .165, .36
    x0, y0 = x + 2.75, y + 1.15
    ax = C.ax(x0, y0, cw * len(cols), rh * len(rows))
    for i, name in enumerate(rows):
        for j, (fa, c) in enumerate(cols):
            d = ora[ora.set.eq(name) & ora.factor.eq(fa) & ora['class'].eq(c)]
            if not len(d):
                continue
            r = d.sort_values('p').iloc[0]
            ax.scatter(j, i, s=4 + 5.5 * min(-np.log10(r.q), 10), color=POS if r.direction == 'up' else NEG, lw=0, alpha=.9)
    for j in range(1, len(MAIN)):
        ax.axvline(2 * j - .5, color='#d5dde1', lw=.7)
    for i in range(len(rows)):
        ax.axhline(i, color='#f0f3f4', lw=.4, zorder=0)
    ax.set_xlim(-.5, len(cols) - .5)
    ax.set_ylim(len(rows) - .5, -.5)
    ax.set_yticks(range(len(rows)), [term(n_, 46) for n_ in rows], fontsize=5.6)
    ax.set_xticks(range(len(cols)), [lab for _ in MAIN for _, lab in CLASSES], rotation=50, ha='right', fontsize=5.6)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_color('#d5dde1')
    for j, fa in enumerate(MAIN):
        ax.text(2 * j + .5, -1.0, FLABEL[fa], ha='center', va='bottom', fontsize=6.2, color=NAVY, weight='bold', clip_on=False)
    # where the hit genes of each term come from: lineage composition of the hit (state, gene) pairs
    src = pd.read_table(RES / 'class_ora_sources.tsv')
    src = src[src.factor.isin(MAIN)].assign(lineage=lambda d: d.population.map(LINEAGE))
    lineages = list(LINEAGE_COLOR)
    bw, gap = .5, .12
    bx0 = x0 + cw * len(cols) + .25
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
                bx.plot([.1, .9], [i, i], color='#e3e9ec', lw=.6)
        bx.set_xlim(0, 1)
        bx.set_ylim(len(rows) - .5, -.5)
        bx.axis('off')
        bx.text(.5, -.9, lab, ha='center', va='bottom', fontsize=5.6, color=GRAY, clip_on=False)
    C.text(bx0 + bw + gap / 2, y0 - .42, 'hit genes by lineage', fontsize=6.0, color=NAVY, weight='bold', ha='center')
    lx = bx0 + 2 * bw + gap + .3
    for k, (lab, colr) in enumerate((('up', POS), ('down', NEG))):
        lg = C.ax(lx, y0 + .05 + .2 * k, .12, .12)
        lg.scatter(0, 0, s=30, color=colr, lw=0)
        lg.axis('off')
        C.text(lx + .18, y0 + .03 + .2 * k, f'genes {lab}', fontsize=5.8, color=GRAY)
    for k, qv in enumerate((2, 5, 10)):
        lg = C.ax(lx, y0 + .6 + .22 * k, .12, .12)
        lg.scatter(0, 0, s=4 + 5.5 * qv, color='#9aa5ab', lw=0)
        lg.axis('off')
        C.text(lx + .18, y0 + .58 + .22 * k, f'q = 1e−{qv}' + (' or less' if qv == 10 else ''), fontsize=5.8, color=GRAY)
    for k, lin in enumerate(lineages):
        lg = C.ax(lx, y0 + 1.45 + .19 * k, .14, .09)
        lg.barh(0, 1, color=LINEAGE_COLOR[lin], height=1)
        lg.set_xlim(0, 1)
        lg.axis('off')
        C.text(lx + .2, y0 + 1.42 + .19 * k, lin if lin != 'Myeloid' else 'myeloid', fontsize=5.8, color=GRAY)
    C.text(x, y0 + rh * len(rows) + .62, 'Genes also found in a sibling state carry the known programs (interferon, TNFα/NF-κB, IL2–STAT5, cytotoxicity); state-specific genes are dominated by translation\n(down) and oxidative phosphorylation, MYC and mTORC1 targets (up), programs that also follow cell quality and the ribosomal / long-transcript axis of states.\nBars: share of the hit (state, gene) pairs from T, NK, B and myeloid states, over the factors and directions in which the term is enriched.', fontsize=5.8, color=GRAY)
    return y0 + rh * len(rows) + 1.15



# ------------------------------------------------------------------------------------------- panel E
def panel_sharing(C, x, y, R):
    C.panel(x, y, 'E', 'Changes are shared within a population')
    C.text(x, y + .42, 'Spearman correlation of the effects (all tested genes) between two\nstates of the same population or of '
           'different populations.', fontsize=6.8, color=GRAY)
    sh = pd.read_table(RES / 'sharing.tsv')
    sh = sh[sh.a.isin(R.feats) & sh.b.isin(R.feats)]
    ax = C.ax(x + .45, y + 1.25, 4.6, 1.6)
    for k, fa in enumerate(MAIN):
        for j, same in enumerate([True, False]):
            v = sh[sh.factor.eq(fa) & sh.same_population.eq(same)].rho.dropna().to_numpy()
            if not len(v):
                continue
            bp = ax.boxplot(v, positions=[k + (j - .5) * .36], widths=.3, showfliers=False, patch_artist=True,
                            medianprops=dict(color='white' if same else NAVY, lw=1.1),
                            whiskerprops=dict(color=GRAY, lw=.6), capprops=dict(color=GRAY, lw=.6))
            bp['boxes'][0].set(facecolor=TEAL if same else '#d3ebe7', edgecolor=TEAL, lw=.6)
    ax.axhline(0, color=MUTED, lw=.6, ls=(0, (3, 2)))
    ax.set_xticks(range(len(MAIN)), [FLABEL[f] for f in MAIN], fontsize=6.2)
    ax.set_ylim(-.3, 1)
    ax.set_ylabel('correlation', fontsize=6.2, color=GRAY)
    spines(ax, ('left', 'bottom'))
    ax.legend(handles=[Patch(facecolor=TEAL, edgecolor=TEAL, label='same population'),
                       Patch(facecolor='#d3ebe7', edgecolor=TEAL, label='different populations')],
              fontsize=5.8, frameon=False, loc='lower left', bbox_to_anchor=(0, 1.0), ncol=2)
    return y + 1.25 + 1.6 + .45


# ------------------------------------------------------------------------------------------- panel E
GO_GMT = Path('/public/slst/home/wangwl1/SampleClustering_20261111/global_astro_20261118_v1/go_bp.gmt')
HALL_GMT = Path('/public/slst/home/wangwl1/SampleClustering_20261111/local_astrocyte_leiden_20261112/'
                'region_cluster_module_diagnosis_v1/human_hallmark.gmt')
_MEM = {}


def members():
    if not _MEM:
        for path in (GO_GMT, HALL_GMT):
            for line in path.read_text().splitlines():
                f = line.split('\t')
                _MEM[f[0]] = set(f[2:])
    return _MEM


def rp_proxy(name):
    """GO terms named after something else but carried by the 41 ribosomal-protein genes (e.g. syncytium formation)."""
    m = members().get(name, set())
    rp = sum(bool(re.match(r'^RP[LS]\d', g)) for g in m)
    return (rp >= 20 or rp / max(len(m), 1) >= .2) and 'TRANSLATION' not in name and 'RIBOSOM' not in name


def redundant(name, kept, cut=.4):
    m = members().get(name, set())
    base_ = clean_term(name, 200).replace('Hallmark: ', '').lower()
    return any(len(m & members().get(k, set())) / max(min(len(m), len(members().get(k, set()))), 1) >= cut
               or clean_term(k, 200).replace('Hallmark: ', '').lower() == base_ for k in kept)


def term(name, width=44):
    return clean_term(name, width).replace('Hallmark: ', '') + (' (H)' if name.startswith('HALLMARK_') else '')




def panel_pathways(C, x, y, R, per_factor=4):
    """Function x state: camera t of every state for the programs that change in the most states, per factor."""
    C.panel(x, y, 'F', 'Which states change which functions (camera, a GSEA-type test)')
    C.text(x, y + .42, 'Competitive, rank-based camera test of each state on all its tested genes (allows for inter-gene '
           'correlation). Rows: for each factor, the 4 programs that change in\nthe most states (GO BP and Hallmark (H); terms '
           'carried only by ribosomal-protein genes dropped, overlapping terms merged). Colour: camera t where q < 0.05.',
           fontsize=6.8, color=GRAY)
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
    rh, cw = .19, .12
    x0, y0 = x + 2.95, y + 1.45
    ax = C.ax(x0, y0, cw * len(feats), rh * len(rows))
    ax.imshow(np.where(avail[..., None], mcolors.to_rgb('#f2f5f6'), mcolors.to_rgb('#d9e0e3')), aspect='auto',
              interpolation='nearest')
    cmap = CM.copy()
    cmap.set_bad((0, 0, 0, 0))
    vmax = 6
    im = ax.imshow(np.ma.masked_invalid(M), cmap=cmap, vmin=-vmax, vmax=vmax, aspect='auto', interpolation='nearest')
    ax.set_xticks(np.arange(-.5, len(feats)), minor=True)
    ax.set_yticks(np.arange(-.5, len(rows)), minor=True)
    ax.grid(which='minor', lw=.3, color='white')
    ax.tick_params(which='both', length=0, pad=2)
    for sp_ in ax.spines.values():
        sp_.set_visible(False)
    pops = [f.split('/')[0] for f in feats]
    for j in range(1, len(feats)):
        if pops[j] != pops[j - 1]:
            ax.axvline(j - .5, color='white', lw=1.6)
    for i in range(1, len(rows)):
        if rows[i][0] != rows[i - 1][0]:
            ax.axhline(i - .5, color='white', lw=2.4)
    ax.set_yticks(range(len(rows)), [term(name, 40) for _, name, _, _ in rows], fontsize=5.7)
    ax.set_xticks(range(len(feats)), [short(f) for f in feats], rotation=90, fontsize=4.7)
    for tl, f in zip(ax.get_xticklabels(), feats):
        tl.set_color(lineage_color(f))
    for k, fa in enumerate(MAIN):
        ix = [i for i, r in enumerate(rows) if r[0] == fa]
        if ix:
            C.text(x, y0 + rh * (np.mean(ix) + .5) - .06, FLABEL[fa], fontsize=6.6, color=NAVY, weight='bold')
    xr = x0 + cw * len(feats) + .07
    C.text(xr, y0 - .2, 'states\nup / down', fontsize=5.2, color=GRAY)
    for i, (fa, _, u, d_) in enumerate(rows):
        C.text(xr, y0 + rh * (i + .5) - .055, f'{u}/{d_}', fontsize=5.4, color=POS if u > d_ else NEG)
    yb = y0 + rh * len(rows) + .75
    cb = C.ax(x0, yb, 1.4, .08)
    plt.colorbar(im, cax=cb, orientation='horizontal', ticks=[-vmax, 0, vmax]).ax.tick_params(labelsize=5.8)
    cb.set_title('camera t (q < 0.05; saturates at ±6)', fontsize=6, color=GRAY, pad=2)
    for k, (colr, lab) in enumerate((('#f2f5f6', 'tested, q ≥ 0.05'), ('#d9e0e3', 'no model for that factor'))):
        sw = C.ax(x0 + 2.0 + k * 1.75, yb - .03, .14, .14)
        sw.set_facecolor(colr)
        sw.set_xticks([])
        sw.set_yticks([])
        for sp_ in sw.spines.values():
            sp_.set_color('#c9d1d5')
        C.text(x0 + 2.2 + k * 1.75, yb - .04, lab, fontsize=5.8, color=GRAY)
    return yb + .45


# ------------------------------------------------------------------------------------------- panel F
def gene_heat(C, x, y, R, feats, factor, genes, title, vmax, w=None):
    rows = []
    for f in feats:
        d = R.gene_table(f, factor)
        rows.append(d)
    M = np.full((len(genes), len(feats)), np.nan)
    S = np.zeros_like(M, bool)
    for j, d in enumerate(rows):
        if d is None:
            continue
        for i, gname in enumerate(genes):
            if gname in d.index:
                M[i, j] = d.at[gname, 'logfc']
                S[i, j] = d.at[gname, 'q'] < .05
    cw = w or .3
    ax = C.ax(x, y, cw * len(feats), .19 * len(genes))
    heat(ax, M, vmax=vmax)
    yy, xx = np.where(S)
    ax.scatter(xx, yy, s=3, c='#132c37', lw=0, zorder=3)
    ax.set_yticks(range(len(genes)), genes, fontsize=5.8, style='italic')
    ax.set_xticks(range(len(feats)), [short(f) for f in feats], rotation=50, ha='right', fontsize=5.6)
    for tl, f in zip(ax.get_xticklabels(), feats):
        tl.set_color(lineage_color(f))
    ax.set_title(title, fontsize=6.6, color=NAVY, loc='left', weight='bold')
    return ax


def tested_genes(R, feats, factor, candidates, min_share=.5, k=12):
    tabs = [R.gene_table(f, factor) for f in feats]
    tabs = [t for t in tabs if t is not None]
    keep = [gn for gn in candidates if np.mean([gn in t.index for t in tabs]) >= min_share]
    return keep[:k]


def panel_examples(C, x, y, R):
    C.panel(x, y, 'H', 'Examples: thymic output, CMV and sepsis')
    C.text(x, y + .42, 'Log2 fold change (per decade for age); dots: q < 0.05. Age: each healthy cohort (open symbols) and the '
           'random-effects estimate (diamond, 95% interval).', fontsize=6.8, color=GRAY)
    # F1: thymic-output (recent thymic emigrant) and classic blood age genes, cohort by cohort.
    feat = 'CD4_Naive/S3'
    cohorts = ['OneK1K', 'CIMA', 'Allen_Sound_Life', 'Perez_SLE', 'Terekhova2023']
    per = {c: single(feat, 'age', c) for c in cohorts}
    cands = ['SOX4', 'IKZF2', 'TOX', 'CACHD1', 'CR2', 'LRRN3', 'SATB1', 'EDA']
    genes = [gn for gn in cands if sum(d is not None and gn in d.index for d in per.values()) >= 2][:9]
    ax = C.ax(x + .55, y + 1.15, 2.3, .27 * len(genes))
    comb = R.gene_table(feat, 'age')
    for k, c in enumerate(cohorts):
        d = per[c]
        if d is None:
            continue
        for i, gname in enumerate(genes):
            if gname in d.index:
                ax.scatter(d.at[gname, 'logfc'], i - .28 + .1 * k, s=8, marker=STUDY_MARK.get(c, 'o'), facecolors='none',
                           edgecolors=GRAY, lw=.6)
    for i, gname in enumerate(genes):
        if comb is not None and gname in comb.index:
            e, se = comb.at[gname, 'logfc'], comb.at[gname, 'se']
            col = NEG if e < 0 else POS
            ax.plot([e - 1.96 * se, e + 1.96 * se], [i + .22] * 2, color=col, lw=1.2)
            ax.scatter(e, i + .22, s=16, marker='D', color=col, zorder=3)
    ax.axvline(0, color=MUTED, lw=.6, ls=(0, (3, 2)))
    ax.set_yticks(range(len(genes)), genes, fontsize=6, style='italic')
    ax.set_ylim(len(genes) - .4, -.6)
    ax.set_xlabel('log2 FC per decade', fontsize=6.2, color=GRAY)
    spines(ax, ('bottom',))
    ax.tick_params(axis='y', length=0)
    ax.set_title(f'Age · {short(feat)}', fontsize=6.6, color=NAVY, loc='left', weight='bold')
    ax.legend(handles=[Line2D([0], [0], marker=STUDY_MARK.get(c, 'o'), ls='', mfc='none', mec=GRAY, ms=4,
                              label=SRC.get(c, c)) for c in cohorts] +
              [Line2D([0], [0], marker='D', ls='', color=NEG, ms=4, label='combined')],
              fontsize=5.2, frameon=False, loc='upper left', bbox_to_anchor=(1.0, 1.0), handletextpad=.1)
    # F2: CMV, late-differentiation genes in the 8 states with the most CMV genes.
    P = R.prim[R.prim.factor.eq('CMV') & R.prim.feature.isin(R.feats)].sort_values('de', ascending=False)
    feats = sorted(P.feature.head(8), key=lambda f: R.feats.index(f))
    genes = tested_genes(R, feats, 'CMV', ['GZMH', 'GZMB', 'TBX21', 'FCRL6', 'LILRB1', 'KLRG1', 'CX3CR1', 'ITGB1', 'ZEB2',
                                            'CD27', 'CD28', 'LTB', 'CCR7', 'SELL'])
    gene_heat(C, x + 4.35, y + 1.15, R, feats, 'CMV', genes, 'CMV+ vs CMV− · Sound Life (8 states with most genes)', vmax=1.5)
    # F3: sepsis, emergency myelopoiesis and lost antigen presentation in monocyte states.
    feats = [f for f in R.feats if f.startswith(('CD14_Mono', 'CD16_Mono', 'cDC2')) and R.gene_table(f, 'sepsis') is not None]
    genes3 = tested_genes(R, feats, 'sepsis', ['PLAC8', 'MCEMP1', 'CLU', 'S100A8', 'S100A12', 'RNASE2', 'CD163', 'IL1R2',
                                                'RETN', 'ALOX5AP', 'HLA-DRA', 'HLA-DPB1', 'CD74', 'FCER1A', 'CD1C'], k=13)
    gene_heat(C, x + 7.75, y + 1.15, R, feats, 'sepsis', genes3, 'Sepsis vs healthy · COMBAT + Reyes', vmax=3)
    hmax = .19 * max(len(genes), len(genes3))
    cb = C.ax(x + 4.35, y + 1.15 + hmax + 1.0, 1.2, .08)
    sm = plt.cm.ScalarMappable(cmap=CM, norm=mcolors.Normalize(-1, 1))
    plt.colorbar(sm, cax=cb, orientation='horizontal', ticks=[-1, 0, 1]).ax.set_xticklabels(['down', '0', 'up'], fontsize=5.6)
    cb.set_title('log2 FC (CMV ±1.5, sepsis ±3)', fontsize=5.8, color=GRAY, pad=2)
    C.text(x + 6.0, y + 1.15 + hmax + .95, 'CMV: late-differentiation (GZMH, TBX21, CX3CR1) up and CD27, CD28, LTB down inside\n'
           'memory T and NK states, i.e. a shift within the state. Sepsis: emergency-myelopoiesis genes up and\n'
           'HLA class II down in every monocyte state.', fontsize=5.8, color=GRAY)
    return y + 1.15 + max(hmax + 1.45, .27 * len(genes) + .6)


# ------------------------------------------------------------------------------------------- panel G
def panel_abundance(C, x, y, R):
    C.panel(x, y, 'G', 'Expression vs abundance changes')
    C.text(x, y + .42, 'Each dot: one state; colour: abundance change of the same state for\nthe same factor (Figure 4 or Figure 3, '
           'q < 0.05).', fontsize=6.8, color=GRAY)
    ab = pd.read_table(RES / 'abundance_expression.tsv')
    ab = ab[ab.feature.isin(R.feats) & ab.factor.isin(MAIN)]
    ax = C.ax(x + .5, y + 1.1, 4.2, 2.0)
    rng = np.random.default_rng(3)
    for k, fa in enumerate(MAIN):
        d = ab[ab.factor.eq(fa)]
        tested = d.abundance_q.notna()
        sig = d.abundance_q.lt(.05)
        col = np.where(sig & d.abundance_effect.gt(0), POS, np.where(sig & d.abundance_effect.lt(0), NEG, '#b9c3c8'))
        yv = np.log10(1 + d.expr_de.to_numpy())
        jit = k + rng.uniform(-.25, .25, len(d))
        t = tested.to_numpy()
        ax.scatter(jit[t], yv[t], s=8, c=col[t], lw=0, alpha=.9)
        ax.scatter(jit[~t], yv[~t], s=8, facecolors='none', edgecolors='#b9c3c8', lw=.5)
        ax.text(k, -.42, f'{int(sig.sum())}/{int(tested.sum())}', fontsize=5.4, color=GRAY, ha='center')
    ax.set_yticks(np.log10(1 + np.array([0, 10, 100, 1000, 5000])), ['0', '10', '100', '1,000', '5,000'], fontsize=5.8)
    ax.set_ylim(-.55, np.log10(1 + 7000))
    ax.set_xticks(range(len(MAIN)), [FLABEL[f] for f in MAIN], fontsize=6.2)
    ax.set_ylabel('genes at q < 0.05 within the state', fontsize=6.2, color=GRAY)
    spines(ax, ('left', 'bottom'))
    ax.legend(handles=[Line2D([0], [0], marker='o', ls='', color=POS, ms=4, label='abundance up'),
                       Line2D([0], [0], marker='o', ls='', color=NEG, ms=4, label='abundance down'),
                       Line2D([0], [0], marker='o', ls='', color='#b9c3c8', ms=4, label='no abundance change')],
              fontsize=5.6, frameon=False, loc='lower left', ncol=3, bbox_to_anchor=(0, 1.0))
    many = ab[ab.expr_de.ge(100) & ab.abundance_q.notna()]
    C.text(x + .5, y + 3.45, f'{len(many)} state × factor pairs with an abundance test have ≥ 100 genes at\nq < 0.05; '
           f'{int((many.abundance_q >= .05).sum())} of them show no abundance change. Under the axis: states\nwith an '
           f'abundance change / with an abundance test (hollow: no test).',
           fontsize=5.8, color=GRAY)
    return y + 4.05


# ------------------------------------------------------------------------------------------- panel H
def panel_scgt(C, x, y, R):
    C.panel(x, y, 'I', 'SCGT00: the six diseases share 8 controls')
    C.text(x, y + .42, 'Correlation of two disease profiles within the same state (moderated t). SCGT00 contrasts agree\n'
           'with each other but not with the same disease elsewhere; excluded from A–H. Right: RPS10 and its read-through\n'
           'RPS10-NUDT3 (detected only in Inflammation Atlas studies) suggest a different annotation for the controls.',
           fontsize=6.8, color=GRAY)
    cc = pd.read_table(RES / 'cross_contrast.tsv')
    cc = cc[cc.feature.isin(R.feats)]
    kinds = [('both SCGT00', 'two SCGT00 diseases\n(shared controls)'),
             ('same disease, two studies', 'same disease,\ntwo studies'),
             ('same study', 'two diseases,\nsame study'),
             ('different disease and study', 'different disease\nand study')]
    ax = C.ax(x + .5, y + 1.1, 2.6, 1.8)
    for k, (kd, lab) in enumerate(kinds):
        v = cc[cc.kind.eq(kd)].rho.dropna().to_numpy()
        if kd == 'same disease, two studies':
            v_scgt = cc[cc.kind.eq(kd) & (cc.a.str.contains('SCGT00') | cc.b.str.contains('SCGT00'))].rho.dropna().to_numpy()
            v_other = cc[cc.kind.eq(kd) & ~(cc.a.str.contains('SCGT00') | cc.b.str.contains('SCGT00'))].rho.dropna().to_numpy()
            for j, (vv, colr) in enumerate([(v_other, TEAL), (v_scgt, '#d07a2e')]):
                if len(vv):
                    bp = ax.boxplot(vv, positions=[k + (j - .5) * .34], widths=.28, showfliers=False, patch_artist=True,
                                    medianprops=dict(color='white', lw=1), whiskerprops=dict(color=GRAY, lw=.6),
                                    capprops=dict(color=GRAY, lw=.6))
                    bp['boxes'][0].set(facecolor=colr, edgecolor=colr)
            continue
        if len(v):
            bp = ax.boxplot(v, positions=[k], widths=.45, showfliers=False, patch_artist=True,
                            medianprops=dict(color='white', lw=1), whiskerprops=dict(color=GRAY, lw=.6),
                            capprops=dict(color=GRAY, lw=.6))
            bp['boxes'][0].set(facecolor='#d07a2e' if kd == 'both SCGT00' else '#9aa5ab', edgecolor='none')
    ax.axhline(0, color=MUTED, lw=.6, ls=(0, (3, 2)))
    ax.set_xticks(range(len(kinds)), [k[1] for k in kinds], fontsize=5.4, rotation=30, ha='right')
    ax.set_ylabel('Spearman ρ', fontsize=6.2, color=GRAY)
    ax.set_ylim(-.45, 1)
    spines(ax, ('left', 'bottom'))
    ax.legend(handles=[Patch(color=TEAL, label='COVID-19 or sepsis, two studies'),
                       Patch(color='#d07a2e', label='involves SCGT00')], fontsize=5.4, frameon=False, loc='lower left',
              bbox_to_anchor=(0, 1.0), ncol=1)
    chk = pd.read_table(RES / 'annotation_check.tsv')
    chk = chk[chk.feature.isin(R.feats)]
    bx = C.ax(x + 3.75, y + 1.1, 1.5, 1.8)
    for k, gname in enumerate(['RPS10', 'RPS10-NUDT3']):
        for j, (lab, sel) in enumerate([('SCGT00', chk.source.eq('SCGT00')), ('other', ~chk.source.eq('SCGT00'))]):
            v = chk[sel & chk.gene.eq(gname)].logfc.to_numpy()
            if len(v):
                bp = bx.boxplot(v, positions=[k + (j - .5) * .36], widths=.3, showfliers=False, patch_artist=True,
                                medianprops=dict(color='white', lw=1), whiskerprops=dict(color=GRAY, lw=.6),
                                capprops=dict(color=GRAY, lw=.6))
                bp['boxes'][0].set(facecolor='#d07a2e' if lab == 'SCGT00' else '#9aa5ab', edgecolor='none')
    bx.axhline(0, color=MUTED, lw=.6, ls=(0, (3, 2)))
    bx.set_xticks([0, 1], ['RPS10', 'RPS10-\nNUDT3'], fontsize=5.6, style='italic')
    bx.set_ylabel('log2 FC, case vs healthy', fontsize=6, color=GRAY)
    spines(bx, ('left', 'bottom'))
    bx.set_title('read-through swap', fontsize=6.2, color=NAVY, loc='left')
    return y + 3.5


def draw(C, R):
    C.text(.3, .25, 'FIGURE 5', color=TEAL, weight='bold', fontsize=12)
    C.text(.3, .5, 'Disease, age, sex and CMV change gene expression within cell states', color=NAVY, weight='bold', fontsize=22)
    C.text(.3, 1.02, 'Donor × state pseudobulks (counts of ≥ 20-cell nodes); edgeR/limma-voom models (filterByExpr, TMM, voom, '
           'eBayes) with age, sex and library size; disease: within-study case vs healthy\nwith the donor rules of Figure 4; '
           'studies or cohorts combined by random-effects meta-analysis.', fontsize=9.5, color=GRAY)
    ya = panel_overview(C, .3, 1.55, R)
    yb = panel_controls(C, 7.25, 1.55, R)
    C.rule(yb + .1, x0=7.25)
    yc = panel_replication(C, 7.25, yb + .25, R)
    C.rule(yc + .1, x0=7.25)
    yd = panel_state_only(C, 7.25, yc + .25, R)
    C.rule(ya + .05, x1=6.9)
    ye = panel_sharing(C, .3, ya + .2, R)
    top = max(ye, yd) + .15
    C.rule(top)
    yf = panel_pathways(C, .3, top + .15, R)
    yg = panel_abundance(C, 11.9, top + .15, R)
    bottom = max(yf, yg) + .15
    C.rule(bottom)
    yh = panel_examples(C, .3, bottom + .15, R)
    yi = panel_scgt(C, 11.3, bottom + .15, R)
    return max(yh, yi) + .55


def figure6():
    R = Results()
    W = 17.5
    probe = Canvas(W, 40)
    H = draw(probe, R)
    plt.close(probe.fig)
    C = Canvas(W, H)
    draw(C, R)
    C.text(.3, H - .15, 'Plasmablast states had too few donors for any model. SCGT00 (six diseases, 8 shared controls) is shown '
           'only in I; SLE therefore rests on Perez. Asthma and COPD: 12 cases each (SCGT02); HNSCC: Cillo.', fontsize=7,
           color=GRAY, va='bottom')
    for fmt in ('pdf', 'png'):
        C.fig.savefig(OUT / f'Figure_5.{fmt}', dpi=160 if fmt == 'png' else None)
    plt.close(C.fig)
    print('Figure 5 (within-state expression) written', flush=True)


if __name__ == '__main__':
    figure6()
