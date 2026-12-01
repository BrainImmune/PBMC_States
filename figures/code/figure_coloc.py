"""Figure 7: colocalization of state-level eQTLs with GWAS and with cell-type-matched molecular QTLs.

usage: figure_coloc.py [examples]

A state is compared with its sibling states (the other states of the same population); only siblings define
'state-specific'. All cells, which pool every state, are a second reference (open marks, pale shades) showing what
the state level adds: A and B split the colocalizations by both (vs_all_cells of co_summary.py), F plots the
immune-disease state-specific pairs against their best sibling and all cells, H shows GWAS loci (two immune diseases,
one eosinophil count) that neither the siblings nor all cells colocalize. 'examples' draws only the locus plots (panel H) to
figures/preview/Figure_7_examples.{pdf,png}.

Inputs: coloc/results/ (co_summary.py: gwas_pairs.tsv.gz, gwas_state_specific.tsv, state_specific_calibration.tsv;
co_susie.py: susie_state_specific.tsv; co_classes.py: classes_rates.tsv, classes_models.tsv,
classes_rates_by_strength.tsv; co_examples.py: examples/), coloc/work/gwas/*_meta.tsv, eqtl/results/summary.tsv.
Output: figures/Figure_7.{pdf,png}.
"""
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

plt.rcParams['hatch.linewidth'] = .4

from figures import BASE, DISPLAY, GRAY, LINEAGE, LINEAGE_COLOR, MUTED, NAVY, OUT, TEAL, Canvas
from figure3 import lineage_color, short

RES = BASE / 'coloc' / 'results'
WORK = BASE / 'coloc' / 'work'
GROUPS = ['CD4_Naive', 'CD4_TCM', 'CD8_Naive', 'CD8_memory', 'NK', 'B_naive', 'CD14_Mono']
INTERP = {'cell program', 'activation / immediate-early', 'interferon response'}
HI, LO = .8, .5
CLS = {'shared across states': TEAL, 'between': '#eadfcf', 'state-specific': '#d07a2e', 'all cells only': '#c9d1d5'}
CLS_LABEL = {'shared across states': '≥ 2 states', 'between': 'one state, a sibling 0.5–0.8',
             'state-specific': 'one state only (siblings < 0.5)', 'all cells only': 'all cells only (reference)'}
SIB = {'none in siblings': '#8a3d12', 'present in a sibling': '#e9b98a'}
SUSIE = [('confirmed', '#8a3d12', 'state-specific after SuSiE'), ('sibling', TEAL, 'a sibling colocalizes after SuSiE'),
         ('nocoloc', '#9aa5ab', 'credible sets do not colocalize'), ('nostate', '#e9b98a', 'state eQTL without credible set'),
         ('nogwas', '#d5dde1', 'GWAS without credible set')]


def susie_status(r):
    if r.susie_class == 'state-specific':
        return 'confirmed'
    if r.susie_class in ('shared', 'between'):
        return 'sibling'
    return {'credible sets do not colocalize': 'nocoloc', 'state eQTL without credible set': 'nostate',
            'GWAS without credible set': 'nogwas'}.get(r.reason, 'nocoloc')
SIB_LABEL = {'none in siblings': 'no sibling eQTL at the variant (P ≥ 0.05)',
             'present in a sibling': 'sibling eQTL at the variant (P < 0.05)'}
TRAIT_ORDER = ['IBD', 'CD', 'UC', 'Celiac', 'PBC', 'RA', 'SLE', 'T1D', 'MS', 'Psoriasis', 'AD', 'Asthma', 'Allergy',
               'COVID19_hosp', 'COVID19_crit', 'WBC', 'Lymphocyte', 'Monocyte', 'Neutrophil', 'Eosinophil', 'Basophil']
TRAIT_NAME = {'IBD': 'IBD', 'CD': "Crohn's disease (CD)", 'UC': 'Ulcerative colitis (UC)', 'Celiac': 'Celiac disease',
              'PBC': 'Primary biliary cholangitis (PBC)', 'RA': 'Rheumatoid arthritis (RA)', 'SLE': 'SLE',
              'T1D': 'Type 1 diabetes (T1D)', 'MS': 'Multiple sclerosis (MS)', 'Psoriasis': 'Psoriasis',
              'AD': 'Atopic dermatitis (AD)', 'Asthma': 'Asthma',
              'Allergy': 'Allergic disease', 'COVID19_hosp': 'COVID-19 hospitalized', 'COVID19_crit': 'COVID-19 critical',
              'WBC': 'White cell count', 'Lymphocyte': 'Lymphocyte count', 'Monocyte': 'Monocyte count',
              'Neutrophil': 'Neutrophil count', 'Eosinophil': 'Eosinophil count', 'Basophil': 'Basophil count'}
DISEASE = TRAIT_ORDER[:15]  # immune diseases and COVID-19; the rest are blood counts
TRAIT_ABBR = {'Celiac': 'celiac', 'Psoriasis': 'psoriasis', 'Asthma': 'asthma', 'Allergy': 'allergy',
              'COVID19_hosp': 'COVID-19 hosp.', 'COVID19_crit': 'COVID-19 crit.'}
# panels A and B: hue = class among the states (the siblings define it); shade = what all cells show (reference only)
STATE_CLS = ['state-specific', 'between', 'shared across states']
FULL = {'state-specific': '#d07a2e', 'between': '#c4a57c', 'shared across states': TEAL}
PALE = {'state-specific': '#eed0b6', 'between': '#ede5d8', 'shared across states': '#acd1cf'}
VS = [('states only', FULL), ('states and all cells', PALE), ('all cells 0.5-0.8', None)]
HATCH = dict(facecolor='white', edgecolor='#a9b2b7', hatch='//////', lw=0)
REF_COLOR = '#b9c2c7'
NOTES = {}  # gene: extra line under an H title


def fmt_pp(v):
    if not np.isfinite(v):
        return '–'
    if v < .001:
        return '<0.001'
    return f'{v:.3f}' if .495 <= v < .5 else f'{v:.2f}'
summ = pd.read_table(BASE / 'eqtl' / 'results' / 'summary.tsv', keep_default_na=False)
INTERP_OF = {(r.group, r.state): r.interpretation for r in summ.itertuples()}


def spines(ax, keep=('left', 'bottom')):
    for sp in ('top', 'right', 'left', 'bottom'):
        ax.spines[sp].set_visible(sp in keep)
    ax.tick_params(labelsize=6)


def class_bars(ax, rows, labels, height=.6, gap=3):
    """States only (outlined), states and all cells, all cells 0.5-0.8 (hatched), then all cells only (thin)."""
    for i, d in enumerate(rows):
        left = 0
        for vs, pal in VS:
            sel = d.vs_all_cells.eq(vs)
            if pal is None:
                n = int((sel & d['class'].isin(STATE_CLS)).sum())
                ax.barh(i, n, left=left, height=height, **HATCH)
                left += n
                continue
            for c in STATE_CLS:
                n = int((sel & d['class'].eq(c)).sum())
                ax.barh(i, n, left=left, color=pal[c], height=height)
                left += n
            if vs == 'states only' and left:
                ax.barh(i, left, left=0, height=height, fill=False, edgecolor=NAVY, lw=.5)
        ref = int(d.vs_all_cells.eq('all cells only').sum())
        ax.barh(i, ref, left=left + gap, color=REF_COLOR, height=height * .55)
    ax.set_yticks(range(len(rows)), labels)
    ax.set_ylim(len(rows) - .5, -.5)
    spines(ax, ('bottom',))
    ax.tick_params(axis='y', length=0)


def class_key(C, x, y, pairs):
    """Colour key of panels A and B with the counts over all populations; returns its bottom."""
    w, rh = 5.5, .19
    h = rh * 5.1
    ax = C.ax(x, y, w, h)
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.axis('off')
    cols, tot = [2.0, 2.85, 3.7], 4.6
    for cx, lab in zip(cols + [tot], ['one state\n(siblings < 0.5)', 'a sibling\n0.5–0.8', '≥ 2 states', 'all']):
        ax.text(cx, rh * .95, lab, fontsize=5.6, color=GRAY, va='bottom', linespacing=1.1)
    rows = [('states only', 'states only (all cells < 0.5)', FULL), ('states and all cells', 'states and all cells (≥ 0.8)', PALE),
            ('all cells 0.5-0.8', 'all cells 0.5–0.8', None), ('all cells only', 'all cells only (no state ≥ 0.8)', 'ref')]
    for j, (vs, lab, pal) in enumerate(rows):
        yc = rh * (1.55 + j)
        bold = 'bold' if j == 0 else 'normal'
        ax.text(0, yc, lab, fontsize=6, color=NAVY, va='center', weight=bold)
        d = pairs[pairs.vs_all_cells.eq(vs)]
        ax.text(tot + .28, yc, f'{len(d)}', fontsize=6, color=NAVY, va='center', weight=bold)
        if pal == 'ref':
            ax.add_patch(Rectangle((tot, yc - .045), .22, .09, color=REF_COLOR))
            continue
        for cx, c in zip(cols, STATE_CLS):
            sw = dict(HATCH) if pal is None else dict(color=pal[c], lw=0)
            ax.add_patch(Rectangle((cx, yc - .06), .22, .12, **sw))
            ax.text(cx + .28, yc, f'{int(d["class"].eq(c).sum())}', fontsize=6, color=NAVY, va='center', weight=bold)
        if j == 0:
            ax.add_patch(Rectangle((cols[0] - .05, yc - .085), cols[-1] + .62 - cols[0], .17, fill=False, edgecolor=NAVY,
                                   lw=.5))
    return y + h


# ------------------------------------------------------------------------------------------- panel A
def panel_groups(C, x, y, pairs):
    C.panel(x, y, 'A', 'GWAS colocalizations seen in states and in all cells')
    C.text(x, y + .42, 'Gene × trait pairs with PP.H4 ≥ 0.8 (coloc.abf) in a state, by the sibling states (hue) and all cells\n'
           '(shade; reference only); outlined: seen only in states. Key: all populations; bars: per population.',
           fontsize=6.8, color=GRAY)
    yb = class_key(C, x + .1, y + .78, pairs) + .25
    order = [g for g in GROUPS if g in set(pairs.group)]
    rows = [pairs[pairs.group.eq(g)] for g in order]
    ax = C.ax(x + 1.45, yb, 3.45, .3 * len(order))
    class_bars(ax, rows, [DISPLAY[g] for g in order])
    ax.set_xlim(0, max(len(d[d.vs_all_cells.ne('other')]) for d in rows) + 4)
    tr = ax.get_yaxis_transform()
    ax.text(1.03, -.65, 'states only\n(one state)', transform=tr, fontsize=5.4, color=GRAY, va='bottom', linespacing=1.1)
    for i, (g, d) in enumerate(zip(order, rows)):
        so = d[d.vs_all_cells.eq('states only')]
        txt = f'{len(so)} ({int(so["class"].eq("state-specific").sum())})' if g != 'CD14_Mono' else 'no states'
        ax.text(1.03, i, txt, transform=tr, fontsize=6, color=NAVY, va='center')
    ax.tick_params(axis='y', labelsize=6.2)
    for t, g in zip(ax.get_yticklabels(), order):
        t.set_color(LINEAGE_COLOR[LINEAGE[g]])
    ax.set_xlabel('gene × trait pairs', fontsize=6.4, color=GRAY)
    return yb + .3 * len(order) + .45


# ------------------------------------------------------------------------------------------- panel B
def panel_traits(C, x, y, pairs, meta):
    C.panel(x, y, 'B', 'By trait')
    C.text(x, y + .42, 'Same classes as A, summed over the populations; immune diseases and blood counts on their own\n'
           'scales. Right: genome-wide significant loci tested (MHC excluded).', fontsize=6.8, color=GRAY)
    order = [t for t in TRAIT_ORDER if t in set(meta.trait)]
    loci = meta.set_index('trait').loci
    yy = y + .95
    for k, grp in enumerate(([t for t in order if t in DISEASE], [t for t in order if t not in DISEASE])):
        h = .155 * len(grp)
        ax = C.ax(x + 1.75, yy, 2.9, h)
        class_bars(ax, [pairs[pairs.trait.eq(t)] for t in grp], [TRAIT_NAME.get(t, t) for t in grp], height=.7)
        ax.tick_params(axis='y', labelsize=5.6)
        tr = ax.get_yaxis_transform()
        for i, t in enumerate(grp):
            ax.text(1.02, i, f'{int(loci[t])}', transform=tr, fontsize=5.2, color=GRAY, va='center')
        if k == 0:
            ax.text(1.02, -1.1, 'loci', transform=tr, fontsize=5.2, color=GRAY)
        yy += h + .4
    ax.set_xlabel('gene × trait pairs', fontsize=6.4, color=GRAY)
    return yy + .15


# ------------------------------------------------------------------------------------------- panel C
def panel_scatter(C, x, y, pairs):
    C.panel(x, y, 'C', 'A state versus its sibling states and all cells')
    C.text(x, y + .42, 'PP.H4 in the best state against the best sibling state (left, filled; this defines state-specific)\n'
           'and against all cells (right, open; a reference for what the state level adds). Orange: state-specific pairs.',
           fontsize=6.6, color=GRAY)
    d = pairs[pairs.PP4_best_sibling.notna()]
    ss = d[d['class'].eq('state-specific')]
    rest = d[~d['class'].eq('state-specific')]
    for k, (col, xlab) in enumerate((('PP4_best_sibling', 'best sibling state'), ('PP4_all_cells', 'all cells (reference)'))):
        ax = C.ax(x + .55 + k * 2.5, y + 1.15, 2.05, 2.05)
        if k == 0:
            ax.scatter(rest[col], rest.PP4_best_state, s=2.5, c='#c9d1d5', lw=0, rasterized=True)
            for k_, c_ in SIB.items():
                z = ss[ss.sibling_eqtl_at_variant.eq(k_)]
                ax.scatter(z[col], z.PP4_best_state, s=8, c=c_, lw=0, alpha=.95)
        else:
            ax.scatter(rest[col].fillna(0), rest.PP4_best_state, s=3, facecolors='none', edgecolors='#c9d1d5', lw=.3,
                       rasterized=True)
            ax.scatter(ss[col].fillna(0), ss.PP4_best_state, s=9, facecolors='none', edgecolors='#d07a2e', lw=.5)
        for v in (LO, HI):
            ax.axvline(v, color=MUTED, lw=.4, ls=(0, (2, 2)))
            ax.axhline(v, color=MUTED, lw=.4, ls=(0, (2, 2)))
        ax.set_xlim(-.02, 1.02)
        ax.set_ylim(-.02, 1.02)
        ax.set_xlabel(f'PP.H4, {xlab}', fontsize=6.2, color=GRAY)
        if k == 0:
            ax.set_ylabel('PP.H4 in the best state', fontsize=6.2, color=GRAY)
        spines(ax)
    lx = C.ax(x + .55, y + 3.6, 4.6, .2)
    lx.axis('off')
    lx.legend(handles=[Line2D([0], [0], marker='o', ls='', color=c_, ms=4, label=SIB_LABEL[k_]) for k_, c_ in SIB.items()]
              + [Line2D([0], [0], marker='o', ls='', mfc='none', mec='#d07a2e', ms=4, label='state-specific, all cells')],
              loc='center left', ncol=2, fontsize=5.4, frameon=False, handletextpad=.2, borderaxespad=0)
    return y + 4.1


# ------------------------------------------------------------------------------------------- panel D
CLASS_COLOR = {'shared': TEAL, 'cell-type unique': '#8f9ca3', 'state-specific': '#d07a2e'}
OUTCOME_NAME = {'gwas': 'GWAS colocalization\n(21 traits)', 'caqtl': 'TenK10K caQTL\ncolocalization',
                'blueprint': 'BLUEPRINT meQTL / histone\nQTL (naive CD4 T)', 'wang_ld': 'Wang 2026 meQTL\nlead r² ≥ 0.8'}
PAIRS = [('A', 'state-specific', 'in each state'), ('B', 'cell-type unique', 'for all cells')]


def or_lines(m, comp, o):
    r = m[m.comparison.eq(comp) & m.outcome.eq(o)]
    if not len(r):
        return ''
    r = r.iloc[0]
    out = []
    if np.isfinite(r.get('MH_OR', np.nan)):
        out.append(f'OR {r.MH_OR:.2f} ({r.MH_lo:.2f}–{r.MH_hi:.2f})')
    if np.isfinite(r.get('OR', np.nan)):
        out.append(f'adj. {r.OR:.2f} ({r.lo:.2f}–{r.hi:.2f})')
    return '\n'.join(out)


def panel_classes(C, x, y, rates, models):
    C.panel(x, y, 'D', 'Shared, cell-type-unique and state-specific eQTLs')
    C.text(x, y + .42, 'Left pair: eGenes of a state whose lead SNP has a same-sign effect (P < 0.05) in ≥ 1 sibling state '
           '(shared) or in none (state-specific), assessed in that state.\nRight pair: all-cells eGenes found in ≥ 1 state '
           '(shared) or in none (cell-type unique), assessed for all cells. Share colocalized (PP.H4 ≥ 0.8) or in LD; bars: '
           '95% Wilson\ninterval. OR: Mantel–Haenszel odds ratio against shared, matched by set × expression decile; adj.: '
           'logistic regression adding eQTL strength (log |z|).', fontsize=6.6, color=GRAY)
    outs = [o for o in OUTCOME_NAME if o in set(rates.outcome)]
    r = rates[rates.level.eq('pooled')]
    w = 2.05
    for k, o in enumerate(outs):
        ax = C.ax(x + .55 + k * (w + .45), y + 1.6, w, 2.1)
        top = 0
        for j, (comp, test, lab) in enumerate(PAIRS):
            d = r[r.comparison.eq(comp) & r.outcome.eq(o)].set_index('cls')
            for i, c in enumerate(('shared', test)):
                if c not in d.index or d.at[c, 'n'] == 0:
                    continue
                xp = j * 2.6 + i
                v, lo, hi = d.at[c, 'rate'], d.at[c, 'lo'], d.at[c, 'hi']
                ax.bar(xp, v, width=.8, color=CLASS_COLOR[c])
                ax.plot([xp, xp], [lo, hi], color=NAVY, lw=.7)
                ax.text(xp, -.03, f'{int(d.at[c, "k"])}/{int(d.at[c, "n"])}', fontsize=4.4, color=GRAY, ha='center',
                        va='top', transform=ax.get_xaxis_transform())
                top = max(top, hi)
            ax.text(j * 2.6 + .5, -.13, lab, fontsize=5.4, color=NAVY, ha='center', va='top',
                    transform=ax.get_xaxis_transform())
            txt = or_lines(models, comp, o)
            if txt:
                ax.text(j * 2.6 + .5, .985, txt, fontsize=4.5, color=NAVY, ha='center', va='top',
                        transform=ax.get_xaxis_transform())
        ax.set_ylim(0, max(top * 1.6, .02))
        ax.set_xlim(-.7, 4.3)
        ax.set_xticks([])
        ax.set_title(OUTCOME_NAME[o], fontsize=6.2, color=NAVY, loc='left', pad=3)
        if k == 0:
            ax.set_ylabel('share of eGenes', fontsize=6.2, color=GRAY)
        spines(ax)
    lx = C.ax(x + .55, y + 4.25, 8.5, .22)
    lx.axis('off')
    lx.legend(handles=[Patch(color=CLASS_COLOR[c], label=lab) for c, lab in (
        ('shared', 'shared'), ('state-specific', 'state-specific (no sibling state)'),
        ('cell-type unique', 'cell-type unique (all cells only)'))],
        loc='center left', ncol=3, fontsize=6.2, frameon=False, handlelength=1, borderaxespad=0)
    C.text(x + .55, y + 4.5, 'Denominators: GWAS, eGenes with a GWAS locus within 1 Mb; molecular QTLs, all state-only '
           'genes and random samples of 150 shared and 150 cell-type-unique genes per population\n(in A also matched by '
           "the class the sample was drawn from), partner features within 250 kb of the gene's lead in the assessed set. "
           'CD14 monocytes (no states) are not included.', fontsize=5.6, color=GRAY)
    return y + 4.95


# ------------------------------------------------------------------------------------------- panel E
def panel_strength(C, x, y, strat):
    C.panel(x, y, 'E', 'At matched eQTL strength')
    C.text(x, y + .42, 'The same comparisons within tertiles of the lead |z|;\npoints with < 10 genes not drawn.',
           fontsize=6.8, color=GRAY)
    outs = [o for o in ('gwas', 'caqtl') if o in set(strat.outcome)]
    for k, o in enumerate(outs):
        for j, (comp, test, lab) in enumerate(PAIRS):
            ax = C.ax(x + .55 + j * 2.3, y + 1.25 + k * 1.45, 1.9, .9)
            d = strat[strat.comparison.eq(comp) & strat.outcome.eq(o)]
            for i, c in enumerate(('shared', test)):
                z = d[d.cls.eq(c) & (d.n >= 10)]
                ax.errorbar(z.tertile + (i - .5) * .18, z.rate, yerr=[z.rate - z.lo, z.hi - z.rate], fmt='o', ms=3,
                            color=CLASS_COLOR[c], lw=.7, capsize=0)
            t = d.drop_duplicates('tertile').sort_values('tertile')
            ax.set_xticks(t.tertile, [f'{a:.0f}–{b:.0f}' for a, b in zip(t.z_lo, t.z_hi)], fontsize=5)
            ax.set_xlim(.5, 3.5)
            ax.set_ylim(bottom=0)
            ax.set_title(f'{OUTCOME_NAME[o].splitlines()[0]} · {lab}', fontsize=5.6, color=NAVY, loc='left', pad=2)
            if j == 0:
                ax.set_ylabel('share', fontsize=5.6, color=GRAY)
            if k == len(outs) - 1:
                ax.set_xlabel('lead |z|', fontsize=5.4, color=GRAY)
            spines(ax)
    return y + 1.25 + len(outs) * 1.45 + .2


# ------------------------------------------------------------------------------------------- panel F
def panel_dots(C, x, y, ss, su):
    C.panel(x, y, 'F', 'State-specific colocalizations with immune-disease GWAS')
    d = ss[ss.trait.isin(DISEASE)].merge(su[['group', 'state', 'gene_id', 'trait', 'susie_class']],
                                         left_on=['group', 'best_state', 'gene_id', 'trait'],
                                         right_on=['group', 'state', 'gene_id', 'trait'], how='left')
    interp = np.array([INTERP_OF.get((g, s_), '') in INTERP for g, s_ in zip(d.group, d.best_state)])
    n_flag = int((~interp).sum())
    d = d[interp].copy()
    d['confirmed'] = d.susie_class.eq('state-specific')
    d['o'] = [(GROUPS.index(g), int(s_[1:]), t) for g, s_, t in zip(d.group, d.best_state, d.gene_symbol)]
    a = d.PP4_all_cells.fillna(0)
    parts = [(d[a < LO], 'All cells < 0.5: seen only in the state'), (d[a >= LO], 'All cells ≥ 0.5')]
    C.text(x, y + .42, 'Each row: a gene × disease pair colocalized in one state (PP.H4 ≥ 0.8) and in no sibling state '
           f'(< 0.5), in states with a cell-program\ninterpretation ({n_flag} more in states flagged as technical or admixture).',
           fontsize=6.6, color=GRAY)
    nmax = max(len(p) for p, _ in parts)
    rh = .19
    for k, (p, title) in enumerate(parts):
        p = p.sort_values('o')
        x0 = x + 2.3 + k * 4.95
        ax = C.ax(x0, y + 1.15, 2.1, rh * nmax)
        yy = np.arange(len(p))
        ax.hlines(yy, p.PP4_best_sibling, p.PP4_best_state, color='#d5dde1', lw=.9, zorder=1)
        ax.scatter(p.PP4_all_cells.fillna(0), yy, s=34, facecolors='none', edgecolors=NAVY, lw=.6, zorder=3)
        ax.scatter(p.PP4_best_sibling, yy, s=12, c=MUTED, lw=0, zorder=2)
        for conf, mk, s_ in ((True, 'D', 17), (False, 'o', 17)):
            z = p.confirmed.to_numpy() == conf
            ax.scatter(p.PP4_best_state[z], yy[z], s=s_, marker=mk, c=FULL['state-specific'], lw=0, zorder=4)
        for v in (LO, HI):
            ax.axvline(v, color=MUTED, lw=.4, ls=(0, (2, 2)), zorder=0)
        ax.set_xlim(-.04, 1.04)
        ax.set_ylim(nmax - .5, -.5)
        ax.set_yticks([])
        ax.set_xticks([0, .5, .8, 1], ['0', '0.5', '0.8', '1'])
        ax.set_xlabel('PP.H4', fontsize=6, color=GRAY)
        spines(ax, ('bottom',))
        ax.set_title(f'{title} ({len(p)})', fontsize=6.6, color=NAVY, loc='left', pad=4)
        for i, r in enumerate(p.itertuples()):
            f = f'{r.group}/{r.best_state}'
            yc = y + 1.15 + rh * (i + .5)
            C.text(x0 - 2.2, yc, r.gene_symbol, fontsize=6, color=NAVY, style='italic', weight='bold', va='center')
            C.text(x0 - 1.5, yc, TRAIT_ABBR.get(r.trait, r.trait), fontsize=5.8, color=GRAY, va='center')
            C.text(x0 - .08, yc, short(f), fontsize=5.8, color=lineage_color(f), ha='right', va='center')
    yl = y + 1.15 + rh * nmax + .42
    lx = C.ax(x + .2, yl, 9.5, .2)
    lx.axis('off')
    sc = FULL['state-specific']
    lx.legend(handles=[Line2D([0], [0], marker='o', ls='', color=sc, ms=4.2, label='state (coloc.abf)'),
                       Line2D([0], [0], marker='D', ls='', color=sc, ms=3.8, label='state, also state-specific with SuSiE'),
                       Line2D([0], [0], marker='o', ls='', color=MUTED, ms=3.2, label='best sibling state'),
                       Line2D([0], [0], marker='o', ls='', mfc='none', mec=NAVY, ms=5.5, label='all cells (reference)')],
              loc='center left', ncol=4, fontsize=6, frameon=False, handletextpad=.3, borderaxespad=0)
    return yl + .35


# ------------------------------------------------------------------------------------------- panel G
def panel_calibration(C, x, y, cal, su):
    C.panel(x, y, 'G', 'How often a state colocalizes alone')
    C.text(x, y + .42, 'Left: GWAS colocalizations of each state (PP.H4 ≥ 0.8) by what its sibling states show on the '
           'same\ngene × trait × locus; open circles: those that all cells miss (< 0.5; reference only). Right: the '
           'state-specific\npairs after SuSiE (credible sets of the state, its siblings and the GWAS; coloc.susie).',
           fontsize=6.6, color=GRAY)
    c = cal.copy()
    c['order'] = [(GROUPS.index(g) if g in GROUPS else 99, int(s_[1:])) for g, s_ in zip(c.group, c.state)]
    c = c.sort_values('order').reset_index(drop=True)
    h = .145 * len(c)
    ax = C.ax(x + 1.55, y + 1.15, 2.7, h)
    for i, r in c.iterrows():
        left = 0
        for col, n_ in ((CLS['state-specific'], r['state_specific']), (CLS['between'], r['between']),
                        (CLS['shared across states'], r['shared_with_sibling'])):  # r.between is a Series method
            ax.barh(i, n_, left=left, color=col, height=.7)
            left += n_
    ax.scatter(c.missed_by_all_cells, np.arange(len(c)), s=12, facecolors='white', edgecolors=NAVY, lw=.6, zorder=4)
    lab = [short(f'{g}/{s_}') + ('' if it in INTERP else ' †') for g, s_, it in zip(c.group, c.state, c.interpretation)]
    ax.set_yticks(range(len(c)), lab, fontsize=5.4)
    for t, g in zip(ax.get_yticklabels(), c.group):
        t.set_color(LINEAGE_COLOR[LINEAGE[g]])
    ax.set_ylim(len(c) - .5, -.5)
    ax.set_xlabel('colocalized gene × trait pairs of the state', fontsize=5.8, color=GRAY)
    spines(ax, ('bottom',))
    ax.tick_params(axis='y', length=0)
    tot = c[['state_specific', 'between', 'shared_with_sibling']].sum()
    ax.text(.98, .02, f'total: {int(tot["state_specific"])} state-specific,\n{int(tot["between"])} in between, '
            f'{int(tot["shared_with_sibling"])} shared;\n{int(c.missed_by_all_cells.sum())} missed by all cells', ha='right', va='bottom', transform=ax.transAxes, fontsize=5.6,
            color=NAVY)
    ax.legend(handles=[Patch(color=CLS['state-specific'], label='no sibling ≥ 0.5'),
                       Patch(color=CLS['between'], label='a sibling 0.5–0.8'),
                       Patch(color=CLS['shared across states'], label='a sibling ≥ 0.8'),
                       Line2D([0], [0], marker='o', ls='', mfc='white', mec=NAVY, ms=4, label='missed by all cells (reference)')],
              fontsize=5.4, frameon=False, loc='lower left', bbox_to_anchor=(0, 1.0), ncol=2, handlelength=1)
    bx = C.ax(x + 5.0, y + 1.15, 1.1, 2.6)
    status = su.apply(susie_status, axis=1).value_counts()
    bottom = 0
    for k_, col, lab_ in SUSIE:
        n_ = int(status.get(k_, 0))
        bx.bar(0, n_, bottom=bottom, color=col, width=.6)
        if n_:
            bx.text(.38, bottom + n_ / 2, f'{lab_} {n_}', fontsize=5.2, color=NAVY, va='center')
        bottom += n_
    bx.set_xlim(-.45, 2.6)
    bx.set_xticks([])
    bx.set_ylabel('state-specific gene × trait pairs', fontsize=5.8, color=GRAY)
    bx.set_title('SuSiE fine-mapping', fontsize=6, color=NAVY, loc='left', pad=3)
    spines(bx, ('left',))
    return y + 1.15 + h + .55


# ------------------------------------------------------------------------------------------- panel H
def r2_color(r2):
    for t, c in ((.8, '#d43f3a'), (.6, '#eea236'), (.4, '#5cb85c'), (.2, '#46b8da')):
        if r2 >= t:
            return c
    return '#357ebd'


def track(ax, pos, p, r2, ylabel, open_marks=False):
    lp = -np.log10(np.clip(p, 1e-300, 1))
    if open_marks:  # all cells: reference
        ax.scatter(pos / 1e6, lp, s=4, facecolors='none', edgecolors=[r2_color(v) for v in r2], lw=.35, rasterized=True)
    else:
        ax.scatter(pos / 1e6, lp, s=3, c=[r2_color(v) for v in r2], lw=0, rasterized=True)
    ax.set_ylabel(ylabel, fontsize=5.4, color=GRAY, rotation=0, ha='right', va='center', labelpad=2)
    spines(ax)
    ax.tick_params(labelsize=5)
    ax.set_ylim(0, max(lp.max() * 1.12 if len(lp) else 2, 2))


def panel_examples(C, x, y, idx, su):
    C.panel(x, y, 'H', 'GWAS loci that only one state colocalizes')
    C.text(x, y + .42, 'Two immune-disease loci and one eosinophil-count locus colocalized with the eQTL of one state (PP.H4 ≥ '
           '0.8) but with neither its sibling states nor all cells (< 0.5). Tracks: −log10 P on the same SNPs (all cells\n'
           'open; reference) and the TenK10K caQTL peak of the matched cell type in the region; colour: r² with the top SNP '
           'under H4 (purple diamond) in the OneK1K donors of the state; dotted line: TSS.', fontsize=6.6, color=GRAY)
    n = len(idx)
    w = (16.9 - x - .5) / max(n, 1) - .45
    h = .66
    for k, e in enumerate(idx.itertuples()):
        t = pd.read_table(RES / 'examples' / e.file)
        pos = t.pos37.to_numpy()
        top = int(np.argmax(t.snp_pp_h4.to_numpy()))
        sib = e.sibling if isinstance(e.sibling, str) else ''
        rows = [('GWAS', t.gwas_p), ('eQTL\nstate', t.eqtl_p_state)]
        if sib and 'eqtl_p_sibling' in t and t.eqtl_p_sibling.notna().any():
            rows.append((f'eQTL\nsibling {sib}', t.eqtl_p_sibling))
        if t.eqtl_p_all.notna().any():
            rows.append(('eQTL\nall cells', t.eqtl_p_all))
        if t.partner_p.notna().any():
            rows.append((f'caQTL\n{e.partner_cell_type.replace("_", " ")}', t.partner_p))
        x0 = x + .75 + k * (w + .45)
        for j, (lab, p) in enumerate(rows):
            ax = C.ax(x0, y + 1.85 + j * (h + .12), w, h)
            pv = p.to_numpy()
            ok = np.isfinite(pv)
            track(ax, pos[ok], pv[ok], t.r2_top.to_numpy()[ok], lab, open_marks=lab.endswith('all cells'))
            if np.isfinite(pv[top]):
                ax.scatter(pos[top] / 1e6, -np.log10(max(pv[top], 1e-300)), s=20, marker='D', c='#7b3294',
                           edgecolor='white', lw=.4, zorder=4)
            ax.axvline(e.tss / 1e6, color=NAVY, lw=.4, ls=(0, (1, 1.5)))
            if j < len(rows) - 1:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel(f'chr{e.chr} position (Mb, GRCh37)', fontsize=5.4, color=GRAY)
        f = f'{e.group}/{e.state}'
        nm = e.state_name if isinstance(e.state_name, str) else ''
        C.text(x0, y + .9, f'{e.gene_symbol} · {TRAIT_NAME.get(e.trait, e.trait)}', fontsize=7.4, color=NAVY, weight='bold')
        C.text(x0, y + 1.08, f'{short(f)}  {nm}', fontsize=6, color=lineage_color(f))
        lines = [f'coloc.abf: state {fmt_pp(e.PP4)} · sibling {sib} {fmt_pp(e.PP4_sibling)} · '
                 f'all cells {fmt_pp(e.PP4_all_cells)}']
        sr = su[su.group.eq(e.group) & su.state.eq(e.state) & su.gene_symbol.eq(e.gene_symbol) & su.trait.eq(e.trait)]
        if len(sr) and np.isfinite(sr.susie_PP4_state.iloc[0]):
            lines.append(f'SuSiE: state {fmt_pp(sr.susie_PP4_state.iloc[0])} · best sibling '
                         f'{fmt_pp(sr.susie_PP4_best_sibling.iloc[0])} · all cells {fmt_pp(sr.susie_PP4_all_cells.iloc[0])}')
        else:
            lines.append('SuSiE: no credible set for the state eQTL')
        pg = getattr(e, 'pp4_gwas_partner', np.nan)
        if np.isfinite(e.pp4_qtl):
            lines.append(f'caQTL {e.partner_cell_type.replace("_", " ")}: PP.H4 {e.pp4_qtl:.2f} with the state eQTL'
                         + (f', {pg:.2f} with the GWAS' if np.isfinite(pg) else ''))
        if e.gene_symbol in NOTES:
            lines.append(NOTES[e.gene_symbol])
        C.text(x0, y + 1.25, '\n'.join(lines), fontsize=5.8, color=GRAY, linespacing=1.25)
    yl = y + 1.85 + 5 * (h + .12) + .3
    lx = C.ax(x + .75, yl, 8, .2)
    lx.axis('off')
    lx.legend(handles=[Patch(color=r2_color(v), label=lab) for v, lab in ((.9, 'r² ≥ 0.8'), (.7, '0.6–0.8'),
                                                                        (.5, '0.4–0.6'), (.3, '0.2–0.4'), (.1, '< 0.2'))]
              + [Line2D([0], [0], marker='D', ls='', color='#7b3294', ms=4, label='top SNP under H4')],
              loc='center left', ncol=6, fontsize=5.8, frameon=False, handlelength=1, borderaxespad=0)
    return yl + .35


def draw(C):
    pairs = pd.read_table(RES / 'gwas_pairs.tsv.gz', dtype={'chr': str})
    ss = pd.read_table(RES / 'gwas_state_specific.tsv')
    cal = pd.read_table(RES / 'state_specific_calibration.tsv')
    su = pd.read_table(RES / 'susie_state_specific.tsv')
    meta = pd.concat([pd.read_table(f) for f in sorted((WORK / 'gwas').glob('*_meta.tsv'))], ignore_index=True)
    crates = pd.read_table(RES / 'classes_rates.tsv')
    cmodels = pd.read_table(RES / 'classes_models.tsv')
    cstrat = pd.read_table(RES / 'classes_rates_by_strength.tsv')
    idx = pd.read_table(RES / 'examples' / 'index.tsv') if (RES / 'examples' / 'index.tsv').exists() else pd.DataFrame()
    C.text(.3, .25, 'FIGURE 7', color=TEAL, weight='bold', fontsize=12)
    C.text(.3, .5, 'State-level eQTLs, disease GWAS and the regulatory layers above expression', color=NAVY, weight='bold',
           fontsize=22)
    C.text(.3, 1.02, f'coloc.abf of the OneK1K state and all-cells eQTLs (Figure 6) with {len(meta)} European GWAS of immune '
           'diseases and blood counts, with TenK10K single-cell caQTLs of the matched cell types (922 donors), with BLUEPRINT '
           'naive CD4 T-cell\nmeQTL and histone QTLs, and lead-SNP LD with the cell-type meQTLs of Wang et al. 2026. A state '
           'is compared with the other states of its population; all cells, which pool every state, are a reference only.',
           fontsize=9.5, color=GRAY)
    ya = panel_groups(C, .3, 1.55, pairs)
    yb = panel_traits(C, 6.15, 1.55, pairs, meta)
    yc = panel_scatter(C, 12.0, 1.55, pairs)
    top = max(ya, yb, yc) + .15
    C.rule(top)
    yd = panel_classes(C, .3, top + .15, crates, cmodels)
    ye = panel_strength(C, 11.95, top + .15, cstrat)
    top = max(yd, ye) + .15
    C.rule(top)
    yf = panel_dots(C, .3, top + .15, ss, su)
    yg = panel_calibration(C, 10.4, top + .15, cal, su)
    top = max(yf, yg) + .15
    if len(idx):
        C.rule(top)
        top = panel_examples(C, .3, top + .15, idx, su)
    return top + .4


def figure7():
    W = 17.5
    probe = Canvas(W, 40)
    H = draw(probe)
    plt.close(probe.fig)
    C = Canvas(W, H)
    draw(C)
    C.text(.3, H - .15, 'PP.H4 ≥ 0.8: colocalized; < 0.5: not. The MHC (chr6:25–34 Mb) is excluded. Colocalization assumes at '
           'most one causal variant per trait in the region; partner QTLs come from other cohorts (TenK10K, BLUEPRINT) and '
           'are cell-type level.', fontsize=7, color=GRAY, va='bottom')
    for fmt in ('pdf', 'png'):
        C.fig.savefig(OUT / f'Figure_7.{fmt}', dpi=160 if fmt == 'png' else None)
    plt.close(C.fig)
    print('written', OUT / 'Figure_7', flush=True)


def figure_examples():
    """Only the locus plots (panel H), to figures/preview/Figure_7_examples.{pdf,png}."""
    idx = pd.read_table(RES / 'examples' / 'index.tsv')
    probe = Canvas(17.5, 12)
    su = pd.read_table(RES / 'susie_state_specific.tsv')
    H = panel_examples(probe, .3, .3, idx, su) + .3
    plt.close(probe.fig)
    C = Canvas(17.5, H)
    panel_examples(C, .3, .3, idx, su)
    for fmt in ('pdf', 'png'):
        C.fig.savefig(OUT / 'preview' / f'Figure_7_examples.{fmt}', dpi=160 if fmt == 'png' else None)
    plt.close(C.fig)
    print('written', OUT / 'preview' / 'Figure_7_examples', flush=True)


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'examples':
        figure_examples()
    else:
        figure7()
