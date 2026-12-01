"""Figure S6: eGenes (Figure 6) vs metadata-associated genes (mGenes, Figure 5) within our cell states.

usage: figure_s6.py

Inputs: egene_vs_meta/results/ (em_features.py, em_compare.py, em_state.py, em_function.py).
Page 1: the 24 states tested for eQTL, every comparison within a state, pooled over states.
Page 2: each state, with the all-cells (cell-type) level of each population as reference.
Output: figures/Figure_S6.pdf (2 pages) and Figure_S6_p1.png, Figure_S6_p2.png.
"""
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D

from figures import DISPLAY, GRAY, MUTED, NAVY, OUT, TEAL, BASE, Canvas
from figure3 import lineage_color, short

RES = BASE / 'egene_vs_meta' / 'results'
POPS = ['CD4_Naive', 'CD4_TCM', 'CD8_Naive', 'CD8_memory', 'NK', 'B_naive', 'CD14_Mono']
FACTORS = ['age', 'sex', 'CMV', 'COVID', 'sepsis', 'SLE']
NAME = {'age': 'Age', 'sex': 'Sex (female)', 'CMV': 'CMV+', 'COVID': 'COVID-19', 'sepsis': 'Sepsis', 'SLE': 'SLE',
        'any': 'Any factor', 'cis-eQTL': 'cis-eQTL'}
COLOR = {'cis-eQTL': NAVY, 'age': '#e07b39', 'sex': '#a05195', 'CMV': '#3a9a8a', 'COVID': '#d45d6e', 'sepsis': '#8c6a4a',
         'SLE': '#5b8fd1', 'any': '#6d6d6d'}
FEAT = {'loeuf': 'LOEUF (tolerance to loss of function)', 'log_ppi_degree': 'protein interaction partners',
        'tf': 'transcription factor (yes vs no)', 'tau': 'cell-type specificity (τ, 18 populations)',
        'state_lfc': 'state marker score (vs sibling states)', 'log_gene_length': 'gene length',
        'log_transcripts': 'annotated transcripts', 'log_intergenic_span': 'intergenic span around the TSS'}
TERMS = [  # (gene set, short label), grouped by the pattern they illustrate
    ('GOBP_PEPTIDE_ANTIGEN_ASSEMBLY_WITH_MHC_CLASS_II_PROTEIN_COMPLEX', 'MHC class II peptide assembly'),
    ('GOBP_ANTIGEN_PROCESSING_AND_PRESENTATION_OF_PEPTIDE_ANTIGEN_VIA_MHC_CLASS_I', 'MHC class I antigen presentation'),
    ('HALLMARK_ALLOGRAFT_REJECTION', 'Hallmark allograft rejection'),
    ('GOBP_CELLULAR_OXIDANT_DETOXIFICATION', 'cellular oxidant detoxification'),
    ('GOBP_SULFUR_AMINO_ACID_BIOSYNTHETIC_PROCESS', 'sulfur amino acid biosynthesis'),
    ('HALLMARK_FATTY_ACID_METABOLISM', 'Hallmark fatty acid metabolism'),
    ('GOBP_POSITIVE_REGULATION_OF_NATURAL_KILLER_CELL_MEDIATED_CYTOTOXICITY', 'NK cell cytotoxicity (+ regulation)'),
    ('GOBP_RNA_SPLICING_VIA_TRANSESTERIFICATION_REACTIONS', 'RNA splicing'),
    ('GOBP_NUCLEAR_TRANSPORT', 'nuclear transport'),
    ('GOBP_CHROMATIN_REMODELING', 'chromatin remodeling'),
    ('GOBP_POSITIVE_REGULATION_OF_TRANSCRIPTION_BY_RNA_POLYMERASE_II', 'activation of Pol II transcription'),
    ('GOBP_DNA_REPAIR', 'DNA repair'),
    ('GOBP_LYMPHOCYTE_DIFFERENTIATION', 'lymphocyte differentiation'),
    ('HALLMARK_MYC_TARGETS_V1', 'Hallmark MYC targets V1'),
    ('HALLMARK_E2F_TARGETS', 'Hallmark E2F targets'),
    ('HALLMARK_INTERFERON_ALPHA_RESPONSE', 'Hallmark IFN-α response'),
    ('HALLMARK_INTERFERON_GAMMA_RESPONSE', 'Hallmark IFN-γ response'),
    ('HALLMARK_TNFA_SIGNALING_VIA_NFKB', 'Hallmark TNFα via NF-κB'),
    ('HALLMARK_IL6_JAK_STAT3_SIGNALING', 'Hallmark IL6–JAK–STAT3'),
    ('HALLMARK_INFLAMMATORY_RESPONSE', 'Hallmark inflammatory response'),
    ('HALLMARK_IL2_STAT5_SIGNALING', 'Hallmark IL2–STAT5'),
    ('HALLMARK_CHOLESTEROL_HOMEOSTASIS', 'Hallmark cholesterol homeostasis'),
    ('GOBP_CYTOPLASMIC_TRANSLATION', 'cytoplasmic translation'),
]
BREAKS = (7, 15)
RIBO = re.compile(r'^(RPL|RPS|MRPL|MRPS)(\d|P\d|A$)|^MT-')
CMAP = plt.get_cmap('RdBu_r')


def spines(ax, keep=('left', 'bottom')):
    for sp in ('top', 'right', 'left', 'bottom'):
        ax.spines[sp].set_visible(sp in keep)
    ax.tick_params(labelsize=6)


def fmt_n(v):
    return f'{int(round(v)):,}'


def bh(p):
    p = np.asarray(p, float)
    q = np.full(len(p), np.nan)
    ok = np.isfinite(p)
    n = int(ok.sum())
    if n:
        o = np.argsort(p[ok])
        r = np.minimum.accumulate((p[ok][o] * n / np.arange(1, n + 1))[::-1])[::-1]
        qq = np.empty(n)
        qq[o] = np.minimum(r, 1)
        q[ok] = qq
    return q


def unit_label(u, width=None):
    g, s = u.split('/')
    return f'{DISPLAY[g]} · all cells' if s == 'ALL' else short(u, width)


def order_units(units):
    rank = {p: i for i, p in enumerate(POPS)}
    return sorted(units, key=lambda u: (rank[u.split('/')[0]], int(u.split('/')[1][1:]) if u.split('/')[1][1:].isdigit() else 99))


def forest(ax, rows, xlim, ticks, xlabel):
    ax.axvline(1, color=MUTED, lw=.6, ls='--')
    ax.set_xscale('log')
    ax.set_xlim(*xlim)
    ax.set_xticks(ticks, [f'{t:g}' for t in ticks])
    ax.minorticks_off()
    ax.set_ylim(rows - .5, -.6)
    ax.set_xlabel(xlabel, fontsize=6.2, color=GRAY)
    spines(ax, ('bottom',))
    ax.tick_params(axis='y', length=0)


# ===================================================================================================== page 1
def panel_overlap(C, x, y, ov):
    C.panel(x, y, 'A', 'eGenes and mGenes of the same state')
    C.text(x, y + .42, 'Pooled over the 24 states (state × expression-decile strata). Filled: Mantel–Haenszel OR (95% CI);\n'
           'open: unadjusted OR. Right: genes that are both (expected by chance), summed over states.',
           fontsize=6.6, color=GRAY)
    d = ov[ov.unit.eq('pooled')].set_index('factor')
    rows = FACTORS + ['any']
    ax = C.ax(x + 1.55, y + 1.1, 2.55, .36 * len(rows))
    for i, f in enumerate(rows):
        r = d.loc[f]
        col = COLOR[f]
        ax.plot([r.mh_lo, r.mh_hi], [i, i], color=col, lw=1.4)
        ax.scatter(r.mh_or, i, s=26, color=col, zorder=3)
        ax.scatter(r.fisher_or, i, s=20, facecolor='white', edgecolor=col, lw=.8, zorder=3)
        ax.text(3.2, i, f'{fmt_n(r.both)} ({fmt_n(r.expected_both)})', fontsize=5.8, color=GRAY, va='center')
    ax.set_yticks(range(len(rows)), [f'{NAME[f]}\n{fmt_n(d.loc[f].mgenes)} mGenes' for f in rows], fontsize=5.8)
    forest(ax, len(rows), (.6, 3), [.6, .8, 1, 1.5, 2, 3], 'odds ratio, eGene × mGene')
    ax.set_title(f'{fmt_n(d.loc["any"].egenes)} state × eGene pairs', fontsize=6, color=GRAY, loc='left')
    return y + 1.1 + .36 * len(rows) + .55


def panel_variance(C, x, y, er):
    C.panel(x, y, 'B', 'Variance explained within a state')
    C.text(x, y + .42, 'OneK1K state pseudobulks, same donors: genes with partial R² ≥ 0.05 for the cis lead SNP (eGenes of\n'
           'the state), for age (per decade) and for sex. In states with few donors (Naive CD8) noise alone reaches 0.05.',
           fontsize=6.6, color=GRAY)
    er = er.set_index('unit').loc[order_units(er.unit)].reset_index()
    ax = C.ax(x + 2.45, y + 1.3, 3.0, .155 * len(er))
    for i, r in enumerate(er.itertuples()):
        for col, v, mk in ((COLOR['cis-eQTL'], r.egenes_r2_ge_0_05, 's'), (COLOR['age'], r.age_r2_ge_0_05, 'o'),
                           (COLOR['sex'], r.sex_r2_ge_0_05, 'o')):
            ax.scatter(max(v, .7), i, s=13, marker=mk, color=col, zorder=3, lw=0)
    ax.set_yticks(range(len(er)), [unit_label(u) for u in er.unit], fontsize=5.4)
    for t, u in zip(ax.get_yticklabels(), er.unit):
        t.set_color(lineage_color(u))
    ax.set_xscale('log')
    ax.set_xlim(.6, 2000)
    ax.set_xticks([1, 10, 100, 1000], ['≤1', '10', '100', '1,000'])
    ax.minorticks_off()
    ax.set_ylim(len(er) - .5, -.5)
    ax.grid(axis='x', color='#eef1f3', lw=.6)
    ax.set_xlabel('genes with R² ≥ 0.05', fontsize=6.2, color=GRAY)
    spines(ax, ('bottom',))
    ax.tick_params(axis='y', length=0)
    ax.legend(handles=[Line2D([], [], marker='s', ls='', color=COLOR['cis-eQTL'], markersize=4, label='cis lead SNP'),
                       Line2D([], [], marker='o', ls='', color=COLOR['age'], markersize=4, label='age'),
                       Line2D([], [], marker='o', ls='', color=COLOR['sex'], markersize=4, label='sex')],
              fontsize=5.6, frameon=False, loc='lower left', bbox_to_anchor=(0, 1.0), ncol=3, handletextpad=.2)
    return y + 1.3 + .155 * len(er) + .55


def panel_features(C, x, y, fm):
    C.panel(x, y, 'C', 'Which genes: constraint, regulators, specificity')
    C.text(x, y + .42, 'Joint logistic model of being an eGene or an mGene of a state, protein-coding genes, state ×\n'
           'expression-decile strata, SEs clustered by gene; OR per SD (95% CI). Hollow: state-specific genes.',
           fontsize=6.6, color=GRAY)
    outs = [('eGene (state)', 'cis-eQTL', 's', True), ('state-specific eGene', 'cis-eQTL', 's', False)]
    outs += [(f'{f} (state)', f, 'o', True) for f in FACTORS]
    outs += [('state-specific mGene (any factor)', 'any', 'o', False)]
    feats = list(FEAT)
    ax = C.ax(x + 2.6, y + 1.35, 2.4, .44 * len(feats))
    off = np.linspace(-.33, .33, len(outs))
    for i, ft in enumerate(feats):
        if i % 2:
            ax.axhspan(i - .5, i + .5, color='#f3f6f7', lw=0, zorder=0)
        for k, (o, kind, mk, filled) in enumerate(outs):
            r = fm[fm.outcome.eq(o) & fm.feature.eq(ft)]
            if not len(r):
                continue
            r = r.iloc[0]
            col = COLOR[kind]
            ax.plot([r.lo, r.hi], [i + off[k]] * 2, color=col, lw=1.0 if kind == 'cis-eQTL' else .7)
            ax.scatter(r.odds_ratio, i + off[k], s=20 if kind == 'cis-eQTL' else 10, marker=mk, zorder=3,
                       color=col if filled else 'white', edgecolor=col, lw=.8)
    ax.set_yticks(range(len(feats)), [FEAT[f] for f in feats], fontsize=5.8)
    forest(ax, len(feats), (.45, 2.6), [.5, .7, 1, 1.5, 2], 'odds ratio per SD')
    ax.set_ylim(len(feats) - .5, -.5)
    ax.legend(handles=[Line2D([], [], marker=mk, ls='', color=COLOR[k], markerfacecolor=COLOR[k] if fl else 'white',
                              markersize=4, label=('eGene' if fl else 'state-specific eGene') if k == 'cis-eQTL'
                              else (NAME[k] if fl else 'state-specific mGene')) for _, k, mk, fl in outs],
              fontsize=5.5, frameon=False, ncol=3, loc='lower left', bbox_to_anchor=(-1.1, 1.0), handletextpad=.2,
              columnspacing=.7)
    return y + 1.35 + .44 * len(feats) + .55


def dotgrid(ax, cells, nrows, sep=None, terms=None, breaks=None):
    """cells: list of (x position, DataFrame indexed by gene set with mh_or, z, q)."""
    terms = TERMS if terms is None else terms
    breaks = BREAKS if breaks is None else breaks
    for xx, sub in cells:
        for i, (s, _) in enumerate(terms):
            if s not in sub.index:
                continue
            r = sub.loc[s]
            lo = np.log2(r.mh_or) if np.isfinite(r.mh_or) and r.mh_or > 0 else (-3 if r.z < 0 else 3)
            size = 5 + 8 * min(-np.log10(max(r.q, 1e-12)), 8)
            ax.scatter(xx, i, s=size, color=CMAP(.5 + np.clip(lo, -2.5, 2.5) / 5), edgecolor=NAVY if r.q < .05 else 'none',
                       lw=.55, zorder=3)
    for b in breaks:
        ax.axhline(b - .5, color='#d5dde1', lw=.6)
    if sep is not None:
        ax.axvline(sep, color='#d5dde1', lw=.8)
    ax.set_yticks(range(nrows), [lab for _, lab in terms], fontsize=5.8)
    ax.set_ylim(nrows - .5, -.5)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)


def legend_dots(C, x, y):
    cax = C.ax(x, y, .1, 1.1)
    cb = C.fig.colorbar(plt.cm.ScalarMappable(cmap=CMAP, norm=plt.Normalize(-2.5, 2.5)), cax=cax)
    cb.set_label('log2 OR', fontsize=5.8, color=GRAY)
    cb.ax.tick_params(labelsize=5.4)
    lax = C.ax(x - .15, y + 1.4, .6, 1.0)
    for k, qv in enumerate([1e-2, 1e-4, 1e-8]):
        lax.scatter(0, k, s=5 + 8 * min(-np.log10(qv), 8), color='#9aa5ab')
        lax.text(.5, k, f'q {qv:.0e}', fontsize=5.4, va='center', color=GRAY)
    lax.set_xlim(-.5, 2.5)
    lax.set_ylim(2.6, -.6)
    lax.axis('off')


def legend_dots_h(C, x, y, below=False):
    cax = C.ax(x, y, 1.4, .09)
    cb = C.fig.colorbar(plt.cm.ScalarMappable(cmap=CMAP, norm=plt.Normalize(-2.5, 2.5)), cax=cax, orientation='horizontal')
    cb.set_label('log2 OR', fontsize=5.8, color=GRAY)
    cb.ax.tick_params(labelsize=5.4)
    lax = C.ax(x, y + .55, 2.2, .3) if below else C.ax(x + 1.9, y - .1, 2.2, .3)
    for k, qv in enumerate([1e-2, 1e-4, 1e-8]):
        lax.scatter(k * .7, 0, s=5 + 8 * min(-np.log10(qv), 8), color='#9aa5ab')
        lax.text(k * .7 + .1, 0, f'q {qv:.0e}', fontsize=5.4, va='center', color=GRAY)
    lax.set_xlim(-.2, 2.2)
    lax.set_ylim(-1, 1)
    lax.axis('off')


def panel_function(C, x, y, fo):
    C.panel(x, y, 'D', 'What the genes do')
    C.text(x, y + .42, 'GO BP / Hallmark over-representation within each state, stratified by the state\'s expression deciles,\n'
           'pooled over states (CMH). Left: eGenes and mGenes against the genes tested in the state. Right: eGene-only vs\n'
           'mGene-only genes of the state (red: more among eGene-only; blue: more among mGene-only). Size: −log10 q;\n'
           'ring: q < 0.05. No dot: < 3 genes of the set in the list, or > 500 tested genes (broad terms, left).',
           fontsize=6.6, color=GRAY)
    P = fo[fo.population.eq('pooled')]
    left = [('eGene', 'any', 'eGenes'), ('mGene', 'any', 'mGenes (any)')] + [('mGene', f, NAME[f]) for f in FACTORS]
    right = [('eGene only vs mGene only', 'any', 'any factor')] + [('eGene only vs mGene only', f, NAME[f]) for f in FACTORS]
    cw = .34
    ncol = len(left) + len(right)
    ax = C.ax(x + 2.45, y + 1.85, cw * ncol + .35, .24 * len(TERMS))
    cells = []
    for j, (lst, f, _) in enumerate(left + right):
        cells.append((j + (.8 if j >= len(left) else 0), P[P.list.eq(lst) & P.factor.eq(f)].set_index('set')))
    dotgrid(ax, cells, len(TERMS), sep=len(left) - .5 + .4)
    ticks = [j + (.8 if j >= len(left) else 0) for j in range(ncol)]
    ax.set_xticks(ticks, [lab for *_, lab in left + right], fontsize=5.8, rotation=50, ha='right')
    ax.set_xlim(-.6, ticks[-1] + .6)
    ax.text((len(left) - 1) / 2, -1.3, 'enrichment', ha='center', fontsize=6, color=GRAY)
    ax.text(len(left) + .8 + (len(right) - 1) / 2, -1.3, 'eGene-only vs mGene-only', ha='center', fontsize=6, color=GRAY)
    legend_dots(C, x + 2.45 + cw * ncol + .75, y + 1.95)
    return y + 1.85 + .24 * len(TERMS) + 1.05


def panel_context(C, x, y, ctx):
    C.panel(x, y, 'E', 'States vs sibling states and vs all cells: same definitions')
    C.text(x, y + .42, 'The 24 states. Filled: each state against the other states of its population (ordered pairs A → B; how\n'
           'states differ). Open: against all cells of the population (what the state level adds; never the comparator\n'
           "for specificity). For genes significant in A (eQTL: at A's lead SNP): same sign and π1 in the reference; not\n"
           'seen = no same-sign P < 0.05 (in any sibling: state-specific); ρ of effects. Bar: median.',
           fontsize=6.6, color=GRAY)
    d = ctx
    kinds = ['cis-eQTL'] + FACTORS
    mets = [('state -> sibling: same sign', 'state -> all cells: same sign', 'same sign in the reference'),
            ('state -> sibling: pi1', 'state -> all cells: pi1', 'π1 in the reference'),
            ('state -> siblings: not seen', 'state -> all cells: not seen', 'not seen (in any sibling = state-specific)'),
            ('state pair: Spearman of effects', 'state vs all cells: Spearman of effects', 'ρ of effects')]
    rng = np.random.default_rng(3)
    for m, (ms, ma, lab) in enumerate(mets):
        ax = C.ax(x + .55 + (m % 2) * 3.3, y + 1.55 + (m // 2) * 1.95, 2.65, 1.35)
        for k, kind in enumerate(kinds):
            for met, off, filled in ((ms, -.2, True), (ma, .2, False)):
                v = d[d.kind.eq(kind) & d.metric.eq(met)].value.dropna()
                if not len(v):
                    continue
                ax.scatter(k + off + rng.uniform(-.08, .08, len(v)), v, s=5, facecolor=COLOR[kind] if filled else 'white',
                           edgecolor=COLOR[kind], lw=.5, alpha=.75)
                ax.plot([k + off - .14, k + off + .14], [v.median()] * 2, color=COLOR[kind], lw=1.5)
                if 'not seen' in met:
                    ax.text(k + off, min(.58, v.max() + .03), f'{100 * v.median():.0f}', ha='center', fontsize=4.8,
                            color=GRAY)
        ax.set_xticks(range(len(kinds)), [NAME[k] for k in kinds], fontsize=5.6, rotation=40, ha='right')
        ax.set_xlim(-.6, len(kinds) - .4)
        ax.set_title(lab, fontsize=6.2, color=NAVY, loc='left')
        ax.set_ylim(*((.6, 1.01) if 'same sign' in ms else (-.02, .62) if 'not seen' in ms else (.2, 1.02)))
        spines(ax)
        if m == 0:
            ax.legend(handles=[Line2D([], [], marker='o', ls='', color=GRAY, markersize=3.4, label='sibling states'),
                               Line2D([], [], marker='o', ls='', color=GRAY, markerfacecolor='white', markersize=3.4,
                                      label='all cells')],
                      fontsize=5.4, frameon=False, loc='lower left', handletextpad=.2)
    return y + 1.55 + 2 * 1.95 + .3


def panel_markers(C, x, y, mk, so):
    C.panel(x, y, 'F', 'State markers and state-specific genes')
    p = so[so.unit.eq('pooled')].iloc[0]
    C.text(x, y + .42, 'Mantel–Haenszel OR (state × decile strata, 95% CI) of being a marker of the state (≥ 0.5 log2 CPM\n'
           'above the sibling states). Hollow: state-specific genes (not seen in any sibling state).\n'
           f'State-specific eGenes ({fmt_n(p.specific_egenes)}) and state-specific mGenes ({fmt_n(p.specific_mgenes)}) share '
           f'{int(p.both_specific)} genes (OR {p.mh_or:.2f}, {p.lo:.2f}–{p.hi:.2f}).', fontsize=6.6, color=GRAY)
    d = mk[mk.unit.eq('pooled')].set_index('list')
    rows = [('eGene', 'cis-eQTL', True), ('state-specific eGene', 'cis-eQTL', False), ('mGene any', 'any', True),
            ('state-specific mGene any', 'any', False)] + [(f'mGene {f}', f, True) for f in FACTORS]
    ax = C.ax(x + 1.75, y + 1.4, 2.4, .27 * len(rows))
    for i, (lst, kind, filled) in enumerate(rows):
        if lst not in d.index:
            continue
        r = d.loc[lst]
        col = COLOR[kind]
        ax.plot([r.lo, r.hi], [i, i], color=col, lw=1.0)
        ax.scatter(r.mh_or, i, s=18, marker='s' if kind == 'cis-eQTL' else 'o', color=col if filled else 'white',
                   edgecolor=col, lw=.8, zorder=3)
        ax.text(5.6, i, fmt_n(r.genes), fontsize=5.4, color=GRAY, va='center')
    labels = {'eGene': 'eGenes', 'state-specific eGene': 'state-specific eGenes', 'mGene any': 'mGenes (any factor)',
              'state-specific mGene any': 'state-specific mGenes'}
    ax.set_yticks(range(len(rows)), [labels.get(lst, f'mGenes · {NAME[k]}') for lst, k, _ in rows], fontsize=5.8)
    forest(ax, len(rows), (.5, 5), [.5, 1, 2, 4], 'odds ratio of being a state marker')
    return y + 1.4 + .27 * len(rows) + .55


def panel_gwas(C, x, y, gw, ntraits):
    C.panel(x, y, 'G', 'Nearest genes of GWAS loci')
    C.text(x, y + .42, 'Nearest protein-coding gene of each genome-wide-significant lead (MHC\n'
           f'excluded). Top: any of {ntraits} immune-mediated diseases. Bottom: the GWAS of\n'
           'the same disease (30 SLE and 34 COVID-19 genes). Pooled over states;\n'
           'a gene counts once per state, so the CIs are too narrow.', fontsize=6.6, color=GRAY)
    rows = [(f, 'immune', NAME[f]) for f in FACTORS + ['any']]
    rows += [('SLE', 'SLE only', 'SLE GWAS × SLE'), ('COVID', 'COVID-19', 'COVID-19 GWAS × COVID-19')]
    sets = [('eGene', 's', 'eGenes'), ('mGene', 'o', 'mGenes'), ('both', 'D', 'both')]
    off = {'eGene': -.22, 'mGene': 0, 'both': .22}
    d = gw[gw.unit.eq('pooled')]
    ax = C.ax(x + 1.45, y + 1.6, 2.6, .36 * len(rows))
    for i, (f, g, _) in enumerate(rows):
        for s, mk, _ in sets:
            r = d[d.factor.eq(f) & d.gwas.eq(g) & d.gene_set.eq(s)]
            if not len(r) or not np.isfinite(r.mh_or.iloc[0]) or r.mh_or.iloc[0] <= 0:
                continue
            r = r.iloc[0]
            col = COLOR['cis-eQTL'] if s == 'eGene' else COLOR[f]
            ax.plot([max(r.lo, .06), min(r.hi, 8)], [i + off[s]] * 2, color=col, lw=.8)
            ax.scatter(r.mh_or, i + off[s], marker=mk, s=14, color=col if s != 'both' else 'white', edgecolor=col, lw=.8,
                       zorder=3)
    ax.axhline(len(FACTORS) + .5, color='#d5dde1', lw=.8)
    ax.set_yticks(range(len(rows)), [lab for *_, lab in rows], fontsize=5.8)
    forest(ax, len(rows), (.1, 6), [.1, .25, .5, 1, 2, 4], 'odds ratio of being a GWAS nearest gene')
    ax.legend(handles=[Line2D([], [], marker=mk, ls='', color=GRAY, markerfacecolor='white' if s == 'both' else GRAY,
                              markersize=4, label=lab) for s, mk, lab in sets],
              fontsize=5.6, frameon=False, loc='lower left', bbox_to_anchor=(0, 1.0), ncol=3, handletextpad=.2)
    return y + 1.6 + .36 * len(rows) + .55


def panel_examples(C, x, y, bg):
    C.panel(x, y, 'H', 'Genes that are both, in the same state')
    C.text(x, y + .42, 'eGene and mGene of the same state, best-ranked by both q values (ribosomal and mitochondrial genes\n'
           'left out). State; eQTL R²; log2 FC with the factor; *e / *m: state-specific eQTL / association (vs siblings).',
           fontsize=6.6, color=GRAY)
    yy = y + 1.05
    for f in FACTORS:
        d = bg[bg.factor.eq(f) & ~bg.gene.str.match(RIBO)].sort_values('rank_score').drop_duplicates('gene').head(4)
        items = []
        for r in d.itertuples():
            star = ('*e' if r.specific_egene else '') + ('*m' if r.specific_mgene else '')
            items.append(f'{r.gene}{star} ({unit_label(r.unit)}; {r.eqtl_r2:.2f}; {r.logfc:+.2f})')
        C.text(x, yy, NAME[f], fontsize=6.4, color=COLOR[f], weight='bold')
        C.text(x + 1.05, yy, ';  '.join(items[:2]) + (';\n' + ';  '.join(items[2:]) if len(items) > 2 else ''),
               fontsize=6.0, color=NAVY, linespacing=1.35)
        yy += .44
    return yy + .3


def draw_p1(C, data):
    C.text(.3, .25, 'FIGURE S6', color=TEAL, weight='bold', fontsize=12)
    C.text(.3, .5, 'Genes under genetic control vs genes that follow host factors and disease, within cell states',
           color=NAVY, weight='bold', fontsize=19)
    C.text(.3, 1.02, 'eGenes: cis-eQTL q < 0.05 in a state (OneK1K, Figure 6). mGenes: expression in the same state changes with '
           'age, sex, CMV, COVID-19, sepsis or SLE (q < 0.05, Figure 5). The 24 states\ntested for eQTL; every comparison '
           'is made within a state and matched on that state\'s expression (OneK1K mean log2 CPM deciles); pooled values '
           'combine the per-state tables (page 2: each state).', fontsize=9.2, color=GRAY)
    ya = panel_overlap(C, .3, 1.6, data['ov_s'])
    yb = panel_variance(C, 6.0, 1.6, data['er'])
    yc = panel_features(C, 12.15, 1.6, data['fm_s'])
    top = max(ya, yb, yc) + .1
    C.rule(top)
    yd = panel_function(C, .3, top + .15, data['fo_s'])
    ye = panel_context(C, 9.6, top + .15, data['ctx'])
    top2 = max(yd, ye) + .1
    C.rule(top2)
    yf = panel_markers(C, .3, top2 + .15, data['mk'], data['so'])
    yg = panel_gwas(C, 5.85, top2 + .15, data['gw_s'], data['ntraits'])
    yh = panel_examples(C, 10.55, top2 + .15, data['bg_s'])
    return max(yf, yg, yh) + .45


# ===================================================================================================== page 2
def state_table(data):
    """One row per state (and per population, all cells): overlap ORs by factor, marker and GWAS ORs, counts."""
    ov_s, ov_p, mk, gw_s, gw_p = data['ov_s'], data['ov_p'], data['mk'], data['gw_s'], data['gw_p']
    units = order_units(ov_s.unit[ov_s.unit.ne('pooled')].unique())
    rows = []
    for u in units + [f'{p}/ALL' for p in POPS]:
        g, s = u.split('/')
        r = dict(unit=u)
        if s == 'ALL':
            o = ov_p[ov_p.group.eq(g) & ov_p.level.eq('population')].set_index('factor')
            o = o.rename(columns={'metadata_genes': 'mgenes'})
            gw = gw_p[gw_p.population.eq(g) & gw_p.factor.eq('any') & gw_p.gwas.eq('immune')].set_index('gene_set')
            mkk = None
        else:
            o = ov_s[ov_s.unit.eq(u)].set_index('factor')
            gw = gw_s[gw_s.unit.eq(u) & gw_s.factor.eq('any') & gw_s.gwas.eq('immune')].set_index('gene_set')
            mkk = mk[mk.unit.eq(u)].set_index('list')
        c = o.loc['any'] if 'any' in o.index else None
        r.update(egenes=c.egenes if c is not None else np.nan, mgenes=c.mgenes if c is not None else np.nan,
                 both=c.both if c is not None else np.nan)
        for f in FACTORS + ['any']:
            r[f'ov_{f}'] = o.mh_or.get(f, np.nan)
            r[f'ovp_{f}'] = o.mh_p.get(f, np.nan)
        for key, lst in (('mk_e', 'eGene'), ('mk_m', 'mGene any')):
            r[key] = mkk.mh_or.get(lst, np.nan) if mkk is not None else np.nan
            r[key + '_p'] = mkk.p.get(lst, np.nan) if mkk is not None else np.nan
        for key, lst in (('gw_e', 'eGene'), ('gw_m', 'mGene')):
            r[key] = gw.mh_or.get(lst, np.nan)
            r[key + '_p'] = gw.p.get(lst, np.nan)
        rows.append(r)
    t = pd.DataFrame(rows)
    for f in FACTORS + ['any']:
        t[f'ovq_{f}'] = bh(t[f'ovp_{f}'])
    for key in ('mk_e', 'mk_m', 'gw_e', 'gw_m'):
        t[key + '_q'] = bh(t[key + '_p'])
    return t


def panel_state_table(C, x, y, data):
    C.panel(x, y, 'A', 'Each state')
    C.text(x, y + .42, 'Mantel–Haenszel OR over the expression deciles of the state (colour: log2 OR; bold: BH q < 0.05 within\n'
           'the column; grey: not estimable). Overlap: eGene × mGene of the factor. Marker: being a state marker. GWAS:\n'
           'being the nearest gene of an immune-disease lead (mGene: any factor). Below the line: all cells of each population.',
           fontsize=6.6, color=GRAY)
    t = state_table(data)
    cols = [(f'ov_{f}', f'ovq_{f}', NAME[f]) for f in FACTORS + ['any']]
    cols += [('mk_e', 'mk_e_q', 'eGene'), ('mk_m', 'mk_m_q', 'mGene')]
    cols += [('gw_e', 'gw_e_q', 'eGene'), ('gw_m', 'gw_m_q', 'mGene')]
    xpos = [j + (.4 if j >= 7 else 0) + (.4 if j >= 9 else 0) for j in range(len(cols))]
    rh = .2
    ax = C.ax(x + 2.9, y + 2.0, .44 * (xpos[-1] + 4.2), rh * len(t))
    for i, r in enumerate(t.to_dict('records')):
        for (c, qc, _), xj in zip(cols, xpos):
            v = r[c]
            if not np.isfinite(v) or v <= 0:
                ax.add_patch(plt.Rectangle((xj - .5, i - .5), 1, 1, color='#eef1f3', lw=0))
                continue
            ax.add_patch(plt.Rectangle((xj - .5, i - .5), 1, 1, color=CMAP(.5 + np.clip(np.log2(v), -1.5, 1.5) / 3), lw=0))
            q = r.get(qc, np.nan)
            ax.text(xj, i, f'{v:.2f}', ha='center', va='center', fontsize=4.8,
                    color='white' if abs(np.log2(v)) > 1 else NAVY, weight='bold' if np.isfinite(q) and q < .05 else 'normal')
        cnt = ' / '.join(fmt_n(r[k]) if np.isfinite(r[k]) else '–' for k in ('egenes', 'mgenes', 'both'))
        ax.text(xpos[-1] + .9, i, cnt, fontsize=5.0, color=GRAY, va='center', ha='left')
    n_states = int((~t.unit.str.endswith('/ALL')).sum())
    ax.axhline(n_states - .5, color=NAVY, lw=.8)
    ax.set_xlim(-.5, xpos[-1] + 4.2)
    ax.set_ylim(len(t) - .5, -.5)
    ax.set_yticks(range(len(t)), [unit_label(u, 30) for u in t.unit], fontsize=5.3)
    for tl, u in zip(ax.get_yticklabels(), t.unit):
        tl.set_color(lineage_color(u))
    ax.set_xticks(xpos, [lab for *_, lab in cols], fontsize=5.6, rotation=45, ha='left')
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    for xm, lab in ((3, 'overlap with mGenes of'), (7.9, 'state marker'), (10.3, 'immune GWAS')):
        ax.text(xm, -4.4, lab, ha='center', fontsize=6, color=NAVY, weight='bold')
    ax.text(xpos[-1] + .9, -4.4, 'eGenes / mGenes / both', ha='left', fontsize=6, color=NAVY, weight='bold')
    return y + 2.0 + rh * len(t) + .5


def panel_state_function(C, x, y, fo_s, fo_p):
    C.panel(x, y, 'B', 'eGene-only vs mGene-only genes, state by state')
    C.text(x, y + .42, 'CMH OR over the expression deciles of each state (any factor; red: more among eGene-only genes;\n'
           'ring: q < 0.05 within the state); last columns: pooled over states and over cell types (all cells).',
           fontsize=6.6, color=GRAY)
    units = order_units([u for u in fo_s.population.unique() if u != 'pooled'])
    lst = 'eGene only vs mGene only'
    sel = fo_s.factor.eq('any') & fo_s.list.eq(lst)
    cells = [(j, fo_s[sel & fo_s.population.eq(u)].set_index('set')) for j, u in enumerate(units)]
    cells.append((len(units) + .6, fo_s[sel & fo_s.population.eq('pooled')].set_index('set')))
    cells.append((len(units) + 1.6, fo_p[fo_p.factor.eq('any') & fo_p.list.eq(lst) & fo_p.population.eq('pooled')].set_index('set')))
    cw = .165
    ax = C.ax(x + 2.05, y + 1.3, cw * (len(units) + 2) + .45, .24 * len(TERMS))
    dotgrid(ax, cells, len(TERMS), sep=len(units) + .05)
    ticks = list(range(len(units))) + [len(units) + .6, len(units) + 1.6]
    ax.set_xticks(ticks, [unit_label(u) for u in units] + ['pooled states', 'pooled cell types'], fontsize=5.2, rotation=60,
                  ha='right')
    for tl, u in zip(ax.get_xticklabels(), units):
        tl.set_color(lineage_color(u))
    ax.set_xlim(-.6, ticks[-1] + .6)
    yl = y + 1.3 + .24 * len(TERMS) + 1.25
    legend_dots_h(C, x + 2.05, yl)
    return yl + .7


def panel_reproducibility(C, x, y, rr):
    C.panel(x, y, 'C', 'Agreement between cohorts (all cells)')
    C.text(x, y + .42, 'mGenes: DE genes of one cohort or study with the same sign (light) or the same sign and\n'
           'P < 0.05 (dark) in another (median over pairs; CMV and SLE have one source). eQTL: our eGenes vs the\n'
           'published OneK1K eQTL — same donors, so this checks the analysis, not an independent cohort.',
           fontsize=6.6, color=GRAY)
    d = rr[rr.level.eq('population')].copy()
    d['kind'] = np.where(d.factor.str.startswith('cis-eQTL'), 'cis-eQTL', d.factor)
    order = ['cis-eQTL'] + [f for f in FACTORS if f in set(d.kind)]
    ax = C.ax(x + .55, y + 1.3, 3.0, 1.6)
    for k, kind in enumerate(order):
        r = d[d.kind.eq(kind)].iloc[0]
        col = COLOR[kind]
        ax.bar(k, r.same_sign, color=col, alpha=.35, width=.65, hatch='///' if kind == 'cis-eQTL' else None,
               edgecolor=col if kind == 'cis-eQTL' else 'none', lw=0)
        if kind != 'cis-eQTL':
            ax.bar(k, r.replicated, color=col, width=.65)
        note = 'same donors' if kind == 'cis-eQTL' else f'{int(r.pairs)} pairs'
        ax.text(k, r.same_sign + .02, f'{100 * r.same_sign:.0f}%\n{note}', ha='center', fontsize=5.2, color=GRAY)
    ax.axhline(.5, color=MUTED, lw=.6, ls='--')
    ax.set_xticks(range(len(order)), [NAME[k] for k in order], fontsize=5.8)
    ax.set_ylim(0, 1.2)
    ax.set_ylabel('share of genes', fontsize=6.2, color=GRAY)
    spines(ax)
    return y + 1.3 + 1.6 + .55


def panel_celltype_features(C, x, y, fm_p):
    C.panel(x, y, 'D', 'Gene features by cell type (all cells)')
    C.text(x, y + .42, 'The joint model of page 1C at the cell-type level, fitted in each population: OR per SD for eGenes\n'
           '(square) and mGenes of any factor (circle); pooled = population × decile strata.', fontsize=6.6, color=GRAY)
    feats = ['loeuf', 'tf', 'log_ppi_degree', 'tau']
    labs = {'loeuf': 'LOEUF', 'tf': 'transcription factor', 'log_ppi_degree': 'PPI partners', 'tau': 'τ (cell-type specificity)'}
    pops = POPS + ['pooled']
    d = fm_p[fm_p.model.eq('joint')]
    for k, ft in enumerate(feats):
        ax = C.ax(x + 1.45 + k * 1.45, y + 1.15, 1.15, .26 * len(pops))
        for i, p in enumerate(pops):
            for o, mk, col, dy in (('eGene (all cells)', 's', COLOR['cis-eQTL'], -.14), ('any factor (population)', 'o', COLOR['any'], .14)):
                r = d[d.population.eq(p) & d.outcome.eq(o) & d.feature.eq(ft)]
                if not len(r):
                    continue
                r = r.iloc[0]
                ax.plot([r.lo, r.hi], [i + dy] * 2, color=col, lw=.7)
                ax.scatter(r.odds_ratio, i + dy, marker=mk, s=10, color=col, zorder=3)
        ax.set_title(labs[ft], fontsize=6.2, color=NAVY)
        forest(ax, len(pops), (.35, 3), [.5, 1, 2], '')
        ax.set_yticks(range(len(pops)), [DISPLAY.get(p, 'pooled') for p in pops] if k == 0 else [''] * len(pops), fontsize=5.6)
    return y + 1.15 + .26 * len(pops) + .5


def draw_p2(C, data):
    C.text(.3, .25, 'FIGURE S6 (continued)', color=TEAL, weight='bold', fontsize=12)
    C.text(.3, .5, 'Each state, and the cell-type (all cells) level for reference', color=NAVY, weight='bold', fontsize=19)
    ya = panel_state_table(C, .3, 1.15, data)
    yb = panel_state_function(C, 10.35, 1.15, data['fo_s'], data['fo_p'])
    top = max(ya, yb) + .05
    C.rule(top)
    yc = panel_reproducibility(C, .3, top + .15, data['rr'])
    yd = panel_celltype_features(C, 5.4, top + .15, data['fm_p'])
    return max(yc, yd) + .35


def load():
    t = pd.read_table
    data = dict(ov_s=t(RES / 'overlap_state.tsv'), ov_p=t(RES / 'overlap.tsv'), er=t(RES / 'effect_size_state.tsv'),
                fm_s=t(RES / 'feature_models_state.tsv'), fm_p=t(RES / 'feature_models.tsv'),
                fo_s=t(RES / 'function_ora_state.tsv.gz'), fo_p=t(RES / 'function_ora.tsv.gz'), ctx=t(RES / 'context_state.tsv'),
                mk=t(RES / 'markers_state.tsv'), so=t(RES / 'state_specific_state.tsv'), gw_s=t(RES / 'gwas_state.tsv'),
                gw_p=t(RES / 'gwas.tsv'), bg_s=t(RES / 'both_genes_state.tsv'), rr=t(RES / 'reproducibility.tsv'))
    near = t(RES / 'gwas_nearest_genes.tsv.gz')
    data['ntraits'] = near[near.kind.eq('immune')].trait.nunique()
    return data


def render(draw, data, W=17.5):
    probe = Canvas(W, 40)
    H = draw(probe, data)
    plt.close(probe.fig)
    C = Canvas(W, H)
    draw(C, data)
    return C, H


def figure_s6():
    data = load()
    pages = []
    for k, draw in enumerate((draw_p1, draw_p2), start=1):
        C, H = render(draw, data)
        C.text(.3, H - .15, 'Expression deciles: OneK1K mean log2(1 + CPM) of the state (or population); both kinds of gene '
               'are easier to detect when well expressed. Partial R² = t² / (t² + residual df).', fontsize=7, color=GRAY,
               va='bottom')
        C.fig.savefig(OUT / f'Figure_S6_p{k}.png', dpi=160)
        pages.append(C.fig)
    with PdfPages(OUT / 'Figure_S6.pdf') as pdf:
        for fig in pages:
            pdf.savefig(fig)
    for fig in pages:
        plt.close(fig)
    old = OUT / 'Figure_S6.png'
    if old.exists():
        old.unlink()
    print('Figure S6 written (2 pages)', flush=True)


if __name__ == '__main__':
    figure_s6()
