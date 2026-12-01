"""Figure 6: genetic effects on expression within cell states (OneK1K state-level cis-eQTL), compared between states and
with all cells of each population (D-F), and woven together with their comparison with mGenes, the host-factor and
disease associations of Figure 5 in the same states (F, I-K; the full comparison is Figure S6).
Two references, with the same definitions: the sibling states (the other states of the same population) show how states
differ, and state-specific always means not seen in any sibling state; all cells of the population (the cell-type level)
show what the state level adds. A cell type mixes its states, so all cells are never the comparator for specificity.

usage: figure_eqtl.py

Inputs: eqtl/results/ (eq_scan.py, eq_summary.py; sharing.tsv from eq_sharing.py), egene_vs_meta/results/ (D-F, I-K);
for the genotype examples the PLINK release and the donor x state
pseudobulks (private/figure6/), shown only as aggregate box plots. Output: figures/Figure_6.{pdf,png}.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import PercentFormatter
from matplotlib.transforms import blended_transform_factory

from figures import BASE, DISPLAY, GRAY, LINEAGE, LINEAGE_COLOR, MUTED, NAVY, OUT, TEAL, Canvas
from figure3 import lineage_color, short
from figure_s6 import COLOR as KCOLOR, FACTORS as KFACTORS, NAME as KNAME, RIBO, dotgrid, forest, legend_dots_h

RES = BASE / 'eqtl' / 'results'
EM = BASE / 'egene_vs_meta' / 'results'
MAIN_TERMS = [
    ('GOBP_PEPTIDE_ANTIGEN_ASSEMBLY_WITH_MHC_CLASS_II_PROTEIN_COMPLEX', 'MHC class II peptide assembly'),
    ('GOBP_ANTIGEN_PROCESSING_AND_PRESENTATION_OF_PEPTIDE_ANTIGEN_VIA_MHC_CLASS_I', 'MHC class I antigen presentation'),
    ('GOBP_CELLULAR_OXIDANT_DETOXIFICATION', 'cellular oxidant detoxification'),
    ('GOBP_POSITIVE_REGULATION_OF_NATURAL_KILLER_CELL_MEDIATED_CYTOTOXICITY', 'NK cell cytotoxicity (+ regulation)'),
    ('GOBP_RNA_SPLICING_VIA_TRANSESTERIFICATION_REACTIONS', 'RNA splicing'),
    ('GOBP_NUCLEAR_TRANSPORT', 'nuclear transport'),
    ('GOBP_CHROMATIN_REMODELING', 'chromatin remodeling'),
    ('GOBP_DNA_REPAIR', 'DNA repair'),
    ('HALLMARK_E2F_TARGETS', 'Hallmark E2F targets'),
    ('HALLMARK_INTERFERON_ALPHA_RESPONSE', 'Hallmark IFN-α response'),
    ('HALLMARK_INTERFERON_GAMMA_RESPONSE', 'Hallmark IFN-γ response'),
    ('HALLMARK_TNFA_SIGNALING_VIA_NFKB', 'Hallmark TNFα via NF-κB'),
    ('HALLMARK_IL6_JAK_STAT3_SIGNALING', 'Hallmark IL6–JAK–STAT3'),
    ('HALLMARK_INFLAMMATORY_RESPONSE', 'Hallmark inflammatory response'),
]
MAIN_BREAKS = (4, 9)
SQ = Path('/public/slst/home/wangwl1/PBMC/StateQTL')
INTERP = {'cell program', 'activation / immediate-early', 'interferon response'}
GROUPS = ['CD4_Naive', 'CD4_TCM', 'CD8_Naive', 'CD8_memory', 'NK', 'B_naive', 'CD14_Mono']
MATCH = {'CD4_Naive': 'CD4 NC', 'CD4_TCM': 'CD4 NC', 'CD8_Naive': 'CD8 NC', 'CD8_memory': 'CD8 ET', 'NK': 'NK',
         'B_naive': 'B IN', 'CD14_Mono': 'Mono C'}
UP, DOWN = '#a04b3e', '#287b89'
# short state names for the state x state panel (eqtl/results/summary.tsv suggested_name, shortened)
STATE_SHORT = {
    'CD4_Naive/S1': 'ribosome-high', 'CD4_Naive/S2': 'long-transcript', 'CD4_Naive/S3': 'immediate-early',
    'CD4_TCM/S1': 'CCR7-high', 'CD4_TCM/S2': 'TSHZ2+ naive-like', 'CD4_TCM/S3': 'GZMK+ HOPX+',
    'CD4_TCM/S4': 'skin-homing-like', 'CD4_TCM/S5': 'Th17-like', 'CD4_TCM/S6': 'Tfh-like', 'CD4_TCM/S7': 'Treg-like',
    'CD8_Naive/S1': 'ribosome-high', 'CD8_Naive/S2': 'long-transcript',
    'CD8_memory/S1': 'TEMRA-like GZMB+', 'CD8_memory/S2': 'GZMK+ EM', 'CD8_memory/S3': 'CM-like',
    'CD8_memory/S4': 'NK-like', 'CD8_memory/S5': 'TEMRA-like GZMH+',
    'NK/S1': 'CD3+ LAG3+', 'NK/S2': 'mature CD56dim', 'NK/S3': 'AREG+ CD56dim', 'NK/S4': 'CD56bright-like',
    'NK/S5': 'terminal CD56dim', 'B_naive/S1': 'ribosome-high', 'B_naive/S2': 'activated EGR1+'}
NOTSEEN = LinearSegmentedColormap.from_list('notseen', ['#fbf8f3', '#f3c99b', '#d07a2e', '#7a3410'])
SHARE_LAYOUT = [('CD4_Naive', 'CD4_TCM'), ('CD8_Naive', 'CD8_memory'), ('NK', 'B_naive')]  # columns of blocks


def spines(ax, keep=('left', 'bottom')):
    for sp in ('top', 'right', 'left', 'bottom'):
        ax.spines[sp].set_visible(sp in keep)
    ax.tick_params(labelsize=6)


def label(g, st):
    return f'{DISPLAY[g]} · all cells' if st == 'ALL' else short(f'{g}/{st}')


# ------------------------------------------------------------------------------------------- panel A
def panel_power(C, x, y, summ, L='A'):
    C.panel(x, y, L, 'eGenes in each state and for all cells')
    C.text(x, y + .42, 'Genes with a cis-eQTL (BH q < 0.05 over Bonferroni-per-gene P) against the number of genotyped\n'
           'OneK1K donors; diamond: all cells of the population; open: likely technical or admixture state.', fontsize=6.8,
           color=GRAY)
    ax = C.ax(x + .5, y + 1.05, 4.6, 3.0)
    for r in summ.itertuples():
        col = LINEAGE_COLOR[LINEAGE[r.group]]
        if r.state == 'ALL':
            ax.scatter(r.donors, r.egenes, s=46, marker='D', color=col, edgecolor='white', lw=.6, zorder=4)
            ax.annotate(DISPLAY[r.group], (r.donors, r.egenes), xytext=(4, 3), textcoords='offset points', fontsize=5.8,
                        color=col)
        else:
            tech = r.interpretation not in INTERP
            ax.scatter(r.donors, r.egenes, s=20, color='white' if tech else col, edgecolor=col, lw=.8, zorder=3)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('genotyped donors', fontsize=6.4, color=GRAY)
    ax.set_ylabel('eGenes', fontsize=6.4, color=GRAY)
    ax.set_xticks([100, 200, 400, 800], ['100', '200', '400', '800'])
    ax.set_yticks([30, 100, 300, 1000, 2000], ['30', '100', '300', '1,000', '2,000'])
    ax.minorticks_off()
    spines(ax)
    ax.legend(handles=[Patch(color=c, label=k) for k, c in LINEAGE_COLOR.items() if k in ('T', 'NK', 'B', 'Myeloid')],
              fontsize=5.8, frameon=False, loc='upper left', handlelength=1)
    return y + 4.5


# ------------------------------------------------------------------------------------------- panels D and E
def panel_sharing(C, x, y, pairs, L='D'):
    C.panel(x, y, L, 'eGenes compared between states, and with all cells')
    C.text(x, y + .42, "Share (%) of a state's eGenes (row) not seen in another state of the population or in all cells (column): no\n"
           "same-sign P < 0.05 at the row state's lead SNP, each state with its own model. Sibling states show how states\n"
           'differ; all cells, what the state level adds. Columns with fewer donors see less (power; e.g. memory CD8 S4).',
           fontsize=6.6, color=GRAY)
    cell, lw, gap = .18, .98, .35
    norm = plt.Normalize(0, .4)
    sts = {g: sorted(set(pairs.state_a[pairs.group.eq(g)]), key=lambda v: int(v[1:])) for g in pairs.group.unique()}
    xx, bottoms, xs = x + .05, [], []
    for col in SHARE_LAYOUT:
        col = [g for g in col if g in sts]
        width = max(len(sts[g]) for g in col) + 1 + gap
        yy = y + 1.2
        for g in col:
            st = sts[g]
            n = len(st)
            d = pairs[pairs.group.eq(g)].set_index(['state_a', 'state_b']).share_seen
            C.text(xx, yy, DISPLAY[g], fontsize=6.6, color=LINEAGE_COLOR[LINEAGE[g]], weight='bold')
            ax = C.ax(xx + lw, yy + .4, (n + 1 + gap) * cell, n * cell)
            for i, a in enumerate(st):
                for j, b in enumerate(st + ['ALL']):
                    xj = j + (gap if b == 'ALL' else 0)
                    if a == b:
                        ax.add_patch(Rectangle((xj - .5, i - .5), 1, 1, facecolor='#e9edef', edgecolor='white', lw=.4))
                        continue
                    if (a, b) not in d.index:
                        continue
                    v = 1 - d[(a, b)]
                    ax.add_patch(Rectangle((xj - .5, i - .5), 1, 1, facecolor=NOTSEEN(norm(v)), edgecolor='white', lw=.4))
                    ax.text(xj, i, f'{100 * v:.0f}', ha='center', va='center', fontsize=4.6,
                            color='white' if v > .2 else NAVY)
            ax.set_xlim(-.5, n + gap + .5)
            ax.set_ylim(n - .5, -.5)
            ax.set_xticks([j + (gap if j == n else 0) for j in range(n + 1)], st + ['all'], fontsize=5.2)
            ax.xaxis.tick_top()
            ax.set_yticks(range(n), [f'{s}  {STATE_SHORT.get(f"{g}/{s}", "")}' for s in st], fontsize=5.2)
            ax.tick_params(length=0, pad=1.5, colors=NAVY)
            for sp in ax.spines.values():
                sp.set_visible(False)
            yy += .4 + n * cell + .3
        bottoms.append(yy)
        xs.append(xx)
        xx += lw + width * cell + .2
    cb = C.ax(xs[-1] + lw, bottoms[-1] + .05, 1.05, .08)
    cb.imshow(np.linspace(0, .4, 200)[None, :], aspect='auto', cmap=NOTSEEN, extent=(0, 40, 0, 1))
    cb.set_yticks([])
    cb.set_xticks([0, 10, 20, 30, 40], ['0', '10', '20', '30', '40%'])
    cb.tick_params(labelsize=5.2, length=2, colors=GRAY)
    cb.set_xlabel('not seen (grey: the state itself)', fontsize=5.6, color=GRAY, labelpad=2)
    for sp in cb.spines.values():
        sp.set_visible(False)
    return max(max(bottoms), bottoms[-1] + .55) + .1


def panel_two_refs(C, x, y, ec, eg, L='E'):
    C.panel(x, y, L, 'eGenes against siblings and all cells')
    C.text(x, y + .42, 'Gene level: the eGenes of ≥ 1 state of a population (= 100%), against its\n'
           'sibling states (eQTL in ≥ 2 states; in one state, seen in a sibling; or specific\n'
           'to one state) and against all cells (also an all-cells eGene; seen there, same\n'
           'sign and P < 0.05 at the state lead SNP; or not seen). Right: state-specific\n'
           'eGenes; eGenes the state level adds to the all-cells scan (not seen there).', fontsize=6.6, color=GRAY)
    order = [g for g in GROUPS if g in set(ec.group)]
    e = ec.set_index('group')
    sib = [('in_2plus_states', TEAL, 'eQTL in ≥ 2 states'), ('one_state_seen_in_sibling', '#8fcfc6', 'one state, seen in a sibling'),
           ('one_state_specific', '#d07a2e', 'specific to one state'), ('one_state_untested', '#e3e8ea', 'siblings not testable')]
    allc = [('#2b4c6f', 'also an eGene for all cells'), ('#a9bccd', 'seen for all cells, not an eGene'),
            ('#7a3410', 'not seen for all cells')]
    for k, (title, items) in enumerate((('vs sibling states', [(c, lab) for _, c, lab in sib]), ('vs all cells', allc))):
        lg = C.ax(x + .05 + k * 2.1, y + 1.08, 2.0, .5)
        lg.axis('off')
        lg.legend(handles=[Patch(color=c, label=lab) for c, lab in items], title=title, title_fontsize=5.8, fontsize=5.4,
                  frameon=False, loc='upper left', handlelength=1, borderaxespad=0)
    h = .46
    ax = C.ax(x + 1.3, y + 1.85, 1.85, h * (len(order) + .05))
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
        ax.text(-.03, i - .19, 'siblings', transform=tr, ha='right', va='center', fontsize=5.2, color=GRAY)
        ax.text(-.03, i + .19, 'all cells', transform=tr, ha='right', va='center', fontsize=5.2, color=GRAY)
        ax.text(-.33, i, f'{DISPLAY[g]}\n{tot:,} eGenes', transform=tr, ha='right', va='center', fontsize=5.8, color=NAVY,
                linespacing=1.25)
        ax.text(1.03, i - .19, f'{int(e.at[g, "one_state_specific"])} specific', transform=tr, va='center', fontsize=5.4,
                color='#b0611f')
        ax.text(1.03, i + .19, f'+{n_only} ({n_un} not seen)', transform=tr, va='center', fontsize=5.4, color='#7a3410')
    ax.set_xlim(0, 1)
    ax.set_ylim(len(order) - .5, -.55)
    ax.set_yticks([])
    ax.set_xticks([0, .25, .5, .75, 1], ['0', '25', '50', '75', '100%'])
    ax.set_xlabel('eGenes of ≥ 1 state', fontsize=6.2, color=GRAY)
    spines(ax, ('bottom',))
    return y + 1.85 + h * (len(order) + .05) + .55


# ------------------------------------------------------------------------------------------- panel C
def panel_onek1k(C, x, y, ok, L='C'):
    C.panel(x, y, L, 'Agreement with OneK1K cell-type eQTLs')
    C.text(x, y + .42, 'Share of our eGenes that are eGenes of the matched OneK1K cell type (TensorQTL, same donors and\n'
           'genotypes; Xue et al. 2026) and sign agreement at the OneK1K lead SNP among genes P < 0.05 here.', fontsize=6.8,
           color=GRAY)
    order = [g for g in GROUPS if g in set(ok.group)]
    ax = C.ax(x + .5, y + 1.15, 4.3, 2.4)
    rng = np.random.default_rng(4)
    for k, g in enumerate(order):
        d = ok[ok.group.eq(g)]
        col = LINEAGE_COLOR[LINEAGE[g]]
        a = d[d.state.eq('ALL')]
        s = d[~d.state.eq('ALL')]
        ax.scatter(k + rng.uniform(-.15, .15, len(s)), s.share_matched, s=14, color=col, alpha=.8, lw=0)
        ax.scatter([k], a.share_matched, s=40, marker='D', color=col, edgecolor='white', lw=.6, zorder=3)
        ax.text(k, .705, f'{100 * d.sign_agreement.min():.0f}–{100 * d.sign_agreement.max():.0f}%', fontsize=5.2,
                color=GRAY, ha='center')
    ax.set_ylim(.7, 1.0)
    ax.set_xticks(range(len(order)), [f'{DISPLAY[g]}\n({MATCH[g]})' for g in order], fontsize=5.6, rotation=40, ha='right')
    ax.set_ylabel('share of eGenes that are\nOneK1K eGenes (matched type)', fontsize=6.2, color=GRAY)
    spines(ax)
    C.text(x + .5, y + 4.35, 'Numbers: sign agreement at the OneK1K lead SNP (range over the sets of the population).',
           fontsize=5.8, color=GRAY)
    return y + 4.6


# ------------------------------------------------------------------------------------------- panel D
def panel_differential(C, x, y, dl, summ, L='G'):
    C.panel(x, y, L, 'eQTL effects that differ between a state and the rest of its population')
    C.text(x, y + .42, 'Within donor: state minus the rest of the population (log2 CPM, rank-normalized) regressed on the '
           'all-cells lead SNP;\nBH over all genes that are eGenes for all cells or in the state. Left: effect in the state '
           'vs for all cells at that SNP.', fontsize=6.8, color=GRAY)
    d = dl[dl.interpretation.isin(INTERP)]
    ax = C.ax(x + .55, y + 1.2, 3.3, 3.3)
    ns = d[~d.differential]
    ax.scatter(ns.all_beta, ns.state_beta_at_all_lead, s=2, c='#d5dde1', lw=0, rasterized=True)
    for flag, col in (('stronger_in_state', UP), ('weaker_in_state', DOWN)):
        z = d[d[flag]]
        ax.scatter(z.all_beta, z.state_beta_at_all_lead, s=8, c=col, lw=0, alpha=.9)
    tech = d.gene_symbol.str.match(r'^(RP[LS]\d|HB[AB])')
    lab = d[d.differential & ~tech].sort_values('q_diff').drop_duplicates('gene_symbol').head(8)
    for r in lab.itertuples():
        ax.annotate(f'{r.gene_symbol} · {short(f"{r.group}/{r.state}")}', (r.all_beta, r.state_beta_at_all_lead),
                    xytext=(3, 2), textcoords='offset points', fontsize=4.9, color=NAVY, style='italic')
    lim = 1.8
    ax.plot([-lim, lim], [-lim, lim], color=MUTED, lw=.6, ls=(0, (3, 2)))
    ax.axhline(0, color=MUTED, lw=.5)
    ax.axvline(0, color=MUTED, lw=.5)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel('effect for all cells (all-cells lead SNP)', fontsize=6.2, color=GRAY)
    ax.set_ylabel('effect in the state (same SNP)', fontsize=6.2, color=GRAY)
    spines(ax)
    ax.legend(handles=[Line2D([0], [0], marker='o', ls='', color=UP, ms=4, label='stronger in the state'),
                       Line2D([0], [0], marker='o', ls='', color=DOWN, ms=4, label='weaker in the state'),
                       Line2D([0], [0], marker='o', ls='', color='#d5dde1', ms=4, label='no difference (q ≥ 0.05)')],
              fontsize=5.6, frameon=False, loc='upper left', handletextpad=.2)
    s = summ[~summ.state.eq('ALL') & summ.interpretation.isin(INTERP)].copy()
    s['feat'] = s.group + '/' + s.state
    s = s.sort_values(['group', 'state'], key=lambda c: c.map(lambda v: GROUPS.index(v) if v in GROUPS else int(v[1:])))
    bx = C.ax(x + 5.35, y + 1.2, 2.4, .2 * len(s))
    for i, r in enumerate(s.itertuples()):
        bx.barh(i, r.stronger_in_state, color=UP, height=.62)
        bx.barh(i, -r.weaker_in_state, color=DOWN, height=.62)
        bx.text(max(r.stronger_in_state, 0) + 1, i, f'{r.differential}/{r.differential_tested}', fontsize=4.9, color=GRAY,
                va='center')
    bx.axvline(0, color=MUTED, lw=.6)
    bx.set_yticks(range(len(s)), [short(f) for f in s.feat], fontsize=5.6)
    for tl, f in zip(bx.get_yticklabels(), s.feat):
        tl.set_color(lineage_color(f))
    bx.set_ylim(len(s) - .5, -.5)
    bx.set_xlabel('weaker  ←  differential eQTLs  →  stronger', fontsize=6, color=GRAY)
    spines(bx, ('bottom',))
    bx.tick_params(axis='y', length=0)
    C.text(x + .55, y + 1.2 + max(3.3, .2 * len(s)) + .55, 'Some differential eQTLs follow technical axes: RPS26 and RPS18 '
           '(ribosomal axis of several states) and HBA1/HBA2 (ambient red-cell RNA);\nlabels show the strongest others. Numbers '
           'right of the bars: differential / tested genes.', fontsize=5.9, color=GRAY)
    return y + 1.2 + max(3.3, .2 * len(s)) + 1.05


# ------------------------------------------------------------------------------------------- panel E
class Plink:
    def __init__(self):
        p = SQ / 'genotypes/onek1k'
        self.fam = pd.read_csv(p.with_suffix('.fam'), sep=r'\s+', header=None, usecols=[0, 1], names=['FID', 'IID'], dtype=str)
        self.bim = pd.read_csv(p.with_suffix('.bim'), sep=r'\s+', header=None, usecols=[1, 4, 5], names=['id', 'A1', 'A2'],
                               dtype=str)
        self.stride = (len(self.fam) + 3) // 4
        self.bed = np.memmap(p.with_suffix('.bed'), dtype='u1', mode='r', offset=3, shape=(len(self.bim), self.stride))
        codes = (np.arange(256)[:, None] >> (2 * np.arange(4))) & 3
        self.lookup = np.array([2, 3, 1, 0], dtype='u1')[codes]
        cw = pd.read_table(SQ / 'genotypes/crosswalk_unrelated.tsv', dtype=str)
        ix = pd.MultiIndex.from_frame(self.fam).get_indexer(pd.MultiIndex.from_frame(cw[['FID', 'IID']]))
        self.donor_ix = pd.Series(ix, index=cw.donor)

    def dosage(self, variant, donors):
        row = int(np.flatnonzero(self.bim.id.to_numpy() == variant)[0])
        d = self.lookup[self.bed[row]].reshape(-1)[:len(self.fam)].astype(float)
        d[d == 3] = np.nan
        return d[self.donor_ix.reindex(donors).to_numpy()], self.bim.A1.iloc[row], self.bim.A2.iloc[row]


def expression_pair(g, st, gene):
    keys = pd.read_table(BASE / 'private' / 'figure6' / f'{g}_pseudobulk_keys.tsv.gz', dtype={'study': str, 'donor': str})
    counts = np.load(BASE / 'private' / 'figure6' / f'{g}_pseudobulk_counts.npy', mmap_mode='r')
    axis = pd.read_table(BASE / 'private' / g / 'genes.tsv').gene.astype(str).tolist()
    j = axis.index(gene)
    k = keys[keys.study.eq('OneK1K')]
    s = k[k.state.eq(st)].set_index('donor')
    a = k[k.state.eq('ALL')].set_index('donor')
    donors = [d for d in s.index if d in a.index and a.at[d, 'cells'] - s.at[d, 'cells'] >= 20]
    cs = np.asarray(counts[s.loc[donors, 'pb'].to_numpy(), j], dtype=float)
    ca = np.asarray(counts[a.loc[donors, 'pb'].to_numpy(), j], dtype=float)
    ls = s.loc[donors, 'library'].to_numpy(float)
    lr = a.loc[donors, 'library'].to_numpy(float) - ls
    return donors, np.log2(1 + cs * 1e6 / ls), np.log2(1 + np.maximum(ca - cs, 0) * 1e6 / lr)


def panel_examples(C, x, y, dl, sl, L='H'):
    C.panel(x, y, L, 'Examples')
    C.text(x, y + .42, 'Donor pseudobulks by genotype: the state (colour) and the rest of the same population (grey), '
           'log2 CPM; box: quartiles.', fontsize=6.8, color=GRAY)
    plink = Plink()
    picks = []
    for g, st, gene, kind in (('CD4_TCM', 'S7', 'HLA-DRB5', 'stronger in the state'), ('CD8_memory', 'S5', 'GNLY', 'stronger in the state'),
                              ('CD8_memory', 'S2', 'AK5', 'weaker in the state'), ('CD4_TCM', 'S4', 'UBR5', 'state only')):
        if kind == 'state only':
            r = sl[sl.group.eq(g) & sl.state.eq(st) & sl.gene_symbol.eq(gene)]
            var = r.variant.iloc[0] if len(r) else None
        else:
            r = dl[dl.group.eq(g) & dl.state.eq(st) & dl.gene_symbol.eq(gene)]
            var = r.all_variant.iloc[0] if len(r) else None
        if var is not None:
            picks.append((g, st, gene, kind, var))
    for k, (g, st, gene, kind, var) in enumerate(picks):
        donors, es, er = expression_pair(g, st, gene)
        keep = np.array([d_ in plink.donor_ix.index for d_ in donors])
        donors = [d_ for d_, k_ in zip(donors, keep) if k_]
        es, er = es[keep], er[keep]
        dose, a1, a2 = plink.dosage(var, donors)
        ax = C.ax(x + .45 + k * 2.25, y + 1.3, 1.75, 2.0)
        col = lineage_color(f'{g}/{st}')
        for gt in (0, 1, 2):
            m = dose == gt
            if m.sum() < 3:
                continue
            for off, vals, c in ((-.18, es[m], col), (.18, er[m], '#9aa5ab')):
                bp = ax.boxplot(vals, positions=[gt + off], widths=.3, showfliers=False, patch_artist=True,
                                medianprops=dict(color='white', lw=1), whiskerprops=dict(color=c, lw=.6),
                                capprops=dict(color=c, lw=.6))
                bp['boxes'][0].set(facecolor=c, edgecolor='none', alpha=.9)
        ax.set_xticks([0, 1, 2], [f'{a2}{a2}', f'{a1}{a2}', f'{a1}{a1}'], fontsize=5.8)
        ax.set_xlabel(f'{var}', fontsize=5.6, color=GRAY, labelpad=1)
        ax.set_title(f'{gene} · {short(f"{g}/{st}")}\n{kind}', fontsize=6.2, color=NAVY, loc='left', weight='bold')
        if k == 0:
            ax.set_ylabel('log2 CPM', fontsize=6.2, color=GRAY)
        spines(ax)
    C.text(x + .45, y + 3.85, 'HLA-DRB5 (present only on DR15/DR16 haplotypes) is expressed mainly in the HLA-DR+ Treg-like state, '
           'where its eQTL is strongest; the GNLY eQTL is steeper in the GNLY-low\nGZMH+ TEMRA-like state; the AK5 eQTL is absent '
           'in GZMK+ effector-memory CD8, which does not express AK5; UBR5 has an eQTL only in the skin-homing-like memory CD4\n'
           'state (all-cells P at that SNP ≥ 0.05). Genotype groups with < 3 donors are not drawn.', fontsize=5.9, color=GRAY)
    return y + 4.35


# --------------------------------------------- panels comparing eGenes with mGenes (Figure 5 genes) of the same states
def panel_downsample(C, x, y, sh, L='B'):
    C.panel(x, y, L, 'Why states have fewer eGenes')
    C.text(x, y + .42, 'All cells restricted to the donors of each state (open) and\n'
           "further thinned to the state's UMIs per donor (filled), against\n"
           'the state itself (BH within the set). Dashed: equal numbers.', fontsize=6.6, color=GRAY)
    ax = C.ax(x + .6, y + 1.3, 2.6, 2.6)
    for r in sh.itertuples():
        col = lineage_color(f'{r.group}/{r.state}')
        yv = max(r.state_egenes_per_set_bh, 1)
        ax.plot([r.egenes_all_cells_same_donors, r.egenes_all_cells_same_donors_and_depth], [yv, yv], color=col, lw=.5,
                alpha=.6)
        ax.scatter(r.egenes_all_cells_same_donors, yv, s=13, facecolor='white', edgecolor=col, lw=.7, zorder=3)
        ax.scatter(max(r.egenes_all_cells_same_donors_and_depth, 1), yv, s=15, color=col, lw=0, zorder=4)
    ax.plot([15, 3000], [15, 3000], color=MUTED, lw=.6, ls=(0, (3, 2)))
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlim(15, 3000)
    ax.set_ylim(15, 3000)
    ax.set_xticks([30, 100, 300, 1000], ['30', '100', '300', '1,000'])
    ax.set_yticks([30, 100, 300, 1000], ['30', '100', '300', '1,000'])
    ax.minorticks_off()
    ax.set_xlabel('eGenes, all cells of the same donors', fontsize=6.2, color=GRAY)
    ax.set_ylabel('eGenes in the state', fontsize=6.2, color=GRAY)
    spines(ax)
    med = sh.state_over_downsampled.median()
    ax.text(.04, .96, f'state / thinned all cells:\nmedian {med:.2f} ({sh.state_over_downsampled.min():.2f}–'
            f'{sh.state_over_downsampled.max():.2f})', transform=ax.transAxes, fontsize=5.8, color=NAVY, va='top')
    return y + 1.3 + 2.6 + .6


def panel_state_only_vs_meta(C, x, y, ctx, L='F'):
    C.panel(x, y, L, 'Not seen in sibling states, or in all cells')
    C.text(x, y + .42, 'The 24 states: share of state-significant genes not seen (no same-sign P < 0.05, so opposite\n'
           'signs count; eQTL: at the state lead SNP) in any sibling state (filled: how states differ) or in all\n'
           'cells of the population (open: what the state level adds to the cell type), for eQTLs and mGenes,\n'
           'with the same definitions. Bar, number: median.', fontsize=6.6, color=GRAY)
    kinds = ['cis-eQTL'] + KFACTORS
    refs = [('state -> siblings: not seen', -.21, True), ('state -> all cells: not seen', .21, False)]
    d = ctx[ctx.metric.isin([m for m, *_ in refs])]
    ax = C.ax(x + .65, y + 1.35, 4.0, 2.45)
    rng = np.random.default_rng(5)
    for k, kind in enumerate(kinds):
        col = KCOLOR[kind]
        for met, off, filled in refs:
            v = d[d.kind.eq(kind) & d.metric.eq(met)].value.dropna()
            if not len(v):
                continue
            ax.scatter(k + off + rng.uniform(-.08, .08, len(v)), v, s=6, color=col if filled else 'white', edgecolor=col,
                       lw=.6, alpha=.9, zorder=3)
            ax.plot([k + off - .14, k + off + .14], [v.median()] * 2, color=col, lw=1.7, zorder=4)
            ax.text(k + off, v.max() + .02, f'{100 * v.median():.0f}%', ha='center', fontsize=5.0, color=NAVY)
    ax.set_xticks(range(len(kinds)), ['cis-eQTL' if k == 'cis-eQTL' else KNAME[k] for k in kinds], fontsize=5.8,
                  rotation=35, ha='right')
    ax.set_xlim(-.6, len(kinds) - .4)
    ax.set_ylim(-.02, d.value.max() + .08)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_ylabel('state-significant genes not seen', fontsize=6.2, color=GRAY)
    spines(ax)
    ax.legend(handles=[Line2D([], [], marker='o', ls='', color=GRAY, markersize=3.6, label='in any sibling state'),
                       Line2D([], [], marker='o', ls='', color=GRAY, markerfacecolor='white', markersize=3.6,
                              label='in all cells')],
              fontsize=5.6, frameon=False, loc='upper left', bbox_to_anchor=(0, 1.02), handletextpad=.2)
    return y + 1.35 + 2.45 + .75


def panel_genes_main(C, x, y, ov, fm, L='I'):
    C.panel(x, y, L, 'Different genes')
    C.text(x, y + .42, "Top: eGene × mGene of the same state, Mantel–Haenszel OR over the state's\n"
           'expression deciles, pooled over the 24 states (95% CI; open: without matching);\n'
           'right: genes that are both, summed over states (expected by chance).\n'
           'Bottom: joint logistic model of being an eGene or an mGene of a state (protein-\n'
           'coding genes; state × expression-decile strata; SEs clustered by gene), OR per\n'
           'SD; hollow: state-specific genes (not seen in any sibling state).', fontsize=6.6, color=GRAY)
    d = ov[ov.unit.eq('pooled')].set_index('factor')
    rows = KFACTORS + ['any']
    ax = C.ax(x + 1.55, y + 1.3, 2.3, .26 * len(rows))
    for i, f in enumerate(rows):
        r = d.loc[f]
        ax.plot([r.mh_lo, r.mh_hi], [i, i], color=KCOLOR[f], lw=1.2)
        ax.scatter(r.mh_or, i, s=18, color=KCOLOR[f], zorder=3)
        ax.scatter(r.fisher_or, i, s=14, facecolor='white', edgecolor=KCOLOR[f], lw=.7, zorder=3)
        ax.text(3.4, i, f'{int(r.both):,} ({r.expected_both:,.0f})', fontsize=5.4, color=GRAY, va='center')
    ax.set_yticks(range(len(rows)), [f'{KNAME[f]} mGenes' for f in rows], fontsize=5.6)
    forest(ax, len(rows), (.6, 3), [.6, .8, 1, 1.5, 2, 3], 'OR, eGene × mGene of the same state')
    y2 = y + 1.3 + .26 * len(rows) + .95
    feats = [('loeuf', 'LOEUF (tolerance)'), ('tf', 'transcription factor'), ('tau', 'cell-type specificity (τ)'),
             ('state_lfc', 'state marker score')]
    outs = [('eGene (state)', 'cis-eQTL', 's', True, 'eGenes'), ('state-specific eGene', 'cis-eQTL', 's', False,
                                                                  'state-specific eGenes'),
            ('any factor (state)', 'any', 'o', True, 'mGenes'), ('state-specific mGene (any factor)', 'any', 'o', False,
                                                                  'state-specific mGenes')]
    bx = C.ax(x + 1.55, y2 + .35, 2.4, .42 * len(feats))
    off = np.linspace(-.27, .27, len(outs))
    for i, (ft, _) in enumerate(feats):
        for k, (o, kind, mk, filled, _) in enumerate(outs):
            r = fm[fm.outcome.eq(o) & fm.feature.eq(ft)]
            if not len(r):
                continue
            r = r.iloc[0]
            col = KCOLOR[kind]
            bx.plot([r.lo, r.hi], [i + off[k]] * 2, color=col, lw=.8)
            bx.scatter(r.odds_ratio, i + off[k], marker=mk, s=14, color=col if filled else 'white', edgecolor=col, lw=.8,
                       zorder=3)
    bx.set_yticks(range(len(feats)), [lab for _, lab in feats], fontsize=5.6)
    forest(bx, len(feats), (.45, 2.6), [.5, 1, 2], 'OR per SD')
    bx.set_ylim(len(feats) - .5, -.5)
    bx.legend(handles=[Line2D([], [], marker=mk, ls='', color=KCOLOR[kind], markerfacecolor=KCOLOR[kind] if fl else 'white',
                              markersize=4, label=lab) for _, kind, mk, fl, lab in outs],
              fontsize=5.4, frameon=False, ncol=2, loc='lower left', bbox_to_anchor=(-.62, 1.0), handletextpad=.2,
              columnspacing=.8)
    return y2 + .35 + .42 * len(feats) + .6


def panel_both_genes(C, x, y, bg, L='K'):
    C.panel(x, y, L, 'Genes under both genetic and host or disease control')
    C.text(x, y + .42, 'eGene and mGene of the same state, best-ranked by both q values (ribosomal and\n'
           'mitochondrial genes left out). State; eQTL R²; log2 FC with the factor.', fontsize=6.6, color=GRAY)
    yy = y + 1.15
    for f in KFACTORS:
        d = bg[bg.factor.eq(f) & ~bg.gene.str.match(RIBO)].sort_values('rank_score').drop_duplicates('gene').head(4)
        items = [f'{r.gene} ({short(r.unit)}; {r.eqtl_r2:.2f}; {r.logfc:+.2f})' for r in d.itertuples()]
        C.text(x, yy, KNAME[f], fontsize=6.4, color=KCOLOR[f], weight='bold')
        C.text(x + 1.05, yy, ';  '.join(items[:2]) + (';\n' + ';  '.join(items[2:]) if len(items) > 2 else ''),
               fontsize=6.0, color=NAVY, linespacing=1.35)
        yy += .5
    return yy + .2


def panel_different_functions(C, x, y, fo, L='J'):
    C.panel(x, y, L, 'Different functions')
    C.text(x, y + .42, 'GO BP / Hallmark over-representation within each state (CMH\n'
           'over its expression deciles), pooled over states. Left: against\n'
           'the genes tested in the state; right: eGene-only vs mGene-only\n'
           'genes (red: more among eGene-only). Ring: q < 0.05.', fontsize=6.6, color=GRAY)
    P = fo[fo.population.eq('pooled')]
    cols = ([('eGene', 'any', 'eGenes'), ('mGene', 'any', 'mGenes (any)')] + [('mGene', f, KNAME[f]) for f in KFACTORS]
            + [('eGene only vs mGene only', 'any', 'eGene- vs mGene-only')])
    cw = .27
    ax = C.ax(x + 2.0, y + 1.5, cw * len(cols) + .5, .2 * len(MAIN_TERMS))
    cells = [(j + (.7 if j == len(cols) - 1 else 0), P[P.list.eq(lst) & P.factor.eq(f)].set_index('set'))
             for j, (lst, f, _) in enumerate(cols)]
    dotgrid(ax, cells, len(MAIN_TERMS), sep=len(cols) - 1.15, terms=MAIN_TERMS, breaks=MAIN_BREAKS)
    ticks = [j + (.7 if j == len(cols) - 1 else 0) for j in range(len(cols))]
    ax.set_xticks(ticks, [lab for *_, lab in cols], fontsize=5.6, rotation=50, ha='right')
    ax.set_xlim(-.6, ticks[-1] + .6)
    ax.tick_params(axis='y', labelsize=5.6)
    yl = y + 1.5 + .2 * len(MAIN_TERMS) + 1.2
    legend_dots_h(C, x + 2.0, yl, below=True)
    return yl + .95


def draw(C):
    summ = pd.read_table(RES / 'summary.tsv')
    eg = pd.read_table(RES / 'egenes.tsv.gz')
    ok = pd.read_table(RES / 'onek1k.tsv')
    dl = pd.read_table(RES / 'differential.tsv.gz')
    sl = pd.read_table(RES / 'state_leads.tsv.gz')
    sh = pd.read_table(RES / 'sharing.tsv')
    ctx = pd.read_table(EM / 'context_state.tsv')
    ec = pd.read_table(EM / 'egene_classes_state.tsv')
    pairs = pd.read_table(EM / 'egene_pairs_state.tsv')
    ov = pd.read_table(EM / 'overlap_state.tsv')
    fm = pd.read_table(EM / 'feature_models_state.tsv')
    fo = pd.read_table(EM / 'function_ora_state.tsv.gz')
    bg = pd.read_table(EM / 'both_genes_state.tsv')
    C.text(.3, .25, 'FIGURE 6', color=TEAL, weight='bold', fontsize=12)
    C.text(.3, .5, 'Genetic effects within cell states, and how they differ from host and disease effects', color=NAVY,
           weight='bold', fontsize=20)
    n_sets = int((~summ.state.eq('ALL')).sum())
    C.text(.3, 1.02, f'OneK1K: 980 genotyped donors (5.3 M common variants); cis-eQTL (± 1 Mb) in {n_sets} states of '
           f'{summ.group.nunique()} populations with ≥ 100 donors and for all cells of each population (same donors, '
           'covariates and genotypes).\nStates are compared with their sibling states, the other states of the same '
           'population (how states differ), and with all cells of the population (what the state level adds). eGenes '
           'are compared with mGenes,\nthe genes whose expression in the same state changes with age, sex, CMV, COVID-19, '
           "sepsis or SLE (Figure 5); every comparison is made within a state and matched on that state's expression.",
           fontsize=9.3, color=GRAY)
    # row 1: how many eQTLs per state, why fewer, and agreement with OneK1K
    ya = panel_power(C, .3, 1.7, summ, 'A')
    yb = panel_downsample(C, 5.85, 1.7, sh, 'B')
    yc = panel_onek1k(C, 10.3, 1.7, ok, 'C')
    top = max(ya, yb, yc) + .1
    C.rule(top)
    # row 2: eGenes between states (sibling states: how states differ) and against all cells (what states add), and
    # the same two references for host and disease effects
    yd = panel_sharing(C, .3, top + .15, pairs, 'D')
    ye = panel_two_refs(C, 7.7, top + .15, ec, eg, 'E')
    yf = panel_state_only_vs_meta(C, 12.2, top + .15, ctx, 'F')
    top = max(yd, ye, yf) + .1
    C.rule(top)
    # row 3: where eQTL effects do differ between states
    yg = panel_differential(C, .3, top + .15, dl, summ, 'G')
    yh = panel_examples(C, 8.55, top + .15, dl, sl, 'H')
    top = max(yg, yh) + .1
    C.rule(top)
    # row 4: different genes, different functions, and genes under both kinds of control
    yi = panel_genes_main(C, .3, top + .15, ov, fm, 'I')
    yj = panel_different_functions(C, 5.0, top + .15, fo, 'J')
    yk = panel_both_genes(C, 10.6, top + .15, bg, 'K')
    return max(yi, yj, yk) + .45


def figure6():
    W = 17.5
    probe = Canvas(W, 30)
    H = draw(probe)
    plt.close(probe.fig)
    C = Canvas(W, H)
    draw(C)
    C.text(.3, H - .15, 'States with < 100 genotyped OneK1K donors (all of CD16 monocytes, DCs, Treg, MAIT, γδ T, CD4 TEM, '
           'intermediate and memory B, NK bright, plasmablasts) were not tested; OneK1K has about 1,000 cells per donor.',
           fontsize=7, color=GRAY, va='bottom')
    for fmt in ('pdf', 'png'):
        C.fig.savefig(OUT / f'Figure_6.{fmt}', dpi=160 if fmt == 'png' else None)
    plt.close(C.fig)
    print('Figure 6 written', flush=True)


if __name__ == '__main__':
    figure6()
