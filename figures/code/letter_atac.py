"""Figure 4 and Figure S4 on US-letter pages: chromatin accessibility of cell states (CIMA scATAC).

usage (from figures/code/): python letter_atac.py [fig4|s4|all]

History: added 2026-11-29 as Figure 7 (pilot: memory CD8 T and CD4 TCM); the user then asked for the other cell types,
for a main figure that shows state-specific features and the findings only visible at the state level (rest to the
supplement), and to make it Figure 4 (old Figures 4-6 -> 5-7). The pilot version is in bak_20261129_renumber/.
Data: atac/results (aggregate tables from atac/code/at_*.py); donor-level scatters read private/atac and private/figure3
(plotted only). Populations: every population whose CIMA ATAC labels isolate it (see atac/README.md).
Figure 4 (one page):
  A every state's own chromatin: peaks that differ from sibling states (with the held-out-gene check of the transfer)
  B transcription-factor motif families in those peaks              C state-specific loci (pseudobulk peak tracks)
  D donor traits within states and in the cell type: peaks, and the share not seen in the cell type
  E motif families in the age and sex peaks of states and cell types
Figure S4 (six pages): A held-out genes and B CIMA label mix for every population, C donor-share agreement vs RNA
  stability, D nodes per donor; E donor share of every state; F RNA of genes next to each state's peaks, G top peaks of
  each state; H every state vs its siblings (volcanoes); I individual motifs behind 4B; J every trait in every state and
  cell type with the permuted-label null, K one age peak seen in a state but not in the cell type.
States shown: >= 20 ATAC nodes and best matched to their own RNA state on held-out genes (r >= 0.2). Trait results
  whose permuted-label null exceeds max(5, 10% of hits) are drawn as open rings and left out of E.
"""
import gzip
import re
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy.sparse as sp
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.transforms import blended_transform_factory
from scipy.stats import spearmanr

from figures import BASE, DISPLAY, GRAY, NAVY, ORDER
from figure3 import names, short
from figstyle_letter import (FS, MARGIN, PAGE_H, PAGE_W, TOP, LetterCanvas, _texts, apply_letter_rc, check_page,
                             save_pages)

apply_letter_rc()
RES = BASE / 'atac' / 'results'
PRIV = BASE / 'private' / 'atac'
GTF = '/public/slst/home/wangwl1/houxr/ref/gencode.v44.annotation.gtf.gz'
RIGHT, BOTTOM = PAGE_W - MARGIN, PAGE_H - MARGIN
POPC = {'CD4_TCM': '#1f5f8b', 'CD8_memory': '#4a8fc9', 'gdT': '#86b6dd', 'NK': '#2f8f7f', 'B_naive': '#8e4a8c',
        'B_memory': '#c27bb5', 'CD14_Mono': '#c2622d', 'CD16_Mono': '#e09a52', 'cDC2': '#9c5a2e'}
NEEDED = ['assignment.tsv', 'check_heldout.tsv', 'da_states.tsv', 'da_profiles.tsv.gz', 'motifs.tsv', 'traits_summary.tsv']
GROUPS = [g for g in ORDER if g in POPC and all((RES / f'{g}_{n}').exists() for n in NEEDED)]
POS, NEG = '#a04b3e', '#287b89'
LIGHT = '#dfe6e9'
MIN_NODES = 20       # a state is shown when it has >= 20 ATAC nodes and its ATAC nodes match its own RNA state best on
MIN_MOTIF_PEAKS = 50  # motif tests shown only for peak sets of at least this size (B, E)
MIN_OWN_R = .2       # held-out genes (own r >= 0.2 and the largest in its row); others are 'not transferred' (white in S4)
TRAIT_NAME = {'age_per_decade': 'Age (per decade)', 'female': 'Female sex', 'bmi_per_5': 'BMI (per 5 kg/m²)',
              'smoking_current': 'Current smoking', 'alcohol_any': 'Any alcohol', 'north_china': 'North China',
              'triglycerides_per_sd': 'Triglycerides', 'cholesterol_per_sd': 'Total cholesterol',
              'ldl_per_sd': 'LDL cholesterol', 'hdl_per_sd': 'HDL cholesterol', 'glucose_per_sd': 'Glucose',
              'uric_acid_per_sd': 'Uric acid', 'alt_per_sd': 'ALT', 'creatinine_per_sd': 'Creatinine'}
FAMILIES = [  # display family, motif-name test (JASPAR names, case-insensitive)
    ('T-box (T-bet, EOMES)', lambda n: n.startswith(('tbx', 'tbr1', 'eomes', 'mga'))),
    ('AP-1 / BATF', lambda n: n.startswith(('fos', 'jun', 'batf', 'jdp2', 'atf3'))),
    ('ROR (RORγt)', lambda n: n.startswith(('rora', 'rorb', 'rorc'))),
    ('TCF7 / LEF1', lambda n: n.startswith(('tcf7', 'lef1'))),
    ('RUNX', lambda n: n.startswith('runx')),
    ('GATA (GATA3)', lambda n: n.startswith(('gata', 'trps1'))),
    ('NFAT', lambda n: n.startswith('nfat')),
    ('NF-κB / REL', lambda n: n.startswith(('nfkb', 'rel'))),
    ('IRF', lambda n: n.startswith('irf')),
    ('STAT', lambda n: n.startswith('stat')),
    ('CEBP', lambda n: n.startswith('cebp')),
    ('PU.1 / SPI-B', lambda n: n.startswith(('spi1', 'spib', 'spic'))),
    ('ETS (ETS1, ELF, GABPA)', lambda n: n.startswith(('ets', 'elf', 'gabpa', 'erg', 'fli1', 'etv', 'elk'))),
    ('EBF', lambda n: n.startswith('ebf')),
    ('PAX5', lambda n: n.startswith('pax5')),
    ('MEF2', lambda n: n.startswith('mef2')),
    ('NR4A', lambda n: n.startswith('nr4a')),
    ('OCT (POU2F)', lambda n: n.startswith('pou2f')),
    ('E-box (ZEB, E2A)', lambda n: n.startswith(('zeb', 'snai', 'tcf3', 'tcf4', 'tcf12'))),
    ('bZIP NFE2 / BACH / MAF', lambda n: n.startswith(('nfe2', 'bach', 'maf'))),
    ('SP / KLF', lambda n: n.startswith(('sp1', 'sp2', 'sp3', 'sp4', 'sp9', 'klf', 'znf148', 'znf281'))),
    ('RFX', lambda n: n.startswith('rfx')),
    ('HOX', lambda n: n.startswith('hox')),
    ('CTCF', lambda n: n.startswith('ctcf')),
]
CANONICAL = ['T-box (T-bet, EOMES)', 'TCF7 / LEF1', 'ROR (RORγt)', 'GATA (GATA3)', 'EBF', 'PU.1 / SPI-B', 'CEBP']
SEEN = LinearSegmentedColormap.from_list('seen', ['#c3d3cc', '#4e9a7a', '#0d4a33'])


def spines(ax, keep=('left', 'bottom')):
    for s in ('top', 'right', 'left', 'bottom'):
        ax.spines[s].set_visible(s in keep)
    ax.tick_params(labelsize=FS['tick'])


def pop(g):
    return DISPLAY[g]


def full_name(f):
    return f'{short(f)}  {names.at[f, "suggested_name"]}'


def check_box(C, pad=.03):
    fig = C.fig
    fig.canvas.draw()
    r, dpi = fig.canvas.get_renderer(), fig.dpi
    x0, x1, y0, y1 = (MARGIN - pad) * dpi, (RIGHT + pad) * dpi, (MARGIN - pad) * dpi, (BOTTOM + pad) * dpi
    out = []
    hidden = {id(t) for ax in fig.axes if not ax.axison for t in ax.get_xticklabels() + ax.get_yticklabels()}
    for ax in fig.axes:  # tick labels of ticks beyond the view limits are not drawn
        for axis, (lo, hi) in ((ax.xaxis, sorted(ax.get_xlim())), (ax.yaxis, sorted(ax.get_ylim()))):
            for tk in axis.get_major_ticks():
                if not lo - 1e-9 <= tk.get_loc() <= hi + 1e-9:
                    hidden.add(id(tk.label1))
    for t in _texts(fig):
        if id(t) in hidden:
            continue
        bb = t.get_window_extent(r)
        if bb.x0 < x0 or bb.x1 > x1 or bb.y0 < y0 or bb.y1 > y1:
            out.append(f'outside content box: "{t.get_text()[:40]}"')
    return out


def qsize(q, k=1.):
    return min(5 + 11 * min(-np.log10(max(q, 1e-30)), 24) / 4, 60) * k


def tsize(n):
    return (4 + 22 * np.log10(n + 1) / np.log10(5000)) ** 1.35


# ------------------------------------------------------------------------------------------------------------ data
def load():
    D = {'states': {}, 'feat': [], 'groups': GROUPS}
    stab = pd.read_table(BASE / 'traits' / 'results' / 'stability.tsv').set_index('feature').icc
    ab = pd.read_table(BASE / 'private' / 'figure3' / 'donor_abundance.tsv.gz', dtype={'study': str, 'donor': str})
    ab = ab[ab.study.eq('CIMA')].set_index('donor')
    rows, scat = [], {}
    for g in GROUPS:
        asg = pd.read_table(RES / f'{g}_assignment.tsv').set_index('state')
        st = sorted([s for s in asg.index if s != 'unassigned'], key=lambda s: int(s[1:]))
        D['states'][g] = st
        D[('assign', g)] = asg
        D[('heldout', g)] = pd.read_table(RES / f'{g}_check_heldout.tsv', index_col=0)
        D[('l4', g)] = pd.read_table(RES / f'{g}_check_l4.tsv', index_col=0)
        D[('da', g)] = pd.read_table(RES / f'{g}_da_states.tsv').set_index('state')
        D[('prof', g)] = pd.read_table(RES / f'{g}_da_profiles.tsv.gz')
        D[('link', g)] = pd.read_table(RES / f'{g}_da_rna_link.tsv').set_index('state')
        D[('cen', g)] = pd.read_table(RES / f'{g}_rna_centroids.tsv.gz', index_col=0)
        D[('motif', g)] = pd.read_table(RES / f'{g}_motifs.tsv')
        tm = RES / f'{g}_trait_motifs.tsv'
        D[('tmotif', g)] = pd.read_table(tm) if tm.exists() else pd.DataFrame(
            columns=['unit', 'trait', 'direction', 'name', 'odds_ratio', 'p', 'q'])
        D[('traits', g)] = pd.read_table(RES / f'{g}_traits_summary.tsv')
        D[('nodes', g)] = pd.read_table(PRIV / g / 'nodes.tsv.gz', usecols=['sample', 'n_cells', 'state'])
        pct = pd.read_table(PRIV / g / 'donor_props.tsv.gz', index_col=0)
        both = pct.index.intersection(ab.index)
        for s in st:
            f = f'{g}/{s}'
            x, y = pct.loc[both, s], ab.loc[both, f'{g}/{s}']
            ok = pct.loc[both, 'coverage'].ge(.5) & ab.loc[both, f'{g}/coverage'].ge(.5) & x.notna() & y.notna()
            r = spearmanr(x[ok], y[ok]) if ok.sum() > 10 else None
            scat[f] = (x[ok].to_numpy(), y[ok].to_numpy())
            tested = s in D[('da', g)].index and pd.notna(D[('da', g)].at[s, 'da_up'])
            H = D[('heldout', g)]
            own = H.at[f'ATAC_{s}', f'RNA_{s}'] if f'ATAC_{s}' in H.index else np.nan
            best = H.loc[f'ATAC_{s}'].idxmax() == f'RNA_{s}' if f'ATAC_{s}' in H.index and H.loc[f'ATAC_{s}'].notna().any() else False
            rows.append(dict(feature=f, group=g, state=s, nodes=int(asg.at[s, 'nodes']), donors=int(ok.sum()),
                             rho=r.statistic if r else np.nan, p=r.pvalue if r else np.nan, icc=stab.get(f, np.nan),
                             tested=tested, own_r=own, own_best=bool(best)))
    D['agree'] = pd.DataFrame(rows).set_index('feature')
    D['scatter'] = scat
    A = D['agree']
    D['feat'] = [f for f in A.index if A.at[f, 'nodes'] >= MIN_NODES and A.at[f, 'tested'] and A.at[f, 'own_best']
                 and A.at[f, 'own_r'] >= MIN_OWN_R]
    D['shown'] = [g for g in GROUPS if any(f.startswith(g + '/') for f in D['feat'])]
    return D


def state_columns(D, gap=.8):
    feats, xs, x, prev = [], [], 0., None
    for f in D['feat']:
        g = f.split('/')[0]
        if prev is not None and g != prev:
            x += gap
        feats.append(f)
        xs.append(x)
        x += 1
        prev = g
    return feats, np.array(xs)


def unit_columns(D, gap=.8):
    """per population: the cell type (ALL) and its states with trait models."""
    cols, xs, x = [], [], 0.
    for k, g in enumerate(D['shown']):
        if k:
            x += gap
        T = D[('traits', g)]
        units = ['ALL'] + [f.split('/')[1] for f in D['feat'] if f.startswith(g + '/') and f.split('/')[1] in set(T.unit)]
        for u in units:
            cols.append((g, u))
            xs.append(x)
            x += 1
    return cols, np.array(xs)


def group_labels(ax, cols_groups, xs, y=-.3, rotate=False):
    tr = blended_transform_factory(ax.transData, ax.transAxes)
    gs = list(dict.fromkeys(cols_groups))
    for k, g in enumerate(gs):
        xx = xs[np.array(cols_groups) == g]
        last = k == len(gs) - 1
        ax.text(xx.max() + .4 if last else xx.mean(), y, pop(g), transform=tr, ha='right' if last else 'center',
                va='top', fontsize=FS['small'], color=POPC[g], weight='bold', rotation=30 if rotate else 0)


def family_table(M, keys, by):
    """M: motif table with columns name, odds_ratio, p, q, direction and the key columns; per key x family the most
    significant motif of the family (signed log2 OR: + for 'up', - for 'down')."""
    M = M.copy()
    M['lname'] = M['name'].str.lower()
    out = []
    for fam, test in FAMILIES:
        x = M[M.lname.map(test) & M.odds_ratio.gt(1)]
        if not len(x):
            continue
        b = x.sort_values('p').drop_duplicates(by)
        for _, r in b.iterrows():
            out.append({**{k: r[k] for k in by}, 'family': fam, 'q': r.q, 'motif': r['name'],
                        'signed': np.log2(r.odds_ratio) * (1 if r.direction == 'up' else -1)})
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------------------------------- Figure 4
def p_state_peaks(C, x, y, D, label_w=1.02, h_strip=.3, h_bar=.72):
    C.panel(x, y, 'A', 'Each cell state has its own chromatin: peaks that differ from the sibling states')
    feats, xs = state_columns(D)
    gs = [f.split('/')[0] for f in feats]
    w = RIGHT - (x + label_w)
    lim = (xs.min() - .7, xs.max() + .7)
    ax0 = C.ax(x + label_w, y + .45, w, h_strip)
    own = [D[('heldout', f.split('/')[0])].at[f'ATAC_{f.split("/")[1]}', f'RNA_{f.split("/")[1]}'] for f in feats]
    oth = [D[('heldout', f.split('/')[0])].loc[f'ATAC_{f.split("/")[1]}'].drop(f'RNA_{f.split("/")[1]}').max()
           for f in feats]
    ax0.scatter(xs, oth, s=14, marker='_', color='#8a979e', lw=.8, zorder=2)
    ax0.scatter(xs, own, s=9, c=[POPC[g] for g in gs], lw=0, zorder=3)
    ax0.axhline(0, color=LIGHT, lw=.5, zorder=0)
    ax0.set_xlim(*lim)
    ax0.set_xticks([])
    ax0.set_ylabel('held-out\ngene r', fontsize=FS['small'], color=GRAY, labelpad=1)
    ax0.yaxis.set_major_locator(plt.MaxNLocator(3))
    spines(ax0, keep=('left',))
    ax0.text(1, 1.02, 'dot: the state\'s own RNA programme;  dash: best other state', transform=ax0.transAxes,
             ha='right', va='bottom', fontsize=FS['small'], color=GRAY)
    ax = C.ax(x + label_w, y + .45 + h_strip + .05, w, h_bar)
    val = lambda f, c: D[('da', f.split('/')[0])].at[f.split('/')[1], c]
    up = np.array([val(f, 'da_up') for f in feats], float)
    dn = np.array([val(f, 'da_down') for f in feats], float)
    ax.bar(xs, up, color=POS, width=.72)
    ax.bar(xs, -dn, color=NEG, width=.72)
    ax.axhline(0, color=GRAY, lw=.5)
    ax.set_xlim(*lim)
    ax.set_xticks(xs, [f.split('/')[1] for f in feats], fontsize=FS['small'])
    for t, g in zip(ax.get_xticklabels(), gs):
        t.set_color(POPC[g])
    ax.tick_params(axis='x', length=0, pad=1)
    m = max(up.max(), dn.max())
    step = 2000 if m > 3000 else 1000
    ticks = np.arange(-np.floor(m / step) * step, m + 1, step)
    ax.set_yticks(ticks, [f'{abs(v) / 1000:g}k' if v else '0' for v in ticks])
    ax.set_ylim(-m * 1.05, m * 1.05)
    ax.set_ylabel('peaks vs\nsibling states', fontsize=FS['small'], color=GRAY, labelpad=1)
    ax.text(.005, .97, 'more open in the state', transform=ax.transAxes, fontsize=FS['small'], color=POS, va='top')
    ax.text(.005, .03, 'less open', transform=ax.transAxes, fontsize=FS['small'], color=NEG, va='bottom')
    nn = int(sum(D[('da', f.split('/')[0])].at[f.split('/')[1], 'null_up'] + D[('da', f.split('/')[0])].at[f.split('/')[1], 'null_down'] for f in feats))
    ax.text(1, .97, f'shuffled state labels: {nn} peaks in all {len(feats)} states', transform=ax.transAxes, ha='right',
            va='top', fontsize=FS['small'], color=GRAY)
    spines(ax, keep=('left',))
    group_labels(ax, gs, xs, y=-.13)
    return y + .45 + h_strip + .05 + h_bar + .32, (x + label_w, w, lim)


def p_state_motifs(C, x, y, D, geom, rh=.108, nfam=14):
    C.panel(x, y, 'B', 'Transcription-factor motif families in those peaks')
    x0, w, lim = geom
    feats, xs = state_columns(D)
    gs = [f.split('/')[0] for f in feats]
    M = pd.concat([D[('motif', g)].assign(feature=g + '/' + D[('motif', g)].state.astype(str)) for g in D['shown']])
    M = M[M.feature.isin(feats) & M.fg_peaks.ge(MIN_MOTIF_PEAKS)]
    F = family_table(M, ['feature', 'direction'], ['feature', 'direction'])
    top_up = F[F.direction.eq('up') & F.q.lt(.05)].sort_values('q').drop_duplicates('feature').family
    F = F.loc[F.groupby(['feature', 'family']).q.idxmin()]          # more significant direction per state x family
    sig = F[F.q.lt(.05)]
    score = sig.groupby('family').q.apply(lambda q: (-np.log10(q.clip(lower=1e-30))).max()).sort_values(ascending=False)
    canon = [f for f in CANONICAL if f in score.index]               # lineage-defining families, when significant
    chosen = list(dict.fromkeys(canon + list(top_up)))               # then each state's own top more-open family
    chosen += [f for f in score.index if f not in chosen][:max(0, nfam - len(chosen))]
    fams = [f for f, _ in FAMILIES if f in chosen]
    ax = C.ax(x0, y + .4, w, rh * len(fams))
    norm = TwoSlopeNorm(0, -3, 3)
    pos = dict(zip(feats, xs))
    for i, fam in enumerate(fams):
        for _, r in sig[sig.family.eq(fam)].iterrows():
            ax.scatter(pos[r.feature], i, s=qsize(r.q, .55), c=[r.signed], cmap='RdBu_r', norm=norm, lw=.2,
                       edgecolor='white')
    ax.set_xlim(*lim)
    ax.set_ylim(len(fams) - .5, -.5)
    ax.set_yticks(range(len(fams)), fams, fontsize=FS['small'])
    ax.set_xticks(xs, [f.split('/')[1] for f in feats], fontsize=FS['small'])
    for t, g in zip(ax.get_xticklabels(), gs):
        t.set_color(POPC[g])
    ax.tick_params(length=0, pad=1)
    ax.grid(color=LIGHT, lw=.35)
    ax.set_axisbelow(True)
    spines(ax, keep=())
    yl = y + .4 + rh * len(fams) + .17
    cax = C.ax(x0, yl + .05, .6, .045)
    cb = plt.colorbar(plt.cm.ScalarMappable(norm=norm, cmap='RdBu_r'), cax=cax, orientation='horizontal', ticks=[-3, 0, 3])
    cb.ax.set_xticklabels(['3', '0', '3'])
    cb.ax.tick_params(labelsize=FS['small'], length=1.5, pad=1)
    cb.outline.set_linewidth(.3)
    C.text(x0 + .68, yl + .01, 'log₂ odds ratio, in the less-open | more-open peaks', fontsize=FS['small'], color=GRAY)
    lx = x0 + 3.3
    for k, (qv, lab) in enumerate(((1e-2, 'q 0.01'), (1e-6, '10⁻⁶'), (1e-24, '≤ 10⁻²⁴'))):
        a = C.ax(lx + k * .55, yl - .02, .14, .14)
        a.scatter(0, 0, s=qsize(qv, .55), color='#8a979e', lw=0)
        a.set_xlim(-1, 1)
        a.set_ylim(-1, 1)
        a.axis('off')
        C.text(lx + k * .55 + .15, yl + .01, lab, fontsize=FS['small'], color=GRAY)
    return yl + .2


def gene_body(gene):
    with gzip.open(GTF, 'rt') as f:
        for line in f:
            if f'gene_name "{gene}";' in line:
                p = line.split('\t')
                if p[2] == 'gene':
                    return p[0], int(p[3]), int(p[4]), p[6]
    return None


def gene_table():
    rec = {}
    with gzip.open(GTF, 'rt') as f:
        for line in f:
            if line.startswith('#'):
                continue
            p = line.split('\t', 8)
            if p[2] != 'gene' or 'gene_type "protein_coding"' not in p[8]:
                continue
            nm = re.search(r'gene_name "([^"]+)"', p[8]).group(1)
            rec.setdefault(nm, (p[0], int(p[3]), int(p[4]), p[6]))
    return pd.DataFrame.from_dict(rec, orient='index', columns=['chrom', 'start', 'end', 'strand'])


def state_markers(f):
    """genes named in the state's suggested name (first), then its RNA up-markers."""
    nm = str(names.at[f, 'suggested_name'])
    named = [t.strip('+()') for t in re.split(r'[\s/]+', nm)]
    named = [t for t in named if re.fullmatch(r'[A-Z][A-Z0-9-]{1,9}', t) and t not in ('CD4', 'CD8', 'TCM', 'TEM', 'NK', 'TEMRA')]
    ups = [g for g in str(names.at[f, 'up_markers']).split(',') if g and g != 'nan']
    return list(dict.fromkeys(named)), ups[:15]


def pick_loci(D, n=3, max_len=150_000):
    """one example per lineage: the state x marker gene (named in the state's name first, else an RNA up-marker) with the
    most peaks more open in the state inside the gene window (at least 2); genes longer than max_len skipped."""
    if 'genes' not in D:
        D['genes'] = gene_table()
    G = D['genes']
    glen = (G.end - G.start)
    lineages = [('CD8_memory', 'CD4_TCM', 'NK', 'gdT'), ('CD14_Mono', 'CD16_Mono', 'cDC2'), ('B_naive', 'B_memory')]
    out = []
    for lin in lineages:
        best = None
        for g in lin:
            if g not in D['shown']:
                continue
            P = D[('prof', g)]
            for s in D['states'][g]:
                f = f'{g}/{s}'
                if f not in D['feat'] or f'da_{s}' not in P:
                    continue
                cnt = P[P[f'da_{s}'].eq(1) & P.gene.notna()].groupby('gene').size()
                named, ups = state_markers(f)
                for rank, pool in ((1, named), (0, ups)):
                    for gene in pool:
                        k = int(cnt.get(gene, 0))
                        if k < 2 or gene not in G.index or glen[gene] > max_len:
                            continue
                        key = (rank, min(k, 8), k)
                        if best is None or key > best[0]:
                            best = (key, g, s, gene)
        if best:
            out.append(best[1:])
    return out[:n]


def p_tracks(C, x, y, D, w=2.15, gap=.3, rh=.1, flank=40_000):
    C.panel(x, y, 'C', 'State-specific loci (pseudobulk accessibility of each state, scaled per peak)')
    loci = pick_loci(D)
    bottom = y
    for k, (g, s, gene) in enumerate(loci):
        chrom, a, b, strand = D['genes'].loc[gene]
        P = D[('prof', g)]
        pk = P.peak.str.extract(r'^(.*):(\d+)-(\d+)$')
        mid = (pk[1].astype(int) + pk[2].astype(int)) / 2
        upm_all = (P[f'da_{s}'].eq(1) & P.gene.eq(gene)).to_numpy()
        centre = np.median(mid[upm_all]) if upm_all.any() else (a + b) / 2
        half = min(max((b - a) / 2 + flank / 4, 20_000), 40_000)
        lo, hi = centre - half, centre + half
        sel = pk[0].eq(chrom) & mid.between(lo, hi)
        Q = P[sel.to_numpy()]
        mids = mid[sel].to_numpy()
        st = [t for t in D['states'][g] if f'{g}/{t}' in D['feat']]
        V = 2 ** Q[st].to_numpy() - 1
        V = V / np.maximum(V.max(1, keepdims=True), 1e-9)
        xx = x + .3 + k * (w + gap)
        ax = C.ax(xx, y + .42, w, rh * (len(st) + 1.4))
        for i, t in enumerate(st):
            col = POPC[g] if t == s else '#9aa6ac'
            ax.vlines(mids, i + .45, i + .45 - V[:, i] * .85, color=col, lw=1.1)
            ax.text(lo - (hi - lo) * .01, i, t, ha='right', va='center', fontsize=FS['small'],
                    color=POPC[g] if t == s else GRAY, weight='bold' if t == s else 'normal')
        upm = Q[f'da_{s}'].eq(1).to_numpy()
        ax.scatter(mids[upm], np.full(upm.sum(), -.45), marker='v', s=7, color=POS, lw=0)
        yg = len(st) + .15
        ga, gb_ = max(a, lo), min(b, hi)
        ax.plot([ga, gb_], [yg, yg], color=NAVY, lw=2.2, solid_capstyle='butt')
        tss = a if strand == '+' else b
        if lo <= tss <= hi:
            ax.annotate('', xy=(tss + (hi - lo) * (.06 if strand == '+' else -.06), yg - .55), xytext=(tss, yg - .55),
                        arrowprops=dict(arrowstyle='-|>', color=NAVY, lw=.6, mutation_scale=5))
            ax.plot([tss, tss], [yg, yg - .55], color=NAVY, lw=.6)
        ax.text((ga + gb_) / 2, yg + .35, gene, ha='center', va='top', fontsize=FS['small'], color=NAVY, style='italic')
        ax.set_xlim(lo, hi)
        ax.set_ylim(len(st) + .9, -.8)
        ax.axis('off')
        C.text(xx, y + .3, f'{short(f"{g}/{s}")}  {names.at[f"{g}/{s}", "suggested_name"]}', fontsize=FS['small'],
               color=POPC[g])
        C.text(xx + w, y + .42 + rh * (len(st) + 1.4) + .02, f'{(hi - lo) / 1000:.0f} kb', ha='right',
               fontsize=FS['small'], color=GRAY)
        bottom = max(bottom, y + .42 + rh * (len(st) + 1.4) + .15)
    C.text(x + .3, bottom, '▼ peaks more open in the highlighted state than in its sibling states (q < 0.05)',
           fontsize=FS['small'], color=POS)
    return bottom + .2


def calibrated(r):
    """a state x trait result is usable when its permuted-label null (age and sex only) is small: <= max(5, 10% of hits)."""
    nh = r.get('null_hits', np.nan)
    return not (pd.notna(nh) and nh > max(5, .1 * r.hits))


def trait_matrix(D):
    T = pd.concat([D[('traits', g)].assign(group=g) for g in D['shown']], ignore_index=True)
    return T


def p_traits(C, x, y, D, label_w=.95, rh=.16, traits=('age_per_decade', 'female')):
    C.panel(x, y, 'D', 'Age and sex within states: chromatin peaks, and the share not seen in the whole cell type')
    y = y + .1
    T = trait_matrix(D)
    cols, xs = unit_columns(D)
    traits = list(traits)
    w = RIGHT - .9 - (x + label_w)
    ax = C.ax(x + label_w, y + .45, w, rh * len(traits))
    for i, t in enumerate(traits):
        for (g, u), xx in zip(cols, xs):
            r = T[T.trait.eq(t) & T.group.eq(g) & T.unit.eq(u)]
            if not len(r) or r.hits.iloc[0] == 0:
                continue
            r = r.iloc[0]
            if not calibrated(r):
                ax.scatter(xx, i, s=tsize(r.hits) * .55, facecolor='none', edgecolor='#9aa6ac', lw=.6)
            elif u == 'ALL':
                ax.scatter(xx, i, s=tsize(r.hits) * .55, color='#8a979e', lw=0)
            else:
                ax.scatter(xx, i, s=tsize(r.hits) * .55, c=[r.not_seen_in_cell_type / r.hits], cmap=SEEN, vmin=0,
                           vmax=.5, lw=0)
    lim = (xs.min() - .7, xs.max() + .7)
    ax.set_xlim(*lim)
    ax.set_ylim(len(traits) - .5, -.5)
    ax.set_yticks(range(len(traits)), [TRAIT_NAME[t] for t in traits], fontsize=FS['small'])
    ax.set_xticks(xs, ['cell type' if u == 'ALL' else u for g, u in cols], rotation=90, fontsize=FS['small'])
    for t_, (g, u) in zip(ax.get_xticklabels(), cols):
        t_.set_color(POPC[g])
    ax.tick_params(length=0, pad=1)
    ax.grid(color=LIGHT, lw=.35)
    ax.set_axisbelow(True)
    spines(ax, keep=())
    tr = blended_transform_factory(ax.transData, ax.transAxes)
    for k, g in enumerate(D['shown']):
        xx = xs[[c[0] == g for c in cols]]
        last = k == len(D['shown']) - 1
        ax.text(xx.max() + .4 if last else xx.mean(), 1.04 + .16 * (k % 2), pop(g), transform=tr,
                ha='right' if last else 'center', va='bottom', fontsize=FS['small'], color=POPC[g], weight='bold')
    lx = RIGHT - .8
    for k, n in enumerate((10, 100, 1000)):
        a = C.ax(lx, y + .45 + k * .17, .14, .14)
        a.scatter(0, 0, s=tsize(n) * .55, color='#8a979e', lw=0)
        a.set_xlim(-1, 1)
        a.set_ylim(-1, 1)
        a.axis('off')
        C.text(lx + .17, y + .45 + k * .17 + .03, f'{n:,} peaks', fontsize=FS['small'], color=GRAY)
    cax = C.ax(lx, y + .45 + .86, .45, .045)
    cb = plt.colorbar(plt.cm.ScalarMappable(cmap=SEEN, norm=plt.Normalize(0, .5)), cax=cax, orientation='horizontal',
                      ticks=[0, .25, .5])
    cb.ax.set_xticklabels(['0', '25', '50%'])
    cb.ax.tick_params(labelsize=FS['small'], length=1.5, pad=1)
    cb.outline.set_linewidth(.3)
    C.text(lx, y + .45 + .82, 'not seen in the\ncell type', fontsize=FS['small'], color=GRAY, va='bottom')
    a = C.ax(lx, y + .45 + 1.0, .14, .14)
    a.scatter(0, 0, s=tsize(100) * .55, facecolor='none', edgecolor='#9aa6ac', lw=.6)
    a.set_xlim(-1, 1)
    a.set_ylim(-1, 1)
    a.axis('off')
    C.text(lx + .17, y + .45 + 1.03, 'null not clean', fontsize=FS['small'], color=GRAY)
    return y + .45 + max(rh * len(traits), .55) + .4, (x + label_w, w, lim)


def p_trait_motifs(C, x, y, D, geom, rh=.1, traits=('age_per_decade', 'female'), min_q=1e-3, nfam=5):
    """Sub-panel E: motif families in the age and sex peaks, columns aligned with D."""
    C.panel(x, y, 'E', 'Motif families in the age and sex peaks (red: more open with age / in women; scale as in B)')
    x0, w, lim = geom
    cols, xs = unit_columns(D)
    M = pd.concat([D[('tmotif', g)].assign(group=g) for g in D['shown']], ignore_index=True)
    M = M[M.trait.isin(traits) & M.fg_peaks.ge(MIN_MOTIF_PEAKS)]
    T = trait_matrix(D)
    bad = {(r.group, r.unit, r.trait) for _, r in T.iterrows() if not calibrated(r)}
    M = M[[(g_, u_, t_) not in bad for g_, u_, t_ in zip(M.group, M.unit, M.trait)]]
    F = family_table(M, ['group', 'unit', 'trait', 'direction'], ['group', 'unit', 'trait', 'direction'])
    if not len(F):
        return y + .4
    F = F.loc[F.groupby(['group', 'unit', 'trait', 'family']).q.idxmin()]
    sig = F[F.q.lt(.05)]
    keepf = sig.groupby('family').q.min().sort_values()
    top = set(keepf[keepf.lt(min_q)].index[:nfam])
    fams = [f for f, _ in FAMILIES if f in top]
    norm = TwoSlopeNorm(0, -3, 3)
    pos = {c: xx for c, xx in zip(cols, xs)}
    yy = y + .42
    for t in traits:
        ax = C.ax(x0, yy, w, rh * len(fams))
        for i, fam in enumerate(fams):
            for _, r in sig[sig.family.eq(fam) & sig.trait.eq(t)].iterrows():
                if (r.group, r.unit) in pos:
                    ax.scatter(pos[(r.group, r.unit)], i, s=qsize(r.q, .5), c=[r.signed], cmap='RdBu_r', norm=norm,
                               lw=.2, edgecolor='white')
        ax.set_xlim(*lim)
        ax.set_ylim(len(fams) - .5, -.5)
        ax.set_yticks(range(len(fams)), fams, fontsize=FS['small'])
        ax.set_xticks([])
        ax.grid(color=LIGHT, lw=.35)
        ax.set_axisbelow(True)
        spines(ax, keep=())
        ax.tick_params(length=0)
        ax.text(-.005, 1.02, TRAIT_NAME[t], transform=ax.transAxes, ha='right', va='bottom', fontsize=FS['small'],
                color=NAVY, weight='bold')
        yy += rh * len(fams) + .08
    ax.set_xticks(xs, ['cell type' if u == 'ALL' else u for g, u in cols], rotation=90, fontsize=FS['small'])
    for t_, (g, u) in zip(ax.get_xticklabels(), cols):
        t_.set_color(POPC[g])
    return yy + .35


def figure4(D):
    C = LetterCanvas()
    C.header('Figure 4', 'Cell states have their own chromatin, and donor effects on chromatin that the cell type misses')
    ya, geom = p_state_peaks(C, MARGIN, TOP, D)
    yb = p_state_motifs(C, MARGIN, ya, D, geom)
    yc = p_tracks(C, MARGIN, yb + .02, D)
    yd, geom2 = p_traits(C, MARGIN, yc + .02, D)
    ye = p_trait_motifs(C, MARGIN, yd + .02, D, geom2)
    return C, ye


# ------------------------------------------------------------------------------------------------------- Figure S4
def s4_heldout(C, x, y, D, letter, title, key, cmap_lim, cell=.11, ncol=5):
    C.panel(x, y, letter, title)
    norm = TwoSlopeNorm(0, -cmap_lim, cmap_lim)
    yy, xx, rowh = y + .45, x + .35, 0
    for k, g in enumerate(GROUPS):
        H = D[(key, g)]
        n = H.shape[0]
        if k and k % ncol == 0:
            yy += rowh + .45
            xx, rowh = x + .35, 0
        ax = C.ax(xx, yy, cell * n, cell * n)
        im = ax.imshow(H.to_numpy(), cmap='RdBu_r', norm=norm)
        for i in range(n):
            ax.add_patch(Rectangle((i - .5, i - .5), 1, 1, fill=False, lw=.5, color='black'))
            f = f'{g}/{H.index[i][5:]}'
            if f not in D['feat']:
                ax.add_patch(Rectangle((-.5, i - .5), n, 1, color='white', alpha=.8, lw=0))
        lab = [c.split('_')[-1] for c in H.columns]
        ax.set_xticks(range(n), lab, fontsize=FS['small'], rotation=90)
        ax.set_yticks(range(n), [c.split('_')[-1] for c in H.index], fontsize=FS['small'])
        ax.tick_params(length=0, pad=1)
        ax.set_title(pop(g), fontsize=FS['small'], color=POPC[g], pad=2)
        xx += cell * n + .42
        rowh = max(rowh, cell * n)
    cax = C.ax(RIGHT - .4, y + .45, .05, .7)
    cb = plt.colorbar(im, cax=cax, ticks=[-cmap_lim, 0, cmap_lim])
    cb.ax.tick_params(labelsize=FS['small'], length=1.5)
    cb.outline.set_linewidth(.3)
    cax.set_title('r', fontsize=FS['small'], color=GRAY, pad=2)
    C.text(x + .35, yy + rowh + .32, 'rows: ATAC state; columns: RNA state; black squares: the matching pair; '
                                       'white rows: states not carried to ATAC (< 20 nodes, or not best matched to their own RNA state, r < 0.2)', fontsize=FS['small'], color=GRAY)
    return yy + rowh + .5


def s4_stability(C, x, y, D, w=2.4, h=1.15):
    C.panel(x, y, 'C', 'Donor-share agreement follows RNA stability')
    ax = C.ax(x + .4, y + .45, w, h)
    A = D['agree']
    A = A[A.donors.gt(10)]
    for g in GROUPS:
        a = A[A.group.eq(g)]
        ok = a.index.isin(D['feat'])
        ax.scatter(a.icc[ok], a.rho[ok], s=10, color=POPC[g], lw=.3, edgecolor='white', zorder=3, label=pop(g))
        ax.scatter(a.icc[~ok], a.rho[~ok], s=10, facecolor='white', edgecolor=POPC[g], lw=.6, zorder=3)
    ok = A.index.isin(D['feat']) & A.icc.notna() & A.rho.notna()
    r = spearmanr(A.icc[ok], A.rho[ok]).statistic
    ax.axhline(0, color=LIGHT, lw=.6, zorder=0)
    ax.text(.03, .97, f'ρ = {r:.2f} over {ok.sum()} states', transform=ax.transAxes, va='top', fontsize=FS['small'],
            color=NAVY)
    ax.set_xlabel('RNA repeat-draw ICC (Figure 3)', fontsize=FS['small'], color=GRAY)
    ax.set_ylabel('ρ, donor share ATAC vs RNA', fontsize=FS['small'], color=GRAY)
    ax.legend(fontsize=FS['small'], frameon=False, loc='upper left', bbox_to_anchor=(1.01, 1), handletextpad=.1)
    spines(ax)
    return y + .45 + h + .45


def s4_nodes(C, x, y, D, w=2.2, h=1.15):
    C.panel(x, y, 'D', 'ATAC nodes per donor')
    ax = C.ax(x + .4, y + .45, w, h)
    data = [D[('nodes', g)].groupby('sample').size().to_numpy() for g in GROUPS]
    bp = ax.boxplot(data, vert=False, widths=.6, showfliers=False, patch_artist=True)
    for b, g in zip(bp['boxes'], GROUPS):
        b.set_facecolor(POPC[g])
        b.set_alpha(.6)
        b.set_linewidth(.4)
    for k in ('medians', 'whiskers', 'caps'):
        for l_ in bp[k]:
            l_.set_linewidth(.5)
            l_.set_color('black')
    ax.set_yticks(range(1, len(GROUPS) + 1), [pop(g) for g in GROUPS], fontsize=FS['small'])
    ax.invert_yaxis()
    ax.set_xlabel('nodes (≥ 20 cells) per donor', fontsize=FS['small'], color=GRAY)
    spines(ax)
    return y + .45 + h + .45


def s4_scatters(C, x, y, D, nc=8, w=.62):
    C.panel(x, y, 'E', 'Donor share of every state, ATAC vs RNA (CIMA donors, both coverages ≥ 50%)')
    feats = [f for f in D['agree'].index if D['agree'].at[f, 'donors'] > 10]
    for k, f in enumerate(feats):
        i, j = divmod(k, nc)
        ax = C.ax(x + .3 + j * .92, y + .5 + i * 1.02, w, w)
        a, b = D['scatter'][f]
        ax.scatter(a, b, s=1, color=POPC[f.split('/')[0]], alpha=.45, lw=0, rasterized=True)
        r = D['agree'].loc[f]
        ax.set_title(f'{short(f)}\nρ = {r.rho:.2f}', fontsize=FS['small'], color=NAVY, pad=1.5, linespacing=1.0)
        ax.tick_params(labelsize=FS['small'], length=1.5, pad=1)
        ax.xaxis.set_major_locator(plt.MaxNLocator(2))
        ax.yaxis.set_major_locator(plt.MaxNLocator(2))
        spines(ax)
        ax.tick_params(labelsize=FS['small'])
    rows = (len(feats) + nc - 1) // nc
    C.text(x + .3, y + .5 + rows * 1.02 - .05, 'x: ATAC % of the cell type; y: RNA % of the cell type',
           fontsize=FS['small'], color=GRAY)
    return y + .5 + rows * 1.02 + .15


def s4_link(C, x, y, D, h=1.0):
    C.panel(x, y, 'F', "RNA of genes next to each state's peaks (state minus donor mean)")
    feats, xs = state_columns(D)
    gs = [f.split('/')[0] for f in feats]
    ax = C.ax(x + .62, y + .45, RIGHT - x - .62, h)
    for xx, f in zip(xs, feats):
        g, s = f.split('/')
        L = D[('link', g)].loc[s]
        ax.plot([xx, xx], [L.rna_down_median, L.rna_up_median], color=LIGHT, lw=1.1, zorder=1)
        ax.scatter(xx, L.rna_up_median, color=POS, s=7, zorder=2)
        ax.scatter(xx, L.rna_down_median, color=NEG, s=7, zorder=2)
        ax.scatter(xx, L.rna_rest_median, color='#8a979e', s=6, marker='_', zorder=2)
    ax.axhline(0, color=LIGHT, lw=.5)
    ax.set_xlim(xs.min() - .7, xs.max() + .7)
    ax.set_xticks(xs, [f.split('/')[1] for f in feats], fontsize=FS['small'])
    for t, g in zip(ax.get_xticklabels(), gs):
        t.set_color(POPC[g])
    ax.tick_params(axis='x', length=0, pad=1)
    ax.set_ylabel('median RNA, log₂', fontsize=FS['small'], color=GRAY)
    spines(ax)
    group_labels(ax, gs, xs, y=-.12)
    lg = [Line2D([], [], marker='o', ls='', color=POS, ms=3, label='genes with more-open peaks'),
          Line2D([], [], marker='o', ls='', color=NEG, ms=3, label='genes with less-open peaks'),
          Line2D([], [], marker='_', ls='', color='#8a979e', ms=4, label='other genes')]
    ax.legend(handles=lg, fontsize=FS['small'], frameon=False, loc='upper right', ncol=3, bbox_to_anchor=(1, 1.18))
    return y + .45 + h + .45


def s4_heat(C, x, y, D, top=10, cell=.1, h=1.35, ncol=5):
    C.panel(x, y, 'G', 'Top peaks of each state (z across the states of the cell type); genes: RNA markers with a more-open peak')
    norm = TwoSlopeNorm(0, -1.8, 1.8)
    xx, yy = x + .2, y + .45
    for k, g in enumerate(GROUPS):
        if k and k % ncol == 0:
            xx, yy = x + .2, yy + h + .5
        P = D[('prof', g)]
        st = [s for s in D['states'][g] if f'{g}/{s}' in D['feat']]
        rows, marks = [], []
        for s in st:
            c = P[P[f'da_{s}'].eq(1)].sort_values(f't_{s}', ascending=False).head(top)
            rows.append(c)
            cen = D[('cen', g)][s]
            up_genes = P.loc[P[f'da_{s}'].eq(1), 'gene'].dropna().unique()
            cand = cen.reindex(up_genes).dropna().sort_values(ascending=False)
            cand = cand[~cand.index.str.contains(r'^(?:LINC|ENSG|LOC|MIR|SNOR)|-AS\d|orf', regex=True)]
            marks.append(cand[cand.gt(.3)].head(1).index.tolist())
        R = pd.concat(rows)
        if not len(R):
            continue
        Z = R[st].to_numpy()
        Z = (Z - Z.mean(1, keepdims=True)) / (Z.std(1, keepdims=True) + 1e-9)
        ax = C.ax(xx, yy, cell * len(st), h)
        ax.imshow(Z, aspect='auto', cmap='RdBu_r', norm=norm, interpolation='nearest')
        ax.set_xticks(range(len(st)), st, fontsize=FS['small'], rotation=90)
        ax.set_yticks([])
        ax.tick_params(length=0, pad=1)
        ax.set_title(pop(g), fontsize=FS['small'], color=POPC[g], pad=2)
        kk = 0
        for c, gene in zip(rows, marks):
            if kk:
                ax.axhline(kk - .5, color='white', lw=.5)
            if gene and len(c):
                ax.text(len(st) - .35, kk + len(c) / 2 - .5, ' ' + gene[0], fontsize=FS['small'], va='center',
                        color=NAVY, style='italic')
            kk += len(c)
        xx += cell * len(st) + .95
    return yy + h + .5


def s4_volcano(C, x, y, D, nc=8):
    C.panel(x, y, 'H', 'State vs sibling states, every tested peak (x: log₂ fold change; y: −log₁₀ P)')
    for k, f in enumerate(D['feat']):
        g, s = f.split('/')
        t = pd.read_table(RES / 'da' / f'{g}_{s}_vs_siblings.tsv.gz')
        i, j = divmod(k, nc)
        ax = C.ax(x + .3 + j * .92, y + .45 + i * .9, .68, .62)
        sig = t.q.lt(.05) & t.log2fc.abs().ge(.5)
        ax.scatter(t.log2fc[~sig], -np.log10(t.p[~sig]), s=.4, color='#c3ccd1', lw=0, rasterized=True)
        ax.scatter(t.log2fc[sig], -np.log10(t.p[sig]), s=.5, color=np.where(t.log2fc[sig] > 0, POS, NEG), lw=0,
                   rasterized=True)
        ax.set_title(short(f), fontsize=FS['small'], color=POPC[g], pad=1.5)
        ax.xaxis.set_major_locator(plt.MaxNLocator(3))
        ax.yaxis.set_major_locator(plt.MaxNLocator(2))
        spines(ax)
        ax.tick_params(labelsize=FS['small'], length=1.5, pad=1)
    rows = (len(D['feat']) + nc - 1) // nc
    return y + .45 + rows * .9 + .1


def s4_motifs_all(C, x, y, D, per=2, rh=.088):
    C.panel(x, y, 'I', 'Individual motifs behind Figure 4B (two most significant per state and direction, q < 0.05, '
                       'at least 50 peaks)')
    from scipy.cluster.hierarchy import leaves_list, linkage
    feats, xs = state_columns(D)
    gs = [f.split('/')[0] for f in feats]
    M = pd.concat([D[('motif', g)].assign(feature=g + '/' + D[('motif', g)].state.astype(str)) for g in D['shown']])
    M = M[M.feature.isin(feats) & M.q.lt(.05) & M.odds_ratio.gt(1) & M.fg_peaks.ge(MIN_MOTIF_PEAKS)].copy()
    M['signed'] = np.log2(M.odds_ratio) * np.where(M.direction.eq('up'), 1, -1)
    pick = M.sort_values('p').groupby(['feature', 'direction']).head(per)
    nm = list(dict.fromkeys(pick['name']))
    best = M[M['name'].isin(nm)].sort_values('p').drop_duplicates(['name', 'feature'])
    mat = best.pivot(index='name', columns='feature', values='signed').reindex(index=nm, columns=feats).fillna(0)
    if len(mat) > 2:
        nm = list(mat.index[leaves_list(linkage(mat.to_numpy(), 'average'))])
    ax = C.ax(x + .95, y + .45, RIGHT - x - .95, rh * len(nm))
    norm = TwoSlopeNorm(0, -3, 3)
    pos = dict(zip(feats, xs))
    for i, n_ in enumerate(nm):
        for _, r in best[best['name'].eq(n_)].iterrows():
            ax.scatter(pos[r.feature], i, s=qsize(r.q, .45), c=[r.signed], cmap='RdBu_r', norm=norm, lw=.15,
                       edgecolor='white')
    ax.set_xlim(xs.min() - .7, xs.max() + .7)
    ax.set_ylim(len(nm) - .5, -.5)
    ax.set_yticks(range(len(nm)), nm, fontsize=FS['small'])
    ax.set_xticks(xs, [f.split('/')[1] for f in feats], fontsize=FS['small'])
    for t, g in zip(ax.get_xticklabels(), gs):
        t.set_color(POPC[g])
    ax.tick_params(length=0, pad=1)
    ax.grid(color=LIGHT, lw=.3)
    ax.set_axisbelow(True)
    spines(ax, keep=())
    group_labels(ax, gs, xs, y=-.5 / (rh * len(nm)) * .2 - .01)
    return y + .45 + rh * len(nm) + .5


def s4_traits_all(C, x, y, D, rh=.16):
    C.panel(x, y, 'J', 'Every trait in every state and cell type (red number: permuted-label null, age and sex)')
    T = trait_matrix(D)
    cols, xs = unit_columns(D)
    traits = list(TRAIT_NAME)
    ax = C.ax(x + 1.0, y + .55, RIGHT - x - 1.0, rh * len(traits))
    for i, t in enumerate(traits):
        for (g, u), xx in zip(cols, xs):
            r = T[T.trait.eq(t) & T.group.eq(g) & T.unit.eq(u)]
            if not len(r):
                continue
            r = r.iloc[0]
            if r.hits:
                if u == 'ALL':
                    ax.scatter(xx, i, s=tsize(r.hits) * .5, color='#8a979e', lw=0)
                else:
                    ax.scatter(xx, i, s=tsize(r.hits) * .5, c=[r.not_seen_in_cell_type / r.hits], cmap=SEEN, vmin=0,
                               vmax=.5, lw=0)
            if t in ('age_per_decade', 'female') and pd.notna(r.get('null_hits', np.nan)) and r.null_hits > 0:
                ax.text(xx + .3, i + .32, f'{int(r.null_hits)}', fontsize=FS['small'], color='#b3463a', ha='center',
                        va='center')
    ax.set_xlim(xs.min() - .7, xs.max() + .7)
    ax.set_ylim(len(traits) - .5, -.5)
    ax.set_yticks(range(len(traits)), [TRAIT_NAME[t] for t in traits], fontsize=FS['small'])
    ax.set_xticks(xs, ['cell type' if u == 'ALL' else u for g, u in cols], rotation=90, fontsize=FS['small'])
    for t_, (g, u) in zip(ax.get_xticklabels(), cols):
        t_.set_color(POPC[g])
    ax.tick_params(length=0, pad=1)
    ax.grid(color=LIGHT, lw=.35)
    ax.set_axisbelow(True)
    spines(ax, keep=())
    tr = blended_transform_factory(ax.transData, ax.transAxes)
    for g in D['shown']:
        xx = xs[[c[0] == g for c in cols]]
        ax.text(xx.mean(), 1.01, pop(g), transform=tr, ha='center', va='bottom', fontsize=FS['small'], color=POPC[g],
                weight='bold')
    C.text(x + 1.0, y + .55 + rh * len(traits) + .5, 'grey: whole cell type; green shade: share of the state\'s peaks '
           'not seen in the cell type (as in Figure 4D);\nred numbers: permuted-label null (age and sex only; none = 0); '
           'traits other than age and sex have no null and are not calibrated', fontsize=FS['small'], color=GRAY)
    return y + .55 + rh * len(traits) + .7


def example_peak(D, t='age_per_decade', min_log2cpm=5.):
    """an age hit not seen in the cell type: well covered, sizeable, near a named gene if possible (smallest P)."""
    cands = []
    for g in GROUPS:
        P = D[('prof', g)].set_index('peak')
        for s in D['states'][g]:
            f = RES / 'traits' / f'{g}_{s}_{t}.tsv.gz'
            if f'{g}/{s}' not in D['feat'] or not f.exists() or s not in P:
                continue
            x = pd.read_table(f)
            x = x[x.q.lt(.05) & ~x.seen_in_cell_type]
            x = x.assign(g=g, s=s, cover=P[s].reindex(x.peak).to_numpy(), named=P.gene.reindex(x.peak).notna().to_numpy())
            cands.append(x)
    if not cands:
        return None
    X = pd.concat(cands, ignore_index=True)
    for rule in (X.cover.ge(min_log2cpm) & X.coef.abs().ge(.25) & X.named, X.cover.ge(min_log2cpm) & X.coef.abs().ge(.2),
                 X.cover.ge(min_log2cpm), X.p.notna()):
        y = X[rule]
        if len(y):
            r = y.loc[y.p.idxmin()]
            return r.g, r.s, r
    return None


def nearest_gene(peak):
    c, a, b = re.match(r'^(.*):(\d+)-(\d+)$', peak).groups()
    mid, best = (int(a) + int(b)) / 2, (np.inf, '')
    with gzip.open(GTF, 'rt') as f:
        for line in f:
            if not line.startswith(c + '\t'):
                continue
            q = line.split('\t')
            if q[2] != 'gene' or 'gene_type "protein_coding"' not in q[8]:
                continue
            tss = int(q[3]) if q[6] == '+' else int(q[4])
            if abs(tss - mid) < best[0]:
                best = (abs(tss - mid), re.search(r'gene_name "([^"]+)"', q[8]).group(1))
    return f'nearest TSS {best[1]}, {best[0] / 1000:.0f} kb' if best[1] else ''


def p_example(C, x, y, D, w=.9, h=.85, letter='K'):
    C.panel(x, y, letter, 'One age peak seen in a state but not in the whole cell type')
    ex = example_peak(D)
    if ex is None:
        return y + .4
    g, s, r = ex
    peaks = pd.read_table(RES / 'peaks.tsv.gz').peak
    pi = int(np.flatnonzero(peaks.eq(r.peak).to_numpy())[0])
    gene = D[('prof', g)].set_index('peak').gene.get(r.peak, '')
    gene = gene if isinstance(gene, str) else nearest_gene(r.peak)
    allt = pd.read_table(RES / 'traits' / f'{g}_ALL_age_per_decade.tsv.gz').set_index('peak')
    meta = pd.read_csv('/public/slst/home/wangwl1/exercise/raw/CIMA/CIMA_Sample_Information_Metadata.csv',
                       encoding='utf-8-sig').set_index('Sample_name')
    outs = []
    for k, (unit, npz, idx) in enumerate((('state', 'pseudobulk_state.npz', 'pseudobulk_state_index.tsv.gz'),
                                           ('cell type', 'pseudobulk_all.npz', 'pseudobulk_all_index.tsv.gz'))):
        M = sp.load_npz(PRIV / g / npz).tocsr()
        ix = pd.read_table(PRIV / g / idx)
        ix = ix[ix.state.eq(s) & ix.cells.ge(20)] if unit == 'state' else ix[ix.cells.ge(20)]
        lib = np.asarray(M[ix.index.to_numpy()].sum(axis=1)).ravel()
        v = np.asarray(M[ix.index.to_numpy(), pi].todense()).ravel()
        cpm = np.log2(v / lib * 1e6 + 1)
        age = meta.Age.reindex(ix['sample']).to_numpy()
        ok = np.isfinite(age)
        ax = C.ax(x + .35 + k * (w + .25), y + .45, w, h)
        ax.scatter(age[ok], cpm[ok], s=1.8, color=POPC[g] if unit == 'state' else '#8a979e', alpha=.5, lw=0)
        b = np.polyfit(age[ok], cpm[ok], 1)
        xs = np.array([age[ok].min(), age[ok].max()])
        ax.plot(xs, np.polyval(b, xs), color='black', lw=.7)
        lab, q = (short(f'{g}/{s}'), r.q) if unit == 'state' else (pop(g) + ', all cells', allt.q.get(r.peak, np.nan))
        ax.set_title(lab, fontsize=FS['small'], color=NAVY, pad=2)
        ax.text(.97, .97, f'q = {q:.1g}' if np.isfinite(q) else 'not tested', transform=ax.transAxes, ha='right',
                va='top', fontsize=FS['small'], color=NAVY)
        ax.set_xlabel('age (years)', fontsize=FS['small'], color=GRAY, labelpad=1)
        if k == 0:
            ax.set_ylabel('log₂(CPM + 1)', fontsize=FS['small'], color=GRAY, labelpad=1)
        spines(ax)
        outs.append(ax)
    lo = min(a.get_ylim()[0] for a in outs)
    hi = max(a.get_ylim()[1] for a in outs)
    for a in outs:
        a.set_ylim(lo, hi)
    C.text(x + .35, y + .45 + h + .27, f'{r.peak}{"  (" + gene + ")" if gene else ""}', fontsize=FS['small'], color=GRAY)
    return y + .45 + h + .42


def s4_pages(D):
    C1 = LetterCanvas()
    C1.header('Figure S4', 'Carrying cell states to scATAC: checks (supplement to Figure 4)')
    y = s4_heldout(C1, MARGIN, TOP, D, 'A', 'Held-out genes: ATAC state gene activity vs RNA state centroids', 'heldout', .7)
    y = s4_heldout(C1, MARGIN, y, D, 'B', 'Mix of CIMA\'s own ATAC labels (L4), ATAC state vs RNA state', 'l4', 1.)
    yc = s4_stability(C1, MARGIN, y, D)
    yd = s4_nodes(C1, 4.75, y, D)
    y1 = max(yc, yd)
    C2 = LetterCanvas()
    C2.header('Figure S4', 'Donor shares of every state, ATAC vs RNA (supplement to Figure 4, continued)')
    y2 = s4_scatters(C2, MARGIN, TOP, D)
    C3 = LetterCanvas()
    C3.header('Figure S4', 'State differences in full (supplement to Figure 4, continued)')
    y = s4_link(C3, MARGIN, TOP, D)
    y3 = s4_heat(C3, MARGIN, y, D)
    C3b = LetterCanvas()
    C3b.header('Figure S4', 'Every state against its sibling states (supplement to Figure 4, continued)')
    y3b = s4_volcano(C3b, MARGIN, TOP, D)
    C4 = LetterCanvas()
    C4.header('Figure S4', 'Every motif in the state peaks (supplement to Figure 4, continued)')
    y4 = s4_motifs_all(C4, MARGIN, TOP, D)
    C5 = LetterCanvas()
    C5.header('Figure S4', 'Donor traits in full (supplement to Figure 4, continued)')
    y = s4_traits_all(C5, MARGIN, TOP, D)
    y5 = p_example(C5, MARGIN, y + .05, D)
    return [(C1, y1), (C2, y2), (C3, y3), (C3b, y3b), (C4, y4), (C5, y5)]


def report(C, name, bottom):
    probs = check_page(C) + check_box(C)
    print(name, f'content ends at {bottom:.2f} in (limit {BOTTOM:.2f}); problems:', len(probs), flush=True)
    for p_ in probs:
        print('  ', p_)


def main(which):
    D = load()
    print('populations with results:', ', '.join(GROUPS), '| shown:', ', '.join(D['shown']), '| states shown:',
          len(D['feat']), flush=True)
    if which in ('fig4', 'all'):
        C, bottom = figure4(D)
        report(C, 'Figure_4', bottom)
        save_pages([C], 'Figure_4')
    if which in ('s4', 'all'):
        pages = []
        for k, (C, bottom) in enumerate(s4_pages(D), 1):
            report(C, f'Figure_S4 page {k}', bottom)
            pages.append(C)
        save_pages(pages, 'Figure_S4')
    agree = D['agree'][['nodes', 'own_r', 'own_best', 'donors', 'rho', 'p', 'icc', 'tested']]
    agree['shown'] = agree.index.isin(D['feat'])
    agree.to_csv(RES / 'check_props_both_coverages.tsv', sep='\t', float_format='%.4g')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'all')
