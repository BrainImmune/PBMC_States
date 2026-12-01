"""Figures 1, 2 and S2 for the azimuth18 PBMC cell states.

usage: figures.py [1] [2] [S2]       (default: all)

Inputs: figures/data/<group>/ (fig_data.py), results*/<group>/{summary.json, qc/, stability/,
rna_*/, function/}, summary/{groups.tsv, state_names.tsv}. Large groups (>=1M cells) use
>=50-cell nodes (results/), the 11 smaller groups >=20-cell nodes (results_fit20/).
Outputs: figures/Figure_1.{pdf,png}, Figure_2.{pdf,png}, Figure_S2.pdf (+ Figure_S2_p<k>.png).
"""
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.colors as mcolors  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

BASE = Path('/public/slst/home/wangwl1/PBMC/revision1/azimuth18')
DATA, OUT = BASE / 'figures' / 'data', BASE / 'figures'
OLD_AB = Path('/public/slst/home/wangwl1/PBMC/revision1/figures/figure1_new_states/code/previous_panels_AB.png')
SMALL = ('Plasmablast', 'pDC', 'NK_CD56bright', 'cDC2', 'Treg', 'B_intermediate', 'B_memory',
         'CD4_TEM_CTL', 'CD16_Mono', 'MAIT', 'gdT')
ORDER = ['CD4_Naive', 'CD4_TCM', 'CD4_TEM_CTL', 'Treg', 'CD8_Naive', 'CD8_memory', 'MAIT', 'gdT', 'NK', 'NK_CD56bright',
         'B_naive', 'B_intermediate', 'B_memory', 'Plasmablast', 'CD14_Mono', 'CD16_Mono', 'cDC2', 'pDC']
LINEAGE = {**{g: 'T' for g in ORDER[:8]}, 'NK': 'NK', 'NK_CD56bright': 'NK',
           **{g: 'B' for g in ORDER[10:14]}, **{g: 'Myeloid' for g in ORDER[14:]}}
LINEAGE_COLOR = {'T': '#2b6f9e', 'NK': '#3a9a8a', 'B': '#a05195', 'Myeloid': '#d07a2e'}
DISPLAY = {'CD4_Naive': 'Naive CD4 T', 'CD4_TCM': 'CD4 TCM', 'CD4_TEM_CTL': 'CD4 TEM / CTL', 'Treg': 'Treg',
           'CD8_Naive': 'Naive CD8 T', 'CD8_memory': 'Memory CD8 T', 'MAIT': 'MAIT', 'gdT': 'γδ T', 'NK': 'NK',
           'NK_CD56bright': 'NK CD56bright', 'B_naive': 'Naive B', 'B_intermediate': 'Intermediate B',
           'B_memory': 'Memory B', 'Plasmablast': 'Plasmablast', 'CD14_Mono': 'CD14 monocytes',
           'CD16_Mono': 'CD16 monocytes', 'cDC2': 'cDC2', 'pDC': 'pDC'}
FIG2_ROWS = ['B_naive', 'B_memory', 'CD4_TCM', 'CD8_memory', 'CD14_Mono', 'CD16_Mono']
TEAL, NAVY, GRAY, MUTED = '#127d76', '#172f3d', '#405765', '#9aa5ab'
PALETTE = ['#2b6f9e', '#e07b39', '#3a9a8a', '#a05195', '#b8a23a', '#d45d6e', '#5b8fd1', '#7aa64a',
           '#8c6a4a', '#5aa3b0', '#c77cc0', '#6d6d6d']
STUDY_MARK = {'CIMA': 'o', 'OneK1K': 's', 'AIDA': 'D', 'Allen_Sound_Life': '^', 'Perez_SLE': 'v',
              'Terekhova2023': 'P'}
EVIDENCE_COLOR = {'every held-out study': '#127d76', 'some held-out studies': '#8fcfc6',
                  'candidate (single-study group)': '#e0a458', 'not replicated': '#c9d1d5'}
INTERP_COLOR = {'cell program': '#172f3d', 'activation / immediate-early': '#d9a21b', 'interferon response': '#7b5ea7',
                'likely technical (ribosomal vs long-transcript axis)': '#b9c3c8',
                'likely admixture / doublets': '#e08a9b', 'low quality': '#6d6d6d'}
INTERP_SHORT = {'cell program': 'cell program', 'activation / immediate-early': 'activation / IEG',
                'interferon response': 'interferon', 'likely technical (ribosomal vs long-transcript axis)':
                'ribosomal vs long-transcript', 'likely admixture / doublets': 'admixture / doublets',
                'low quality': 'low quality'}
plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42, 'font.size': 8, 'axes.linewidth': .6,
                     'xtick.major.width': .6, 'ytick.major.width': .6, 'axes.edgecolor': '#5c6f7a'})
NAMES = pd.read_table(BASE / 'summary' / 'state_names.tsv')
GROUPS = pd.read_table(BASE / 'summary' / 'groups.tsv').set_index('group')


def fit_min(g):
    return 20 if g in SMALL else 50


def res_dir(g):
    return BASE / ('results_fit20' if g in SMALL else 'results') / g


def skey(s):
    return int(str(s)[1:])


class Canvas:
    """Figure with an inch-based layout measured from the top-left corner."""

    def __init__(self, w, h):
        self.w, self.h = w, h
        self.fig = plt.figure(figsize=(w, h), facecolor='white')

    def ax(self, x, y, w, h, **kw):
        return self.fig.add_axes([x / self.w, 1 - (y + h) / self.h, w / self.w, h / self.h], **kw)

    def text(self, x, y, s, **kw):
        kw.setdefault('va', 'top')
        return self.fig.text(x / self.w, 1 - y / self.h, s, **kw)

    def panel(self, x, y, letter, title, size=13):
        self.text(x, y, letter, color=TEAL, weight='bold', fontsize=size + 5)
        self.text(x + .42, y + .04, title, color=NAVY, weight='bold', fontsize=size)

    def rule(self, y, x0=.3, x1=None):
        ax = self.ax(x0, y, (x1 or self.w - .3) - x0, .001)
        ax.axhline(0, color='#d5dde1', lw=.8)
        ax.axis('off')


ACRONYMS = {'mhc': 'MHC', 'ii': 'II', 'nfkb': 'NF-κB', 'tnfa': 'TNFα', 'il2': 'IL2', 'il6': 'IL6', 'stat5': 'STAT5',
            'stat3': 'STAT3', 'jak': 'JAK', 'mtorc1': 'mTORC1', 'myc': 'MYC', 'e2f': 'E2F', 'g2m': 'G2M',
            'dna': 'DNA', 'rna': 'RNA', 'mrna': 'mRNA', 'atp': 'ATP', 'nk': 'NK', 'jnk': 'JNK', 'kras': 'KRAS',
            'p38mapk': 'p38 MAPK', 'uv': 'UV', 'tgf': 'TGF', 'il12': 'IL12', 'ifn': 'IFN', 'pi3k': 'PI3K',
            'akt': 'AKT', 'mtor': 'mTOR', 'wnt': 'WNT', 'ros': 'ROS', 't': 'T', 'b': 'B'}


def clean_term(t, width=46):
    hall = t.startswith('HALLMARK_')
    s = t.replace('GOBP_', '').replace('HALLMARK_', '').lower().split('_')
    s = ' '.join(ACRONYMS.get(w, w) for w in s)
    s = ('Hallmark: ' + s) if hall else s
    return s if len(s) <= width else s[:width - 1] + '…'


class Group:
    def __init__(self, g):
        self.g, self.M, self.res = g, fit_min(g), res_dir(g)
        d = DATA / g
        self.nodes = pd.read_table(d / 'nodes.tsv.gz')
        z = np.load(d / 'similarity.npz')
        self.sim, self.bin_state = z['sim'].astype(float), z['bin_state']
        try:
            self.ev = pd.read_table(d / 'evidence.tsv')
        except pd.errors.EmptyDataError:
            self.ev = pd.DataFrame(columns=['state', 'heldout'])
        self.summary = json.loads((self.res / 'summary.json').read_text())
        self.qc = pd.read_table(self.res / 'qc' / 'summary.tsv').iloc[0]
        f = self.res / 'function'
        self.eff = pd.read_table(f / 'gene_effects_all.tsv.gz', usecols=['state', 'gene', 'mean_effect'])
        self.ann = pd.read_table(f / 'state_annotation.tsv')
        self.enr = pd.read_table(f / 'enrichment.tsv')
        # Cross-donor consistency (state_donor_function.py).
        self.dm = np.load(f / 'donor_markers.npz') if (f / 'donor_markers.npz').exists() else None
        self.dg = np.load(f / 'donor_gsea.npz') if (f / 'donor_gsea.npz').exists() else None
        self.ds = np.load(f / 'donor_setscore.npz') if (f / 'donor_setscore.npz').exists() else None
        self.mc = pd.read_table(f / 'marker_consistency.tsv') if (f / 'marker_consistency.tsv').exists() else None
        self.pc = pd.read_table(f / 'pathway_consistency.tsv') if (f / 'pathway_consistency.tsv').exists() else None
        self.sc = pd.read_table(f / 'study_consistency.tsv') if (f / 'study_consistency.tsv').exists() else None
        # State separation among cells and among donor x cluster nodes, and the cell embedding (fig_data.py).
        self.sep = json.loads((d / 'separation.json').read_text()) if (d / 'separation.json').exists() else None
        self.cell_xy = self.cell_state = self.cell_info = None
        if (d / 'cell_umap.npy').exists():
            self.cell_xy = np.load(d / 'cell_umap.npy')
            self.cell_state = pd.read_table(d / 'cell_umap_meta.tsv.gz').label.str.rsplit('_', n=1).str[-1].to_numpy()
            self.cell_info = json.loads((d / 'cell_umap.json').read_text())
        self.term_owner = []
        self.states = sorted(self.nodes.state.unique(), key=skey)
        self.colors = {s: PALETTE[i % len(PALETTE)] for i, s in enumerate(self.states)}
        self.studies = [s for s in dict.fromkeys(self.ev.heldout)] if len(self.ev) else []
        lab = NAMES[NAMES.group.eq(g)].copy()
        lab['state'] = lab.label.str.rsplit('_', n=1).str[-1]
        self.lab = lab.set_index('state')

    def name(self, s, width=None):
        v = self.lab.loc[s, 'suggested_name'] if s in self.lab.index else ''
        return v if width is None or len(v) <= width else v[:width - 1] + '…'

    def markers(self, k):
        chosen, owner = [], []
        for s in self.states:
            row = self.ann[self.ann.state.eq(s)]
            cands = []
            for col in ('replicated_up', 'up_markers'):
                v = row[col].iloc[0] if len(row) else None
                if isinstance(v, str):
                    cands += v.split(',')
            got = 0
            for gene in dict.fromkeys(cands):
                if gene not in chosen:
                    chosen.append(gene)
                    owner.append(s)
                    got += 1
                if got == k:
                    break
        mat = (self.eff[self.eff.gene.isin(chosen)].pivot(index='gene', columns='state', values='mean_effect')
               .reindex(index=chosen, columns=self.states))
        return chosen, owner, mat.to_numpy(dtype=float)

    def terms(self, k):
        e = self.enr[self.enr['pass'].eq('all') & self.enr.basis.eq('raw') & self.enr.direction.eq('up')
                     & self.enr.fdr.lt(.05)]
        chosen, owners = [], []
        for s in self.states:
            got, local = 0, []
            for r in e[e.state.eq(s)].sort_values('p').itertuples():
                genes = set(str(r.overlap_genes).split(','))
                if r.term in chosen or any(len(genes & o) / max(1, len(genes | o)) > .5 for o in local):
                    continue
                chosen.append(r.term)
                owners.append(s)
                local.append(genes)
                got += 1
                if got == k:
                    break
        self.term_owner = owners
        if not chosen:
            return [], np.zeros((0, len(self.states)))
        mat = (e[e.term.isin(chosen)].assign(v=lambda d: -np.log10(d.fdr))
               .pivot_table(index='term', columns='state', values='v', aggfunc='max')
               .reindex(index=chosen, columns=self.states))
        return chosen, mat.to_numpy(dtype=float)

    def marker_fraction(self, genes):
        """Fraction of donors in which each gene is higher in the state than in the donor's other states."""
        if self.mc is None:
            return np.full((len(genes), len(self.states)), np.nan)
        m = self.mc.pivot_table(index='gene', columns='state', values='fraction_up').reindex(index=genes,
                                                                                            columns=self.states)
        return m.to_numpy(dtype=float)

    def term_fraction(self, terms, value='fraction_setscore_positive'):
        """Across donors: fraction with a positive set score (default; mean Δ of the set minus mean Δ of all
        genes), with per-donor GSEA NES > 0 ('fraction_positive') or with q < 0.05 and NES > 0."""
        if self.pc is None:
            return np.full((len(terms), len(self.states)), np.nan)
        m = self.pc.pivot_table(index='term', columns='state', values=value, aggfunc='max')
        return m.reindex(index=terms, columns=self.states).to_numpy(dtype=float)

    def marker_support(self, genes, owners):
        """Donor support of each marker in the state that selected it: fraction of donors with Δ > 0."""
        if self.mc is None:
            return np.full(len(genes), np.nan)
        s = self.mc.drop_duplicates(['state', 'gene']).set_index(['state', 'gene']).fraction_up
        return np.array([s.get((o, g), np.nan) for g, o in zip(genes, owners)], dtype=float)

    def term_support(self, terms, owners, value='fraction_setscore_positive'):
        """Donor support of each pathway in the state that selected it: fraction of donors with set score > 0."""
        if self.pc is None:
            return np.full(len(terms), np.nan)
        s = self.pc.drop_duplicates(['state', 'term']).set_index(['state', 'term'])[value]
        return np.array([s.get((o, t), np.nan) for t, o in zip(terms, owners)], dtype=float)

    def cells(self, n=None):
        """Cell UMAP coordinates and states; n caps the sample (fixed subset)."""
        xy, st = self.cell_xy, self.cell_state
        if n is not None and xy is not None and len(xy) > n:
            keep = np.sort(np.random.default_rng(3).choice(len(xy), n, replace=False))
            xy, st = xy[keep], st[keep]
        return xy, st


def color_ticks(ax, labels, colors, axis='x'):
    ticks = ax.get_xticklabels() if axis == 'x' else ax.get_yticklabels()
    for t, s in zip(ticks, labels):
        t.set_color(colors.get(s, NAVY))
        t.set_fontweight('bold')


def draw_similarity(ax, G):
    ax.imshow(G.sim, cmap='RdBu_r', vmin=-1, vmax=1, interpolation='nearest', aspect='auto', rasterized=True)
    strip = ax.inset_axes([0, 1.015, 1, .055])
    strip.imshow([[mcolors.to_rgb(G.colors[f'S{k}']) for k in G.bin_state]], aspect='auto', interpolation='nearest')
    strip.axis('off')
    ax.set_xticks([])
    ax.set_yticks([])


def draw_umap(ax, xy, states, colors, s=2., alpha=.7):
    order = np.random.default_rng(7).permutation(len(xy))
    ax.scatter(xy[order, 0], xy[order, 1], s=s, c=[colors[v] for v in np.asarray(states)[order]], alpha=alpha,
               linewidths=0, rasterized=True)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def draw_replication(ax, G, ylabel=True, ms=4.2):
    x = np.arange(len(G.states))
    studies = G.studies
    offs = np.linspace(-.22, .22, len(studies)) if len(studies) > 1 else [0.]
    lo_all, hi_all = [0.], [0.]
    for f, off in zip(studies, offs):
        e = G.ev[G.ev.heldout.eq(f)].set_index('state')
        for i, s in enumerate(G.states):
            if s not in e.index or pd.isna(e.loc[s].get('adj_cosine', np.nan)):
                continue
            v, lo, hi = (float(e.loc[s, c]) for c in ('adj_cosine', 'adj_lower', 'adj_upper'))
            ok = lo > 0
            col = G.colors[s] if ok else MUTED
            ax.plot([i + off, i + off], [lo, hi], color=col, lw=.9, solid_capstyle='butt')
            ax.plot(i + off, v, marker=STUDY_MARK.get(f, 'o'), ms=ms, color=col, mfc=col if ok else 'white', mew=.9)
            lo_all.append(lo)
            hi_all.append(hi)
    ax.axhline(0, color=GRAY, lw=.6, ls=(0, (3, 2)))
    ax.set_xlim(-.6, len(G.states) - .4)
    pad = .05 * (max(hi_all) - min(lo_all) + 1e-3)
    ax.set_ylim(min(lo_all) - pad, max(hi_all) + pad)
    ax.set_xticks(x, G.states, fontsize=6.5)
    color_ticks(ax, G.states, G.colors)
    ax.tick_params(axis='y', labelsize=6.5)
    if ylabel:
        ax.set_ylabel('held-out cosine\n(cluster adjusted)', fontsize=6.8, color=GRAY)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    if not studies:
        ax.text(.5, .5, 'no held-out study possible\n(fit-eligible donors in one study)', transform=ax.transAxes,
                ha='center', va='center', fontsize=6.8, color=GRAY)


def draw_heat(ax, rows, mat, G, cmap, vmin, vmax, fontsize=6.2, bad='#eef2f4', row_colors=None):
    cm = plt.get_cmap(cmap).copy()
    cm.set_bad(bad)
    im = ax.imshow(np.ma.masked_invalid(mat), cmap=cm, vmin=vmin, vmax=vmax, aspect='auto', interpolation='nearest')
    ax.set_yticks(range(len(rows)), rows, fontsize=fontsize)
    ax.set_xticks(range(len(G.states)), G.states, fontsize=6.3)
    color_ticks(ax, G.states, G.colors)
    if row_colors is not None:
        for t, c in zip(ax.get_yticklabels(), row_colors):
            t.set_color(c)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_color('#c5cfd4')
    return im


SUPPORT_OK, SUPPORT_MID, SUPPORT_LOW = NAVY, '#b07d10', '#c0392b'


def support_color(v):
    if not np.isfinite(v):
        return MUTED
    return SUPPORT_OK if v >= .7 else SUPPORT_MID if v >= .5 else SUPPORT_LOW


TRACK = '#e3e9ec'  # bar track from the value to 1 = distance to full donor support


def support_bars(C, x, y, w, h, values, inner=None, header=None, header_size=6):
    """Donor support as bars on a 0-1 track, rows top to bottom, aligned with a heatmap / dot plot drawn at the
    same y and height. inner: an optional second fraction drawn as a thin dark bar inside the first."""
    v = np.asarray(values, dtype=float)
    n = len(v)
    ax = C.ax(x, y, w, h)
    yy = np.arange(n)
    ax.barh(yy, np.ones(n), height=.64, color=TRACK, zorder=1)
    ax.barh(yy, np.nan_to_num(v), height=.64, color=[support_color(z) for z in v], zorder=2)
    if inner is not None:
        ax.barh(yy, np.nan_to_num(np.asarray(inner, dtype=float)), height=.22, color='white', zorder=3)
    ax.axvline(.5, color='#7f8c93', lw=.5, ls=(0, (2, 1.5)), zorder=4)
    ax.set_xlim(0, 1)
    ax.set_ylim(n - .5, -.5)
    ax.set_yticks([])
    ax.set_xticks([0, .5, 1], ['0', '.5', '1'])
    ax.tick_params(axis='x', labelsize=5.4, length=1.5, pad=1, colors=GRAY)
    for sp in ('top', 'right', 'left'):
        ax.spines[sp].set_visible(False)
    ax.spines['bottom'].set_color('#c5cfd4')
    if header:
        ax.set_title(header, fontsize=header_size, color=GRAY, loc='left', pad=2)
    return ax


def bar_table(ax, mat, rows, cols, row_colors):
    """Table of donor-support bars: one cell per row x column, each a bar on a 0-1 track (dashed = 0.5)."""
    n, m = mat.shape
    for i in range(n):
        for j in range(m):
            v = mat[i, j]
            ax.barh(i, .84, left=j + .08, height=.62, color=TRACK, zorder=1)
            if np.isfinite(v):
                ax.barh(i, .84 * v, left=j + .08, height=.62, color=support_color(v), zorder=2)
            ax.plot([j + .5] * 2, [i - .31, i + .31], color='#7f8c93', lw=.45, ls=(0, (1.5, 1)), zorder=3)
    ax.set_xlim(0, m)
    ax.set_ylim(n - .5, -.5)
    ax.set_yticks(range(n), rows, fontsize=6.5)
    color_ticks(ax, rows, row_colors, axis='y')
    ax.set_xticks(np.arange(m) + .5, cols, fontsize=6, rotation=35, ha='right')
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)


def outline_owner(ax, owners, states, lw=.9):
    """Box the cell of the state that selected each row."""
    for i, o in enumerate(owners):
        if o in states:
            ax.add_patch(plt.Rectangle((states.index(o) - .5, i - .5), 1, 1, fill=False, edgecolor=NAVY, lw=lw,
                                       zorder=3, clip_on=False))


def separation_text(G, kind):
    if not G.sep or kind not in G.sep:
        return 'separation not computed'
    s = G.sep[kind]
    return f"silhouette {s['silhouette']:.2f} · R² {100 * s['variance_explained']:.0f}%"


def population_row(C, y, G, h=2.55):
    """One population band of Figures 2 / S2 at y inches from the top."""
    C.text(.3, y + .02, DISPLAY[G.g], color=NAVY, weight='bold', fontsize=12)
    s = G.summary
    lines = [f"{s['cells_all']:,} cells · {s['donors_all']:,} donors", f"{G.qc.input_studies} studies · "
             f"{len(G.nodes):,} nodes (≥{G.M}-cell fit)", f"{len(G.states)} states · {s['assigned_donors']:,} "
             f"donors with state", f"OneK1K donors with state: {s['OneK1K_donors']}"]
    for i, t in enumerate(lines):
        C.text(.3, y + .3 + i * .17, t, fontsize=7.2, color=GRAY)
    for i, st in enumerate(G.states[:12]):
        C.text(.3, y + 1.05 + i * (1.35 / max(8, len(G.states))), f'{st}  {G.name(st, 34)}', fontsize=5.6,
               color=G.colors[st], weight='bold')
    # Cells (Harmony UMAP) next to donor x cluster nodes (similarity): the same states, two representations.
    cu = C.ax(2.75, y + .3, 1.95, 1.85)
    xy, st = G.cells(30000)
    if xy is not None:
        draw_umap(cu, xy, st, G.colors, s=.3, alpha=.5)
    else:
        cu.axis('off')
    cu.text(.5, -.02, separation_text(G, 'cells'), transform=cu.transAxes, ha='center', va='top', fontsize=6.3,
            color=NAVY)
    C.text(4.83, y + 1.08, '→', fontsize=13, color=MUTED, ha='center')
    sim = C.ax(5.0, y + .3, 1.85, 1.85)
    draw_similarity(sim, G)
    sim.text(.5, -.02, separation_text(G, 'nodes'), transform=sim.transAxes, ha='center', va='top', fontsize=6.3,
             color=NAVY)
    rep = C.ax(7.65, y + .32, 2.3, 1.65)
    draw_replication(rep, G)
    if G.studies:
        handles = [Line2D([0], [0], marker=STUDY_MARK.get(f, 'o'), ls='', color=NAVY, mfc='white', ms=4, label=f)
                   for f in G.studies]
        rep.legend(handles=handles, fontsize=5.8, frameon=False, loc='lower left', bbox_to_anchor=(0, 1.0),
                   ncol=len(handles), handletextpad=.2, columnspacing=.6, borderaxespad=0)
    # Markers and the top pathway: colour = fraction of donors in which the state is higher; boxed = the state
    # that selected the row; numbers = that state's donor support (%).
    k = 2 if len(G.states) <= 8 else 1
    genes, owner, _ = G.markers(k)
    width = min(1.75, max(1.0, .17 * len(G.states)))
    mfs = max(4.6, 6.4 - .07 * len(genes))
    mk = C.ax(11.05, y + .3, width, 1.85)
    draw_heat(mk, genes, G.marker_fraction(genes), G, 'RdBu_r', 0, 1, fontsize=mfs,
              row_colors=[G.colors[o] for o in owner])
    outline_owner(mk, owner, G.states)
    support_bars(C, 11.05 + width + .1, y + .3, .42, 1.85, G.marker_support(genes, owner), header='support')
    terms, _ = G.terms(1)
    tx = C.ax(16.6 - width, y + .3, width, 1.85)
    if terms:
        tfs = max(4.6, 6.2 - .07 * len(terms))
        draw_heat(tx, [clean_term(t, 40 if len(G.states) <= 8 else 30) for t in terms], G.term_fraction(terms), G,
                  'RdBu_r', 0, 1, fontsize=tfs, row_colors=[G.colors[o] for o in G.term_owner])
        outline_owner(tx, G.term_owner, G.states)
        support_bars(C, 16.7, y + .3, .42, 1.85, G.term_support(terms, G.term_owner), header='support')
    else:
        tx.axis('off')
        tx.text(.5, .5, 'no term with FDR < 0.05', ha='center', va='center', fontsize=7, color=GRAY,
                transform=tx.transAxes)
    C.rule(y + h - .08)


def row_headers(C, y):
    for x, t in ((.3, 'Population'), (2.75, 'Cells · Harmony UMAP'), (5.0, 'Donor × cluster similarity'),
                 (7.65, 'Held-out study replication'), (10.45, 'Markers · donor support'),
                 (13.45, 'Top pathway · donor support')):
        C.text(x, y, t, fontsize=9.5, weight='bold', color=NAVY)
    C.text(2.75, y + .2, 'states overlap among single cells', fontsize=6.8, color=GRAY, style='italic')
    C.text(5.0, y + .2, 'the same states separate among donor × cluster nodes', fontsize=6.8, color=GRAY,
           style='italic')


ROW_LEGEND_H = 1.25  # inches below the last row used by row_legend


def row_legend(C, y, n_cells=30000):
    specs = [(5.0, 'RdBu_r', -1, 1, 'cosine similarity'), (11.05, 'RdBu_r', 0, 1, 'fraction of donors with Δ > 0'),
             (14.6, 'RdBu_r', 0, 1, 'fraction of donors with set score > 0')]
    for x, cmap, lo, hi, lab in specs:
        ax = C.ax(x, y + .2, 1.6, .09)
        ax.imshow(np.linspace(lo, hi, 256)[None], cmap=cmap, aspect='auto', extent=(lo, hi, 0, 1))
        ax.set_yticks([])
        ax.tick_params(labelsize=6, length=2)
        ax.set_title(lab, fontsize=6.8, color=GRAY, pad=2)
    C.text(.3, y + .05, 'Donor support bars (fraction of donors, max 1; grey = distance to 1; dashed = 0.5)',
           fontsize=6.8, color=NAVY, weight='bold')
    for i, (c, t) in enumerate(((SUPPORT_OK, '≥ 0.7'), (SUPPORT_MID, '0.5–0.69'), (SUPPORT_LOW, '< 0.5'))):
        sw = C.ax(.3 + i * 1.0, y + .24, .22, .09)
        sw.barh(0, 1, color=c, height=1)
        sw.axis('off')
        C.text(.58 + i * 1.0, y + .22, t, fontsize=6.6, color=GRAY)
    C.text(.3, y + .55, '\n'.join([
        f'Cells: {n_cells:,} random labelled cells per population (UMAP of Harmony coordinates, random drawing order, coloured by state). '
        'Similarity: donor × cluster nodes (pseudobulk log₂CPM centred within donor), cosine, ordered by state. Below each: state '
        'silhouette (cosine)',
        'and R² = share of variance explained by state, both on unit vectors (cells: Harmony coordinates; nodes: the vectors behind '
        'the similarity matrix). Replication: filled = 95% donor-bootstrap interval above 0 after removing upstream-cluster effects;',
        'open/grey = not; marker shape = held-out study. Markers / pathway: colour = fraction of donors in which the state is higher '
        'than the donor\'s other states (marker Δ > 0; pathway set score = mean Δ of its genes minus mean Δ of all expressed genes',
        '> 0; 0.5 = no consistency); box = the state that selected the row; bar = that state\'s donor support (fraction of donors, '
        'max 1). Donors: those with the state and at least one other assigned state.']), fontsize=6.4, color=GRAY)


STUDY_COLORS = ['#2b6f9e', '#e07b39', '#3a9a8a', '#a05195', '#b8a23a', '#d45d6e', '#5b8fd1']


def donor_strips(C, y, G, per_state=3, terms_per_state=2):
    """Figure 1G: per-donor marker contrasts and per-donor pathway set scores, one column per donor and state."""
    dm, dg = G.dm, G.dg
    genes, owner = list(dm['genes']), list(dm['owner'])
    sel = []
    for s in G.states:
        sel += [i for i, o in enumerate(owner) if o == s][:per_state]
    gnames, gown = [genes[i] for i in sel], [owner[i] for i in sel]
    terms, _ = G.terms(terms_per_state)
    tnames = list(G.ds['terms'])  # same gene sets and donor order as donor_gsea.npz
    keep = [j for j, t in enumerate(terms) if t in tnames]
    terms, towners = [terms[j] for j in keep], [G.term_owner[j] for j in keep]
    tidx = [tnames.index(t) for t in terms]
    included = [s for s in G.states if f'{s}_delta' in dm.files]
    allst = np.concatenate([dm[f'{s}_studies'] for s in included])
    top = list(pd.Series(allst).value_counts().index[:7])
    scol = {s: STUDY_COLORS[i] for i, s in enumerate(top)}
    mk, nk, st_all, bounds = [], [], [], [0]
    for s in included:
        dv, st = dm[f'{s}_delta'][:, sel], dm[f'{s}_studies']
        own = [j for j, o in enumerate(gown) if o == s]
        score = dv[:, own].mean(1) if own else np.zeros(len(dv))
        size = pd.Series(st).map(pd.Series(st).value_counts()).to_numpy()
        order = np.lexsort((-score, st, -size))  # largest study first, then by the state's own markers
        mk.append(dv[order].T)
        nk.append(G.ds[f'{s}_score'][:, tidx][order].T)
        st_all.append(st[order])
        bounds.append(bounds[-1] + len(order))
    mk, nk, st_all = np.concatenate(mk, 1), np.concatenate(nk, 1), np.concatenate(st_all)
    total = bounds[-1]
    x0, w = 2.75, 9.4
    hm, ht = .135 * len(gnames), .135 * max(1, len(terms))
    for s, b0, b1 in zip(included, bounds[:-1], bounds[1:]):
        C.text(x0 + w * (b0 + b1) / 2 / total, y, f'{s}\n{b1 - b0:,}', ha='center', fontsize=6.8,
               color=G.colors[s], weight='bold')
    sa = C.ax(x0, y + .36, w, .09)
    sa.imshow([[mcolors.to_rgb(scol.get(v, '#d5dde1')) for v in st_all]], aspect='auto', interpolation='nearest')
    sa.axis('off')
    C.text(x0 - .08, y + .34, 'study', ha='right', fontsize=6.5, color=GRAY)

    def strip(yy, h, mat, rows, owners, vmax, cmap):
        ax = C.ax(x0, yy, w, h)
        cm = plt.get_cmap(cmap).copy()
        cm.set_bad('#e3e8eb')  # not evaluable for this donor
        im = ax.imshow(np.ma.masked_invalid(np.clip(mat, -vmax, vmax)), cmap=cm, vmin=-vmax, vmax=vmax,
                       aspect='auto', interpolation='antialiased', rasterized=True)
        ax.set_yticks(range(len(rows)), rows, fontsize=6.2)
        for t, o in zip(ax.get_yticklabels(), owners):
            t.set_color(G.colors[o])
        ax.set_xticks([])
        for b in bounds[1:-1]:
            ax.axvline(b - .5, color='white', lw=1.4)
        return im

    # Right of each strip: donor support of each row in the state that selected it (bars, max 1).
    im1 = strip(y + .5, hm, mk, gnames, gown, 2.5, 'RdBu_r')
    support_bars(C, x0 + w + .12, y + .5, .62, hm, G.marker_support(gnames, gown), header='donors up')
    yt = y + .5 + hm + .3
    im2 = strip(yt, ht, nk, [clean_term(t, 46) for t in terms], towners, .6, 'RdBu_r')
    support_bars(C, x0 + w + .12, yt, .62, ht, G.term_support(terms, towners),
                 inner=G.term_support(terms, towners, 'fraction_sig_up'), header='score > 0 (inner: GSEA)')
    for i, (im, lab, xx) in enumerate(((im1, 'within-donor Δ log₂CPM (marker rows)', x0),
                                       (im2, 'per-donor set score (pathway rows)', x0 + 2.6))):
        cb = C.ax(xx, yt + ht + .32, 1.8, .08)
        plt.colorbar(im, cax=cb, orientation='horizontal').ax.tick_params(labelsize=6)
        cb.set_title(lab, fontsize=6.4, color=GRAY, pad=2)
    handles =[Patch(color=c, label=s) for s, c in scol.items()] + [Patch(color='#d5dde1', label='other studies')]
    lg = C.ax(x0 + 5.0, yt + ht + .18, 4.4, .4)
    lg.axis('off')
    lg.legend(handles=handles, ncol=4, fontsize=6, frameon=False, loc='upper left', handlelength=1,
              columnspacing=.8, title='study (top bar)', title_fontsize=6.4)
    # Per-study agreement for each state's own top markers and top pathway.
    sc = G.sc
    studies = top[:6]
    m1 = np.full((len(included), len(studies)), np.nan)
    m2 = m1.copy()
    first_term = {}
    for t, o in zip(terms, towners):
        first_term.setdefault(o, t)
    for i, s in enumerate(included):
        own = [g for g, o in zip(gnames, gown) if o == s]
        for j, stdy in enumerate(studies):
            r = sc[sc.kind.eq('marker') & sc.state.eq(s) & sc.study.eq(stdy) & sc.term.isin(own)]
            if len(r):
                m1[i, j] = r.fraction_positive.mean()
            if s in first_term:
                r2 = sc[sc.kind.eq('pathway_score') & sc.state.eq(s) & sc.study.eq(stdy) & sc.term.eq(first_term[s])]
                if len(r2):
                    m2[i, j] = r2.fraction_positive.iloc[0]
    for k, (mat, title) in enumerate(((m1, 'Own top-3 markers · donor support by study'),
                                      (m2, 'Own top pathway · donor support by study'))):
        ax = C.ax(13.75, y + .5 + k * 2.45, 2.9, .28 * len(included))
        bar_table(ax, mat, included, [s.replace('_', ' ') for s in studies], G.colors)
        ax.set_title(title, fontsize=7.4, weight='bold', color=NAVY, loc='left')
    return yt + ht + .75


# ----------------------------------------------------------------------------------------- Figure 1
def cell_node_row(C, yd, G, label, note, h=4.3):
    """Figure 1D row: single-cell Harmony UMAP -> donor x cluster node similarity -> node UMAP, with the state
    legend. h: panel height (inches); widths scale with it, columns keep the same left edges."""
    k = h / 4.3
    cu, cstate = G.cells()
    info = G.cell_info
    a1 = C.ax(.4, yd + .35, 4.2 * k, h)
    draw_umap(a1, cu, cstate, G.colors, s=.6 if len(cu) > 40000 else .9, alpha=.55)
    a1.set_title(f'{label} · single cells (Harmony UMAP)', loc='left', fontsize=9.5, weight='bold', color=NAVY)
    a1.text(.5, -.03, f"{info['sampled']:,} of {info['labelled']:,} labelled cells, random drawing order\n"
            f"states among cells: {separation_text(G, 'cells')}", transform=a1.transAxes, ha='center', va='top',
            fontsize=7, color=GRAY)
    ym = yd + .35 + h * .45
    C.text(4.85, ym, '→', fontsize=20, color=MUTED, ha='center')
    C.text(4.85, ym + .5, 'pseudobulk\nby donor ×\ncluster,\ncentre within\ndonor', fontsize=6.2, color=GRAY,
           ha='center')
    a2 = C.ax(5.3, yd + .5, 3.8 * k, 3.8 * k)
    draw_similarity(a2, G)
    a2.set_title('Donor × cluster node cosine similarity', loc='left', fontsize=9.5, weight='bold', color=NAVY,
                 pad=14)
    a2.text(.5, -.03, f"{len(G.nodes):,} nodes, ordered by state, binned for display\n"
            f"states among nodes: {separation_text(G, 'nodes')}", transform=a2.transAxes, ha='center', va='top',
            fontsize=7, color=GRAY)
    a3 = C.ax(9.5, yd + .35, 3.6 * k, h)
    draw_umap(a3, G.nodes[['umap1', 'umap2']].to_numpy(), G.nodes.state, G.colors, s=3, alpha=.75)
    a3.set_title('Node UMAP · state', loc='left', fontsize=9.5, weight='bold', color=NAVY)
    C.text(13.3, yd + .2, note, fontsize=7, color=TEAL, weight='bold')
    ss = pd.read_table(G.res / 'state_summary.tsv').set_index('state')
    step = min(.62, (h - .2) / len(G.states))
    for i, st in enumerate(G.states):
        yy0 = yd + .55 + i * step
        C.text(13.3, yy0, '●', color=G.colors[st], fontsize=11)
        C.text(13.55, yy0 + .02, f'{st}  {G.name(st, 40)}', fontsize=7.2, color=NAVY, weight='bold')
        C.text(13.55, yy0 + .22, f"{int(ss.loc[st, 'cells']):,} cells · {int(ss.loc[st, 'donors']):,} donors · "
               f"{int(ss.loc[st, 'OneK1K_donors'])} OneK1K", fontsize=6.4, color=GRAY)


def figure1():
    G = Group('CD8_memory')
    C = Canvas(17, 37.6 + 3.7 + 1.05)
    C.text(.3, .25, 'FIGURE 1', color=TEAL, weight='bold', fontsize=12)
    C.text(.3, .5, 'Memory CD8 T cell states across donors', color=NAVY, weight='bold', fontsize=22)
    C.text(16.7, .3, f"{G.summary['cells_all']:,} memory CD8 T cells  ·  {G.qc.input_studies} studies  ·  "
           f"{G.summary['donors_all']:,} donors", fontsize=10, color=GRAY, ha='right')
    # A, B: cohort coverage and method schematic from the previous figure (same cohort and similarity).
    img = plt.imread(OLD_AB)
    ab = C.ax(.25, 1.1, 16.5, 16.5 * img.shape[0] / img.shape[1])
    ab.imshow(img)
    ab.axis('off')
    y = 1.1 + 16.5 * img.shape[0] / img.shape[1] + .25
    C.rule(y - .12)
    # C: annotation groups and node QC.
    C.panel(.3, y, 'C', 'Azimuth l2 populations and node quality control')
    yc = y + .55
    ax = C.ax(1.9, yc + .25, 4.4, 4.1)
    gr = GROUPS.reindex(ORDER)
    yy = np.arange(len(ORDER))[::-1]
    ax.barh(yy, np.log10(gr.cells), color=[LINEAGE_COLOR[LINEAGE[g]] for g in ORDER], height=.68)
    for yv, g in zip(yy, ORDER):
        ax.text(np.log10(gr.loc[g, 'cells']) + .05, yv, f"{int(gr.loc[g, 'states'])} states · ≥{int(gr.loc[g, 'fit_min'])}",
                va='center', fontsize=6.4, color=NAVY if g == 'CD8_memory' else GRAY,
                weight='bold' if g == 'CD8_memory' else 'normal')
    ax.set_yticks(yy, [DISPLAY[g] for g in ORDER], fontsize=7)
    for t, g in zip(ax.get_yticklabels(), ORDER):
        if g == 'CD8_memory':
            t.set_fontweight('bold')
            t.set_color(NAVY)
    ax.set_xlim(4.5, 7.6)
    ax.set_xticks([5, 6, 7], ['10⁵', '10⁶', '10⁷'], fontsize=7)
    ax.set_xlabel('cells (log scale); label = states · node depth', fontsize=7, color=GRAY)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    ax.set_title('18 populations from 28.27M re-annotated cells', loc='left', fontsize=9, weight='bold', color=NAVY)
    ax.legend(handles=[Patch(color=c, label=k) for k, c in LINEAGE_COLOR.items()], fontsize=6.5, frameon=False,
              loc='lower right', ncol=2)
    # QC funnel.
    q = G.qc
    stages = [('input', 'all donor × cluster nodes'), ('depth', '≥50 cells'), ('paired', '≥2 nodes per donor'),
              ('fit', 'cluster ≥8 donors')]
    for j, (metric, lab) in enumerate((('nodes', 'nodes'), ('donors', 'donors'), ('cells', 'cells'))):
        a = C.ax(8.0 + j * 2.95, yc + .45, 2.45, 1.7)
        vals = [q[f'{s}_{metric}'] for s, _ in stages]
        a.barh(range(4)[::-1], vals, color=['#c9d1d5', '#9bb7c4', '#5d8fa8', TEAL], height=.62)
        for i, v in enumerate(vals):
            a.text(v, 3 - i, f' {v:,}', va='center', fontsize=6.2, color=NAVY)
        a.set_yticks(range(4)[::-1], [s for _, s in stages] if j == 0 else [], fontsize=6.6)
        a.set_xticks([])
        a.set_xlim(0, max(vals) * 1.55)
        a.set_title(lab, fontsize=8.5, weight='bold', color=NAVY, loc='left')
        for sp in ('top', 'right', 'bottom'):
            a.spines[sp].set_visible(False)
    folds = pd.read_table(G.res / 'folds.tsv', header=None)
    fold_txt = ', '.join(f'{r[1]} ({r[2]} eligible donors)' for r in folds.itertuples(index=False))
    C.text(8.0 - 1.7, yc + 2.55, 'State discovery and validation (brain revision2 node50 design)', fontsize=9,
           weight='bold', color=NAVY)
    notes = ['Node = study × donor × upstream Leiden cluster; raw counts → log₂(1+CPM), centred within donor.',
             'Graph: 2,500 genes (800 held-out genes excluded), 50-component basis, exact cosine 30-NN, Leiden 0.25.',
             '20–49-cell nodes in retained clusters take the weighted vote of their 30 nearest fitted nodes.',
             f'Leave-one-study-out refits: {fold_txt}.',
             'Held-out direction: per donor, state vs other states on the 800 held-out genes, raw and after',
             'removing upstream-cluster means; ≥8 training and ≥5 held-out donors per state; 2,000 donor bootstraps.',
             'Training masking: 1/5 of donors per study held out, ~25% natural cluster loss, 3 refits.']
    for i, t in enumerate(notes):
        C.text(6.3, yc + 2.85 + i * .19, t, fontsize=7, color=GRAY)
    y = yc + 4.95
    C.rule(y - .12)
    # D: cells, similarity, nodes.
    C.panel(.3, y, 'D', 'States overlap among single cells but separate clearly among donor × cluster nodes')
    yd = y + .55
    cell_node_row(C, yd, G, 'Memory CD8 T', 'Memory CD8 T (this figure): the cytotoxic\naxis is partly visible among cells')
    yd2 = yd + 5.35
    cell_node_row(C, yd2, Group('CD4_TCM'), 'CD4 TCM',
                  'CD4 TCM: largest separation gain among\nthe populations with ≥1M cells', h=3.7)
    y = yd2 + 3.7 + 1.05
    C.rule(y - .12)
    # E: held-out validation forest.
    C.panel(.3, y, 'E', 'Held-out study validation of each state')
    ye = y + .55
    rep = C.ax(2.9, ye + .3, 7.0, 3.2)
    ystates = list(reversed(G.states))
    offs = np.linspace(-.17, .17, len(G.studies))
    for f, off in zip(G.studies, offs):
        e = G.ev[G.ev.heldout.eq(f)].set_index('state')
        for i, st in enumerate(ystates):
            if st not in e.index or pd.isna(e.loc[st].get('adj_cosine', np.nan)):
                continue
            r = e.loc[st]
            ok = r.adj_lower > 0
            col = G.colors[st] if ok else MUTED
            rep.plot([r.adj_lower, r.adj_upper], [i + off] * 2, color=col, lw=1.4)
            rep.plot(r.adj_cosine, i + off, marker=STUDY_MARK.get(f, 'o'), ms=6.5, color=col,
                     mfc=col if ok else 'white', mew=1.1)
            rep.plot(r.raw_cosine, i + off, marker=STUDY_MARK.get(f, 'o'), ms=5.5, color=col, mfc='none', mew=.6,
                     alpha=.55)
            rep.plot(r.raw_null, i + off, marker='|', ms=7, color='#7f8c93')
    rep.axvline(0, color=GRAY, lw=.7, ls=(0, (3, 2)))
    rep.set_yticks(range(len(ystates)), [f'{s}  {G.name(s, 30)}' for s in ystates], fontsize=7)
    color_ticks(rep, ystates, G.colors, axis='y')
    rep.set_xlabel('mean donor cosine with the training direction (800 held-out genes)', fontsize=7.5, color=GRAY)
    for sp in ('top', 'right'):
        rep.spines[sp].set_visible(False)
    handles = [Line2D([0], [0], marker=STUDY_MARK.get(f, 'o'), ls='', color=NAVY, ms=6, label=f'held out: {f}')
               for f in G.studies]
    handles += [Line2D([0], [0], marker='o', ls='', color=NAVY, mfc='none', ms=5.5, alpha=.6, label='raw (no cluster adjustment)'),
                Line2D([0], [0], marker='|', ls='', color='#7f8c93', ms=7, label='gene-permuted null (raw)')]
    rep.legend(handles=handles, fontsize=6.6, frameon=False, loc='lower left', bbox_to_anchor=(0, 1.01), ncol=4)
    # Match and stability table.
    tm = pd.read_table(G.res / 'stability' / 'training_mask_repeats.tsv')
    tmJ = tm[tm.scope.eq('native') & tm.arm.eq('filtered50')].state_J.mean()
    qm = {f: pd.read_table(G.res / f'rna_{f}' / 'query_mask_repeats.tsv') for f in G.studies}
    qmJ = {f: d[d.scope.eq('native') & d.arm.eq('filtered50')].state_J.mean() for f, d in qm.items()}
    tab = C.ax(10.6, ye + .3, 6.0, 3.2)
    tab.axis('off')
    cols = ['state'] + [f'{f}\nmatch J · donors' for f in G.studies]
    tab.text(0, 1.02, cols[0], fontsize=7, weight='bold', color=NAVY, transform=tab.transAxes)
    for j, c in enumerate(cols[1:]):
        tab.text(.16 + j * .33, 1.02, c, fontsize=7, weight='bold', color=NAVY, transform=tab.transAxes)
    for i, st in enumerate(G.states):
        yv = .9 - i * (.85 / len(G.states))
        tab.text(0, yv, st, fontsize=7.2, weight='bold', color=G.colors[st], transform=tab.transAxes)
        for j, f in enumerate(G.studies):
            e = G.ev[G.ev.heldout.eq(f)].set_index('state')
            if st in e.index and pd.notna(e.loc[st, 'match_J']):
                td = e.loc[st].get('adj_test_donors', np.nan)
                txt = f"{e.loc[st, 'match_J']:.2f} · {int(td) if pd.notna(td) else '–'}"
            else:
                txt = 'no match'
            tab.text(.16 + j * .33, yv, txt, fontsize=7.2, color=GRAY, transform=tab.transAxes)
    tab.text(0, -.02, f"Training masking (separate 1/5-donor split, 3 refits): mean state Jaccard {tmJ:.2f}.\n"
             + 'Query masking of held-out donors (5 repeats): ' + ', '.join(f'{f} {v:.2f}' for f, v in qmJ.items())
             + '.', fontsize=6.8, color=GRAY, transform=tab.transAxes, va='top')
    y = ye + 4.25
    C.rule(y - .12)
    # F: markers and pathways.
    C.panel(.3, y, 'F', 'Markers and pathways of each state, with donor support')
    yf = y + .6
    genes, owner, mat = G.markers(5)
    mk = C.ax(1.6, yf + .2, 3.6, 5.6)
    im = draw_heat(mk, genes, mat, G, 'RdBu_r', -2.5, 2.5, fontsize=6.4, row_colors=[G.colors[o] for o in owner])
    outline_owner(mk, owner, G.states)
    support_bars(C, 5.3, yf + .2, .75, 5.6, G.marker_support(genes, owner), header='donor support (Δ > 0)',
                 header_size=6.4)
    mk.set_title('Top markers (held-out-replicated first)', loc='left', fontsize=8.5, weight='bold', color=NAVY,
                 pad=12)
    cb = C.ax(1.6, yf + 6.3, 1.6, .09)
    plt.colorbar(im, cax=cb, orientation='horizontal').ax.tick_params(labelsize=6)
    cb.set_title('mean within-donor Δ log₂CPM', fontsize=6.6, color=GRAY, pad=2)
    terms, tmat = G.terms(3)  # tmat: -log10 FDR (terms x states); sets G.term_owner
    towner = list(G.term_owner)
    sup = G.term_fraction(terms)  # fraction of donors with set score > 0, every state
    dp = C.ax(9.6, yf + .2, 3.6, 5.6)
    cmap_s = plt.get_cmap('RdBu_r')
    for i, t in enumerate(terms):
        for j, st in enumerate(G.states):
            v = tmat[i, j]
            if np.isfinite(v):
                own = st == towner[i]
                dp.scatter(j, i, s=10 + 7 * min(v, 10), c=[cmap_s(sup[i, j]) if np.isfinite(sup[i, j]) else '#d5dde1'],
                           edgecolors=NAVY if own else '#8a989f', linewidths=1.1 if own else .3, zorder=3 if own else 2)
    dp.set_xlim(-.6, len(G.states) - .4)
    dp.set_ylim(len(terms) - .5, -.5)
    dp.set_yticks(range(len(terms)), [clean_term(t, 58) for t in terms], fontsize=6.6)
    for tl, o in zip(dp.get_yticklabels(), towner):
        tl.set_color(G.colors[o])
    dp.set_xticks(range(len(G.states)), G.states, fontsize=7)
    color_ticks(dp, G.states, G.colors)
    dp.grid(color='#eef2f4', lw=.6)
    dp.set_axisbelow(True)
    dp.set_title('Enriched pathways of up-regulated genes (FDR < 0.05)', loc='left', fontsize=8.5, weight='bold',
                 color=NAVY, pad=12)
    support_bars(C, 13.3, yf + .2, .75, 5.6, G.term_support(terms, towner), header='donor support (score > 0)',
                 header_size=6.4)
    for v, lab in ((2, 'FDR 10⁻²'), (5, 'FDR 10⁻⁵'), (10, 'FDR ≤ 10⁻¹⁰')):
        dp.scatter([], [], s=10 + 7 * v, c='white', edgecolors=NAVY, linewidths=.4, label=lab)
    dp.legend(fontsize=6.4, frameon=False, loc='upper left', bbox_to_anchor=(1.4, 1), labelspacing=1.3)
    cb2 = C.ax(14.75, yf + 2.4, 1.4, .09)
    sm = plt.cm.ScalarMappable(cmap='RdBu_r', norm=mcolors.Normalize(0, 1))
    plt.colorbar(sm, cax=cb2, orientation='horizontal').ax.tick_params(labelsize=6)
    cb2.set_title('fraction of donors with\nset score > 0 (dot colour)', fontsize=6.6, color=GRAY, pad=2)
    C.text(3.6, yf + 6.2, 'Box (markers) or thick outline (pathways) = the state that selected the row. Bars = donor '
           'support in that state: fraction of donors (with the state and another assigned state) with Δ > 0 (markers) or '
           'with pathway set score > 0;', fontsize=6.6, color=GRAY)
    C.text(3.6, yf + 6.38, 'max 1, grey = distance to 1, dashed = 0.5; navy ≥ 0.7, amber 0.5–0.69, red < 0.5. Pathway set '
           'score = mean Δ of the set\'s genes minus mean Δ of all expressed genes in that donor. Panel G shows the per-donor '
           'values behind these bars.', fontsize=6.6, color=GRAY)
    # G: cross-donor consistency.
    y = yf + 6.75
    C.rule(y - .12)
    C.panel(.3, y, 'G', 'Cross-donor consistency of markers and pathways')
    y_end = donor_strips(C, y + .6, G)
    C.text(.3, y_end + .05, '\n'.join([
        'Columns: every donor with the state and at least one other assigned state (n above each block), ordered by '
        'study size and then by the state\'s own-marker score; both strips share the donor order.',
        'Row labels are coloured by the state that selected the marker or pathway. Pathway set score = mean Δ of '
        'the set\'s genes minus mean Δ of all expressed genes in that donor.',
        'Bars right of each strip (max 1; grey = distance to 1; dashed = 0.5): fraction of donors in that state with Δ > 0 '
        '(markers) or with set score > 0 (pathways); thin white inner bar = fraction with per-donor GSEA q < 0.05 and NES > 0',
        '(|Δ|-weighted preranked GSEA, 1,000 size-matched permutations, BH within donor). Right: the same fractions '
        '(own top-3 markers; own top pathway score) within the six largest studies (≥5 donors).']), fontsize=6.6,
        color=GRAY)
    C.text(.3, C.h - .12, 'Panels A–B are reproduced from the previous Figure 1 (same 31-study cohort and similarity '
           'construction). States, validation and annotation use the revision2 node50 pipeline on Azimuth-l2 memory CD8 T '
           'cells (CD8 TEM + TCM). Names are marker-based suggestions.', fontsize=7, color=GRAY, va='bottom')
    for fmt in ('pdf', 'png'):
        C.fig.savefig(OUT / f'Figure_1.{fmt}', dpi=170 if fmt == 'png' else None)
    plt.close(C.fig)
    print('Figure 1 written', flush=True)


# ----------------------------------------------------------------------------------------- Figure 2 / S2
def evidence_class(v):
    if v.startswith('candidate'):
        return 'candidate (single-study group)'
    if v == 'replicated in every held-out study':
        return 'every held-out study'
    if v.startswith('replicated in'):
        return 'some held-out studies'
    return 'not replicated'


def summary_panel(C, y):
    """Figure 2A: one line per population."""
    names = NAMES.assign(ev=NAMES.evidence.map(evidence_class))
    gr = GROUPS.reindex(ORDER)
    yy = np.arange(len(ORDER))[::-1]
    cols = [(1.9, 1.45, 'Cells (log)'), (3.75, 2.0, 'States by held-out evidence'),
            (6.15, 2.0, 'States by interpretation'), (8.55, 1.75, 'State separation (silhouette)'),
            (10.65, 1.55, 'Donor support (median)'), (12.55, 1.2, 'Cells with a state'),
            (14.1, 1.35, 'OneK1K donors with state'), (15.95, 1.2, 'Training-mask Jaccard')]
    axes = [C.ax(x, y + .35, w, 4.2) for x, w, _ in cols]
    for a, (_, _, t) in zip(axes, cols):
        a.set_title(t, fontsize=8.1, weight='bold', color=NAVY, loc='left')
        a.set_ylim(-.6, len(ORDER) - .4)
        for sp in ('top', 'right'):
            a.spines[sp].set_visible(False)
        a.tick_params(labelsize=6.5)
        a.set_yticks([])
    a = axes[0]
    a.barh(yy, np.log10(gr.cells), color=[LINEAGE_COLOR[LINEAGE[g]] for g in ORDER], height=.66)
    a.set_xlim(4.5, 7.2)
    a.set_xticks([5, 6, 7], ['10⁵', '10⁶', '10⁷'])
    a.set_yticks(yy, [f'{DISPLAY[g]}  ≥{fit_min(g)}' for g in ORDER], fontsize=7)
    for t, g in zip(a.get_yticklabels(), ORDER):
        t.set_color(LINEAGE_COLOR[LINEAGE[g]])
        t.set_fontweight('bold')
    for a_, key, palette in ((axes[1], 'ev', EVIDENCE_COLOR), (axes[2], 'interpretation', INTERP_COLOR)):
        for yv, g in zip(yy, ORDER):
            left = 0
            vc = names[names.group.eq(g)][key].value_counts()
            for cat, col in palette.items():
                v = int(vc.get(cat, 0))
                if v:
                    a_.barh(yv, v, left=left, color=col, height=.66, edgecolor='white', linewidth=.4)
                    left += v
        a_.set_xlim(0, 12.5)
        a_.set_xticks([0, 4, 8, 12])
        labels = {**EVIDENCE_COLOR} if key == 'ev' else {INTERP_SHORT[k]: v for k, v in INTERP_COLOR.items()}
        a_.legend(handles=[Patch(color=c, label=k) for k, c in labels.items()], fontsize=5.8, frameon=False,
                  loc='upper left', bbox_to_anchor=(0, -.06), ncol=1 if key == 'ev' else 2, handlelength=.9,
                  columnspacing=.6)
    # State separation: the same state labels among single cells vs among donor x cluster nodes.
    a = axes[3]
    sep = {g: json.loads((DATA / g / 'separation.json').read_text()) for g in ORDER
           if (DATA / g / 'separation.json').exists()}
    vals = []
    for yv, g in zip(yy, ORDER):
        if g in sep and 'cells' in sep[g]:
            c, nd = sep[g]['cells']['silhouette'], sep[g]['nodes']['silhouette']
            a.plot([c, nd], [yv, yv], color='#c5cfd4', lw=1.6, zorder=1)
            a.scatter(c, yv, s=20, facecolor='white', edgecolor=GRAY, lw=.9, zorder=2)
            a.scatter(nd, yv, s=20, color=TEAL, zorder=3)
            vals += [c, nd]
    lo, hi = (min(vals + [0]), max(vals + [.1])) if vals else (-.1, .5)
    a.set_xlim(lo - .04, hi + .04)
    a.axvline(0, color=GRAY, lw=.6, ls=(0, (3, 2)))
    a.legend(handles=[Line2D([0], [0], marker='o', ls='', mfc='white', mec=GRAY, ms=4.5, label='cells (Harmony)'),
                      Line2D([0], [0], marker='o', ls='', color=TEAL, ms=4.5, label='donor × cluster nodes')],
             fontsize=5.8, frameon=False, loc='upper left', bbox_to_anchor=(0, -.06), handletextpad=.2)
    # Donor support: median over states of the own top-3 markers and of the top pathway (consistency_summary.py).
    a = axes[4]
    cg = pd.read_table(BASE / 'summary' / 'consistency_by_group.tsv').set_index('group').reindex(ORDER)
    a.axvline(.5, color=GRAY, lw=.6, ls=(0, (3, 2)))
    a.scatter(cg.marker_fraction_up_median, yy, s=20, color=NAVY, zorder=3)
    a.scatter(cg.pathway_setscore_positive_median, yy, s=22, marker='D', facecolor='white', edgecolor='#d07a2e',
              lw=1, zorder=2)
    a.set_xlim(.45, 1.02)
    a.set_xticks([.5, .75, 1.0], ['50', '75', '100%'])
    a.grid(axis='x', color='#eef2f4')
    a.legend(handles=[Line2D([0], [0], marker='o', ls='', color=NAVY, ms=4.5, label='own top-3 markers (Δ > 0)'),
                      Line2D([0], [0], marker='D', ls='', mfc='white', mec='#d07a2e', ms=4.5,
                             label='top pathway (score > 0)')],
             fontsize=5.8, frameon=False, loc='upper left', bbox_to_anchor=(0, -.06), handletextpad=.2)
    axes[5].barh(yy, 100 * gr.cell_fraction_with_state, color='#5d8fa8', height=.66)
    axes[5].set_xlim(0, 100)
    axes[5].set_xticks([0, 50, 100], ['0', '50', '100%'])
    axes[6].barh(yy, gr.OneK1K_donors_with_state, color='#b8a23a', height=.66)
    for yv, v in zip(yy, gr.OneK1K_donors_with_state):
        axes[6].text(v + 8, yv, f'{int(v)}', va='center', fontsize=6, color=GRAY)
    axes[6].set_xlim(0, 1250)
    axes[6].set_xticks([0, 500, 1000])
    axes[7].scatter(gr.training_mask_J, yy, s=18, color=NAVY)
    axes[7].set_xlim(.3, 1.02)
    axes[7].set_xticks([.4, .6, .8, 1.0])
    axes[7].grid(axis='x', color='#eef2f4')


def figure2():
    y_rows = 8.95
    C = Canvas(17.5, y_rows + 2.55 * len(FIG2_ROWS) + ROW_LEGEND_H + .3)
    C.text(.3, .25, 'FIGURE 2', color=TEAL, weight='bold', fontsize=12)
    C.text(.3, .5, 'Immune cell states across PBMC populations', color=NAVY, weight='bold', fontsize=22)
    C.text(.3, 1.02, 'Donor × cluster states in 18 Azimuth-l2 populations, tested on whole held-out studies. '
           'Each state is contrasted with the other assigned states of the same donor.', fontsize=10, color=GRAY)
    C.panel(.3, 1.45, 'A', 'State evidence across 18 populations')
    summary_panel(C, 1.9)
    C.text(.3, 7.3, 'Labels: population and node depth (≥50 or ≥20 cells per node, by population size). Separation: '
           'silhouette of the state labels (cosine) among 30,000 random labelled cells (Harmony coordinates) and among the '
           'donor × cluster nodes of the similarity matrix.\nDonor support: median over states of the % of donors in which '
           'the state\'s own top-3 markers are higher (Δ > 0) and its top pathway scores higher (set score > 0). '
           'Technical, admixture and low-quality states are labelled, not removed.', fontsize=6.8, color=GRAY)
    C.rule(7.75)
    C.panel(.3, 7.95, 'B', 'Six populations in detail')
    row_headers(C, 8.5)
    y = y_rows
    for g in FIG2_ROWS:
        population_row(C, y, Group(g))
        y += 2.55
    row_legend(C, y + .1)
    for fmt in ('pdf', 'png'):
        C.fig.savefig(OUT / f'Figure_2.{fmt}', dpi=160 if fmt == 'png' else None)
    plt.close(C.fig)
    print('Figure 2 written', flush=True)


def figure_s2():
    rest = [g for g in ORDER if g not in FIG2_ROWS]
    pages = [rest[:6], rest[6:]]
    with PdfPages(OUT / 'Figure_S2.pdf') as pdf:
        for k, groups in enumerate(pages, 1):
            C = Canvas(17.5, 1.8 + 2.55 * len(groups) + ROW_LEGEND_H + .3)
            C.text(.3, .25, f'FIGURE S2 · {k}/{len(pages)}', color=TEAL, weight='bold', fontsize=12)
            C.text(.3, .5, 'Cell states of the remaining populations', color=NAVY, weight='bold', fontsize=18)
            row_headers(C, 1.25)
            y = 1.8
            for g in groups:
                population_row(C, y, Group(g))
                y += 2.55
            row_legend(C, y + .1)
            pdf.savefig(C.fig)
            C.fig.savefig(OUT / f'Figure_S2_p{k}.png', dpi=140)
            plt.close(C.fig)
    print('Figure S2 written', flush=True)


if __name__ == '__main__':
    which = set(sys.argv[1:]) or {'1', '2', 'S2'}
    if '1' in which:
        figure1()
    if '2' in which:
        figure2()
    if 'S2' in which:
        figure_s2()
