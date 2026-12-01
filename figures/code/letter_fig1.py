"""Figure 1 and Figure S1 on US-letter pages: how memory CD8 T cell states are defined and validated.

usage: python letter_fig1.py [1] [S1]        (default: both; run from figures/code/)

Inputs: the same as figures.py Figure 1 (figures/data/<group>/, results/<group>/, summary/); Figure S1A reads the
study rows of Table S1 (summary/Supplementary_Tables.xlsx). Only aggregate values are drawn; nothing is written
except figures.
Outputs: figures/letter/Figure_1.{pdf,png}, figures/letter/Figure_S1.{pdf,png}. check_page problems are printed.

Figure 1  A 18 populations · B design schematic (redrawn from old 1B) · C memory CD8 T node QC ·
          D cells vs donor x cluster nodes · E held-out study validation · F markers and pathways with donor support
Figure S1 A cohort and diagnostic coverage (donors per study and diagnosis, from Table S1; redrawn 2026-12-01) ·
          B CD4 TCM cells vs nodes (old 1D row 2) ·
          C per-donor consistency (old 1G)
"""
import sys

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.textpath import TextToPath

from figures import (BASE, DISPLAY, GRAY, GROUPS, LINEAGE, LINEAGE_COLOR, MUTED, NAVY, ORDER, PALETTE,
                     STUDY_COLORS, STUDY_MARK, SUPPORT_LOW, SUPPORT_MID, SUPPORT_OK, TEAL, TRACK, Group, clean_term,
                     color_ticks, draw_similarity, draw_umap, outline_owner, separation_text, support_color)
from figstyle_letter import CONTENT_W, MARGIN, TOP, LetterCanvas, apply_letter_rc, check_page, save_pages

apply_letter_rc()
X0, X1, Y1 = MARGIN, MARGIN + CONTENT_W, 11 - MARGIN          # content box: 0.45-8.05 x 0.45-10.55 in
PURPLE = '#8a4f9e'
SUB = dict(fontsize=6, weight='bold', color=NAVY)              # sub-panel titles


T2P = TextToPath()


def text_w(s, fontsize, weight='normal'):
    """Width (in) of one line of DejaVu Sans text, measured from the glyph outlines."""
    prop = FontProperties(family='DejaVu Sans', size=fontsize, weight=weight)
    return T2P.get_text_width_height_descent(s, prop, ismath=False)[0] / 72


def wrap_w(s, width, fontsize, weight='normal'):
    """Word-wrap s into lines no wider than width (in), measured; words are never cut, nothing is dropped.
    Lines are balanced: the narrowest width that still gives the same number of lines is used."""
    def greedy(wd):
        lines = []
        for word in s.split():
            if lines and text_w(f'{lines[-1]} {word}', fontsize, weight) <= wd:
                lines[-1] += f' {word}'
            else:
                lines.append(word)
        return lines
    lines = greedy(width)
    lo, hi = 0., width
    for _ in range(12):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if len(greedy(mid)) <= len(lines) else (mid, hi)
    return greedy(hi)


def despine(ax, keep=('left', 'bottom')):
    for k, sp in ax.spines.items():
        sp.set_visible(k in keep)


def bars(C, x, y, w, h, values, inner=None, header=None):
    """Donor support (fraction of donors, 0-1 track, dashed = 0.5), rows aligned with a heatmap at the same y/h."""
    v = np.asarray(values, dtype=float)
    n = len(v)
    ax = C.ax(x, y, w, h)
    yy = np.arange(n)
    ax.barh(yy, np.ones(n), height=.66, color=TRACK, zorder=1)
    ax.barh(yy, np.nan_to_num(v), height=.66, color=[support_color(z) for z in v], zorder=2)
    if inner is not None:
        ax.barh(yy, np.nan_to_num(np.asarray(inner, dtype=float)), height=.22, color='white', zorder=3)
    ax.axvline(.5, color='#7f8c93', lw=.4, ls=(0, (2, 1.5)), zorder=4)
    ax.set_xlim(0, 1)
    ax.set_ylim(n - .5, -.5)
    ax.set_yticks([])
    ax.set_xticks([0, .5, 1], ['0', '.5', '1'])
    ax.tick_params(axis='x', labelsize=5, length=1.5, pad=1, colors=GRAY)
    despine(ax, ('bottom',))
    ax.spines['bottom'].set_color('#c5cfd4')
    if header:
        ax.set_title(header, fontsize=5, color=GRAY, loc='left', pad=2)
    return ax


def heat(ax, rows, mat, G, cmap, vmin, vmax, row_colors=None):
    cm = plt.get_cmap(cmap).copy()
    cm.set_bad('#eef2f4')
    im = ax.imshow(np.ma.masked_invalid(mat), cmap=cm, vmin=vmin, vmax=vmax, aspect='auto', interpolation='nearest')
    ax.set_yticks(range(len(rows)), rows, fontsize=5.5)
    ax.set_xticks(range(len(G.states)), G.states, fontsize=5.5)
    color_ticks(ax, G.states, G.colors)
    if row_colors is not None:
        for t, c in zip(ax.get_yticklabels(), row_colors):
            t.set_color(c)
    ax.tick_params(length=0, pad=1.5)
    for sp in ax.spines.values():
        sp.set_color('#c5cfd4')
    return im


def hbar_cb(C, x, y, w, im_or_sm, title, ticks=None):
    cb = C.ax(x, y, w, .06)
    bar = plt.colorbar(im_or_sm, cax=cb, orientation='horizontal')
    if ticks is not None:
        bar.set_ticks(ticks)
    bar.ax.tick_params(labelsize=5, length=1.5, pad=1)
    bar.outline.set_linewidth(.3)
    cb.set_title(title, fontsize=5, color=GRAY, pad=2, loc='left')
    return cb


# ------------------------------------------------------------------------------------------------ Figure 1
def panel_populations(C, x, y, w, h):
    gr = GROUPS.reindex(ORDER)
    C.panel(x, y, 'A', f'18 PBMC populations · {gr.cells.sum() / 1e6:.2f}M cells')
    ax = C.ax(x + .66, y + .4, w - .66, h - .72)
    yy = np.arange(len(ORDER))[::-1]
    ax.barh(yy, np.log10(gr.cells), color=[LINEAGE_COLOR[LINEAGE[g]] for g in ORDER], height=.7)
    for yv, g in zip(yy, ORDER):
        hl = g == 'CD8_memory'
        ax.text(np.log10(gr.loc[g, 'cells']) + .05, yv, f"{int(gr.loc[g, 'states'])} · ≥{int(gr.loc[g, 'fit_min'])}",
                va='center', fontsize=5, color=NAVY if hl else GRAY, weight='bold' if hl else 'normal')
    ax.set_yticks(yy, [DISPLAY[g] for g in ORDER], fontsize=5.5)
    for t, g in zip(ax.get_yticklabels(), ORDER):
        if g == 'CD8_memory':
            t.set_fontweight('bold')
            t.set_color(NAVY)
    ax.set_ylim(-.6, len(ORDER) - .4)
    ax.set_xlim(4.5, 7.75)
    ax.set_xticks([5, 6, 7], ['10⁵', '10⁶', '10⁷'])
    ax.set_xlabel('cells · label = states · min. node cells', color=GRAY)
    despine(ax)
    ax.legend(handles=[Patch(color=c, label=k) for k, c in LINEAGE_COLOR.items()], frameon=False, loc='lower left',
              ncol=4, fontsize=5, handlelength=.8, handleheight=.6, handletextpad=.3, columnspacing=.8,
              borderaxespad=0, bbox_to_anchor=(-.02, 1.03))


def _mini_heat(ax, x0, y0, vals, cmap, vmin, vmax, cw, ch):
    norm = mcolors.Normalize(vmin, vmax)
    cm = plt.get_cmap(cmap)
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            ax.add_patch(Rectangle((x0 + j * cw, y0 + i * ch), cw, ch, facecolor=cm(norm(vals[i, j])),
                                   edgecolor='white', lw=.35))


def panel_schematic(C, x, y, w, h):
    """B: donor x cluster nodes -> centring within donor -> cosine similarity -> Leiden states -> held-out study."""
    C.panel(x, y, 'B', 'From donor × cluster nodes to validated states')
    ax = C.ax(x, y + .27, w, h - .27)
    hh = h - .27
    ax.set_xlim(0, w)
    ax.set_ylim(hh, 0)
    ax.axis('off')
    rng = np.random.default_rng(11)
    donors, shapes = [TEAL, PURPLE], ['o', '^', 's']
    base, clus = rng.normal(0, 1, 6), rng.normal(0, .9, (3, 6))
    raw = np.stack([base + rng.normal(0, .9, 6) + clus + rng.normal(0, .25, (3, 6)) for _ in donors])
    cen = raw - raw.mean(1, keepdims=True)
    vec = np.concatenate(cen)
    vec /= np.linalg.norm(vec, axis=1, keepdims=True)
    sim = vec @ vec.T
    n = 5
    sw = w / n
    heads = ['Donor × cluster nodes', 'Centre within donor', 'Cosine similarity', 'Leiden states', 'Held-out study']
    subs = ['pseudobulk log₂CPM', 'minus the donor mean', '50-PC basis, 2,500 genes',
            'cosine 30-NN graph', 'refit without the study;\ncosine of donor directions\non 800 held-out genes']
    g0 = .17                                            # graphic band top
    for i in range(n):
        cx = sw * (i + .5)
        ax.text(cx, 0, heads[i], ha='center', va='top', fontsize=5.5, weight='bold', color=NAVY)
        ax.text(cx, .66, subs[i], ha='center', va='top', fontsize=5, color=GRAY, linespacing=1.15)
        if i < n - 1:
            ax.annotate('', xy=(sw * (i + 1) + .07, .4), xytext=(sw * (i + 1) - .07, .4),
                        arrowprops=dict(arrowstyle='-|>', color=MUTED, lw=.7, mutation_scale=6))
    cw, ch = .068, .06
    for k, (vals, cmap, lo, hi) in enumerate(((raw, 'Greys', raw.min() - .5, raw.max()),
                                             (cen, 'RdBu_r', -1.6, 1.6))):
        cx = sw * (k + .5)
        for d, col in enumerate(donors):
            y0 = g0 + .03 + d * .23
            _mini_heat(ax, cx - .15, y0, vals[d], cmap, lo, hi, cw, ch)
            for r, m in enumerate(shapes):
                ax.scatter(cx - .2, y0 + (r + .5) * ch, marker=m, s=3.5, color=col, linewidths=0)
            if k == 0:
                ax.text(cx - .26, y0 + 1.5 * ch, f'donor {d + 1}', ha='right', va='center', fontsize=5, color=col)
    # Cosine similarity of the six centred nodes (true cosine of the vectors drawn in step 2).
    cx, cs = sw * 2.5, .062
    x0, y0 = cx - 3 * cs + .03, g0 + .07
    _mini_heat(ax, x0, y0, sim, 'RdBu_r', -1, 1, cs, cs)
    for j in range(6):
        col, m = donors[j // 3], shapes[j % 3]
        ax.scatter(x0 + (j + .5) * cs, y0 - .035, marker=m, s=3, color=col, linewidths=0, clip_on=False)
        ax.scatter(x0 - .035, y0 + (j + .5) * cs, marker=m, s=3, color=col, linewidths=0, clip_on=False)
    for (i, j) in ((0, 3), (3, 0)):
        ax.add_patch(Rectangle((x0 + j * cs, y0 + i * cs), cs, cs, fill=False, edgecolor=NAVY, lw=.7))
    # Leiden states on the node graph.
    cx = sw * 3.5
    cents = [(cx - .2, .29), (cx + .2, .3), (cx, .52)]
    pts, lab = [], []
    for k, (a, b) in enumerate(cents):
        pts.append(np.c_[a + rng.normal(0, .05, 9), b + rng.normal(0, .035, 9)])
        lab += [k] * 9
    pts, lab = np.concatenate(pts), np.array(lab)
    dd = ((pts[:, None] - pts[None]) ** 2).sum(-1)
    for i in range(len(pts)):
        for j in np.argsort(dd[i])[1:3]:
            ax.plot(*pts[[i, j]].T, color='#c5cfd4', lw=.3, zorder=1)
    ax.scatter(pts[:, 0], pts[:, 1], s=4, c=[PALETTE[k] for k in lab], linewidths=0, zorder=2)
    # Held-out study: donor direction (held-out genes) vs training direction.
    cx = sw * 4.5
    o = np.array([cx - .25, .55])
    for (dx, dy), col, lab_ in (((.42, -.16), NAVY, 'training'), ((.3, -.34), TEAL, 'held-out')):
        ax.annotate('', xy=o + (dx, dy), xytext=o, arrowprops=dict(arrowstyle='-|>', color=col, lw=.8,
                                                                    mutation_scale=5))
        ax.text(*(o + (dx + .03, dy)), lab_, fontsize=5, color=col, va='center', ha='left')
    t = np.linspace(np.arctan2(.16, .42), np.arctan2(.34, .3), 20)
    ax.plot(o[0] + .12 * np.cos(t), o[1] - .12 * np.sin(t), color=GRAY, lw=.5)
    a = t.mean()
    ax.text(o[0] + .2 * np.cos(a), o[1] - .2 * np.sin(a), 'θ', fontsize=5, color=GRAY, va='center', ha='center')


def panel_qc(C, G, x, y, w, h):
    C.panel(x, y, 'C', 'Memory CD8 T node quality control')
    q = G.qc
    stages = [('input', 'all nodes'), ('depth', '≥50 cells'), ('paired', '≥2 nodes per donor'),
              ('fit', 'cluster ≥8 donors')]
    lab_w = .88
    cw = (w - lab_w) / 3
    for j, metric in enumerate(('nodes', 'donors', 'cells')):
        a = C.ax(x + lab_w + j * cw, y + .4, cw - .2, h - .42)
        vals = [int(q[f'{s}_{metric}']) for s, _ in stages]
        a.barh(range(4)[::-1], vals, color=['#c9d1d5', '#9bb7c4', '#5d8fa8', TEAL], height=.68)
        for i, v in enumerate(vals):
            a.text(v, 3 - i, f' {v:,}', va='center', fontsize=5, color=NAVY)
        a.set_yticks(range(4)[::-1], [s for _, s in stages] if j == 0 else [], fontsize=5.5)
        a.tick_params(axis='y', length=0)
        a.set_xticks([])
        a.set_xlim(0, max(vals) * 1.5)
        a.set_title(metric, fontsize=5.5, weight='bold', color=NAVY, loc='left', pad=2)
        despine(a, ('left',))


def state_legend(C, G, x, y, w, h, lh=.088, sh=.085):
    """State key: colour, state, the full suggested name (wrapped to the measured column width with a hanging
    indent, never shortened), cells and donors (OneK1K donors). If the key is too tall at 5.5 pt, the names drop to
    5 pt; the names are never cut."""
    ss = pd.read_table(G.res / 'state_summary.tsv').set_index('state')
    n = len(G.states)
    for fs in (5.5, 5):
        k = fs / 5.5
        idw = max(text_w(st, fs, 'bold') for st in G.states) + .06          # state column; names hang after it
        names = {st: wrap_w(G.name(st), w - .13 - idw - .03, fs, 'bold') for st in G.states}
        need = sum(len(L) for L in names.values()) * lh * k + n * sh
        if need <= h - .03 * n:
            break
    if need > h:
        print(f'state_legend {G.g}: key needs {need:.2f} in, has {h:.2f} in (names kept in full)', flush=True)
    gap = max(0., (h - need) / n)
    y0 = y
    for st in G.states:
        lines = names[st]
        C.text(x, y0 - .01, '●', color=G.colors[st], fontsize=7)
        C.text(x + .13, y0, st, fontsize=fs, color=NAVY, weight='bold')
        C.text(x + .13 + idw, y0, '\n'.join(lines), fontsize=fs, color=NAVY, weight='bold', linespacing=1.05)
        c = int(ss.loc[st, 'cells'])
        C.text(x + .13 + idw, y0 + lh * k * len(lines) + .005, f"{c / 1e6:.2f}M cells · "
               f"{int(ss.loc[st, 'donors']):,} donors ({int(ss.loc[st, 'OneK1K_donors'])} OneK1K)", fontsize=5,
               color=GRAY)
        y0 += len(lines) * lh * k + sh + gap


def cells_vs_nodes(C, G, x, y, letter, title, h=2.45, s_cell=None):
    """Single-cell Harmony UMAP -> donor x cluster node cosine similarity -> node UMAP, with the state key."""
    C.panel(x, y, letter, title)
    ys = y + .3                      # sub-titles
    ya = ys + .14                    # axes top
    ah = h - .75                     # axes height
    cu, cs = G.cells()
    a1 = C.ax(x + .05, ya, 1.75, ah)
    draw_umap(a1, cu, cs, G.colors, s=s_cell or (.12 if len(cu) > 40000 else .2), alpha=.5)
    C.text(x + .05, ys, 'Single cells · Harmony UMAP', **SUB)
    a1.text(.5, -.02, f"{len(cu):,} cells\n{separation_text(G, 'cells')}", transform=a1.transAxes, ha='center',
            va='top', fontsize=5.5, color=GRAY, linespacing=1.15)
    C.text(x + 1.99, ya + ah * .42, '→', fontsize=11, color=MUTED, ha='center', va='center')
    C.text(x + 1.99, ya + ah * .42 + .12, 'pseudo-\nbulk', fontsize=5, color=GRAY, ha='center')
    sq = min(1.55, ah - .12)
    a2 = C.ax(x + 2.2, ya + ah - sq, sq, sq)
    draw_similarity(a2, G)
    C.text(x + 2.2, ys, 'Donor × cluster nodes · cosine', **SUB)
    a2.text(.5, -.02, f"{len(G.nodes):,} nodes\n{separation_text(G, 'nodes')}", transform=a2.transAxes, ha='center',
            va='top', fontsize=5.5, color=GRAY, linespacing=1.15)
    a3 = C.ax(x + 3.95, ya, 1.6, ah)
    draw_umap(a3, G.nodes[['umap1', 'umap2']].to_numpy(), G.nodes.state, G.colors, s=.5, alpha=.75)
    C.text(x + 3.95, ys, 'Node UMAP', **SUB)
    state_legend(C, G, x + 5.75, ys, X1 - x - 5.75, h - .3)


def panel_heldout(C, G, x, y):
    C.panel(x, y, 'E', 'Held-out study validation')
    states = G.states
    n = len(states)
    ya, ah = y + .48, 1.0
    labels = [f'{s}  {G.name(s)}' for s in states]                       # full state names, one line each
    rx = x + max(1.4, max(text_w(t, 5.5, 'bold') for t in labels) + .07)  # label column fits the longest name
    rw = x + 4.25 - rx
    rep = C.ax(rx, ya, rw, ah)
    offs = np.linspace(-.17, .17, len(G.studies))
    for f, off in zip(G.studies, offs):
        e = G.ev[G.ev.heldout.eq(f)].set_index('state')
        for i, st in enumerate(states):
            if st not in e.index or pd.isna(e.loc[st].get('adj_cosine', np.nan)):
                continue
            r = e.loc[st]
            ok = r.adj_lower > 0
            col = G.colors[st] if ok else MUTED
            mk = STUDY_MARK.get(f, 'o')
            rep.plot([r.adj_lower, r.adj_upper], [i + off] * 2, color=col, lw=.9)
            rep.plot(r.adj_cosine, i + off, marker=mk, ms=3.2, color=col, mfc=col if ok else 'white', mew=.7)
            rep.plot(r.raw_cosine, i + off, marker=mk, ms=2.8, color=col, mfc='none', mew=.45, alpha=.55)
            rep.plot(r.raw_null, i + off, marker='|', ms=3.5, color='#7f8c93', mew=.6)
    rep.axvline(0, color=GRAY, lw=.5, ls=(0, (3, 2)))
    rep.set_ylim(n - .5, -.5)
    rep.set_yticks(range(n), labels, fontsize=5.5)
    color_ticks(rep, states, G.colors, axis='y')
    rep.tick_params(axis='y', length=0)
    rep.set_xlabel('cosine with the training direction (800 held-out genes)', color=GRAY)
    despine(rep, ('bottom',))
    h = [Line2D([0], [0], marker=STUDY_MARK.get(f, 'o'), ls='', color=NAVY, ms=3.2, label=f'held out: {f}')
         for f in G.studies]
    h += [Line2D([0], [0], marker='o', ls='', color=NAVY, mfc='none', ms=2.8, alpha=.6, mew=.45, label='raw'),
          Line2D([0], [0], marker='|', ls='', color='#7f8c93', ms=3.5, label='permuted null'),
          Line2D([0], [0], marker='o', ls='', color=MUTED, mfc='white', ms=3.2, mew=.7, label='CI not above 0')]
    rep.legend(handles=h, fontsize=5, frameon=False, loc='lower left', bbox_to_anchor=((x + .02 - rx) / rw, 1.02),
               ncol=5, handletextpad=.2, columnspacing=.8, borderaxespad=0, handlelength=1)
    # State match between the held-out refit and the full fit (Jaccard), with test donors; rows align with rep.
    J = np.full((n, len(G.studies)), np.nan)
    ann = [['' for _ in G.studies] for _ in states]
    for j, f in enumerate(G.studies):
        e = G.ev[G.ev.heldout.eq(f)].set_index('state')
        for i, st in enumerate(states):
            if st in e.index and pd.notna(e.loc[st, 'match_J']):
                J[i, j] = e.loc[st, 'match_J']
                td = e.loc[st].get('adj_test_donors', np.nan)
                ann[i][j] = f"{J[i, j]:.2f} ({int(td) if pd.notna(td) else '–'})"
    mj = C.ax(x + 4.5, ya, .52 * len(G.studies), ah)
    cm = plt.get_cmap('BuGn')
    mj.imshow(J, cmap=cm, vmin=0, vmax=1.15, aspect='auto', interpolation='nearest')
    for i in range(n):
        for j in range(len(G.studies)):
            mj.text(j, i, ann[i][j], ha='center', va='center', fontsize=5,
                    color='white' if np.nan_to_num(J[i, j]) > .7 else NAVY)
    mj.set_xticks(range(len(G.studies)), G.studies, fontsize=5.5)
    mj.xaxis.tick_top()
    mj.set_yticks([])
    mj.tick_params(length=0, pad=1.5)
    for sp in mj.spines.values():
        sp.set_visible(False)
    C.text(x + 4.5, y + .27, 'State match J (test donors)', **SUB)
    # Re-fit stability: training-donor masking and query masking of held-out donors (state Jaccard per repeat).
    tm = pd.read_table(G.res / 'stability' / 'training_mask_repeats.tsv')
    rows = [('training mask', tm[tm.scope.eq('native') & tm.arm.eq('filtered50')].state_J.to_numpy())]
    for f in G.studies:
        d = pd.read_table(G.res / f'rna_{f}' / 'query_mask_repeats.tsv')
        rows.append((f'query mask · {f}', d[d.scope.eq('native') & d.arm.eq('filtered50')].state_J.to_numpy()))
    st = C.ax(X1 - .95, ya, .95, ah)
    for i, (lab, v) in enumerate(rows):
        st.barh(i, v.mean(), height=.6, color='#9bb7c4' if i == 0 else '#8fcfc6', zorder=1)
        st.scatter(v, np.full(len(v), i) + np.linspace(-.15, .15, len(v)), s=3, color=NAVY, linewidths=0,
                   zorder=2)
        st.text(max(v.max(), v.mean()) + .04, i, f'{v.mean():.2f}', va='center', fontsize=5, color=NAVY)
    st.set_xlim(0, 1.3)
    st.set_xticks([0, .5, 1], ['0', '.5', '1'])
    st.set_ylim(len(rows) - .5, -.5)
    st.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=5.5)
    st.tick_params(axis='y', length=0)
    st.set_xlabel('state J (dots = repeats)', color=GRAY)
    despine(st, ('bottom',))
    C.text(X1 - 1.62, y + .27, 'Re-fit stability', **SUB)


def panel_markers(C, G, x, y, h, k_markers=4, k_terms=3):
    C.panel(x, y, 'F', 'Markers and pathways of each state, with donor support')
    ys, ya = y + .29, y + .52
    ah = h - .72
    genes, owner, mat = G.markers(k_markers)
    mk = C.ax(x + .42, ya, 1.25, ah)
    im = heat(mk, genes, mat, G, 'RdBu_r', -2.5, 2.5, row_colors=[G.colors[o] for o in owner])
    outline_owner(mk, owner, G.states, lw=.6)
    C.text(x, ys, 'Top markers', **SUB)
    bars(C, x + 1.73, ya, .38, ah, G.marker_support(genes, owner), header='Δ > 0')
    terms, tmat = G.terms(k_terms)
    towner = list(G.term_owner)
    sup = G.term_fraction(terms)
    px = x + 4.55
    dp = C.ax(px, ya, 1.3, ah)
    cm = plt.get_cmap('RdBu_r')
    for i in range(len(terms)):
        for j, st in enumerate(G.states):
            v = tmat[i, j]
            if np.isfinite(v):
                own = st == towner[i]
                dp.scatter(j, i, s=3 + 2.6 * min(v, 10), c=[cm(sup[i, j]) if np.isfinite(sup[i, j]) else '#d5dde1'],
                           edgecolors=NAVY if own else '#8a989f', linewidths=.8 if own else .2, zorder=3 if own else 2)
    dp.set_xlim(-.6, len(G.states) - .4)
    dp.set_ylim(len(terms) - .5, -.5)
    tl = [clean_term(t, 1000) for t in terms]                             # full terms, never shortened
    room = px - (x + 1.73 + .38) - .06                                    # between the marker bars and the dots
    fs_t = 5.5 if max(text_w(s, 5.5) for s in tl) <= room else 5
    if max(text_w(s, fs_t) for s in tl) > room:
        print(f'panel_markers: longest term needs {max(text_w(s, fs_t) for s in tl):.2f} in, has {room:.2f} in',
              flush=True)
    dp.set_yticks(range(len(terms)), tl, fontsize=fs_t)
    for tl, o in zip(dp.get_yticklabels(), towner):
        tl.set_color(G.colors[o])
    dp.set_xticks(range(len(G.states)), G.states, fontsize=5.5)
    color_ticks(dp, G.states, G.colors)
    dp.tick_params(length=0, pad=1.5)
    dp.grid(color='#eef2f4', lw=.5)
    dp.set_axisbelow(True)
    for sp in dp.spines.values():
        sp.set_color('#c5cfd4')
    C.text(x + 2.55, ys, 'Enriched pathways (up-regulated genes, FDR < 0.05)', **SUB)
    bars(C, px + 1.37, ya, .38, ah, G.term_support(terms, towner), header='score > 0')
    # Key column.
    kx, kw = X1 - .92, .82
    hbar_cb(C, kx, ya + .12, kw, im, 'marker Δ log₂CPM', ticks=[-2, 0, 2])
    sm = plt.cm.ScalarMappable(cmap='RdBu_r', norm=mcolors.Normalize(0, 1))
    hbar_cb(C, kx, ya + .55, kw, sm, 'donors with set\nscore > 0 (dots)', ticks=[0, .5, 1])
    C.text(kx, ya + .86, 'pathway FDR (dots)', fontsize=5, color=GRAY)
    lg = C.ax(kx, ya + .97, kw, .42)
    lg.axis('off')
    for i, (v, lab) in enumerate(((2, '10⁻²'), (5, '10⁻⁵'), (10, '≤10⁻¹⁰'))):
        lg.scatter(.08, 2 - i, s=3 + 2.6 * v, c='white', edgecolors=NAVY, linewidths=.4)
        lg.text(.25, 2 - i, lab, va='center', fontsize=5, color=GRAY)
    lg.set_xlim(0, 1)
    lg.set_ylim(-.5, 2.5)
    C.text(kx, ya + 1.5, 'donor support (bars)', fontsize=5, color=GRAY)
    for i, (c, t) in enumerate(((SUPPORT_OK, '≥ 0.7'), (SUPPORT_MID, '0.5–0.69'), (SUPPORT_LOW, '< 0.5'))):
        sw = C.ax(kx, ya + 1.63 + i * .12, .16, .06)
        sw.barh(0, 1, color=c, height=1)
        sw.set_xlim(0, 1)
        sw.axis('off')
        C.text(kx + .22, ya + 1.61 + i * .12, t, fontsize=5, color=GRAY)
    bx = C.ax(kx, ya + 2.04, .1, .08)
    bx.add_patch(Rectangle((0, 0), 1, 1, fill=False, edgecolor=NAVY, lw=.6))
    bx.axis('off')
    C.text(kx + .16, ya + 2.02, 'state that\nselected the row', fontsize=5, color=GRAY)


def figure1(G):
    C = LetterCanvas()
    C.header('Figure 1', 'Memory CD8 T cell states across donors: definition and validation')
    C.text(X1, MARGIN + .01, f"{G.summary['cells_all']:,} memory CD8 T cells · {G.qc.input_studies} studies · "
           f"{G.summary['donors_all']:,} donors", fontsize=6, color=GRAY, ha='right')
    y = TOP
    panel_populations(C, X0, y, 2.5, 2.3)
    panel_schematic(C, X0 + 2.75, y, X1 - X0 - 2.75, 1.27)
    panel_qc(C, G, X0 + 2.75, y + 1.4, X1 - X0 - 2.75, .9)
    y += 2.48
    cells_vs_nodes(C, G, X0, y, 'D', 'States overlap among single cells but separate among donor × cluster nodes')
    y += 2.6
    panel_heldout(C, G, X0, y)
    y += 1.86
    panel_markers(C, G, X0, y, Y1 - y)
    return C


# ------------------------------------------------------------------------------------------------ Figure S1
# S1A is drawn from Table S1 ("Studies in the atlas", summary/Supplementary_Tables.xlsx), so the panel and the table
# give the same studies, donors, cells and diagnoses (2026-12-01; replaces the raster of the old cohort panel).
TABLE_S1 = BASE / 'summary' / 'Supplementary_Tables.xlsx'
DX_GROUPS = [('', ['healthy'], '#7f7f7f'),
             ('Immune-mediated', ['SLE', 'RA', 'PS', 'PsA', 'CD', 'UC', 'MS'], '#7b4f9e'),
             ('Infection', ['COVID-19', 'sepsis', 'influenza', 'HIV', 'HBV'], '#d55e00'),
             ('Cancer', ['HNSCC', 'NPC', 'CRC', 'BRCA'], '#0072b2'),
             ('Other', ['asthma', 'COPD', 'cirrhosis', 'AD'], '#009e73')]


def cohort_table():
    """Table S1 study rows -> (studies: study, donors, cells; counts: study x diagnosis donors). Checks the sums."""
    t = pd.read_excel(TABLE_S1, sheet_name='Table S1', header=None, dtype=object)
    head = t.index[t[0].eq('study') & t[3].eq('donors')][0]
    s = t.iloc[head + 1:].copy()
    s = s.iloc[:s[0].isna().to_numpy().argmax()]          # the first block ends at the first empty row
    s = pd.DataFrame({'study': s[0].astype(str), 'donors': s[3].astype(int), 'cells': s[4].astype(int),
                      'dx': s[5].astype(str)}).reset_index(drop=True)
    rows = []
    for st, n, dx in zip(s.study, s.donors, s.dx):
        if dx.startswith('healthy') and ',' not in dx and not dx.split()[-1].isdigit():
            rows.append((st, 'healthy', n))                 # 'healthy', 'healthy (exercise)': every donor
            continue
        for part in dx.split(', '):
            name, k = part.rsplit(' ', 1)
            rows.append((st, name, int(k)))
    counts = pd.DataFrame(rows, columns=['study', 'diagnosis', 'donors'])
    order = [d for _, ds, _ in DX_GROUPS for d in ds]
    assert len(s) == 31, len(s)
    assert set(counts.diagnosis) == set(order), set(counts.diagnosis) ^ set(order)
    assert (counts.groupby('study').donors.sum().reindex(s.study).to_numpy() == s.donors.to_numpy()).all()
    return s, counts


def dot_pt(n):
    """Dot diameter (pt) for n donors: log scale, 1.5 pt for one donor to 5.8 pt for 1,000."""
    return 1.5 + 4.3 * np.log10(np.maximum(n, 1)) / 3


def panel_cohort(C, x, y, w=None, pitch=.08):
    """S1A: donors per study and diagnosis (dots), with donors and cells per study (bars); data from Table S1."""
    s, counts = cohort_table()
    s = s.sort_values(['donors', 'cells'], ascending=False).reset_index(drop=True)
    # diagnoses ordered within their group by total donors
    tot = counts.groupby('diagnosis').donors.sum()
    groups = [(g, sorted(ds, key=lambda d: -tot[d]), c) for g, ds, c in DX_GROUPS]
    cols = [d for _, ds, _ in groups for d in ds]
    colour = {d: c for _, ds, c in groups for d in ds}
    n_rows, n_cols = len(s), len(cols)
    print(f'S1A: {n_rows} studies, {s.donors.sum():,} donors, {s.cells.sum():,} cells, '
          f'{n_cols - 1} diagnoses besides healthy', flush=True)

    C.panel(x, y, 'A', 'Cohort and diagnostic coverage')
    cw = .165                                           # column pitch (in)
    xm, ym = x + .85, y + .76                           # matrix top-left
    wm, hm = n_cols * cw, n_rows * pitch
    xb1 = xm + wm + .35                                 # donors bars
    wb = 1.15
    xb2 = xb1 + wb + .35                                # cells bars

    # alternate row bands behind the matrix and both bar charts
    bg = C.ax(x, ym, xb2 + wb - x, hm, zorder=-5)
    bg.set_xlim(0, 1)
    bg.set_ylim(n_rows - .5, -.5)
    for i in range(0, n_rows, 2):
        bg.axhspan(i - .5, i + .5, color='#f0f0f0', lw=0)
    bg.axis('off')

    ax = C.ax(xm, ym, wm, hm)
    ax.patch.set_alpha(0)
    idx = {st: i for i, st in enumerate(s.study)}
    jdx = {d: j for j, d in enumerate(cols)}
    ax.scatter([jdx[d] for d in counts.diagnosis], [idx[st] for st in counts.study],
               s=dot_pt(counts.donors.to_numpy()) ** 2, c=[colour[d] for d in counts.diagnosis], lw=0, zorder=3)
    ax.set_xlim(-.5, n_cols - .5)
    ax.set_ylim(n_rows - .5, -.5)
    ax.set_yticks(range(n_rows), s.study, fontsize=5.5)
    ax.set_xticks([])
    ax.tick_params(axis='y', length=0, pad=2)
    for sp in ax.spines.values():
        sp.set_visible(False)

    # diagnosis names above their columns, group brackets above the names
    for d, j in jdx.items():
        C.text(xm + (j + .5) * cw, ym - .03, d, fontsize=5.5, rotation=90, ha='center', va='bottom')
    j0 = 0
    for g, ds, _ in groups:
        if g:
            xa, xz = xm + (j0 + .12) * cw, xm + (j0 + len(ds) - .12) * cw
            line = Line2D([xa / C.w, xz / C.w], [1 - (y + .33) / C.h] * 2, transform=C.fig.transFigure,
                          color='black', lw=.5)
            C.fig.add_artist(line)
            C.text((xa + xz) / 2, y + .31, g, fontsize=5.5, ha='center', va='bottom')
        j0 += len(ds)

    # donors and cells per study
    for xb, col, label, lim, ticks, fmt in (
            (xb1, 'donors', 'Donors', (1, 1500), [1, 10, 100, 1000], lambda v: f'{v:,}'),
            (xb2, 'cells', 'Cells', (1e3, 3e7), [1e3, 1e4, 1e5, 1e6, 1e7], lambda v: f'$10^{{{int(np.log10(v))}}}$')):
        b = C.ax(xb, ym, wb, hm)
        b.patch.set_alpha(0)
        b.barh(range(n_rows), s[col] - lim[0], height=.62, left=lim[0], color='#595959', lw=0)   # bars end at the value
        b.set_xscale('log')
        b.set_xlim(*lim)
        b.set_ylim(n_rows - .5, -.5)
        b.set_yticks([])
        b.set_xticks(ticks, [fmt(v) for v in ticks], fontsize=5.5)
        b.minorticks_off()
        b.tick_params(axis='x', length=2, pad=1.5)
        b.set_xlabel(label, fontsize=6, labelpad=2)
        for side in ('top', 'right'):
            b.spines[side].set_visible(False)

    # dot size key under the matrix
    ky = ym + hm + .17
    C.text(xm, ky, 'Donors', fontsize=5.5, va='center')
    kx = xm + .38
    for n in (3, 30, 300):
        k = C.ax(kx, ky - .05, .1, .1)
        k.scatter([0], [0], s=dot_pt(n) ** 2, c='#7f7f7f', lw=0)
        k.set_xlim(-1, 1)
        k.set_ylim(-1, 1)
        k.axis('off')
        C.text(kx + .11, ky, f'{n:,}', fontsize=5.5, va='center')
        kx += .36
    return ym + hm + .33


def donor_consistency(C, G, x, y, per_state=3, terms_per_state=2):
    """S1C (old 1G): per-donor marker contrasts and pathway set scores, one column per donor; support by study."""
    C.panel(x, y, 'C', 'Per-donor consistency of markers and pathways')
    dm = G.dm
    genes, owner = list(dm['genes']), list(dm['owner'])
    sel = []
    for s in G.states:
        sel += [i for i, o in enumerate(owner) if o == s][:per_state]
    gnames, gown = [genes[i] for i in sel], [owner[i] for i in sel]
    terms, _ = G.terms(terms_per_state)
    tnames = list(G.ds['terms'])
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
        order = np.lexsort((-score, st, -size))
        mk.append(dv[order].T)
        nk.append(G.ds[f'{s}_score'][:, tidx][order].T)
        st_all.append(st[order])
        bounds.append(bounds[-1] + len(order))
    mk, nk, st_all = np.concatenate(mk, 1), np.concatenate(nk, 1), np.concatenate(st_all)
    total = bounds[-1]
    tl = [clean_term(t, 1000) for t in terms]                             # full terms, never shortened
    lab = max(text_w(s, 5.5) for s in tl + gnames) + .06                  # row-label column fits the longest
    x0 = x + max(1.62, lab)
    w, rh = x + 1.62 + 3.55 - x0, .085                                    # strips keep their right edge
    hm, ht = rh * len(gnames), rh * max(1, len(terms))
    yh = y + .3
    for s, b0, b1 in zip(included, bounds[:-1], bounds[1:]):
        C.text(x0 + w * (b0 + b1) / 2 / total, yh, f'{s}\n{b1 - b0:,}', ha='center', fontsize=5.5,
               color=G.colors[s], weight='bold', linespacing=1.05)
    sa = C.ax(x0, yh + .22, w, .06)
    sa.imshow([[mcolors.to_rgb(scol.get(v, '#d5dde1')) for v in st_all]], aspect='auto', interpolation='nearest')
    sa.axis('off')
    C.text(x0 - .05, yh + .195, 'study', ha='right', fontsize=5.5, color=GRAY)

    def strip(yy, h, mat, rows, owners, vmax):
        ax = C.ax(x0, yy, w, h)
        cm = plt.get_cmap('RdBu_r').copy()
        cm.set_bad('#e3e8eb')
        im = ax.imshow(np.ma.masked_invalid(np.clip(mat, -vmax, vmax)), cmap=cm, vmin=-vmax, vmax=vmax,
                       aspect='auto', interpolation='antialiased', rasterized=True)
        ax.set_yticks(range(len(rows)), rows, fontsize=5.5)
        for t, o in zip(ax.get_yticklabels(), owners):
            t.set_color(G.colors[o])
        ax.tick_params(length=0, pad=1.5)
        ax.set_xticks([])
        for sp in ax.spines.values():
            sp.set_linewidth(.3)
        for b in bounds[1:-1]:
            ax.axvline(b - .5, color='white', lw=.9)
        return im

    ym = yh + .33
    im1 = strip(ym, hm, mk, gnames, gown, 2.5)
    bars(C, x0 + w + .08, ym, .38, hm, G.marker_support(gnames, gown), header='Δ > 0')
    yt = ym + hm + .22
    im2 = strip(yt, ht, nk, tl, towners, .6)
    bars(C, x0 + w + .08, yt, .38, ht, G.term_support(terms, towners),
         inner=G.term_support(terms, towners, 'fraction_sig_up'), header='score > 0')
    # Keys in the free column left of the marker strip.
    hbar_cb(C, x, ym + .12, .95, im1, 'within-donor Δ log₂CPM\n(marker rows)', ticks=[-2, 0, 2])
    hbar_cb(C, x, ym + .56, .95, im2, 'per-donor set score\n(pathway rows)', ticks=[-.5, 0, .5])
    C.text(x, ym + .82, 'white inner bar: donors\nwith GSEA q < 0.05', fontsize=5, color=GRAY)
    handles = [Patch(color=c, label=s.replace('_', ' ')) for s, c in scol.items()]
    handles += [Patch(color='#d5dde1', label='other')]
    lg = C.ax(x, ym + 1.1, 1.0, .5)
    lg.axis('off')
    lg.legend(handles=handles, ncol=2, fontsize=5, frameon=False, loc='upper left', handlelength=.8,
              handleheight=.6, columnspacing=.5, handletextpad=.25, labelspacing=.2, borderaxespad=0,
              title='study (top bar)', title_fontsize=5, alignment='left')
    yb = yt + ht
    # Support by study: own top-3 markers and own top pathway within the six largest studies.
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
                r2 = sc[sc.kind.eq('pathway_score') & sc.state.eq(s) & sc.study.eq(stdy)
                        & sc.term.eq(first_term[s])]
                if len(r2):
                    m2[i, j] = r2.fraction_positive.iloc[0]
    tx = X1 - 1.62
    for yy, (mat, title) in zip((ym, yt), ((m1, 'Own top-3 markers by study'), (m2, 'Own top pathway by study'))):
        ax = C.ax(tx, yy + .17, 1.62, .11 * len(included))
        bar_table(ax, mat, included, [s.replace('_', ' ') for s in studies], G.colors)
        C.text(tx - .2, yy - .03, title, **SUB)
    return yb + .15


def bar_table(ax, mat, rows, cols, row_colors):
    """Donor support as bars, one cell per state x study (0-1 track, dashed = 0.5)."""
    n, m = mat.shape
    for i in range(n):
        for j in range(m):
            v = mat[i, j]
            ax.barh(i, .84, left=j + .08, height=.64, color=TRACK, zorder=1)
            if np.isfinite(v):
                ax.barh(i, .84 * v, left=j + .08, height=.64, color=support_color(v), zorder=2)
            ax.plot([j + .5] * 2, [i - .32, i + .32], color='#7f8c93', lw=.35, ls=(0, (1.5, 1)), zorder=3)
    ax.set_xlim(0, m)
    ax.set_ylim(n - .5, -.5)
    ax.set_yticks(range(n), rows, fontsize=5.5)
    color_ticks(ax, rows, row_colors, axis='y')
    ax.set_xticks(np.arange(m) + .5, cols, fontsize=5, rotation=40, ha='right', rotation_mode='anchor')
    ax.tick_params(length=0, pad=1.5)
    for sp in ax.spines.values():
        sp.set_visible(False)


def figure_s1(G, H):
    C = LetterCanvas()
    C.header('Figure S1', 'Memory CD8 T cell states: cohort, a second population and per-donor consistency')
    y = panel_cohort(C, X0, TOP, 7.0)
    cells_vs_nodes(C, H, X0, y, 'B', 'CD4 TCM: states overlap among single cells but separate among nodes',
                   h=2.45, s_cell=.25)
    y += 2.6
    end = donor_consistency(C, G, X0, y)
    return C, end


def report(name, C):
    probs = check_page(C)
    print(f'{name}: {len(probs)} check_page problems', *probs, sep='\n  ', flush=True)
    return probs


def main(args):
    which = set(args) or {'1', 'S1'}
    G = Group('CD8_memory')
    if '1' in which:
        C = figure1(G)
        report('Figure 1', C)
        save_pages([C], 'Figure_1')
    if 'S1' in which:
        C, end = figure_s1(G, Group('CD4_TCM'))
        print(f'Figure S1 content ends at {end:.2f} in (limit {Y1})')
        report('Figure S1', C)
        save_pages([C], 'Figure_S1')


if __name__ == '__main__':
    main(sys.argv[1:])
