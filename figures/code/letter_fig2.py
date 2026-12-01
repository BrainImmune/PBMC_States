"""Letter-size Figure 2 and Figure S2 (US letter, 8.5 x 11 in): state evidence across the 18 azimuth18 cell types.

usage: python letter_fig2.py [2] [S2]        (default: both; run from figures/code/)

Figure 2 (one page):
  A   summary row per cell type for all 18 (adapted from figures.summary_panel)
  B-D the Figure-2B row layout for CD4 TCM, Memory B and CD14 monocytes (T, B and myeloid examples)
Figure S2 (3 pages, 5 rows each, A-O): the same rows for the other 15 cell types in figures.ORDER
(Memory CD8 T, the Figure 1 example, is here).
Row columns: state names | single-cell Harmony UMAP | donor x cluster node similarity | held-out replication |
markers + donor support | top pathway + donor support. State names and pathway term labels are always drawn in full
(wrap_full: wrapped, never shortened; crowded term labels are stacked with leader lines, see term_labels).
Inputs as figures.py. Outputs: figures/letter/Figure_2.{pdf,png}, figures/letter/Figure_S2.pdf + _p<k>.png.
"""
import json
import re
import sys
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.colors as mcolors  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FuncFormatter, MaxNLocator  # noqa: E402

from figures import (DATA, BASE, DISPLAY, EVIDENCE_COLOR, GRAY, GROUPS, INTERP_COLOR, INTERP_SHORT, LINEAGE,  # noqa: E402
                     LINEAGE_COLOR, MUTED, NAMES, NAVY, ORDER, STUDY_MARK, SUPPORT_LOW, SUPPORT_MID, SUPPORT_OK, TEAL,
                     TRACK, Group, clean_term, color_ticks, draw_similarity, draw_umap, evidence_class, fit_min,
                     outline_owner, separation_text, support_color)
from figstyle_letter import (FS, MARGIN, TOP, LetterCanvas, apply_letter_rc, check_page, save_pages)  # noqa: E402

apply_letter_rc()

MAIN_ROWS = ['CD4_TCM', 'B_memory', 'CD14_Mono']          # in figures.ORDER order
S2_ROWS = [g for g in ORDER if g not in MAIN_ROWS]        # 15 cell types
S2_PER_PAGE = 5
INK = '#33434d'

# Row geometry (inches from the page's left edge); the content box is 0.45-8.05.
XN, WN = MARGIN, 1.39            # state names: code + full name (name text 0.62-1.82, never shortened)
XU, WSQ = 1.88, .90              # cell UMAP (square)
XS = XU + WSQ + .12              # node similarity (square), 2.90-3.80
XR, WR = 4.21, .72               # held-out replication (y labels sit in 3.91-4.21)
NAME_GAP = (.02, .06)            # min / max space between two state names (in)
XM, WH = 5.44, .50               # marker heatmap (gene labels to its left)
XMB, WB = XM + WH + .04, .20     # marker support bars
XT = 7.31                        # pathway heatmap (full term labels in 6.28-7.29, see term_labels)
TERM_GAP = (.008, .03)           # min / max space between two stacked term labels (in)
XTB = XT + WH + .04              # pathway support bars (ends 8.05)
PANEL_Y = .30                    # panel top below the row title


# ----------------------------------------------------------------------------------------------- helpers
def measure(C, s, fs, weight='normal'):
    t = C.fig.text(0, 0, s, fontsize=fs, weight=weight)
    w = t.get_window_extent(C.fig.canvas.get_renderer()).width / C.fig.dpi
    t.remove()
    return w


def fit(C, s, maxw, fs, weight='normal', lines=1):
    """Wrap s into at most `lines` lines no wider than maxw inches (measured); truncate with an ellipsis.
    Not used for state names or term labels any more (wrap_full never shortens); kept for older callers."""
    out, cur = [], ''
    for w in s.split():
        trial = f'{cur} {w}'.strip()
        if not cur or measure(C, trial, fs, weight) <= maxw:
            cur = trial
        else:
            out.append(cur)
            cur = w
    out.append(cur)
    if len(out) > lines:
        last = ' '.join(out[lines - 1:])
        while len(last) > 1 and measure(C, last + '…', fs, weight) > maxw:
            last = last[:-1]
        out = out[:lines - 1] + [last.rstrip(' ,/(') + '…']
    for i, ln in enumerate(out):
        while len(ln) > 2 and measure(C, ln, fs, weight) > maxw:
            ln = ln[:-2].rstrip() + '…'
        out[i] = ln
    return '\n'.join(out)


_SCRATCH = Figure(figsize=(1, 1), dpi=300)    # off-page figure for measuring text at print resolution
FigureCanvasAgg(_SCRATCH)
_SIZES = {}


def text_wh(s, fs, weight='normal', linespacing=1.2):
    """(width, height) of a text in inches, measured at 300 dpi."""
    key = (s, fs, weight, linespacing)
    if key not in _SIZES:
        t = _SCRATCH.text(0, 0, s, fontsize=fs, weight=weight, linespacing=linespacing)
        bb = t.get_window_extent(_SCRATCH.canvas.get_renderer())
        t.remove()
        _SIZES[key] = (bb.width / _SCRATCH.dpi, bb.height / _SCRATCH.dpi)
    return _SIZES[key]


def wrap_full(s, maxw, fs=5, weight='normal'):
    """Break s at spaces into the fewest lines no wider than maxw inches, with line widths as even as possible.
    Never shortens s (no ellipsis): a single word wider than maxw keeps a line of its own. A no-break space
    (\\u00a0) keeps two words together; it is drawn as an ordinary space."""
    words = [w for w in s.split(' ') if w]
    if not words:
        return ''

    def wid(a, b):
        return text_wh(' '.join(words[a:b]), fs, weight)[0]

    k, start = 1, 0                                   # fewest lines: greedy fill
    for i in range(1, len(words)):
        if wid(start, i + 1) > maxw:
            k, start = k + 1, i
    best = None                                       # most even breaks for k lines
    for cut in combinations(range(1, len(words)), k - 1):
        b = (0,) + cut + (len(words),)
        w = max(wid(b[j], b[j + 1]) for j in range(k))
        if best is None or w < best[0]:
            best = (w, b)
    b = best[1]
    return '\n'.join(' '.join(words[b[j]:b[j + 1]]) for j in range(k)).replace('\u00a0', ' ')


def glue_words(term):
    """Term label for wrapping: 'Hallmark:' stays with the next word, and 'T cell' / 'B cell' / 'NK cell' stay whole."""
    term = re.sub(r'^Hallmark: ', 'Hallmark:\u00a0', term)
    return re.sub(r'\b(T|B|NK) cell\b', '\\1\u00a0cell', term)


def stack_centres(ys, hs, lo, hi, gap):
    """Centres for labels of heights hs, kept in order, at least `gap` apart and inside [lo, hi], as close as possible
    (least squares) to the targets ys. Returns None when they cannot fit."""
    off = [0.]
    for i in range(1, len(ys)):
        off.append(off[-1] + (hs[i - 1] + hs[i]) / 2 + gap)
    blocks = []                                       # z = centre - offset must not decrease: isotonic fit (PAVA)
    for v in (y - o for y, o in zip(ys, off)):
        blocks.append([v, 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            m2, c2 = blocks.pop()
            m1, c1 = blocks.pop()
            blocks.append([(m1 * c1 + m2 * c2) / (c1 + c2), c1 + c2])
    lo_z, hi_z = lo + hs[0] / 2, hi - hs[-1] / 2 - off[-1]
    if lo_z > hi_z + 1e-9:
        return None
    return [min(max(m, lo_z), hi_z) + o for (m, c), o in zip([b for b in blocks for _ in range(b[1])], off)]


def term_labels(C, labels, colors, top, hh, rh):
    """Full pathway term labels (never shortened) left of the term heatmap at `top` (height hh) in a row of height rh.
    Each label sits level with its heatmap row when the rows have room; otherwise the labels are stacked as close to
    their rows as possible, between the row title and the row rule, and joined to their rows by thin leader lines."""
    n = len(labels)
    x0 = XMB + WB + .10                               # left edge of the label column
    ys = [top + (i + .5) * hh / n for i in range(n)]  # heatmap row centres
    lo, hi = top - .08, top - PANEL_Y + rh - .09
    for lead in (False, True):
        right = XT - (.085 if lead else .025)
        wrapped = [wrap_full(glue_words(s), right - x0, 5) for s in labels]
        hs = [text_wh(t, 5, linespacing=.92)[1] for t in wrapped]
        if not lead:
            if (ys[0] - hs[0] / 2 >= lo and ys[-1] + hs[-1] / 2 <= hi and
                    all(ys[i + 1] - ys[i] >= (hs[i] + hs[i + 1]) / 2 + .015 for i in range(n - 1))):
                cs = ys
                break
        else:
            gap = min(TERM_GAP[1], (hi - lo - sum(hs)) / max(1, n - 1))
            if gap < TERM_GAP[0]:
                print(f'  WARNING: term labels need {sum(hs) + TERM_GAP[0] * (n - 1):.2f} in, row has '
                      f'{hi - lo:.2f} in', flush=True)
            cs = stack_centres(ys, hs, lo, hi, max(gap, 0.)) or ys
    for t, c, col in zip(wrapped, cs, colors):
        C.text(right, c, t, ha='right', va='center', fontsize=5, color=col, linespacing=.92)
    if lead:
        ld = C.ax(right + .005, lo, XT - right - .005, hi - lo)
        ld.set_xlim(0, 1)
        ld.set_ylim(hi, lo)
        ld.axis('off')
        for c, yv in zip(cs, ys):
            ld.plot([0, .22, .78, 1], [c, c, yv, yv], color='#a9b4ba', lw=.4, solid_capstyle='butt', clip_on=False)


def state_ticks(ax, G, width):
    """State labels under a per-state axis; horizontal, rotated, or (too narrow) a colour strip above the axis
    with every other state labelled."""
    n = len(G.states)
    per = width / n
    labels = list(G.states)
    if per >= .12:
        ax.set_xticks(range(n), labels, fontsize=5)
    elif per >= .055:
        ax.set_xticks(range(n), labels, fontsize=5, rotation=90)
    else:
        strip = ax.inset_axes([0, 1.012, 1, .03])
        strip.imshow([[mcolors.to_rgb(G.colors[s]) for s in G.states]], aspect='auto', interpolation='nearest')
        strip.axis('off')
        labels = labels[::2]
        ax.set_xticks(range(0, n, 2), labels, fontsize=5, rotation=90)
    color_ticks(ax, labels, G.colors)


def heat(ax, rows, mat, G, fontsize, row_colors, width):
    cm = plt.get_cmap('RdBu_r').copy()
    cm.set_bad('#eef2f4')
    ax.imshow(np.ma.masked_invalid(mat), cmap=cm, vmin=0, vmax=1, aspect='auto', interpolation='nearest')
    ax.set_yticks(range(len(rows)), rows, fontsize=fontsize)
    for t, c in zip(ax.get_yticklabels(), row_colors):
        t.set_color(c)
        t.set_linespacing(.92)
    state_ticks(ax, G, width)
    ax.tick_params(length=0, pad=1.5)
    for sp in ax.spines.values():
        sp.set_color('#c5cfd4')
        sp.set_linewidth(.4)


def bars(C, x, y, w, h, values, header=None):
    """Donor support on a 0-1 track (grey = distance to 1; dashed = 0.5), rows aligned with a heatmap."""
    v = np.asarray(values, dtype=float)
    n = len(v)
    ax = C.ax(x, y, w, h)
    yy = np.arange(n)
    ax.barh(yy, np.ones(n), height=.62, color=TRACK, zorder=1, lw=0)
    ax.barh(yy, np.nan_to_num(v), height=.62, color=[support_color(z) for z in v], zorder=2, lw=0)
    ax.axvline(.5, color='#7f8c93', lw=.4, ls=(0, (2, 1.5)), zorder=4)
    ax.set_xlim(0, 1)
    ax.set_ylim(n - .5, -.5)
    ax.set_yticks([])
    ax.set_xticks([0, 1], ['0', '1'])
    ax.tick_params(axis='x', labelsize=5, length=1.2, pad=1, colors=GRAY)
    for sp in ('top', 'right', 'left'):
        ax.spines[sp].set_visible(False)
    ax.spines['bottom'].set_color('#c5cfd4')
    if header:
        ax.set_title(header, fontsize=5, color=GRAY, loc='left', pad=1.5)
    return ax


def fmt_num(v, _=None, strip=False):
    s = f'{v:g}'
    if strip:
        s = s.replace('0.', '.', 1) if s.startswith(('0.', '-0.')) else s
    return s.replace('-', '−')


def fmt_strip(v, _=None):
    return fmt_num(v, strip=True)


def replication(ax, G):
    """figures.draw_replication at letter size: cluster-adjusted held-out cosine, shape = held-out study."""
    n = len(G.states)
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
            ax.plot([i + off, i + off], [lo, hi], color=col, lw=.6, solid_capstyle='butt')
            ax.plot(i + off, v, marker=STUDY_MARK.get(f, 'o'), ms=2.6, color=col, mfc=col if ok else 'white', mew=.6)
            lo_all.append(lo)
            hi_all.append(hi)
    ax.axhline(0, color=GRAY, lw=.45, ls=(0, (3, 2)))
    ax.set_xlim(-.6, n - .4)
    pad = .06 * (max(hi_all) - min(lo_all) + 1e-3)
    ax.set_ylim(min(lo_all) - pad, max(hi_all) + pad)
    ax.yaxis.set_major_locator(MaxNLocator(4))
    ax.yaxis.set_major_formatter(FuncFormatter(fmt_strip))
    state_ticks(ax, G, WR)
    ax.tick_params(axis='x', length=1.5)
    ax.tick_params(axis='y', labelsize=5)
    ax.set_ylabel('cluster-adjusted cosine', fontsize=5, color=GRAY, labelpad=1.5)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    if not studies:
        ax.text(.5, .5, 'no held-out study\n(fit donors in one study)', transform=ax.transAxes, ha='center',
                va='center', fontsize=5, color=GRAY)


def term_label(t):
    s = clean_term(t, width=200)
    return s


# ----------------------------------------------------------------------------------------------- panel A
A_COLS = [(1.40, .55, 'Cells\n(log₁₀)'), (2.11, .80, 'States by\nheld-out evidence'),
          (3.07, .80, 'States by\ninterpretation'), (4.03, .85, 'State separation\n(silhouette)'),
          (5.04, .75, 'Donor support\n(median)'), (5.95, .55, 'Cells with\na state'),
          (6.66, .66, 'OneK1K donors\nwith a state'), (7.48, .57, 'Training-mask\nJaccard')]
A_PITCH = .13


def summary_letter(C, y0):
    """Figure 2A: one line per cell type. Returns the bottom (inches) of the panel."""
    names = NAMES.assign(ev=NAMES.evidence.map(evidence_class))
    gr = GROUPS.reindex(ORDER)
    n = len(ORDER)
    yy = np.arange(n)[::-1]
    ay, ah = y0 + .52, A_PITCH * n
    axes = [C.ax(x, ay, w, ah) for x, w, _ in A_COLS]
    for a, (x, _, t) in zip(axes, A_COLS):
        C.text(x, y0 + .2, t, fontsize=FS['label'], weight='bold', color=NAVY, linespacing=1.05)
        a.set_ylim(-.6, n - .4)
        for sp in ('top', 'right'):
            a.spines[sp].set_visible(False)
        a.tick_params(labelsize=5)
        a.set_yticks([])
    a = axes[0]
    a.barh(yy, np.log10(gr.cells), color=[LINEAGE_COLOR[LINEAGE[g]] for g in ORDER], height=.66, lw=0)
    a.set_xlim(4.5, 7.2)
    a.set_xticks([5, 6, 7], ['10⁵', '10⁶', '10⁷'])
    a.set_yticks(yy, [f'{DISPLAY[g]}  ≥{fit_min(g)}' for g in ORDER], fontsize=5.5)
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
                    a_.barh(yv, v, left=left, color=col, height=.66, edgecolor='white', linewidth=.3)
                    left += v
        a_.set_xlim(0, 12.5)
        a_.set_xticks([0, 4, 8, 12])
    # State separation: the same labels among single cells vs among donor x cluster nodes.
    a = axes[3]
    sep = {g: json.loads((DATA / g / 'separation.json').read_text()) for g in ORDER
           if (DATA / g / 'separation.json').exists()}
    vals = []
    for yv, g in zip(yy, ORDER):
        if g in sep and 'cells' in sep[g]:
            c, nd = sep[g]['cells']['silhouette'], sep[g]['nodes']['silhouette']
            a.plot([c, nd], [yv, yv], color='#c5cfd4', lw=1.1, zorder=1)
            a.scatter(c, yv, s=7, facecolor='white', edgecolor=GRAY, lw=.6, zorder=2)
            a.scatter(nd, yv, s=7, color=TEAL, lw=0, zorder=3)
            vals += [c, nd]
    lo, hi = (min(vals + [0]), max(vals + [.1])) if vals else (-.1, .5)
    a.set_xlim(lo - .03, hi + .03)
    a.set_xticks([0, .2, .4], ['0', '.2', '.4'])
    a.axvline(0, color=GRAY, lw=.45, ls=(0, (3, 2)))
    a.legend(handles=[Line2D([0], [0], marker='o', ls='', mfc='white', mec=GRAY, mew=.6, ms=3, label='cells'),
                      Line2D([0], [0], marker='o', ls='', color=TEAL, ms=3, label='nodes')],
             fontsize=5, frameon=False, loc='lower left', bbox_to_anchor=(-.02, 1.0), ncol=2, handletextpad=.1,
             columnspacing=.7, borderpad=.1, borderaxespad=.2, handlelength=1)
    # Donor support: median over states of own top-3 markers and of the top pathway (consistency_summary.py).
    a = axes[4]
    cg = pd.read_table(BASE / 'summary' / 'consistency_by_group.tsv').set_index('group').reindex(ORDER)
    a.axvline(.5, color=GRAY, lw=.45, ls=(0, (3, 2)))
    a.scatter(cg.marker_fraction_up_median, yy, s=7, color=NAVY, lw=0, zorder=3)
    a.scatter(cg.pathway_setscore_positive_median, yy, s=8, marker='D', facecolor='white', edgecolor='#d07a2e',
              lw=.6, zorder=2)
    a.set_xlim(.45, 1.02)
    a.set_xticks([.5, .75, 1.0], ['50', '75', '100%'])
    a.grid(axis='x', color='#eef2f4', lw=.5)
    a.legend(handles=[Line2D([0], [0], marker='o', ls='', color=NAVY, ms=3, label='markers'),
                      Line2D([0], [0], marker='D', ls='', mfc='white', mec='#d07a2e', mew=.6, ms=2.8,
                             label='pathway')],
             fontsize=5, frameon=False, loc='lower left', bbox_to_anchor=(-.02, 1.0), ncol=2, handletextpad=.1,
             columnspacing=.7, borderpad=.1, borderaxespad=.2, handlelength=1)
    axes[5].barh(yy, 100 * gr.cell_fraction_with_state, color='#5d8fa8', height=.66, lw=0)
    axes[5].set_xlim(0, 100)
    axes[5].set_xticks([0, 50, 100], ['0', '50', '100%'])
    axes[6].barh(yy, gr.OneK1K_donors_with_state, color='#b8a23a', height=.66, lw=0)
    for yv, v in zip(yy, gr.OneK1K_donors_with_state):
        axes[6].text(v + 15, yv, f'{int(v)}', va='center', fontsize=5, color=GRAY)
    axes[6].set_xlim(0, 1250)
    axes[6].set_xticks([0, 500, 1000], ['0', '500', '1000'])
    axes[7].scatter(gr.training_mask_J, yy, s=7, color=NAVY, lw=0)
    axes[7].set_xlim(.3, 1.02)
    axes[7].set_xticks([.4, .6, .8, 1.0], ['.4', '.6', '.8', '1'])
    axes[7].grid(axis='x', color='#eef2f4', lw=.5)
    # Category keys for the two stacked-bar columns, in one strip under the panel.
    ly = ay + ah + .17
    ev_h = [Patch(color=c, label=k) for k, c in EVIDENCE_COLOR.items()]
    in_h = [Patch(color=c, label=INTERP_SHORT[k]) for k, c in INTERP_COLOR.items()]
    common = dict(fontsize=5, frameon=False, handlelength=.9, handleheight=.7, handletextpad=.3, columnspacing=.9,
                  labelspacing=.25, borderpad=0, borderaxespad=0, loc='upper left')
    leg = C.fig.legend(handles=ev_h, ncol=2, bbox_to_anchor=(A_COLS[1][0] / C.w, 1 - ly / C.h), **common)
    C.fig.canvas.draw()
    bb = leg.get_window_extent(C.fig.canvas.get_renderer())
    x2 = bb.x1 / C.fig.dpi + .25
    C.fig.legend(handles=in_h, ncol=3, bbox_to_anchor=(x2 / C.w, 1 - ly / C.h), **common)
    return ly + .2


# ----------------------------------------------------------------------------------------------- B rows
def row_headers(C, y):
    for x, t in ((XN, 'States'), (XU, 'Single cells · UMAP'), (XS, 'Donor × cluster nodes'),
                 (XR - .18, 'Held-out replication'), (XM - .38, 'Markers'), (XT - .87, 'Top pathway')):
        C.text(x, y, t, fontsize=FS['label'], weight='bold', color=NAVY)
    ax = C.ax(XN, y - .09, 7.6, .001)
    ax.axhline(0, color='#c5cfd4', lw=.5)
    ax.axis('off')


def population_row(C, y, G, letter, rh):
    """One cell-type row at y inches from the top; rh = row height."""
    C.panel(XN, y, letter, DISPLAY[G.g])
    s = G.summary
    stats = (f"{s['cells_all']:,} cells · {s['donors_all']:,} donors · {G.qc.input_studies} studies · "
             f"{len(G.nodes):,} nodes (≥{G.M} cells) · {len(G.states)} states in {s['assigned_donors']:,} donors · "
             f"{s['OneK1K_donors']} OneK1K donors with a state")
    x = XN + .2 + measure(C, DISPLAY[G.g], FS['panel'], 'bold') + .12
    C.text(x, y + .045, stats, fontsize=5.5, color=GRAY)
    top = y + PANEL_Y
    hh = rh - .55                           # heatmap height
    # State names: bold state code + the full suggested name (never shortened), wrapped into the fewest lines that
    # fit the column and stacked from the panel top; the space between states shrinks for cell types with many states.
    n = len(G.states)
    names = [wrap_full(G.name(st), WN - .19, 5) for st in G.states]
    hs = [text_wh(t, 5, linespacing=.95)[1] for t in names]
    room = rh - PANEL_Y - .09                         # down to just above the row rule
    gap = min(NAME_GAP[1], (room - sum(hs)) / max(1, n - 1))
    if gap < NAME_GAP[0]:
        print(f'  WARNING {G.g}: state names need {sum(hs) + NAME_GAP[0] * (n - 1):.2f} in, row has {room:.2f} in',
              flush=True)
    yy = top
    for st, txt, h in zip(G.states, names, hs):
        C.text(XN, yy, st, color=G.colors[st], weight='bold', fontsize=5)
        C.text(XN + .17, yy, txt, color=INK, fontsize=5, linespacing=.95)
        yy += h + gap
    # Cells (Harmony UMAP) next to donor x cluster nodes (similarity): the same states, two representations.
    cu = C.ax(XU, top, WSQ, WSQ)
    xy, sts = G.cells(30000)
    if xy is not None:
        draw_umap(cu, xy, sts, G.colors, s=.12, alpha=.55)
    else:
        cu.axis('off')
    cu.text(.5, -.025, separation_text(G, 'cells'), transform=cu.transAxes, ha='center', va='top', fontsize=5.5,
            color=NAVY)
    C.text(XU + WSQ + .06, top + WSQ / 2, '→', fontsize=7, color=MUTED, ha='center', va='center')
    sim = C.ax(XS, top, WSQ, WSQ)
    draw_similarity(sim, G)
    for sp in sim.spines.values():
        sp.set_linewidth(.4)
    sim.text(.5, -.025, separation_text(G, 'nodes'), transform=sim.transAxes, ha='center', va='top', fontsize=5.5,
             color=NAVY)
    rep = C.ax(XR, top + .02, WR, hh - .1)
    replication(rep, G)
    # Markers and the top pathway per state: colour = fraction of donors in which the state is higher; box = the
    # state that selected the row; bar = that state's donor support.
    k = 2 if n <= 8 else 1
    genes, owner, _ = G.markers(k)
    pitch = hh * 72 / max(1, len(genes))
    mk = C.ax(XM, top, WH, hh)
    heat(mk, genes, G.marker_fraction(genes), G, min(5.5, max(5, pitch * .85)), [G.colors[o] for o in owner], WH)
    outline_owner(mk, owner, G.states, lw=.6)
    bars(C, XMB, top, WB, hh, G.marker_support(genes, owner), header='support')
    terms, _ = G.terms(1)
    tx = C.ax(XT, top, WH, hh)
    if terms:
        colors = [G.colors[o] for o in G.term_owner]
        heat(tx, [''] * len(terms), G.term_fraction(terms), G, 5, colors, WH)
        term_labels(C, [term_label(t) for t in terms], colors, top, hh, rh)
        outline_owner(tx, G.term_owner, G.states, lw=.6)
        bars(C, XTB, top, WB, hh, G.term_support(terms, G.term_owner), header='support')
    else:
        tx.axis('off')
        tx.text(.5, .5, 'no term with\nFDR < 0.05', ha='center', va='center', fontsize=5, color=GRAY,
                transform=tx.transAxes)
    ax = C.ax(XN, y + rh - .06, 7.6, .001)
    ax.axhline(0, color='#dfe5e8', lw=.5)
    ax.axis('off')


def cbar(C, x, y, w, lo, hi, label, ticks):
    ax = C.ax(x, y + .13, w, .055)
    ax.imshow(np.linspace(lo, hi, 256)[None], cmap='RdBu_r', aspect='auto', extent=(lo, hi, 0, 1))
    ax.set_yticks([])
    ax.set_xticks(ticks, [fmt_num(t) for t in ticks])
    ax.tick_params(labelsize=5, length=1.5, pad=1, width=.4)
    for sp in ax.spines.values():
        sp.set_linewidth(.3)
    C.text(x, y, label, fontsize=5, color=GRAY)


def row_legend(C, y):
    """Shared key for the cell-type rows."""
    C.text(XN, y, 'Held-out study (filled = 95% CI > 0)', fontsize=5, color=GRAY)
    handles = [Line2D([0], [0], marker=m, ls='', color=NAVY, mfc='white', ms=3, mew=.6, label=f)
               for f, m in STUDY_MARK.items()]
    C.fig.legend(handles=handles, ncol=3, fontsize=5, frameon=False, loc='upper left', handletextpad=.15,
                 columnspacing=.6, labelspacing=.25, borderpad=0, borderaxespad=0,
                 bbox_to_anchor=(XN / C.w, 1 - (y + .11) / C.h))
    cbar(C, XS, y, WSQ, -1, 1, 'node cosine similarity', [-1, 0, 1])
    cbar(C, XR - .05, y, 1.05, 0, 1, 'fraction of donors, state higher', [0, .5, 1])
    x0 = XM + .24                                     # 'selecting state' then ends at the content edge (8.05)
    C.text(x0, y, 'Donor support of the boxed state', fontsize=5, color=GRAY)
    for i, (c, t) in enumerate(((SUPPORT_OK, '≥ 0.7'), (SUPPORT_MID, '0.5–0.69'), (SUPPORT_LOW, '< 0.5'))):
        sw = C.ax(x0 + i * .55, y + .135, .14, .055)
        sw.barh(0, 1, color=c, height=1)
        sw.axis('off')
        C.text(x0 + .17 + i * .55, y + .12, t, fontsize=5, color=GRAY)
    bx = C.ax(x0 + 1.75, y + .125, .07, .07)
    bx.set_xticks([])
    bx.set_yticks([])
    for sp in bx.spines.values():
        sp.set_color(NAVY)
        sp.set_linewidth(.6)
    C.text(x0 + 1.86, y + .12, 'selecting state', fontsize=5, color=GRAY)


# ----------------------------------------------------------------------------------------------- pages
def report(C, name):
    probs = check_page(C)
    print(f'{name}: {len(probs)} check_page problems', flush=True)
    for p in probs:
        print('   ', p, flush=True)
    return probs


def figure2():
    C = LetterCanvas()
    C.header('Figure 2', 'Immune cell states across PBMC populations')
    C.panel(MARGIN, TOP, 'A', 'State evidence across 18 cell types')
    y = summary_letter(C, TOP) + .16
    row_headers(C, y)
    y += .2
    rh = 1.9
    for g, letter in zip(MAIN_ROWS, 'BCD'):
        population_row(C, y, Group(g), letter, rh)
        y += rh
    row_legend(C, y + .02)
    print(f'Figure 2 bottom of legend ~ {y + .35:.2f} in', flush=True)
    report(C, 'Figure 2')
    save_pages([C], 'Figure_2')
    print('Figure 2 written', flush=True)


def figure_s2():
    pages = [S2_ROWS[i:i + S2_PER_PAGE] for i in range(0, len(S2_ROWS), S2_PER_PAGE)]
    letters = iter('ABCDEFGHIJKLMNOPQRSTUVWXYZ')
    out = []
    for k, groups in enumerate(pages, 1):
        C = LetterCanvas()
        C.header('Figure S2', f'Cell states in the other {len(S2_ROWS)} cell types ({k} of {len(pages)})')
        row_headers(C, TOP)
        y = TOP + .22
        rh = 1.8
        for g in groups:
            population_row(C, y, Group(g), next(letters), rh)
            y += rh
        row_legend(C, y + .02)
        print(f'S2 page {k} bottom of legend ~ {y + .35:.2f} in', flush=True)
        report(C, f'Figure S2 page {k}')
        out.append(C)
    save_pages(out, 'Figure_S2')
    print('Figure S2 written', flush=True)


if __name__ == '__main__':
    which = set(sys.argv[1:]) or {'2', 'S2'}
    if '2' in which:
        figure2()
    if 'S2' in which:
        figure_s2()
