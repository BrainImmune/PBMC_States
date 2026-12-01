"""Journal look for every figure (2026-12-01; user request: figures that look like the figures in Nature Genetics).

The panel code is not changed. A finished page is restyled just before it is saved:

- Font: Liberation Sans, which has the same letter widths as Arial (Arial itself is not installed on the cluster);
  DejaVu Sans only draws the few characters Liberation Sans lacks (for example superscript plus).
- Figures (main and supplementary): no figure label or title on the image (both are in the legend), no panel titles,
  panel letters 8 pt bold black upper case (Cell Press style; the manuscript cites "Figure 3A").
- Data files (multi-page): a plain one-line header ("Data S4, page 3 of 10") and the page title stay, in regular
  weight; panel titles stay as short regular-weight lines.
- Text is black; the old dark-grey secondary text becomes mid grey. Text colours that encode a category (states,
  lineages, diseases) are kept.
- Bold only for panel letters. " · " separators become commas.
- Gene symbols in italics: a text that is one gene symbol, or a label that starts with one ("GNLY, Mem CD8 S5").
- Axes: black spines and ticks, 0.5 pt, ticks pointing out; legends without frames.
- Figures are saved cropped to the drawn content (vector PDF with embedded TrueType fonts, PNG at 300 dpi); Data pages
  keep the letter page.

usage:  import journal_style as js
        js.save_figure(C, 'Figure_3')            # restyle + figures/final/Figure_3.{pdf,png}
        js.restyle(C.fig, 'data')                 # restyle only (Data pages)
"""
import glob
import re
from pathlib import Path

import matplotlib
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.colors import to_hex

BASE = Path('/public/slst/home/wangwl1/PBMC/revision1/azimuth18')
OUT_FINAL = BASE / 'figures' / 'final'
FONT = ['Liberation Sans', 'DejaVu Sans']
INK, SOFT = '#000000', '#595959'
LETTER_PT, HEADER_PT, TITLE_PT, PTITLE_PT = 8, 8, 7, 6.5
# decoration colours of the old style -> ink; secondary greys -> SOFT; anything else encodes data and stays
TO_INK = {'#127d76', '#172f3d', '#33434d', '#1b2a33', '#000000', '#222222', '#333333', '#1a1a1a', '#0b2530', '#203a48'}
TO_SOFT = {'#405765', '#5c6f7a', '#4a5a63', '#56656d', '#4d5f69', '#3f4f58', '#6b7b84', '#555555', '#666666',
           '#5f6b72', '#47585f', '#4f5d66', '#606f78'}
NOT_GENES = {'CD4', 'CD8', 'CD14', 'CD16', 'NK', 'MAIT', 'HLA', 'IFN', 'CMV', 'ATAC', 'RNA', 'TCR', 'BCR', 'MHC',
             'SLE', 'RA', 'MS', 'PBC', 'IBD', 'UC', 'AD', 'CD', 'T1D', 'COVID', 'ALL', 'ICC', 'GWAS', 'QTL', 'PC',
             'UMAP', 'ID', 'OR', 'CI', 'SD', 'NA', 'AA', 'GG', 'CC', 'TT', 'AC', 'AG', 'AT', 'CA', 'CG', 'CT', 'GA',
             'GC', 'GT', 'TA', 'TC', 'TG', 'MAF', 'LD', 'PP4', 'PIP', 'CS', 'H4', 'B', 'T', 'S1', 'S2', 'S3', 'S4',
             'S5', 'S6', 'S7', 'S8', 'IL2', 'TNF', 'AIDA'}
_GENES = None
_FONTS = False


def _fonts():
    global _FONTS
    if _FONTS:
        return
    for f in glob.glob('/usr/share/fonts/liberation/LiberationSans-*.ttf'):
        fm.fontManager.addfont(f)
    plt.rcParams.update({'font.family': FONT, 'pdf.fonttype': 42, 'mathtext.fontset': 'custom',
                         'mathtext.rm': 'Liberation Sans', 'mathtext.it': 'Liberation Sans:italic',
                         'mathtext.bf': 'Liberation Sans:bold', 'mathtext.sf': 'Liberation Sans',
                         'axes.edgecolor': INK, 'xtick.color': INK, 'ytick.color': INK,
                         'xtick.direction': 'out', 'ytick.direction': 'out'})
    _FONTS = True


def genes():
    global _GENES
    if _GENES is None:
        import pandas as pd
        g = pd.read_table(BASE / 'run' / 'genes.tsv', usecols=['gene_symbol']).gene_symbol.dropna()
        _GENES = set(g) - NOT_GENES
    return _GENES


def _hex(c):
    try:
        return to_hex(c).lower()
    except ValueError:
        return None


def texts(fig, visible_only=False):
    """Every text artist of a figure, with tick labels, legend texts and axis labels."""
    out = list(fig.texts)
    for ax in fig.axes:
        out += list(ax.texts) + [ax.title, ax._left_title, ax._right_title, ax.xaxis.label, ax.yaxis.label]
        out += list(ax.get_xticklabels()) + list(ax.get_yticklabels())
        leg = ax.get_legend()
        if leg is not None:
            out += list(leg.get_texts()) + [leg.get_title()]
    for leg in fig.legends:
        out += list(leg.get_texts()) + [leg.get_title()]
    seen, res = set(), []
    for t in out:
        if id(t) in seen or not t.get_text().strip():
            continue
        seen.add(id(t))
        if visible_only and not t.get_visible():
            continue
        res.append(t)
    return res


def role(t):
    """'header', 'title', 'letter', 'ptitle' (set by figstyle_letter.LetterCanvas) or None."""
    r = getattr(t, '_role', None)
    if r is None and re.fullmatch(r'[A-Z]', t.get_text()) and t.get_fontsize() >= 9.5 and t.get_weight() in ('bold', 700):
        r = 'letter'
    return r


def italic_genes(s):
    """Gene symbols in italics: the whole text, or the first item of 'GENE, rest' / 'GENE (rest)' / 'GENE rest'."""
    G = genes()
    if '$' in s:
        return s, False
    if s in G:
        return s, True
    m = re.match(r'^([A-Za-z0-9][A-Za-z0-9.\-]*[A-Za-z0-9])(, | \(|\n| · )(.*)$', s, flags=re.S)
    if m and m.group(1) in G:
        g = '-'.join(rf'$\mathit{{{p}}}$' for p in m.group(1).split('-'))
        return g + m.group(2) + m.group(3), False
    return s, False


def plain(s):
    return s.replace(' · ', ', ').replace(' ·\n', ',\n') if '·' in s else s


SHORT_TITLE = 22      # panel titles up to this many characters name the panel content and stay (regular weight)
HEADER_BAND = .75    # in from the top of the letter page: figure-level text above this line is header (label, title,
                      # summary line); panels start at figstyle_letter.TOP = 0.87 in


def _in_header_band(t, fig):
    if t not in fig.texts:
        return False
    y = t.get_position()[1]                     # figure fraction, origin bottom-left
    return (1 - y) * fig.get_figheight() < HEADER_BAND


def _label(s):
    """Tick-label text in the journal style: separators as commas, a leading gene symbol in italics (a label that is
    only a gene symbol is italicised through its font style instead)."""
    s = plain(str(s))
    s2, whole = italic_genes(s)
    return s if whole else s2


def _fixed_ticklabels(ax):
    """Tick labels given as strings are redrawn from the axis formatter at every draw, so their text is edited there:
    FixedFormatter (set_ticklabels without fixed ticks) and FuncFormatter (set_ticks(..., labels=...) since
    matplotlib 3.5)."""
    from matplotlib.ticker import FixedFormatter, FuncFormatter
    for axis in (ax.xaxis, ax.yaxis):
        for fmt in (axis.get_major_formatter(), axis.get_minor_formatter()):
            if isinstance(fmt, FixedFormatter):
                fmt.seq = [_label(s) for s in fmt.seq]
            elif isinstance(fmt, FuncFormatter) and not getattr(fmt, '_journal', False):
                func = fmt.func
                fmt.func = lambda x, pos=None, f=func: _label(f(x, pos))
                fmt._journal = True


def restyle(fig, kind='figure', log=None):
    """kind: 'figure' (main and supplementary figures) or 'data' (pages of the multi-page Data files)."""
    _fonts()
    for ax in fig.axes:
        _fixed_ticklabels(ax)
    for t in texts(fig):
        r = role(t)
        if kind == 'figure' and r != 'letter' and _in_header_band(t, fig):
            r = 'header'
        if kind == 'figure' and r == 'ptitle' and len(t.get_text()) <= SHORT_TITLE:
            r = 'name'                              # a short title names what the panel shows (e.g. 'CD4 TCM')
        if kind == 'figure' and r in ('header', 'title', 'ptitle'):
            if log is not None:
                log.setdefault('removed', []).append(t.get_text())
            if t in fig.texts:
                t.remove()
            else:
                t.set_visible(False)
            continue
        t.set_fontfamily(FONT)
        s = plain(t.get_text())
        if r == 'letter':
            t.set_text(s)
            t.set_color(INK)
            t.set_fontsize(LETTER_PT)
            t.set_fontweight('bold')
            continue
        if r == 'header':
            t.set_color(INK)
            t.set_fontsize(HEADER_PT)
            t.set_fontweight('bold')
            t.set_text(s)
            continue
        if r == 'title':
            t.set_color(INK)
            t.set_fontsize(TITLE_PT)
            t.set_fontweight('normal')
            t.set_text(s)
            continue
        if r in ('ptitle', 'name'):
            t.set_color(INK)
            t.set_fontsize(PTITLE_PT)
        t.set_fontweight('normal')
        h = _hex(t.get_color())
        if h in TO_INK:
            t.set_color(INK)
        elif h in TO_SOFT:
            t.set_color(SOFT)
        elif log is not None and h is not None:
            log.setdefault(h, []).append(s[:30])
        s2, whole = italic_genes(s)
        if whole:
            t.set_fontstyle('italic')
        t.set_text(s2)
    for ax in fig.axes:
        for sp in ax.spines.values():
            if sp.get_visible() and _hex(sp.get_edgecolor()) not in (None, '#ffffff'):
                sp.set_edgecolor(INK)
                sp.set_linewidth(min(max(sp.get_linewidth(), .5), .6))
        ax.tick_params(which='both', direction='out', color=INK, labelfontfamily=FONT)
        leg = ax.get_legend()
        if leg is not None:
            leg.set_frame_on(False)
    for leg in fig.legends:
        leg.set_frame_on(False)
    if kind == 'figure':
        snug_letters(fig)
        cut = compact(fig)
        if log is not None and cut:
            log['compact'] = cut
    return fig


def snug_letters(fig, window=.75, pad=.03):
    """Move each panel letter down to the top of its panel's content (the removed title line left a gap). Content =
    visible texts and axes whose top lies within `window` in below the letter, between the letter and the next letter
    of the same row; a letter never moves onto content directly beneath it, and never moves up."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    dpi = fig.dpi
    letters = [t for t in fig.texts if t.get_visible() and role(t) == 'letter']
    boxes = [t.get_window_extent(r) for t in fig.texts if t.get_visible() and t not in letters]
    boxes += [ax.get_tightbbox(r) for ax in fig.axes if ax.get_visible()]
    boxes = [b for b in boxes if b is not None and b.width > 0 and b.height > 0]
    H = fig.get_figheight() * dpi
    lbox = {t: t.get_window_extent(r) for t in letters}
    for t in letters:
        L = lbox[t]
        # the panel ends where the next letter of the same row starts
        right = min([o.x0 for u, o in lbox.items() if u is not t and abs(o.y1 - L.y1) < .35 * dpi and o.x0 > L.x1]
                    + [fig.get_figwidth() * dpi])
        cand = [b for b in boxes if L.y1 - window * dpi < b.y1 <= L.y1 + 1
                and b.x0 < right - .02 * dpi and b.x1 > L.x0 - .02 * dpi]
        if not cand:
            continue
        top = max(b.y1 for b in cand)
        under = [b for b in cand if b.x0 < L.x1 + .04 * dpi and b.x1 > L.x0 - .02 * dpi]
        if under:
            top = max([top] + [b.y1 + L.height + pad * dpi for b in under])
        if top < L.y1 - 1:
            x, y = t.get_position()
            t.set_position((x, y - (L.y1 - top) / H))


def _boxes(fig, r):
    out = [(t, t.get_window_extent(r)) for t in fig.texts if t.get_visible()]
    out += [(ax, ax.get_tightbbox(r)) for ax in fig.axes if ax.get_visible()]
    out += [(a, a.get_window_extent(r)) for a in list(fig.patches) + list(fig.lines) + list(fig.images)
            + list(fig.artists) + list(fig.legends) if a.get_visible()]
    return [(a, b) for a, b in out if b is not None and b.width > 0 and b.height > 0]


def _movable(a, fig):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle
    return (a in fig.axes or a in fig.texts
            or (isinstance(a, (Line2D, Rectangle)) and a.get_transform() == fig.transFigure))


def _shift(a, fig, dy):
    """Move a figure-level artist up by dy (figure fraction)."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle
    if a in fig.axes:
        p = a.get_position(original=True)
        a.set_position([p.x0, p.y0 + dy, p.width, p.height])
    elif a in fig.texts:
        x, y = a.get_position()
        a.set_position((x, y + dy))
    elif isinstance(a, Line2D) and a.get_transform() == fig.transFigure:
        a.set_ydata([v + dy for v in a.get_ydata()])
    elif isinstance(a, Rectangle) and a.get_transform() == fig.transFigure:
        a.set_y(a.get_y() + dy)
    else:
        return False
    return True


def compact(fig, max_gap=.22, gap=.15):
    """Close empty horizontal bands taller than max_gap in (rows of panels drawn with a title line above them) down to
    gap in, by moving everything below the band up. Returns the total height removed (in)."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    dpi, H = fig.dpi, fig.get_figheight() * fig.dpi
    items = _boxes(fig, r)
    if not items:
        return 0.
    spans = sorted((b.y0, b.y1) for _, b in items)          # display coords, y up
    merged = []
    for y0, y1 in spans:
        if merged and y0 <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], y1)
        else:
            merged.append([y0, y1])
    removed = 0.
    for k in range(len(merged) - 1, 0, -1):                 # from the top band down
        lo_top, hi_bottom = merged[k - 1][1], merged[k][0]   # band between block k-1 (below) and block k (above)
        excess = (hi_bottom - lo_top) - gap * dpi
        if hi_bottom - lo_top <= max_gap * dpi:
            continue
        below = [a for a, b in items if b.y1 <= lo_top + 1]  # everything below the band moves up
        fixed = [type(a).__name__ for a in below if not _movable(a, fig)]
        if fixed:
            print(f'  compact: band at {(H - hi_bottom) / dpi:.2f} in kept (cannot move {", ".join(set(fixed))})',
                  flush=True)
            continue
        for a in below:
            _shift(a, fig, excess / H)
        removed += excess / dpi
    return removed


def save_figure(C, name, out=None, kind='figure', dpi=300, pad=.08):
    """Restyle page C and save it cropped to its content: <out>/<name>.pdf and .png (default out: figures/final/)."""
    out = Path(out or OUT_FINAL)
    out.mkdir(parents=True, exist_ok=True)
    fig = C.fig if hasattr(C, 'fig') else C
    log = {}
    restyle(fig, kind, log)
    for s in log.pop('removed', []):
        print(f'  {name}: removed title "{s}"', flush=True)
    if 'compact' in log:
        print(f'  {name}: {log.pop("compact"):.2f} in of empty rows removed', flush=True)
    for h, ex in sorted(log.items(), key=lambda kv: -len(kv[1])):
        print(f'  {name}: text colour {h} kept ({len(ex)}x, e.g. "{ex[0]}")', flush=True)
    fig.savefig(out / f'{name}.pdf', bbox_inches='tight', pad_inches=pad)
    fig.savefig(out / f'{name}.png', dpi=dpi, bbox_inches='tight', pad_inches=pad)
    plt.close(fig)
    return out / f'{name}.pdf'


def size_mm(pdf):
    """Width and height of a saved figure in mm (from the PDF MediaBox)."""
    import subprocess
    info = subprocess.run(['pdfinfo', str(pdf)], capture_output=True, text=True).stdout
    w, h = re.search(r'Page size:\s+([\d.]+) x ([\d.]+)', info).groups()
    return round(float(w) / 72 * 25.4), round(float(h) / 72 * 25.4)
