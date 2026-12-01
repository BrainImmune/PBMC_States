"""Shared letter-size layout for every figure (US letter, 8.5 x 11 in, portrait).

Rules (2026-11-28, user request: every figure on letter pages):
- Each main figure is ONE letter page. Panels that do not fit move to supplementary figure S<N> (S<N> supplements
  Figure <N>; old S3, the Figure 4 supplement, becomes S4). Supplementary figures may span several letter pages.
- Text at least 5 pt everywhere; long explanatory captions inside figures are dropped (they go to the legends).
- Outputs go to figures/letter/ (the 17.5-in versions in figures/ stay untouched). Since 2026-12-01 the main
  figures go to figures/final/, restyled by journal_style.py (header and panel titles removed, cropped).

usage (in a figure script, after all other imports):
    from figstyle_letter import (LetterCanvas, apply_letter_rc, check_page, save_pages, MARGIN, CONTENT_W, CONTENT_H,
                                 TOP, FS, OUT_LETTER)
    apply_letter_rc()
    C = LetterCanvas(); C.header('Figure 6', 'Genetic effects within cell states'); C.panel(MARGIN, TOP, 'A', 'title')
    problems = check_page(C)      # list of strings; fix until empty
    save_pages([C], 'Figure_6')   # figures/letter/Figure_6.pdf + Figure_6.png
"""
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

from figures import BASE, Canvas, GRAY, NAVY, TEAL  # noqa: E402

PAGE_W, PAGE_H = 8.5, 11.0
MARGIN = 0.45                                       # outer margin (in)
CONTENT_W, CONTENT_H = PAGE_W - 2 * MARGIN, PAGE_H - 2 * MARGIN   # 7.6 x 10.1 in
TOP = MARGIN + 0.42                                 # first panel row, below the header
OUT_LETTER = BASE / 'figures' / 'letter'
MIN_FONT = 5.0
FS = {'header': 9, 'title': 8, 'letter': 10, 'panel': 7, 'text': 6, 'label': 6, 'tick': 5.5, 'small': 5}
LETTER_RC = {'font.family': 'DejaVu Sans', 'pdf.fonttype': 42, 'font.size': 6, 'axes.titlesize': 6.5,
             'axes.labelsize': 6, 'xtick.labelsize': 5.5, 'ytick.labelsize': 5.5, 'legend.fontsize': 5.5,
             'legend.title_fontsize': 5.5, 'axes.linewidth': .5, 'xtick.major.width': .5, 'ytick.major.width': .5,
             'xtick.major.size': 2, 'ytick.major.size': 2, 'xtick.major.pad': 1.5, 'ytick.major.pad': 1.5,
             'axes.labelpad': 2, 'lines.linewidth': .8, 'lines.markersize': 3, 'patch.linewidth': .4,
             'axes.edgecolor': '#5c6f7a'}


def apply_letter_rc():
    """Call after every import: other figure modules set their own rcParams when imported."""
    plt.rcParams.update(LETTER_RC)


class LetterCanvas(Canvas):
    """One portrait letter page; (x, y) in inches from the top-left corner of the page."""

    def __init__(self):
        super().__init__(PAGE_W, PAGE_H)

    def header(self, label, title):
        """'Figure 6' and its title on the first two lines of the content box; panels start at TOP."""
        self.text(MARGIN, MARGIN, label, color=TEAL, weight='bold', fontsize=FS['header'])._role = 'header'
        self.text(MARGIN, MARGIN + .17, title, color=NAVY, weight='bold', fontsize=FS['title'])._role = 'title'

    def panel(self, x, y, letter, title='', size=None):
        self.text(x, y, letter, color=TEAL, weight='bold', fontsize=FS['letter'])._role = 'letter'
        if title:
            self.text(x + .2, y + .025, title, color=NAVY, weight='bold', fontsize=FS['panel'])._role = 'ptitle'


def _texts(fig):
    out = list(fig.texts)
    for ax in fig.axes:
        out += list(ax.texts) + [ax.title, ax._left_title, ax._right_title, ax.xaxis.label, ax.yaxis.label]
        out += [t for t in ax.get_xticklabels() + ax.get_yticklabels()]
        leg = ax.get_legend()
        if leg is not None:
            out += list(leg.get_texts()) + [leg.get_title()]
    for leg in fig.legends:
        out += list(leg.get_texts()) + [leg.get_title()]
    return [t for t in out if t.get_visible() and t.get_text().strip()]


def check_page(C, tol=0.2):
    """Problems on a page: text under MIN_FONT, text or axes beyond the page (tolerance tol inches), and
    overlapping figure-level texts. Returns a list of strings (empty = clean)."""
    fig = C.fig
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    dpi = fig.dpi
    W, H = PAGE_W * dpi, PAGE_H * dpi
    lo, hi = -tol * dpi, tol * dpi
    probs = []
    boxes = []
    for t in _texts(fig):
        bb = t.get_window_extent(r)
        s = t.get_text().replace('\n', ' ')[:40]
        if t.get_fontsize() < MIN_FONT - 1e-6:
            probs.append(f'font {t.get_fontsize():.1f} pt < {MIN_FONT}: "{s}"')
        if bb.x0 < lo or bb.y0 < lo or bb.x1 > W + hi or bb.y1 > H + hi:
            probs.append(f'outside page: "{s}"')
        if t in fig.texts:
            boxes.append((bb, s))
    for ax in fig.axes:
        bb = ax.get_window_extent(r)
        if bb.x0 < lo or bb.y0 < lo or bb.x1 > W + hi or bb.y1 > H + hi:
            probs.append(f'axes outside page at ({bb.x0 / dpi:.2f}, {(H - bb.y1) / dpi:.2f}) in')
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if boxes[i][0].overlaps(boxes[j][0]):
                probs.append(f'overlapping texts: "{boxes[i][1]}" / "{boxes[j][1]}"')
    return probs


MAIN_FIGURES = {f'Figure_{k}' for k in range(1, 8)}


def save_pages(pages, name, dpi=200):
    """Main figures (Figure_1-7): restyled for the journal and saved cropped to figures/final/<name>.{pdf,png}
    (journal_style.py, 2026-12-01). Anything else: letter pages to figures/letter/<name>.pdf (multi-page) and PNGs
    (<name>.png or <name>_p<k>.png); the numbered supplement is built by supp_single_pages.py."""
    if name in MAIN_FIGURES and len(pages) == 1:
        import journal_style
        print('written', journal_style.save_figure(pages[0], name), flush=True)
        return
    OUT_LETTER.mkdir(exist_ok=True)
    with PdfPages(OUT_LETTER / f'{name}.pdf') as pdf:
        for C in pages:
            pdf.savefig(C.fig)
    for k, C in enumerate(pages, 1):
        C.fig.savefig(OUT_LETTER / (f'{name}.png' if len(pages) == 1 else f'{name}_p{k}.png'), dpi=dpi)
    for C in pages:
        plt.close(C.fig)
