"""Every figure in one PDF (2026-11-29, user request: "把所有的图整理成一个pdf"; 2026-12-01: journal-style figures).

usage: make_figures_book.py
Output: figures/final/Figures_complete.pdf
  page 1        contents (figure, title, page number)
  pages 2-8     Figures 1-7
  then          Figures S1-S12 (one page each), then Data S1-S7 (Data S5 is the 43-page plasma atlas)
The pages are the files in figures/final/ (main) and figures/final/supp/ (supplement) unchanged: figures keep their own
size (cropped to the content), Data pages are letter pages. Ghostscript merges them with lossless image settings (no
downsampling, Flate only) and adds one bookmark per figure. Titles come from the manuscript legends
(build_figure_notebooks.TITLES), since the figures no longer carry a title.
The letter-page version of 2026-11-30 is figures/letter/Figures_complete.pdf.
"""
import subprocess
import tempfile
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

import journal_style as JS  # noqa: E402
from build_figure_notebooks import TITLES  # noqa: E402
from figstyle_letter import MARGIN, PAGE_H, PAGE_W  # noqa: E402

PAPER = 'Cell-state resolution of human immune cells reveals disease and genetic effects missed at the cell-type level'
PARTS = ([(f'Figure {k}', f'Figure_{k}') for k in range(1, 8)]
         + [(f'Figure S{k}', f'supp/Figure_S{k}') for k in range(1, 13)]
         + [(f'Data S{k}', f'supp/Data_S{k}') for k in range(1, 8)])
OUT = JS.OUT_FINAL / 'Figures_complete.pdf'
INK, SOFT = JS.INK, JS.SOFT


def n_pages(pdf):
    info = subprocess.run(['pdfinfo', str(pdf)], capture_output=True, text=True, check=True).stdout
    return int(next(ln.split()[-1] for ln in info.splitlines() if ln.startswith('Pages:')))


def contents_page(rows, path, atlas):
    JS._fonts()
    fig = plt.figure(figsize=(PAGE_W, PAGE_H), facecolor='white')

    def text(x, y, s, **kw):
        kw.setdefault('va', 'top')
        kw.setdefault('color', INK)
        return fig.text(x / PAGE_W, 1 - y / PAGE_H, s, **kw)
    text(MARGIN, MARGIN, 'Figures', weight='bold', fontsize=11)
    text(MARGIN, MARGIN + .26, PAPER, fontsize=8)
    xl, xt, xp = MARGIN, MARGIN + 1.0, PAGE_W - MARGIN
    y = MARGIN + .62
    text(xl, y, 'figure', color=SOFT, fontsize=6)
    text(xt, y, 'title', color=SOFT, fontsize=6)
    text(xp, y, 'page', color=SOFT, fontsize=6, ha='right')
    y += .2
    for label, title, page in rows:
        lines = textwrap.wrap(title, 120) or ['']
        y += .07
        text(xl, y, label, weight='bold', fontsize=6.5)
        text(xt, y, '\n'.join(lines), fontsize=6.5, linespacing=1.15)
        text(xp, y, str(page), fontsize=6.5, ha='right')
        y += .15 * len(lines) + .04
    text(xl, PAGE_H - MARGIN - .12, f'The plasma atlas (pages {atlas[0]}–{atlas[1]}) is optional for printing. '
         'Bookmarks in this PDF jump to each figure.', color=SOFT, fontsize=6)
    fig.savefig(path)
    plt.close(fig)
    return y


def pdfmark_string(s):
    return '<FEFF' + s.encode('utf-16-be').hex().upper() + '>'


def main():
    files = [(label, JS.OUT_FINAL / f'{stem}.pdf') for label, stem in PARTS]
    rows, marks, page = [], [], 2
    for label, pdf in files:
        n = n_pages(pdf)
        title = TITLES[label.replace(' ', '_')]
        marks.append((f'{label} · {title}', page))
        if label.startswith('Data S'):
            rows.append((label, f'{title} ({n} page{"s" if n > 1 else ""})', f'{page}–{page + n - 1}' if n > 1 else page))
            if label == 'Data S5':
                atlas = (page, page + n - 1)
        else:
            rows.append((label, title, page))
        page += n
    total = page - 1
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        bottom = contents_page(rows, tmp / 'contents.pdf', atlas)
        print(f'contents page: table ends at {bottom:.2f} in (limit {PAGE_H - MARGIN - .2:.2f})', flush=True)
        with open(tmp / 'marks.ps', 'w') as fh:
            fh.write(f'[/Title {pdfmark_string("Figures · " + PAPER)} /DOCINFO pdfmark\n')
            fh.write(f'[/Title {pdfmark_string("Contents")} /Page 1 /OUT pdfmark\n')
            for t, p in marks:
                fh.write(f'[/Title {pdfmark_string(t)} /Page {p} /OUT pdfmark\n')
        tmp_out = OUT.with_suffix('.pdf.tmp')
        cmd = ['gs', '-q', '-dBATCH', '-dNOPAUSE', '-dSAFER', '-sDEVICE=pdfwrite', '-dCompatibilityLevel=1.6',
               '-dAutoRotatePages=/None', '-dEmbedAllFonts=true', '-dSubsetFonts=true',
               '-dDownsampleColorImages=false', '-dDownsampleGrayImages=false', '-dDownsampleMonoImages=false',
               '-dAutoFilterColorImages=false', '-dAutoFilterGrayImages=false',
               '-dColorImageFilter=/FlateEncode', '-dGrayImageFilter=/FlateEncode',
               f'-sOutputFile={tmp_out}', str(tmp / 'contents.pdf')] + [str(p) for _, p in files] + [str(tmp / 'marks.ps')]
        subprocess.run(cmd, check=True)
    got = n_pages(tmp_out)
    assert got == total, (got, total)
    tmp_out.replace(OUT)
    print(f'{OUT}: {total} pages ({len(marks)} figures + contents)', flush=True)


if __name__ == '__main__':
    main()
