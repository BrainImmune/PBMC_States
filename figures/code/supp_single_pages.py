"""One supplementary figure per page (user request 2026-11-30: "sup figures也要编号引用，不要写多少page").

The 35 pages of the multi-page letter supplements (Figure S1-S7, built by the letter_* scripts) are split: the 12 pages
that carry a main claim become single-page Figures S1-S12, numbered in the order the manuscript first cites them, and
the other 23 pages go into multi-page Data files S1-S4, S6 and S7 (user, 2026-11-30: "Trim harder (~12)"); the plasma
atlas becomes Data S5. Panel letters restart at A on every page (a lone letter is dropped). Nothing in the letter_* scripts changes: each builder runs as usual, save_pages is intercepted,
and on every page the header label, the title, the panel letters and any in-figure cross-references are rewritten
before the page is saved on its own.

usage (from figures/code):  python supp_single_pages.py dry      # log headers, letters and cross-references
                             python supp_single_pages.py build    # write figures/final/supp/Figure_S<n>.{pdf,png}
                                                                  #   and figures/final/supp/Data_S<m>.pdf
2026-12-01: pages are restyled by journal_style.py (figures: no header, no panel titles, cropped; Data pages keep a
one-line header "Data S4, page 3 of 10" and their titles). The earlier outputs stay in figures/letter/supp/.
Map old page -> new figure or Data file: NEW and DATA below (also written to letter/supp/supp_map.tsv).
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib  # noqa: E402

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import to_hex  # noqa: E402

import figstyle_letter as FL  # noqa: E402
import journal_style as JS  # noqa: E402
from figures import TEAL  # noqa: E402

MODE = sys.argv[1] if len(sys.argv) > 1 else 'dry'
OUT = JS.OUT_FINAL / 'supp'      # 2026-12-01: journal style (was figures/letter/supp)

# (old figure, page) -> new supplementary figure number (order of first citation in the manuscript).
# User, 2026-11-30: "Trim harder (~12)": only pages that carry a main claim stay as figures; the rest go to Data files.
NEW = {('S1', 1): 1, ('S3', 1): 2, ('S4', 1): 3, ('S4', 3): 4, ('S4', 6): 5, ('S5', 1): 6, ('S5', 2): 7,
       ('S5', 13): 8, ('S5', 14): 9, ('S6', 1): 10, ('S6', 2): 11, ('S7', 1): 12}

# (old figure, page) -> (Data file number, position); the plasma atlas is Data S5 (atlas() below)
DATA = {('S2', 1): (1, 1), ('S2', 2): (1, 2), ('S2', 3): (1, 3),
        ('S3', 2): (2, 1), ('S3', 3): (2, 2), ('S3', 4): (2, 3), ('S3', 5): (2, 4),
        ('S4', 2): (3, 1), ('S4', 4): (3, 2), ('S4', 5): (3, 3),
        ('S5', 3): (4, 1), ('S5', 4): (4, 2), ('S5', 5): (4, 3), ('S5', 6): (4, 4), ('S5', 7): (4, 5),
        ('S5', 8): (4, 6), ('S5', 9): (4, 7), ('S5', 10): (4, 8), ('S5', 11): (4, 9), ('S5', 12): (4, 10),
        ('S5', 15): (6, 1), ('S5', 16): (6, 2),
        ('S6', 3): (7, 1)}
DATA_TITLE = {1: 'Cell states of the other 15 cell types', 2: 'Donor-level state analyses in full',
              3: 'Chromatin of cell states in full', 4: 'State abundance in disease in full',
              5: 'Plasma atlas: every state × assay estimate of every plasma screen',
              6: 'Gene expression within states in full', 7: 'State eQTLs per state and per cell type'}

# new figure titles (None: keep the page's own title)
TITLE = {
    3: 'Carrying cell states to scATAC: checks (related to Figure 4)',
    4: 'State chromatin and the RNA of nearby genes (related to Figure 4)',
    5: 'Donor traits in chromatin within states (related to Figure 4)',
    10: 'Power and replication of state eQTLs, and eGenes compared with host- and disease-associated genes (mGenes)',
    12: 'Colocalization by trait and by eQTL class (related to Figure 7)',
}
# page titles inside Data files: strip the old 'supplement to Figure N, continued' notes
DATA_PAGE_TITLE = {('S4', 2): 'Donor shares of every state, ATAC vs RNA (related to Figure 4)',
                   ('S4', 4): 'Every state against its sibling states (related to Figure 4)',
                   ('S4', 5): 'Every motif in the state peaks (related to Figure 4)'}

# in-figure cross-references: (new figure, old text) -> new text; from the dry run of 2026-11-30
XREF = {(('S5', 3), 'As page 1, panel A,'): 'As Figure S6,',
        (('S5', 4), 'as page 1, panel A;'): 'as Figure S6;',
        (('S6', 2), 'as in I;'): 'as in A;'}

XRE = re.compile(r'\b(page|pages|panel|panels|Figure S\d|Fig\. S\d|continued)\b|\bas in [A-Z]\b|\b[A-Z] and [A-Z]\b')
CAPTURED = []


def capture(pages, name, dpi=200):
    CAPTURED.append((name, list(pages)))


FL.save_pages = capture                        # before any builder is imported


def is_style(t, size, color=None):
    if abs(t.get_fontsize() - size) > .01:
        return False
    return color is None or to_hex(t.get_color()) == to_hex(color)


def rewrite(C, old_fig, k, label, new_title, apply=None):
    """Relabel one page: header -> label, title -> new_title (if given), panel letters restart at A (a lone letter is
    dropped), cross-references per XREF. apply: change the page (default: only in 'build' mode; notebooks pass True)."""
    apply = (MODE == 'build') if apply is None else apply
    texts = FL._texts(C.fig)
    header = [t for t in texts if is_style(t, FL.FS['header'], TEAL) and t.get_text().startswith('Figure')]
    title = [t for t in texts if is_style(t, FL.FS['title']) and t.get_position()[1] != header[0].get_position()[1]] \
        if header else []
    letters = [t for t in texts if is_style(t, FL.FS['letter'], TEAL) and re.fullmatch(r'[A-Z]', t.get_text())]
    order = sorted({t.get_text() for t in letters})
    remap = {old: chr(65 + i) for i, old in enumerate(order)}
    if len(order) == 1:                        # a single panel needs no letter: the page is cited as a whole
        remap = {order[0]: ''}
    xrefs = [t for t in texts if t not in header + title + letters and XRE.search(t.get_text())]
    info = dict(label=label, old=f'{old_fig} p{k}', header=header[0].get_text() if header else None,
                title=title[0].get_text() if title else None, letters=''.join(order),
                new_letters=''.join(remap[o] for o in order), xrefs=[t.get_text() for t in xrefs])
    if apply:
        if len(header) != 1:
            raise SystemExit(f'{old_fig} p{k}: {len(header)} header texts')
        header[0].set_text(label)
        if title and new_title:
            title[0].set_text(new_title)
        info['title'] = new_title or info['title']
        for t in letters:
            t.set_text(remap[t.get_text()])
        for t in xrefs:
            s = t.get_text()
            for (key, a), b in XREF.items():
                if key == (old_fig, k) and a in s:
                    s = s.replace(a, b)
            t.set_text(s)
    return info


def run_builders():
    import letter_fig1
    letter_fig1.main(['S1'])
    import letter_fig2
    letter_fig2.figure_s2()
    import letter_s3
    letter_s3.build_pages()
    import letter_atac
    D = letter_atac.load()
    capture([C for C, _ in letter_atac.s4_pages(D)], 'Figure_S4')
    import letter_disease
    capture(letter_disease.figure_s4_pages(letter_disease.load()), 'Figure_S5')
    import letter_s6
    letter_s6.main()
    import letter_fig7
    C, _ = letter_fig7.figure_s7(letter_fig7.load())
    capture([C], 'Figure_S7')


def main():
    run_builders()
    OUT.mkdir(exist_ok=True)
    rows, data_pages = [], {}
    n_data = {m: sum(1 for v in DATA.values() if v[0] == m) for m in {v[0] for v in DATA.values()}}
    for name, pages in CAPTURED:
        old_fig = name.replace('Figure_', '')
        for k, C in enumerate(pages, 1):
            key = (old_fig, k)
            if key in NEW:
                n = NEW[key]
                info = rewrite(C, old_fig, k, f'Figure S{n}', TITLE.get(n))
                if MODE == 'build':
                    probs = FL.check_page(C)
                    if probs:
                        print('   check_page:', probs, flush=True)
                    JS.save_figure(C, f'Figure_S{n}', OUT)
                plt.close(C.fig)
            else:
                m, pos = DATA[key]
                info = rewrite(C, old_fig, k, f'Data S{m}, page {pos} of {n_data[m]}', DATA_PAGE_TITLE.get(key))
                data_pages.setdefault(m, []).append((pos, C))
            rows.append(info)
            print(info, flush=True)
    if MODE == 'build':
        for m, pages in data_pages.items():
            save_data(m, [C for _, C in sorted(pages, key=lambda x: x[0])])
        with open(OUT / 'supp_map.tsv', 'w') as f:
            f.write('new\told_figure_page\told_letters\tnew_letters\ttitle\n')
            for r in rows:
                f.write(f'{r["label"]}\t{r["old"]}\t{r["letters"]}\t{r["new_letters"]}\t{r["title"]}\n')
        atlas()
    else:
        for m, pages in data_pages.items():
            for _, C in pages:
                plt.close(C.fig)
    assert sorted(NEW.values()) == list(range(1, 13)) and len(rows) == 35, len(rows)


def atlas():
    """The 43-page plasma atlas as Data S5 (header 'Figure S5 · plasma atlas · k/43' -> 'Data S5 · k/43')."""
    orig = FL.LetterCanvas.header

    def header(self, label, title):
        k, n = label.rsplit(' · ', 1)[1].split('/')
        return orig(self, f'Data S5, page {k} of {n}', title)
    FL.LetterCanvas.header = header
    import letter_s4_atlas as A
    A.OUT_LETTER = OUT
    A.FINISH = lambda fig: JS.restyle(fig, 'data')
    A.build_atlas()
    FL.LetterCanvas.header = orig
    (OUT / 'Figure_S5_plasma_atlas.pdf').rename(OUT / 'Data_S5.pdf')
    print('Data S5 (plasma atlas) written', flush=True)


# ------------------------------------------------------------------------------------------------ one page at a time
# Used by the notebooks in figures/notebooks/ (2026-12-01): each notebook draws only the pages it needs, with the same
# builders as main().
_DATA = {}


def _data(old_fig):
    """Inputs of an old multi-page supplement, loaded once per session."""
    if old_fig not in _DATA:
        if old_fig == 'S3':
            import letter_s3
            _DATA[old_fig] = letter_s3.load()
        elif old_fig == 'S4':
            import letter_atac
            _DATA[old_fig] = letter_atac.load()
        elif old_fig == 'S5':
            import letter_disease
            _DATA[old_fig] = letter_disease.load()
        elif old_fig == 'S6':
            import pandas as pd
            import letter_s6
            _DATA[old_fig] = (letter_s6.load(), pd.read_table(letter_s6.EQ / 'sharing.tsv'),
                              pd.read_table(letter_s6.EQ / 'onek1k.tsv'))
        elif old_fig == 'S7':
            import letter_fig7
            _DATA[old_fig] = letter_fig7.load()
    return _DATA[old_fig]


def pages(old_fig, ks):
    """Draw pages ks (1-based) of the old multi-page supplement old_fig ('S1'-'S7'); returns their LetterCanvases."""
    ks = list(ks)
    if old_fig == 'S1':
        import letter_fig1
        from figures import Group
        assert ks == [1]
        return [letter_fig1.figure_s1(Group('CD8_memory'), Group('CD4_TCM'))[0]]
    if old_fig in ('S2', 'S4'):                    # these builders draw every page at once
        if old_fig == 'S2':
            import letter_fig2
            n = len(CAPTURED)
            letter_fig2.figure_s2()                # its save_pages call is captured
            every = CAPTURED.pop(n)[1]
        else:
            import letter_atac
            every = [C for C, _ in letter_atac.s4_pages(_data('S4'))]
        for j, C in enumerate(every, 1):
            if j not in ks:
                plt.close(C.fig)
        return [every[k - 1] for k in ks]
    if old_fig == 'S3':
        import letter_s3
        return [letter_s3.MAKERS[k - 1](k, _data('S3')) for k in ks]
    if old_fig == 'S5':
        import letter_disease as LD
        import letter_s4
        old = letter_s4.N_PAGES                   # page numbering as in letter_disease.figure_s4_pages
        letter_s4.N_PAGES = LD.N_PAGES
        try:
            return [LD.MAKERS[k - 1](k, _data('S5')) for k in ks]
        finally:
            letter_s4.N_PAGES = old
    if old_fig == 'S6':
        import letter_s6
        data, sh, ok = _data('S6')
        out = []
        for k in ks:
            C = FL.LetterCanvas()
            if k == 1:
                letter_s6.page1(C, data, sh, ok)
            else:
                (letter_s6.page2, letter_s6.page3)[k - 2](C, data)
            out.append(C)
        return out
    if old_fig == 'S7':
        import letter_fig7
        assert ks == [1]
        return [letter_fig7.figure_s7(_data('S7'))[0]]
    raise KeyError(old_fig)


def source(n):
    """(old figure, page) that becomes Figure S<n>."""
    return next(key for key, v in NEW.items() if v == n)


def data_source(m):
    """[(old figure, page), ...] of Data S<m>, in page order."""
    return [key for key, _ in sorted(((key, v[1]) for key, v in DATA.items() if v[0] == m), key=lambda x: x[1])]


def save_data(m, canvases):
    """Restyle Data pages and write figures/final/supp/Data_S<m>.pdf (letter pages, in the given order)."""
    from matplotlib.backends.backend_pdf import PdfPages
    OUT.mkdir(parents=True, exist_ok=True)
    with PdfPages(OUT / f'Data_S{m}.pdf') as pdf:
        for C in canvases:
            JS.restyle(C.fig, 'data')
            pdf.savefig(C.fig)
            plt.close(C.fig)
    return OUT / f'Data_S{m}.pdf'


if __name__ == '__main__':
    main()
