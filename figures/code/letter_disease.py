"""Figure 5 and Figure S5 on US-letter pages: cell states in disease, abundance and gene expression within states.

2026-11-29 (approved by the user): the old Figure 4 (state abundance in disease) and Figure 5 (gene expression within
states) are merged into this one main Figure 5, with everything else in one Figure S5; the later figures moved up by one
(eQTL: letter_fig6.py -> Figure 5 / letter_s6.py -> Figure S5; colocalization: letter_fig7.py -> Figure 6 and S6).
This is the only script that writes Figure_5 and Figure_S5; letter_fig4.py, letter_fig5.py and letter_s4.py only provide
the panels and page makers (their __main__ blocks print a note).

usage: letter_disease.py [5] [S5]        (default: both; run from figures/code/)

Outputs: figures/letter/Figure_5.{pdf,png}; figures/letter/Figure_S5.pdf and Figure_S5_p<k>.png (k = 1..16).
The plasma atlas figures/letter/Figure_S5_plasma_atlas.pdf is made by letter_s4_atlas.py and left as it is.

Figure 5 (one page; figure4(d, d['R'])): A disease effects on state abundance, the interpretable states with >= 1
association (within-study or combined BH q < 0.05; letter_fig4.panel_a, old 4A) · B genes that change within each state
(letter_fig5.panel_overview, old 5A) · C state genes against sibling states and all cells (letter_fig5.panel_state_specific
without the forest examples, old 5C) · D state effects vs cell-type effects (letter_fig5.panel_state_vs_celltype, old 5D).
Figure S5 (pages 'Figure S5 · k/16'; panel letters restart on each page; MAKERS[k - 1](k, d) draws page k):
   1  p_states            all 65 interpretable states with the SCGT00 re-test (old 4A)
   2  p_similarity        disease similarity and diagnosis prediction (old 4B, 4C)
   3-12  letter_s4.MAKERS the pages of the retired 10-page Figure S5, in order (old S4 page k -> page k + 2)
  13  p_controls          sex-chromosome and interferon controls (old 5B) and the two forest examples (from old 5C)
  14  p_replication       replication and functions of state-specific genes (old S5 page 1)
  15  p_sharing           sharing, abundance, examples and the SCGT00 artefact (old S5 page 2)
  16  p_pathways          pathways that change within each state (old S5 page 3)
In-figure references use this numbering (letter_s4: 'page 1, panel A' = page 1 here).
Panel code is imported from letter_fig4, letter_s4 and letter_fig5; the keywords used here (panel_a letter/title/
keys_right, panel_b/panel_c letter, panel_state_specific examples, panel_state_vs_celltype s/rh, panel_pathways rh)
default to the drawing of the retired figures.
"""
# renumbered 2026-11-29 (scATAC = Figure 4)
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import letter_fig4 as f4  # noqa: E402
import letter_s4 as s4  # noqa: E402
import letter_fig5 as f5  # noqa: E402
from figures import GRAY  # noqa: E402
from figure3 import FEATURES  # noqa: E402
from figstyle_letter import MARGIN, PAGE_H, TOP, LetterCanvas, _texts, apply_letter_rc, check_page, save_pages  # noqa: E402

apply_letter_rc()
X0, W = MARGIN, f5.W
GAP = .16                 # between the panel rows of the combined Figure 5


def content_bottom(C):
    """Lowest drawn text or axes on a page (in from the top), measured with the page's renderer; panel functions return
    a y with spacing for the next panel, which can lie below the drawn content."""
    fig = C.fig
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    y0 = min([t.get_window_extent(r).y0 for t in _texts(fig)] +
             [ax.get_tightbbox(r).y0 for ax in fig.axes if ax.axison] +
             [ax.get_window_extent(r).y0 for ax in fig.axes if not ax.axison and ax.get_legend() is None])
    return PAGE_H - y0 / fig.dpi


# ------------------------------------------------------------------------------------------------ Figure 5
def associated_states(d):
    """Interpretable states with >= 1 disease association: within-study BH q < 0.05 (any study) or combined q < 0.05."""
    prim, comb = d['prim'], d['comb']
    hit = set(prim[prim.reason.eq('estimated') & prim.q.lt(.05)].feature) | set(comb[comb.q.lt(.05)].feature)
    return [f for f in FEATURES if f in hit]


def figure4(d, R):
    C = LetterCanvas()
    C.header('Figure 5', 'Cell states in disease: abundance and gene expression within states')
    ya = f4.panel_a(C, X0, TOP, d['prim'], d['comb'], d['scgt'], feats=associated_states(d), rh=.088, cw=.15,
                    letter='A', title='Which states change with disease?', keys_right=True)
    yb = f5.panel_overview(C, X0, ya + GAP, R, letter='B')
    yc = f5.panel_state_specific(C, X0, yb + GAP, R, letter='C', examples=False)
    yd = f5.panel_state_vs_celltype(C, X0, yc + GAP, R, letter='D', s=1.55, rh=.21)
    return C, yd


# ------------------------------------------------------------------------------------------------ Figure S5
def page(k, title):
    return s4.page(k, title, fig='S5', n=N_PAGES)


def p_states(k, d):
    """Page 1 (old Figure 4A): all 65 interpretable states, and the SCGT00 hits re-tested against the other SCGT00
    diseases."""
    C = page(k, 'Disease effects on all 65 interpretable states')
    ya = f4.panel_a(C, MARGIN, TOP, d['prim'], d['comb'], d['scgt'])
    f4.panel_scgt(C, MARGIN, ya + .12, d['prim'], d['scgt'])
    return C


def p_similarity(k, d):
    """Page 2: old Figure 4B and 4C side by side."""
    C = page(k, 'Disease similarity and diagnosis prediction')
    f4.panel_b(C, MARGIN, TOP, d['prof'], s=3.3, letter='A')
    f4.panel_c(C, MARGIN + 4.35, TOP, d['perf'], d['tf'], letter='B')
    return C


def panel_forest_examples(C, x, y, R, letter='B', w=2.3, rh=.3, step=3.6):
    """The two forest examples of the old Figure 5C: a state against its sibling states (all cells not shown)."""
    C.panel(x, y, letter, 'Associations specific to one state, against its sibling states')
    y0 = y + .5
    hmax = 0
    for k, (feat, factor, gene) in enumerate(f5.pick_examples(R)[:2]):
        hmax = max(hmax, f5.forest_example(C, x + .4 + k * step, y0, R, feat, factor, gene, w=w, rh=rh))
    ly = y0 + hmax + .42
    f5.dot_key(C, x + .25, ly, GRAY, 'q < 0.05')
    f5.dot_key(C, x + .9, ly, GRAY, 'q ≥ 0.05', filled=False)
    C.text(x + 1.56, ly + .05, 'bold: the state; others: its sibling states', fontsize=f5.SM, color=GRAY, va='center')
    return ly + .25


def p_controls(k, d):
    """Page 13: old Figure 5B and the two forest examples of old 5C."""
    C = page(k, 'Known sex-chromosome and interferon genes, and state-specific examples')
    y = f5.panel_controls(C, X0, TOP, d['R'], letter='A')
    panel_forest_examples(C, X0, y + f5.GAP, d['R'], letter='B')
    return C


def p_replication(k, d):
    """Page 14: old Figure S5 page 1."""
    C = page(k, 'Replication and functions of state-specific genes')
    y = f5.panel_replication(C, X0, TOP, d['R'], letter='A')
    f5.panel_class_ora(C, X0, y + f5.GAP, letter='B')
    return C


def p_sharing(k, d):
    """Page 15: old Figure S5 page 2."""
    C = page(k, 'Sharing, abundance, examples and the SCGT00 shared-control artefact')
    R = d['R']
    half = (W - .35) / 2
    ya = f5.panel_sharing(C, X0, TOP, R, half, letter='A')
    yb = f5.panel_abundance(C, X0 + half + .35, TOP, R, half, letter='B')
    y = f5.panel_examples(C, X0, max(ya, yb) + f5.GAP, R, letter='C')
    f5.panel_scgt(C, X0, y + f5.GAP, R, letter='D')
    return C


def p_pathways(k, d):
    """Page 16: old Figure S5 page 3."""
    C = page(k, 'Pathways that change within each state')
    f5.panel_pathways(C, X0, TOP, d['R'], letter='A', rh=.12)
    return C


MAKERS = [p_states, p_similarity] + list(s4.MAKERS) + [p_controls, p_replication, p_sharing, p_pathways]
N_PAGES = len(MAKERS)


def figure_s4_pages(d):
    """All pages of the combined Figure S5. The letter_s4 page makers number their pages 'k/letter_s4.N_PAGES', so that
    count is set to this figure's for the duration of the build and restored afterwards."""
    old = s4.N_PAGES
    s4.N_PAGES = N_PAGES
    try:
        return [make(k, d) for k, make in enumerate(MAKERS, 1)]
    finally:
        s4.N_PAGES = old


def load():
    d = s4.load()          # every input of letter_fig4.load() and more
    d['R'] = f5.Results()
    return d


def main(which):
    d = load()
    clean = True
    if '5' in which:
        C, _ = figure4(d, d['R'])
        probs = check_page(C)
        clean &= not probs
        print(f'Figure 5: drawn content ends at {content_bottom(C):.2f} in (limit {MARGIN + 10.1:.2f}); '
              f'check_page {probs or "clean"}', flush=True)
        save_pages([C], 'Figure_5')
        print('Figure 5 (letter) written', flush=True)
    if 'S5' in which:
        pages = figure_s4_pages(d)
        for k, P in enumerate(pages, 1):
            probs = check_page(P)
            clean &= not probs
            print(f'Figure S5 p{k}/{len(pages)}: drawn content ends at {content_bottom(P):.2f} in; '
                  f'check_page {probs or "clean"}', flush=True)
        save_pages(pages, 'Figure_S5')
        print(f'Figure S5 (letter) written: {len(pages)} pages', flush=True)
    print('all pages clean' if clean else 'PROBLEMS: see above', flush=True)


if __name__ == '__main__':
    main(set(sys.argv[1:]) or {'5', 'S5'})
