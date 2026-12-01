"""Write the figure notebooks: one notebook per figure file, all in figures/notebooks/ (2026-12-01, user request:
"organize the figure codes (jupyter notebooks), in one folder").

usage: build_figure_notebooks.py            (run from figures/code/; rewrites every notebook)

Each notebook draws one figure and writes it to figures/final/ (main figures) or figures/final/supp/ (Figures S1-S12,
Data S1-S7), restyled by journal_style.py. The drawing functions stay in figures/code/ (one module per figure), so the
notebooks and the command-line builders give identical files:
- Figures 1-7: one cell per panel, with the call and position used on the page.
- Figures S1-S12: draw the source page, renumber its panel letters (supp_single_pages.rewrite), save.
- Data S1-S7: draw the pages, renumber, save as one multi-page PDF (Data S5: the plasma atlas).
Run all: bash figures/notebooks/run_all.sh  (kernel: mousemodels)
"""
import textwrap
from pathlib import Path

import nbformat as nbf

CODE = Path(__file__).resolve().parent
OUT = CODE.parent / 'notebooks'

TITLES = {
    'Figure_1': 'Defining and validating cell states in memory CD8 T cells',
    'Figure_2': 'Cell states across 18 blood cell types',
    'Figure_3': 'Which cell states behave as donor traits',
    'Figure_4': 'Cell states have their own chromatin, and donor effects on chromatin that the cell type misses',
    'Figure_5': 'Cell states in disease: abundance and gene expression within states',
    'Figure_6': 'Cell-state resolution reveals genetic effects missed at the cell-type level',
    'Figure_7': 'State-level eQTLs, disease GWAS and the regulatory layers above expression',
    'Figure_S1': 'Memory CD8 T cell states: cohort, a second cell type and consistency across donors',
    'Figure_S2': 'State abundance changes with age, sex and CMV',
    'Figure_S3': 'Carrying cell states to scATAC: checks',
    'Figure_S4': 'State chromatin and the RNA of nearby genes',
    'Figure_S5': 'Donor traits in chromatin within states',
    'Figure_S6': 'Disease effects on the abundance of all 65 interpretable states',
    'Figure_S7': 'Similarity between diseases and prediction of disease',
    'Figure_S8': 'Known sex-chromosome and interferon genes, and state-specific examples',
    'Figure_S9': 'Replication and functions of within-state expression changes',
    'Figure_S10': 'Power and replication of state eQTLs, and eGenes compared with host- and disease-associated genes',
    'Figure_S11': 'Functions of eGenes and mGenes, and their links to disease GWAS',
    'Figure_S12': 'Colocalization by trait and by eQTL class',
    'Data_S1': 'Cell states of the other 15 cell types',
    'Data_S2': 'Donor-level state analyses in full',
    'Data_S3': 'Chromatin of cell states in full',
    'Data_S4': 'State abundance in disease in full',
    'Data_S5': 'Plasma atlas',
    'Data_S6': 'Gene expression within states in full',
    'Data_S7': 'State eQTLs per state and per cell type',
}

SETUP = """
import sys
from pathlib import Path

import IPython.core.pylabtools as _pt
if not hasattr(_pt, 'backend2gui'):     # matplotlib 3.8 in this environment still looks for it; IPython 9 removed it
    _pt.backend2gui = {}

sys.path.insert(0, str(Path('../code').resolve()))   # drawing functions: figures/code/
from IPython.display import Image, display
import journal_style as js                           # journal look; writes figures/final/
"""


def md(s):
    return nbf.v4.new_markdown_cell(textwrap.dedent(s).strip())


def code(s):
    return nbf.v4.new_code_cell(textwrap.dedent(s).strip())


def show(path_expr):
    return f"display(Image(filename=str({path_expr}.with_suffix('.png')), width=900))"


# ------------------------------------------------------------------------------------------------ main figures
# (module, imports, data cell, [(letter, what, code)]); the calls and positions are those of the page functions
MAIN = {
    'Figure_1': ('letter_fig1', """
        from figures import Group
        from letter_fig1 import (X0, X1, Y1, TOP, LetterCanvas, panel_populations, panel_schematic, panel_qc,
                                 cells_vs_nodes, panel_heldout, panel_markers)""",
                 "G = Group('CD8_memory')        # memory CD8 T: states, nodes, markers, held-out validation", [
        ('A', 'the 18 cell types', 'panel_populations(C, X0, TOP, 2.5, 2.3)'),
        ('B', 'from donor × cluster nodes to validated states (schematic)',
         'panel_schematic(C, X0 + 2.75, TOP, X1 - X0 - 2.75, 1.27)'),
        ('C', 'node quality control', 'panel_qc(C, G, X0 + 2.75, TOP + 1.4, X1 - X0 - 2.75, .9)'),
        ('D', 'single cells against donor × cluster nodes', """
            y = TOP + 2.48
            cells_vs_nodes(C, G, X0, y, 'D', 'States overlap among single cells but separate among donor × cluster nodes')"""),
        ('E', 'held-out study validation', """
            y += 2.6
            panel_heldout(C, G, X0, y)"""),
        ('F', 'markers and pathways, with donor support', """
            y += 1.86
            panel_markers(C, G, X0, y, Y1 - y)"""),
    ]),
    'Figure_2': ('letter_fig2', """
        from figures import Group
        from letter_fig2 import (MARGIN, TOP, MAIN_ROWS, LetterCanvas, summary_letter, row_headers, population_row,
                                 row_legend)""",
                 "groups = {g: Group(g) for g in MAIN_ROWS}      # rows B-D: CD4 TCM, memory B, CD14 monocytes", [
        ('A', 'state evidence across the 18 cell types', """
            C.panel(MARGIN, TOP, 'A', 'State evidence across 18 cell types')
            y = summary_letter(C, TOP) + .16"""),
        ('', 'column headers of rows B-D', """
            row_headers(C, y)
            y += .2
            rh = 1.9                                      # row height (in)"""),
        ('B', 'CD4 TCM', """
            population_row(C, y, groups['CD4_TCM'], 'B', rh)
            y += rh"""),
        ('C', 'memory B', """
            population_row(C, y, groups['B_memory'], 'C', rh)
            y += rh"""),
        ('D', 'CD14 monocytes', """
            population_row(C, y, groups['CD14_Mono'], 'D', rh)
            y += rh"""),
        ('', 'key shared by rows B-D', 'row_legend(C, y + .02)'),
    ]),
    'Figure_3': ('letter_fig3', """
        import pandas as pd
        from letter_fig3 import (RES, XR, RIGHT, MARGIN, TOP, LetterCanvas, load_draws, load_donors, panel_atlas,
                                 panel_clusters, panel_year, panel_cmv, panel_age, panel_day7)""", """
        stab = pd.read_table(RES / 'stability.tsv')
        day7 = pd.read_table(RES / 'day7_change.tsv')
        host = pd.read_table(RES / 'host_effects.tsv')
        comb = pd.read_table(RES / 'host_combined.tsv')
        clu = pd.read_table(RES / 'cluster_stability.tsv')
        draws = load_draws()
        donors = load_donors()""", [
        ('A', 'each state as a donor trait', 'ya = panel_atlas(C, MARGIN, TOP, stab, day7, host, comb)'),
        ('B', 'state against cluster stability', """
            xr, wr = XR, RIGHT - XR
            yb = panel_clusters(C, xr, TOP, wr, stab, clu)"""),
        ('C', 'the same donors one year apart', 'panel_year(C, xr, yb + .42, wr, stab, draws)'),
        ('D', 'CMV', """
            yl = max(ya, 7.72) + .12
            h = 10.55 - .24 - (yl + .45)
            panel_cmv(C, MARGIN, yl, h, donors, host)"""),
        ('E', 'age', 'panel_age(C, 3.2, yl, xr - .3 - 3.2, h, donors, comb)'),
        ('F', 'day 7 after vaccination', 'panel_day7(C, xr, yl, wr, h, day7)'),
    ]),
    'Figure_4': ('letter_atac', """
        from letter_atac import (MARGIN, TOP, LetterCanvas, load, p_state_peaks, p_state_motifs, p_tracks, p_traits,
                                 p_trait_motifs)""", 'D = load()', [
        ('A', 'peaks that differ from the sibling states', 'ya, geom = p_state_peaks(C, MARGIN, TOP, D)'),
        ('B', 'motif families in those peaks', 'yb = p_state_motifs(C, MARGIN, ya, D, geom)'),
        ('C', 'state-specific loci', 'yc = p_tracks(C, MARGIN, yb + .02, D)'),
        ('D', 'age and sex peaks within states', 'yd, geom2 = p_traits(C, MARGIN, yc + .02, D)'),
        ('E', 'motif families in the age and sex peaks', 'ye = p_trait_motifs(C, MARGIN, yd + .02, D, geom2)'),
    ]),
    'Figure_5': ('letter_disease', """
        from letter_disease import X0, GAP, TOP, LetterCanvas, load, associated_states, f4, f5""", """
        d = load()
        R = d['R']""", [
        ('A', 'states whose abundance changes with disease', """
            ya = f4.panel_a(C, X0, TOP, d['prim'], d['comb'], d['scgt'], feats=associated_states(d), rh=.088, cw=.15,
                            letter='A', title='Which states change with disease?', keys_right=True)"""),
        ('B', 'genes that change within each state', "yb = f5.panel_overview(C, X0, ya + GAP, R, letter='B')"),
        ('C', 'state genes against sibling states and all cells',
         "yc = f5.panel_state_specific(C, X0, yb + GAP, R, letter='C', examples=False)"),
        ('D', 'state effects against cell-type effects',
         "yd = f5.panel_state_vs_celltype(C, X0, yc + GAP, R, letter='D', s=1.55, rh=.21)"),
    ]),
    'Figure_6': ('letter_fig6', """
        import pandas as pd
        from letter_fig6 import (RES, EM, X0, TOP, LetterCanvas, panel_power, panel_sharing, panel_two_refs,
                                 panel_not_seen, panel_differential, panel_examples)""", """
        summ = pd.read_table(RES / 'summary.tsv')
        eg = pd.read_table(RES / 'egenes.tsv.gz')
        dl = pd.read_table(RES / 'differential.tsv.gz')
        sl = pd.read_table(RES / 'state_leads.tsv.gz')
        ctx = pd.read_table(EM / 'context_state.tsv')
        ec = pd.read_table(EM / 'egene_classes_state.tsv')
        pairs = pd.read_table(EM / 'egene_pairs_state.tsv')""", [
        ('A', 'eGenes against genotyped donors', "ya = panel_power(C, X0, TOP, summ, 'A')"),
        ('B', 'eGenes not seen in a sibling state or in all cells', "yb = panel_sharing(C, X0 + 2.3, TOP, pairs, 'B')"),
        ('C', 'eGenes against sibling states and all cells', """
            y = max(ya, yb) + .12
            yc = panel_two_refs(C, X0, y, ec, eg, 'C')"""),
        ('D', 'state genes not seen in siblings or all cells', "yd = panel_not_seen(C, X0 + 3.95, y, ctx, 'D')"),
        ('E', 'differential eQTLs', """
            y = max(yc, yd) + .12
            y = panel_differential(C, X0, y, dl, summ, 'E') + .12"""),
        ('F', 'examples by genotype', "y = panel_examples(C, X0, y, dl, sl, 'F')"),
    ]),
    'Figure_7': ('letter_fig7', """
        from letter_fig7 import MARGIN, TOP, LetterCanvas, load, p_groups, p_scatter, p_dots, p_calibration, p_examples""",
                 'D = load()', [
        ('A', 'GWAS colocalizations in states and in all cells', "ya = p_groups(C, MARGIN, TOP, D['pairs'])"),
        ('B', 'a state against its siblings and all cells', "yb = p_scatter(C, 4.4, TOP, D['pairs'])"),
        ('C', 'state-specific colocalizations', """
            y2 = max(ya, yb) + .12
            yc = p_dots(C, MARGIN, y2, D['ss'], D['su'])"""),
        ('D', 'how often a state colocalizes alone', "yd = p_calibration(C, 5.45, y2, D['cal'], D['su'])"),
        ('E', 'three loci', """
            y3 = max(yc, yd) + .12
            ye = p_examples(C, MARGIN, y3, D['idx'], D['su'])"""),
    ]),
}


def main_notebook(name):
    module, imports, load, panels = MAIN[name]
    label = name.replace('_', ' ')
    cells = [md(f"""
        # {label} | {TITLES[name]}

        Draws {label} panel by panel and writes `figures/final/{name}.pdf` (vector) and `.png` (300 dpi).
        The drawing functions are in `figures/code/{module}.py`; each cell below calls one panel at its place on the
        page (positions in inches from the top-left corner). Run the cells from top to bottom: later panels are placed
        below the ones above them. The last cell applies the journal style (`figures/code/journal_style.py`: no titles
        on the figure, black text, Arial-metric font, panel letters moved to their panels) and saves."""),
             code(SETUP), code(imports), md('## Data'), code(load), md('## Panels'),
             code('C = LetterCanvas()      # the page; panels are added to it')]
    for letter, what, call in panels:
        head = f'# {letter}: {what}' if letter else f'# {what}'
        cells.append(code(head + '\n' + textwrap.dedent(call).strip()))
    cells += [md('## Save'), code(f"""
        pdf = js.save_figure(C, '{name}')
        print(pdf, js.size_mm(pdf), 'mm')
        {show('pdf')}""")]
    return cells


def supp_notebook(name):
    n = int(name.split('S')[1])
    return [md(f"""
        # Figure S{n} | {TITLES[name]}

        Draws Figure S{n} and writes `figures/final/supp/Figure_S{n}.pdf` and `.png`. The page is drawn by the
        supplementary page functions in `figures/code/` (`supp_single_pages.pages` names the function for each page);
        its panel letters are then renumbered from A, and the journal style is applied when it is saved."""),
            code(SETUP), code("""
        import supp_single_pages as SP                     # page functions, numbering and titles of the supplement"""),
            md('## Draw'), code(f"""
        old_fig, k = SP.source({n})                         # the page of the earlier multi-page supplement
        print('drawn from', old_fig, 'page', k)
        C = SP.pages(old_fig, [k])[0]"""),
            md('## Renumber panel letters and cross-references'), code(f"""
        info = SP.rewrite(C, old_fig, k, 'Figure S{n}', SP.TITLE.get({n}), apply=True)
        print(info['letters'], '->', info['new_letters'] or '(single panel, no letter)')"""),
            md('## Save'), code(f"""
        pdf = js.save_figure(C, 'Figure_S{n}', SP.OUT)
        print(pdf, js.size_mm(pdf), 'mm')
        {show('pdf')}""")]


def data_notebook(name):
    m = int(name.split('S')[1])
    head = md(f"""
        # Data S{m} | {TITLES[name]}

        Draws the pages of Data S{m} and writes `figures/final/supp/Data_S{m}.pdf` (letter pages, journal style with a
        one-line header per page).""")
    if m == 5:
        return [head, code(SETUP), code('import supp_single_pages as SP'), md('## Draw and save (43 pages)'),
                code("""
        SP.atlas()                       # letter_s4_atlas.build_atlas: cover page + one page per block of assays
        print(SP.OUT / 'Data_S5.pdf')""")]
    return [head, code(SETUP), code('import supp_single_pages as SP'), md('## Draw'), code(f"""
        src = SP.data_source({m})                           # [(earlier supplement, page), ...] in page order
        print(src)
        old_fig = src[0][0]
        canvases = SP.pages(old_fig, [k for _, k in src])"""),
            md('## Renumber and save'), code(f"""
        for pos, ((fig_, k), C) in enumerate(zip(src, canvases), 1):
            SP.rewrite(C, fig_, k, f'Data S{m}, page {{pos}} of {{len(src)}}', SP.DATA_PAGE_TITLE.get((fig_, k)), apply=True)
        pdf = SP.save_data({m}, canvases)
        print(pdf)""")]


RUN_ALL = """#!/bin/bash
# Execute every figure notebook in this folder (main figures, supplementary figures, Data files), one after another.
# usage: bash figures/notebooks/run_all.sh [Figure_3 Data_S2 ...]      (default: all 26)
# Output: figures/final/ and figures/final/supp/; the executed notebooks keep their output (figures shown inline).
here=$(cd "$(dirname "$0")" && pwd)
bin=/public/slst/home/wangwl1/MouseModels/.software/miniforge3/envs/mousemodels/bin
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMBA_NUM_THREADS=2
names=("$@")
[ ${#names[@]} -eq 0 ] && names=(Figure_{1..7} Figure_S{1..12} Data_S{1..7})
mkdir -p "$here/logs"
for nb in "${names[@]}"; do
    start=$(date +%s)
    (cd "$here" && timeout 1500 $bin/jupyter nbconvert --to notebook --execute --inplace \\
        --ExecutePreprocessor.kernel_name=mousemodels --ExecutePreprocessor.timeout=1500 "$nb.ipynb") \\
        > "$here/logs/$nb.log" 2>&1
    echo "$nb exit $? in $(( $(date +%s) - start )) s"
done
"""


def main():
    OUT.mkdir(exist_ok=True)
    names = list(TITLES)
    for name in names:
        if name in MAIN:
            cells = main_notebook(name)
        elif name.startswith('Figure_S'):
            cells = supp_notebook(name)
        else:
            cells = data_notebook(name)
        nb = nbf.v4.new_notebook()
        nb.cells = cells
        nb.metadata['kernelspec'] = {'name': 'mousemodels', 'display_name': 'mousemodels', 'language': 'python'}
        nbf.write(nb, OUT / f'{name}.ipynb')
    (OUT / 'run_all.sh').write_text(RUN_ALL)
    print(len(names), 'notebooks written to', OUT)


if __name__ == '__main__':
    main()
