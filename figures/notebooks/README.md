# Figure notebooks

One notebook per figure file of the manuscript, all in this folder. Each notebook draws its figure from the analysis
results and writes it to `figures/final/` (Figures 1–7) or `figures/final/supp/` (Figures S1–S12 and Data S1–S7).
Kernel: `mousemodels`.

| Notebook | Drawing functions (in `figures/code/`) |
|---|---|
| `Figure_1.ipynb` | `letter_fig1.py` |
| `Figure_2.ipynb` | `letter_fig2.py`, `figures.py` (`population_row`) |
| `Figure_3.ipynb` | `letter_fig3.py` |
| `Figure_4.ipynb` | `letter_atac.py` |
| `Figure_5.ipynb` | `letter_disease.py`, with panels from `letter_fig4.py` and `letter_fig5.py` |
| `Figure_6.ipynb` | `letter_fig6.py` |
| `Figure_7.ipynb` | `letter_fig7.py` |
| `Figure_S1.ipynb` | `letter_fig1.figure_s1` |
| `Figure_S2.ipynb` | `letter_s3.py`, page 1 |
| `Figure_S3.ipynb`, `Figure_S4.ipynb`, `Figure_S5.ipynb` | `letter_atac.s4_pages`, pages 1, 3 and 6 |
| `Figure_S6.ipynb` to `Figure_S9.ipynb` | `letter_disease.MAKERS`, pages 1, 2, 13 and 14 |
| `Figure_S10.ipynb`, `Figure_S11.ipynb` | `letter_s6.page1`, `letter_s6.page2` |
| `Figure_S12.ipynb` | `letter_fig7.figure_s7` |
| `Data_S1.ipynb` | `letter_fig2.figure_s2` (3 pages) |
| `Data_S2.ipynb` | `letter_s3.py`, pages 2–5 |
| `Data_S3.ipynb` | `letter_atac.s4_pages`, pages 2, 4 and 5 |
| `Data_S4.ipynb` | `letter_disease.MAKERS`, pages 3–12 (`letter_s4.py`) |
| `Data_S5.ipynb` | `letter_s4_atlas.py` (plasma atlas, 43 pages) |
| `Data_S6.ipynb` | `letter_disease.MAKERS`, pages 15–16 |
| `Data_S7.ipynb` | `letter_s6.page3` |

## How the notebooks are laid out

- **Figures 1–7**: a setup cell, a data cell, then one cell per panel. Each panel cell calls the panel's drawing
  function at its place on the page (positions in inches from the top-left corner). The last cell saves the figure.
- **Figures S1–S12**: the page is drawn by its page function, its panel letters are renumbered from A
  (`supp_single_pages.rewrite`), and the figure is saved.
- **Data S1–S7**: the pages are drawn, given a one-line header ("Data S4, page 3 of 10"), and saved as one PDF.

Run the cells from top to bottom: later panels are placed below the ones drawn before them.

## Style

`figures/code/journal_style.py` is applied when a figure is saved:

- The figure label, the figure title and the long panel titles are removed; they belong in the legend. Short panel
  titles that name what a panel shows (for example "CD4 TCM") stay.
- Panel letters are 8 pt, bold, black and upper case, and they are moved down to the top of their panel. Empty bands
  between rows of panels are closed.
- The font is Liberation Sans, which has the same letter widths as Arial; text is black.
- Gene symbols are in italics, and " · " separators become commas.
- Axes are black, 0.5 pt, with ticks pointing out.
- Figures are cropped to their content and saved as a vector PDF with embedded fonts and a 300 dpi PNG. Data pages keep
  the letter page size.

## Commands

| Task | Command |
|---|---|
| Run every notebook | `bash run_all.sh` (logs in `logs/`) |
| Run some notebooks | `bash run_all.sh Figure_3 Data_S2` |
| Rebuild the notebooks | `python build_figure_notebooks.py` (in `figures/code`; overwrites the notebooks) |
| Command-line build, main figures | `python letter_fig1.py 1`, … (in `figures/code`) |
| Command-line build, supplement | `python supp_single_pages.py build` (in `figures/code`) |
| Combined PDF | `python make_figures_book.py` (in `figures/code`; writes `figures/final/Figures_complete.pdf`) |

The notebooks and the command-line builders call the same functions. On 2026-12-01 the 19 figure PNGs from both were byte-identical and the 7 Data PDFs had the same page counts; running all 26 notebooks took 8.5 min.
