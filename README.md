# PBMC_States

Code for the figures of *Cell-state resolution of human immune cells reveals disease and genetic effects missed at the
cell-type level* (manuscript in preparation).

The figures are drawn from summary results of the analysis: cell-state definitions, abundance and expression contrasts,
chromatin accessibility, eQTL and colocalization results. Those results and the analysis code are not yet in this
repository. Donor-level data from the source studies are not distributed.

## Contents

| Path | Contents |
|---|---|
| `figures/notebooks/` | One Jupyter notebook per figure file (Figure_1–7, Figure_S1–S12, Data_S1–S6; 25 notebooks, outputs removed), `run_all.sh` and a [README](figures/notebooks/README.md) that maps each notebook to its drawing functions. |
| `figures/code/` | The drawing functions the notebooks call, the journal style applied when a figure is saved (`journal_style.py`), the notebook generator (`build_figure_notebooks.py`) and the combined PDF of all figures (`make_figures_book.py`). |
| `figures/code/fig_data.py`, `fig.pbs` | Prepare the per-cell-type figure inputs (cell and node embeddings) from the analysis output. They need the state-definition library (`lib.py`), which will be released with the analysis code. |

## Running

The scripts read their inputs from absolute paths on the lab server, mostly the analysis directory set by `BASE` in
`figures/code/figures.py`; change these paths to run elsewhere. `run_all.sh` uses the Python of the server environment
(the `bin` line). Then:

```bash
cd figures/notebooks
bash run_all.sh              # all 25 notebooks
bash run_all.sh Figure_3     # selected notebooks
```

Figures are written to `figures/final/` (Figures 1–7) and `figures/final/supp/` (Figures S1–S12, Data S1–S6).

Tested with Python 3.11.16, matplotlib 3.8.4, pandas 1.5.3, numpy 1.26.4, scipy 1.11.4, scikit-learn 1.7.2,
statsmodels 0.14.6, umap-learn 0.5.12, nbformat 5.11.1 and nbconvert 7.17.1. The figure font is Liberation Sans
(the same letter widths as Arial), with DejaVu Sans as a fallback.
