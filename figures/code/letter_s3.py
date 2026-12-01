"""Figure S3 (supplement to Figure 3: cell states as donor traits) on US-letter pages (8.5 x 11 in).

usage: letter_s3.py                           (all pages: figures/letter/Figure_S3.pdf + Figure_S3_p<k>.png)
       letter_s3.py preview <k> [<k> ...]      (single pages to /tmp/letter_s3_preview/, with check_page)

pages
   1  how states change with age (A), sex (B) and CMV (C): combined effect with its 95% CI, every cohort's own
      estimate and the cohorts with the combined sign; two age effects across cohorts (D)
   2  states that co-vary across donors: 65 interpretable states (E) and the strongest supported pairs (F)
      (was Figure S4 page 9; moved from letter_s4.p_pairs65 on 2026-11-29)
   3  all 85 states: pooled (upper) and within-study (lower) rho (G)      (was Figure S4 page 10, letter_s4.p_pairs85)
   4  do state abundances group donors? (added 2026-11-29; the user chose S3 only, main Figure 3 unchanged): states vs
      cell types (H: donors on state PC1 x PC2, cross-validated age / sex / CMV performance), year-to-year stability of
      the axes (I), loadings and trait associations (J), cross-cohort replication of PC1 (K)
   5  donor groups, neighbourhoods and the other state sets: k-means profiles and silhouette vs the Gaussian null (L),
      traits shared with the 15 nearest donors (M), gain of the stable and cohort-wide state sets over cell types (N)
Inputs: traits/results/host_combined.tsv and host_effects.tsv (A-D); figure3/results/state_pairs.tsv.gz and
all_donor_coverage.tsv (E-G); traits/results/donor_axes_*.tsv and the private donor and draw scores
private/figure3/donor_axes_{scores,draws}.tsv.gz (H-N; traits/code/tr_donor_axes.py, panels in letter_donor_axes.py).
Panels D, H and I plot donors without identifiers. State names are always shown in full, never shortened.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.cluster.hierarchy import dendrogram, leaves_list

from figures import DISPLAY, GRAY, MUTED, NAVY
from figure3 import FEATURES, NEG, POS, RES, available_linkage, heat, lineage_color, mn, sci, short
from figure_s3 import ALL, square
from figure_traits import COHORT, COHORT_COLOR, load_donors
from figure_traits import RES as TRAITS
from letter_fig3 import state_label
from letter_fig4 import hcolorbar, light_spines, state_name, text_width, wrap_text
from letter_s4 import build, class_legend, class_strip, dot, key_legend, page, text_lines
from letter_donor_axes import (load_donor_axes, panel_axes_clusters, panel_axes_loadings, panel_axes_neighbours,
                               panel_axes_prediction, panel_axes_replication, panel_axes_stability, panel_donor_axes)
from figstyle_letter import MARGIN, TOP, apply_letter_rc

apply_letter_rc()
N_PAGES = 5
RIGHT = MARGIN + 7.6
RED = '#c0392b'
ROW = .118                      # forest row pitch (in)
GUIDE = '#edf0f2'               # faint row guides of the forests
HOST_X = {'age_per_decade': 'pp of the cell type per decade',
          'female': 'pp of the cell type, female − male',
          'cmv_positive': 'pp of the cell type, CMV+ − CMV−'}


# ------------------------------------------------------------------------------------------------ page 1: host effects
def host_rows(comb, term, feats=FEATURES, q=.05):
    """The states of feats with combined BH q < q for one host term, largest combined effect first."""
    return comb[comb.term.eq(term) & comb.feature.isin(feats) & (comb.q < q)].sort_values('coef', ascending=False)


def label_width(C, feats, fs=5):
    """Width (in) of the widest row label (state id + full name) of feats."""
    return max(text_width(C, state_label(f), fs) for f in feats)


def host_key(C, x, y, w):
    """Key to the host forests (two rows): cohort colours; combined estimate, mixed signs, weak sign agreement."""
    key_legend(C, x, y, w, .1, [dot(COHORT[c], COHORT_COLOR[c], ms=2.6) for c in COHORT_COLOR], ncol=len(COHORT_COLOR))
    key_legend(C, x, y + .13, w, .1,
               [Line2D([0], [0], color=NAVY, lw=.8, marker='D', ms=2.8, label='combined effect, 95% CI'),
                Line2D([0], [0], color=NAVY, lw=.8, marker='D', ms=2.8, mfc='white', label='cohorts differ in sign'),
                Line2D([0], [0], ls='', marker='$1/2$', ms=7, color=RED, label='half of the cohorts or fewer share the sign')],
               ncol=3)


def host_forest(C, x, y, w, comb, host, term, letter, title, legend=False, same=True, cohorts=True, rh=ROW):
    """One host term for the interpretable states with combined q < 0.05: row label = state id + full name; navy line and
    diamond = combined effect and 95% CI (filled: every cohort has the combined sign; open: the cohorts differ); small
    dots = each cohort's own estimate (cohort colour); right column = cohorts with the combined sign (red when half of
    them or fewer). The panel spans x .. x + w; legend adds the key (host_key) under the title. Returns the bottom edge."""
    rows = host_rows(comb, term)
    feats = rows.feature.tolist()
    n = len(feats)
    C.panel(x, y, letter, title)
    top = y + (.57 if legend else .32)
    if legend:
        host_key(C, x, y + .21, w)
    xa = x + label_width(C, feats) + .05
    wc = .3 if same else .12
    ax = C.ax(xa, top, x + w - wc - xa, rh * n)
    H = host[host.term.eq(term)].set_index(['feature', 'cohort']).coef
    for i, v in enumerate(rows.itertuples()):
        ax.axhline(i, color=GUIDE, lw=.5, zorder=0)
        ax.plot([v.coef - 1.96 * v.se, v.coef + 1.96 * v.se], [i, i], color=NAVY, lw=.8, zorder=2, solid_capstyle='butt')
        if cohorts:
            cs = [c for c in COHORT_COLOR if c in v.cohort_list.split(',')]
            ax.scatter([H[(v.feature, c)] for c in cs], [i] * len(cs), s=7, c=[COHORT_COLOR[c] for c in cs], lw=.25,
                       edgecolors='white', zorder=3)
        agree = v.same_sign == v.cohorts
        ax.plot(v.coef, i, 'D', ms=3.2, color=NAVY, mfc=NAVY if agree else 'white', mew=.7, zorder=4)
        if same:
            C.text(x + w, top + rh * (i + .5), f'{int(v.same_sign)}/{int(v.cohorts)}', fontsize=5,
                   color=RED if v.same_sign <= v.cohorts / 2 else NAVY, ha='right', va='center')
    if same:
        C.text(x + w, top - .05, 'same sign', fontsize=5, color=GRAY, ha='right', va='bottom')
    ax.axvline(0, color=MUTED, lw=.5, ls=(0, (3, 2)), zorder=1)
    ax.set_ylim(n - .5, -.5)
    ax.set_yticks(range(n), [state_label(f) for f in feats], fontsize=5)
    for tl, f in zip(ax.get_yticklabels(), feats):
        tl.set_color(lineage_color(f))
    ax.tick_params(axis='y', length=0, pad=2)
    ax.tick_params(axis='x', labelsize=5)
    light_spines(ax)
    ax.set_xlabel(HOST_X[term], fontsize=5.5, color=GRAY)
    return top + rh * n + .32


def panel_age_effects(C, x, y, w, comb, host):
    """A: age (pp of the cell type per decade), with the key to the cohort colours and the diamonds."""
    return host_forest(C, x, y, w, comb, host, 'age_per_decade', 'A', 'Age', legend=True)


def panel_sex_effects(C, x, y, w, comb, host):
    """B: female vs male."""
    return host_forest(C, x, y, w, comb, host, 'female', 'B', 'Female vs male')


def panel_cmv_effects(C, x, y, w, comb, host):
    """C: CMV+ vs CMV-; Sound Life is the only cohort with CMV serology, so no cohort dots or sign column."""
    return host_forest(C, x, y, w, comb, host, 'cmv_positive', 'C', 'CMV+ vs CMV− (Sound Life only)', same=False,
                       cohorts=False)


def age_scatter(C, x, y, w, h, donors, comb, f):
    """One state's abundance against age in each cohort of its combined age estimate (donors without identifiers), with a
    least-squares line per cohort and the donor count in the key, as Figure 3E."""
    r = comb[comb.term.eq('age_per_decade') & comb.feature.eq(f)].iloc[0]
    ax = C.ax(x, y, w, h)
    top = 0
    for c in [c for c in COHORT_COLOR if c in r.cohort_list.split(',')]:
        z = donors[donors.study.eq(c)][['age', f]].dropna()
        ax.scatter(z.age, z[f], s=1.6, color=COHORT_COLOR[c], alpha=.35, lw=0, rasterized=True)
        b = np.polyfit(z.age, z[f], 1)
        xs = np.array([z.age.min(), z.age.max()])
        ax.plot(xs, np.polyval(b, xs), color=COHORT_COLOR[c], lw=1.1, label=f'{COHORT[c]} ({len(z)})')
        top = max(top, float(z[f].max()))
    ax.set_ylim(-.03 * top, 1.2 * top)
    ax.set_xlabel('age (years)', fontsize=5.5, color=GRAY)
    ax.set_ylabel(f'% of {DISPLAY[f.split("/")[0]]}', fontsize=5.5, color=GRAY)
    light_spines(ax, ('left', 'bottom'))
    ax.tick_params(labelsize=5)
    ax.legend(fontsize=5, frameon=False, loc='upper left', ncol=4, handlelength=1, columnspacing=.8, handletextpad=.3,
              borderaxespad=.1)
    t = ax.set_title(short(f), fontsize=6, color=NAVY, weight='bold', loc='left', pad=10)
    ax.annotate(state_name(f), (1, 0), xycoords=t, xytext=(4, 0), textcoords='offset points', fontsize=5, color=GRAY,
                va='bottom')
    ax.text(0, 1.02, f'combined {mn(r.coef)} pp/decade · {int(r.same_sign)}/{int(r.cohorts)} cohorts same sign · q {sci(r.q)}',
            transform=ax.transAxes, fontsize=5, color=GRAY, va='bottom')
    return ax


def panel_age_examples(C, x, y, w, h, donors, comb, feats=('gdT/S4', 'Treg/S3')):
    """D: one declining and one rising age effect across cohorts, side by side (axes h in tall); returns the bottom edge."""
    C.panel(x, y, 'D', 'Two age effects across cohorts')
    lab, gap = .38, .2
    wa = (w - 2 * lab - gap) / 2
    for k, f in enumerate(feats):
        age_scatter(C, x + lab + k * (wa + gap + lab), y + .62, wa, h, donors, comb, f)
    return y + .62 + h + .3


def page_host(k, d):
    """Page 1: A age, B sex, C CMV, D age examples."""
    C = page(k, 'How states change with age, sex and CMV',
             'Interpretable states with combined BH q < 0.05 (inverse-variance fixed effect over cohorts); effects in '
             'percentage points (pp) of the cell type.', fig='S3', n=N_PAGES)
    comb, host = d['comb'], d['host']
    ya = panel_age_effects(C, MARGIN, TOP + .28, RIGHT - MARGIN, comb, host)
    wb = 3.55
    yb = panel_sex_effects(C, MARGIN, ya + .1, wb, comb, host)
    yc = panel_cmv_effects(C, MARGIN + wb + .3, ya + .1, RIGHT - MARGIN - wb - .3, comb, host)
    panel_age_examples(C, MARGIN, max(yb, yc) + .1, RIGHT - MARGIN, 1.7, d['donors'], comb)
    return C


# ------------------------------------------------------------------------------------------------ pages 2-3: state pairs
def pair_subset(pairs, feats=FEATURES):
    return pairs[pairs.state1.isin(feats) & pairs.state2.isin(feats)]


def panel_pair_matrix(C, x, y, pairs, feats=FEATURES, s=5.15):
    """E: within-study Spearman rho across donors, combined over studies (n - 1 weights), for the 65 interpretable states
    in average-linkage order, with the dendrogram, colour bar and counts; returns the heatmap's bottom edge (in)."""
    sub = pair_subset(pairs, feats)
    M = pd.DataFrame(np.nan, index=feats, columns=feats)
    for v in sub.dropna(subset=['rho_stratified']).itertuples():
        M.at[v.state1, v.state2] = M.at[v.state2, v.state1] = v.rho_stratified
    measured = M.notna().sum()
    ids = measured[measured > 0].index
    tree = available_linkage(M.loc[ids, ids].to_numpy())
    order = list(ids[leaves_list(tree)])
    C.panel(x, y, 'E', 'Within-study ρ across donors · 65 interpretable states')
    xh = x + .65
    tx = C.ax(xh, y + .3, s, .32)
    with plt.rc_context({'lines.linewidth': .4}):
        dendrogram(tree, ax=tx, no_labels=True, color_threshold=0, above_threshold_color='#47616c')
    tx.set_axis_off()
    y_h = y + .64
    ax = C.ax(xh, y_h, s, s)
    im = heat(ax, M.loc[order, order].to_numpy(), vmax=.4, grid=False)
    ax.set_yticks(range(len(order)), [short(f) for f in order], fontsize=5)
    for tl, f in zip(ax.get_yticklabels(), order):
        tl.set_color(lineage_color(f))
    ax.set_xticks([])
    xr = xh + s + .2
    cb = C.ax(xr, y_h, .06, 1.0)
    bar = plt.colorbar(im, cax=cb, orientation='vertical', ticks=[-.4, 0, .4])
    bar.ax.set_yticklabels(['≤ −0.4', '0', '≥ 0.4'])
    bar.ax.tick_params(labelsize=5, length=1.5, pad=1)
    bar.outline.set_linewidth(.4)
    cb.set_title('ρ', fontsize=5.5, color=GRAY, pad=2)
    xs = sub[sub.cross_group & sub.q_stratified.notna()]
    sp_ = xs[xs.supported]
    C.text(xr, y_h + 1.3, '\n'.join([
        'Spearman ρ within each', 'study, combined over', 'studies (n − 1 weights);', 'average-linkage order on',
        'observed 1 − ρ.', '',
        f'{len(xs):,} cross-population', 'pairs estimable;',
        f'{int((xs.q_stratified < .05).sum())} with BH q < 0.05', '(BH over all 85 states);',
        f'{len(sp_)} supported', f'({int((sp_.rho_stratified > 0).sum())} positive, {int((sp_.rho_stratified < 0).sum())} negative).', '',
        'Supported: ≥ 100 donors,', '≥ 3 studies, ≥ 75% of studies', 'with the same sign, sign', 'unchanged when any one',
        'study is left out.', '',
        'Pairs within one population', 'share a denominator, which', 'favours negative', 'correlations.']), fontsize=5,
        color=GRAY, linespacing=1.3)
    return y_h + s


def panel_pair_list(C, x, y, pairs, feats=FEATURES, n_top=7):
    """F: the n_top strongest supported cross-population pairs, positive (left) and negative (right): state ids with full
    names (wrapped when long), combined rho (dot) with its leave-one-study-out range (line) and the studies with the same
    sign. The two columns span x .. x + 7.6; returns the bottom edge (in)."""
    sub = pair_subset(pairs, feats)
    sup = sub[sub.supported & sub.cross_group]
    C.panel(x, y, 'F', 'Strongest supported cross-population pairs')
    # each column: state id | full state name (wrapped when long) | combined rho and LOO range | rho · studies same sign
    sels = (sup[sup.rho_stratified > 0].nlargest(n_top, 'rho_stratified'),
            sup[sup.rho_stratified < 0].nsmallest(n_top, 'rho_stratified'))
    pitch, colw, w_fx, w_val, lh, gap = 3.9, 3.7, .62, .62, .085, .015
    w_id = max(text_width(C, short(st), 5.3, True) for sel in sels for v in sel.itertuples() for st in (v.state1, v.state2))
    x_nm = w_id + .08
    w_nm = colw - x_nm - .1 - w_fx - .1 - w_val
    wrapped = [[(wrap_text(C, state_name(v.state1), w_nm, 5), wrap_text(C, state_name(v.state2), w_nm, 5))
                for v in sel.itertuples()] for sel in sels]
    nrow = max(len(sel) for sel in sels)
    # one block per pair, as tall as its longer side (both columns share the row heights)
    hts = [max(lh * (a.count('\n') + b.count('\n') + 2) + gap + .16 for col in wrapped if i < len(col) for a, b in [col[i]])
           for i in range(nrow)]
    tops = np.concatenate([[0], np.cumsum(hts)])
    y0 = y + .45
    key_legend(C, x, y0 - .25, 2.6, .1, [dot('combined ρ', GRAY, ms=2.6),
                                         Line2D([0], [0], color=GRAY, lw=1, label='leave-one-study-out range')], ncol=2)
    for j, sel in enumerate(sels):
        xl = x + j * pitch
        xf = xl + colw - w_val - .1 - w_fx
        C.text(xl + colw, y0 - .17, 'ρ · studies same sign', fontsize=5, color=GRAY, ha='right')
        fx = C.ax(xf, y0, w_fx, tops[len(sel)])
        # wide enough for every rho and leave-one-out range shown (2026-11-29: the strongest pair reaches +0.59)
        lim = max(.45, 1.08 * float(np.nanmax(np.abs(pd.concat(
            [s[['rho_stratified', 'loo_min', 'loo_max']] for s in sels]).to_numpy(float)))))
        fx.set_xlim(-lim, lim)
        fx.set_ylim(tops[len(sel)], 0)
        fx.axvline(0, color=MUTED, lw=.5)
        for i, v in enumerate(sel.itertuples()):
            col = POS if v.rho_stratified > 0 else NEG
            yc = tops[i] + hts[i] / 2
            fx.plot([v.loo_min, v.loo_max], [yc, yc], color=col, lw=1.0, solid_capstyle='butt')
            fx.plot(v.rho_stratified, yc, 'o', color=col, ms=2.6, mec='white', mew=.3)
            na, nb = (t.count('\n') + 1 for t in wrapped[j][i])
            yy = y0 + yc - (lh * (na + nb) + gap) / 2 + lh / 2
            for st, txt, nl in ((v.state1, wrapped[j][i][0], na), (v.state2, wrapped[j][i][1], nb)):
                C.text(xl, yy, short(st), fontsize=5.3, color=lineage_color(st), weight='bold', va='center')
                text_lines(C, xl + x_nm, yy, txt, lh, fontsize=5, color=GRAY, va='center')
                yy += nl * lh + gap
            C.text(xl + colw - w_val, y0 + yc, f'{mn(v.rho_stratified)} · {int(v.studies_same_direction)}/{int(v.n_studies)}',
                   fontsize=5.3, color=col, va='center')
        fx.set_yticks([])
        fx.set_xticks([-.4, 0, .4], ['−0.4', '0', '+0.4'])
        fx.tick_params(labelsize=5)
        light_spines(fx)
    return y0 + tops[nrow] + .3


def panel_pair_all(C, x, y, pairs, feats=ALL, s=6.8):
    """G: all 85 states in population order; upper triangle: all donors pooled (>= 20 shared donors); lower triangle:
    within-study rho combined (>= 2 studies); square left of each row: interpretation class. Returns the bottom edge."""
    up = square(pairs, 'rho_pooled', feats)
    lo = square(pairs, 'rho_stratified', feats)
    n = len(feats)
    Mx = np.where(np.triu(np.ones((n, n), bool), 1), up, lo)
    np.fill_diagonal(Mx, np.nan)
    C.panel(x, y, 'G', 'Pooled and within-study ρ · all 85 states')
    x0 = x + .78
    y0 = y + .55
    C.text(x0, y0 - .22, 'Upper triangle: all donors pooled (≥ 20 shared donors)', fontsize=6, color=NAVY, weight='bold')
    C.text(x0 + s, y0 - .22, 'Lower triangle: within-study ρ, combined (≥ 2 studies)', fontsize=6, color=NAVY, weight='bold',
           ha='right')
    st = class_strip(C, x0 - .1, y0, s, feats, w=.07)
    st.set_yticks(range(n), [short(f) for f in feats], fontsize=5)
    for tl, f in zip(st.get_yticklabels(), feats):
        tl.set_color(lineage_color(f))
    ax = C.ax(x0, y0, s, s)
    im = heat(ax, Mx, vmax=.4, grid=False)
    gs = [f.split('/')[0] for f in feats]
    for b in [i for i in range(1, n) if gs[i] != gs[i - 1]]:
        ax.axhline(b - .5, color='white', lw=.5)
        ax.axvline(b - .5, color='white', lw=.5)
    ax.plot([-.5, n - .5], [-.5, n - .5], color=NAVY, lw=.6)
    ax.set_xticks(range(n), [short(f) for f in feats], rotation=90, fontsize=5)
    for tl, f in zip(ax.get_xticklabels(), feats):
        tl.set_color(lineage_color(f))
    ax.set_yticks([])
    yk = y0 + s + .78
    hcolorbar(C, im, x + .13, yk, .85, [-.4, 0, .4], ['≤ −0.4', '0', '≥ 0.4'], 'ρ')
    class_legend(C, x + 1.3, yk - .1)
    C.text(x + 5.0, yk - .12, 'White lines: population boundaries. States of one\npopulation share a denominator, which favours\n'
           'negative correlations within a block. Gray: fewer\ndonors than required.', fontsize=5, color=GRAY, linespacing=1.3)
    return yk + .35


def page_pairs(k, d):
    """Page 2: E state x state matrix of the 65 interpretable states, F strongest supported pairs."""
    C = page(k, 'States that co-vary across donors', fig='S3', n=N_PAGES)
    ye = panel_pair_matrix(C, MARGIN, TOP, d['pairs'])
    panel_pair_list(C, MARGIN, ye + .2, d['pairs'])
    return C


def page_pairs_all(k, d):
    """Page 3: G all 85 states."""
    cover = d['cover']
    C = page(k, 'States that co-vary across donors · all 85 states',
             f'{int(cover.donors_with_eligible_population.sum()):,} study–donor records in {len(cover)} studies; states in '
             'population order.', fig='S3', n=N_PAGES)
    panel_pair_all(C, MARGIN, TOP + .28, d['pairs'])
    return C


# ------------------------------------------------------------------------------------------------ pages 4-5: donor axes
SENSITIVITY_SETS = ('stable states', 'cell types + stable states', 'cohort states', 'cell types + cohort states')


def page_axes(k, d):
    """Page 4: H states vs cell types, I stability, J loadings and associations, K replication."""
    C = page(k, 'Do state abundances group donors? Mostly not',
             'Shared features: 14 states of CD4 naive, CD4 TCM and memory CD8 T cells, z-scored within study; healthy '
             'donors of six cohorts.', fig='S3', n=N_PAGES)
    a = d['axes']
    y1 = TOP + .28
    yh = panel_donor_axes(C, MARGIN, y1, 3.6, 2.3, a, letter='H', title='Cell types, not states, carry age')
    yi = panel_axes_stability(C, MARGIN + 4.1, y1, RIGHT - MARGIN - 4.1, a, letter='I',
                              title='State axes do not persist over a year')
    y2 = max(yh, yi) + .15
    panel_axes_loadings(C, MARGIN, y2, a, letter='J', title='State axes follow CMV more than age')
    panel_axes_replication(C, MARGIN + 5.3, y2, RIGHT - MARGIN - 5.3, a, letter='K',
                           title='State PC1 differs between cohorts')
    return C


def page_axes_groups(k, d):
    """Page 5: L donor groups (k-means), M nearest-donor neighbourhoods, N other state sets."""
    C = page(k, 'Donors form a gradient; other state sets add little', fig='S3', n=N_PAGES)
    a = d['axes']
    yl = panel_axes_clusters(C, MARGIN, TOP, a, letter='L', title='k-means groups are weak and cohort-free')
    ym = panel_axes_neighbours(C, MARGIN + 5.35, TOP, RIGHT - MARGIN - 5.35, a, letter='M',
                               title='Age neighbours come from cell types')
    panel_axes_prediction(C, MARGIN, max(yl, ym) + .15, RIGHT - MARGIN, a, letter='N',
                          title='Other state sets add little, except sex in CIMA', sets=SENSITIVITY_SETS)
    return C


# ------------------------------------------------------------------------------------------------ build
def load():
    return dict(comb=pd.read_table(TRAITS / 'host_combined.tsv'), host=pd.read_table(TRAITS / 'host_effects.tsv'),
                donors=load_donors(), pairs=pd.read_table(RES / 'state_pairs.tsv.gz'),
                cover=pd.read_table(RES / 'all_donor_coverage.tsv'), axes=load_donor_axes())


MAKERS = [page_host, page_pairs, page_pairs_all, page_axes, page_axes_groups]
assert len(MAKERS) == N_PAGES


def build_pages(which=None, preview=None):
    return build(MAKERS, load, 'Figure_S3', which, preview)


if __name__ == '__main__':
    args = sys.argv[1:]
    if args and args[0] == 'preview':
        build_pages({int(a) for a in args[1:]} or None, preview=Path('/tmp/letter_s3_preview'))
    else:
        build_pages()
