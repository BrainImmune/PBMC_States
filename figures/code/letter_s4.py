"""Pages 3-12 of Figure S4 (supplement to Figure 4) on US-letter pages (8.5 x 11 in).

Since 2026-11-29 (old Figures 4 and 5 merged into one Figure 4 and one Figure S4) Figure S4 is built by
letter_disease.py, which draws these pages as its pages 3-12 ('Figure S5 · k/16'). This module no longer writes
Figure_S4 itself: running it only prints a note. The page makers stay importable; each is called as make(k, d) with
k = the page number in the header and d = load() (letter_disease.load() returns the same keys and more).

page makers (MAKERS order) -> page of the combined Figure S4 (page of the retired 10-page Figure S4 in brackets)
  p_disease               3  (1)  state x disease, all 85 states, with the interpretation class
  p_scgt                  4  (2)  SCGT00: against the 8 shared healthy donors and against each other
  p_forest(k, d, 0)       5  (3)  cross-study combination, COVID-19 and sepsis
  p_forest(k, d, 1)       6  (4)  cross-study combination, SLE
  p_coverage              7  (5)  coverage of every disease contrast; Perez_SLE known-batch sensitivity
  p_profiles              8  (6)  disease x disease for the three profile measures and two state sets
  p_cases                 9  (7)  case vs case classification
  p_prediction           10  (8)  most important states; stable vs unstable states; every task
  p_plasma               11  (9)  plasma proteins: summary and pooled screen by platform
  p_plasma_groups        12  (10) plasma proteins: within COMBAT groups and COVID-19 vs sepsis
The state x state pages (65 states with the supported pairs; all 85 states) moved to Figure S3 (letter_s3.py, pages 2-3)
on 2026-11-29.
State names are always shown in full, never shortened (2026-11-28): wrapped where a column is narrow. 2026-11-29: the
marker genes of p_prediction and the protein names of p_plasma are no longer cut either (columns sized by the names);
old-numbering notes ('former Figure ...') are gone from the page texts, and references to other pages use the combined
Figure S4 numbering ('page 1, panel A' = the 65-state heatmap of letter_disease.p_states).
Coverage rule (2026-11-29, figure3/code/f3_abundance.py): the counts of stable / unstable states (p_cases, p_prediction)
come from traits/results/stability.tsv instead of fixed numbers; the plasma texts of p_plasma and p_plasma_groups follow
the between-group hits (panel C of p_plasma_groups, the scatter plots of those hits, is drawn only when a pair passes).
build() (used by letter_s3.py) is unchanged.
Plasma atlas: figures/letter/Figure_S4_plasma_atlas.pdf (letter_s4_atlas.py), every state x assay estimate of every
plasma screen (letter pages).
Panel code adapted from figure_s3.py, figure3.py, figure4.py and figure5.py; same inputs (figure3/results/,
figure5/results/; page 10 scatter plots read private/figure3/sample_abundance.tsv.gz and the COMBAT pairing files for an
aggregate display only, through figure_s3.combat_luminex).
"""
# renumbered 2026-11-29 (scATAC = Figure 4)
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D

from figures import BASE, GRAY, INTERP_COLOR, INTERP_SHORT, MUTED, NAVY, TEAL
from figure3 import DX, FEATURES, NEG, PLATFORM_COLOR, POS, RES, STUDY, heat, lineage_color, mn, names, sci, short
from figure5 import DXF, SETS, own_markers, task_label
from figure_s3 import ALL, combat_luminex, residual_ranks
from letter_fig4 import (RES5, SCGT, contrast_setup, grouped_labels, hcolorbar, label_column, light_spines, pop_name,
                         profile_matrix, sep_rows, small_dots, state_name, text_width, wrap_text)
from figstyle_letter import MARGIN, OUT_LETTER, TOP, LetterCanvas, apply_letter_rc, check_page, save_pages

apply_letter_rc()
N_PAGES = 10
RIGHT = MARGIN + 7.6
BOTTOM = MARGIN + 10.1
INTERP = ['cell program', 'activation / immediate-early', 'interferon response']


# ------------------------------------------------------------------------------------------------ helpers
def page(k, title, desc=None, fig='S5', n=None):
    """A letter page headed 'Figure <fig> · k/n' (n: the page count, default that of Figure S5) and its title."""
    C = LetterCanvas()
    C.header(f'Figure {fig} · {k}/{n or N_PAGES}', title)
    if desc:
        C.text(MARGIN, TOP, desc, fontsize=6, color=GRAY)
    return C


def subtitle(C, x, y, s, size=6.5):
    C.text(x, y, s, fontsize=size, color=NAVY, weight='bold')


def text_lines(C, x, y, s, lh=.085, **kw):
    """Multi-line text with an exact line pitch lh (in), one text object per line; returns the number of lines."""
    lines = s.split('\n')
    for k, line in enumerate(lines):
        C.text(x, y + k * lh, line, **kw)
    return len(lines)


def heat_grid(ax, z, vmax, lw=.3):
    im = heat(ax, z, vmax=vmax, grid=False)
    ax.set_xticks(np.arange(-.5, z.shape[1]), minor=True)
    ax.set_yticks(np.arange(-.5, z.shape[0]), minor=True)
    ax.grid(which='minor', lw=lw, color='white')
    ax.tick_params(which='both', length=0)
    return im


def class_strip(C, x, y, h, feats, w=.075):
    """Interpretation-class squares; the axis carries the row labels (set by the caller)."""
    ax = C.ax(x, y, w, h)
    ax.imshow([[mcolors.to_rgb(INTERP_COLOR[names.at[f, 'interpretation']])] for f in feats], aspect='auto',
              interpolation='nearest')
    ax.set_xticks([])
    ax.tick_params(length=0, pad=2)
    for sp in ax.spines.values():
        sp.set_visible(False)
    return ax


def class_legend(C, x, y, ncol=3, dx=1.2, dy=.15):
    for i, (k, c) in enumerate(INTERP_COLOR.items()):
        xx, yy = x + (i % ncol) * dx, y + (i // ncol) * dy
        sw = C.ax(xx, yy, .1, .075)
        sw.imshow([[mcolors.to_rgb(c)]], aspect='auto')
        sw.axis('off')
        C.text(xx + .14, yy + .037, INTERP_SHORT[k], fontsize=5, color=GRAY, va='center')


def key_legend(C, x, y, w, h, handles, ncol=1, **kw):
    kx = C.ax(x, y, w, h)
    kx.axis('off')
    kx.legend(handles=handles, loc='upper left', ncol=ncol, fontsize=5, frameon=False, handletextpad=.3, columnspacing=1.0,
              borderaxespad=0, labelspacing=.35, **kw)
    return kx


def dot(label, color='#132c37', open_=False, marker='o', ms=2.8):
    return Line2D([0], [0], marker=marker, ls='', ms=ms, label=label, color=color,
                  **({'mfc': 'white', 'mec': color} if open_ else {}))


def contrast_axis(ax, contrasts, size, top_labels=True, fs=5):
    ax.set_xticks(range(len(contrasts)), [f'{STUDY.get(s, s)} {int(size.at[(d, s), "cases"])}/{int(size.at[(d, s), "controls"])}'
                                          for d, s in contrasts], rotation=60, ha='right', rotation_mode='anchor', fontsize=fs)
    for tl, (d, s) in zip(ax.get_xticklabels(), contrasts):
        if s == 'SCGT00':
            tl.set_color(SCGT)
            tl.set_weight('bold')
    dl = [d for d, _ in contrasts]
    for d in dict.fromkeys(dl):
        ix = [i for i, v in enumerate(dl) if v == d]
        if top_labels:
            ax.text(np.mean(ix) - .2, -.9, DX[d], rotation=55, ha='left', va='bottom', rotation_mode='anchor', fontsize=5.5,
                    color=NAVY, clip_on=False)
        if ix[0]:
            ax.axvline(ix[0] - .5, color='#7a8a92', lw=.6)


def across(comb, feats):
    multi = [d for d in DX if (comb.disease.eq(d) & comb.feature.isin(feats)).any()]
    Cb = comb.set_index(['feature', 'disease'])
    cr = np.array([[Cb.partial_r_median.get((f, d), np.nan) for d in multi] for f in feats])
    cq = np.array([[Cb.q.get((f, d), np.nan) for d in multi] for f in feats])
    agree = np.array([[Cb.same_sign.get((f, d), 0) == Cb.studies.get((f, d), -1) for d in multi] for f in feats])
    return multi, cr, cq, agree


# ------------------------------------------------------------------------------------------------ page 1
def p_disease(k, d):
    C = page(k, 'State × disease · all 85 states',
             'As page 1, panel A, with all 85 states. Square left of each row: interpretation class. '
             'Dot: BH q < 0.05 (all 85 states).')
    prim = d['prim']
    contrasts, size = contrast_setup(prim, ALL)
    E = prim.set_index(['feature', 'disease', 'study'])
    r = np.array([[E.partial_r.get((f, dd, s), np.nan) for dd, s in contrasts] for f in ALL])
    q = np.array([[E.q.get((f, dd, s), np.nan) for dd, s in contrasts] for f in ALL])
    multi, cr, cq, agree = across(d['comb'], ALL)
    n, rh, cw = len(ALL), .092, .28
    h = rh * n
    top = TOP + .78
    x0 = MARGIN + label_column(C, ALL) + .03 + .11
    st = class_strip(C, x0 - .11, top, h, ALL)
    grouped_labels(C, st, ALL, top, rh, MARGIN)
    ax = C.ax(x0, top, cw * len(contrasts), h)
    im = heat_grid(ax, r, .6)
    small_dots(ax, q < .05, size=4)
    sep_rows(ax, ALL)
    ax.set_yticks([])
    contrast_axis(ax, contrasts, size)
    ax2 = C.ax(x0 + cw * len(contrasts) + .12, top, cw * len(multi), h)
    heat_grid(ax2, cr, .6)
    small_dots(ax2, (cq < .05) & agree, size=6)
    yy, xx = np.where((cq < .05) & ~agree)
    ax2.scatter(xx, yy, s=6, facecolors='none', edgecolors='#132c37', linewidths=.5, zorder=3)
    sep_rows(ax2, ALL)
    ax2.set_yticks([])
    ax2.set_xticks(range(len(multi)), [DX[m] for m in multi], rotation=60, ha='right', rotation_mode='anchor', fontsize=5)
    ax2.text(-.5, -.9, 'Across\nstudies', ha='left', va='bottom', fontsize=5.5, color=NAVY, weight='bold', clip_on=False)
    yk = top + h + .72
    hcolorbar(C, im, MARGIN + .13, yk, .85, [-.6, 0, .6], ['≤ −0.6', '0', '≥ 0.6'], 'partial r')
    class_legend(C, MARGIN + 1.3, yk - .1)
    key_legend(C, MARGIN + 5.0, yk - .12, 2.6, .35,
               [dot('BH q < 0.05'), dot('across studies: q < 0.05, signs differ', open_=True),
                Line2D([0], [0], marker='s', ls='', color=SCGT, ms=3, label='SCGT00: 8 shared healthy controls')])
    return C


# ------------------------------------------------------------------------------------------------ page 2
def p_scgt(k, d):
    C = page(k, 'SCGT00: against the shared healthy donors and against each other',
             'The six SCGT00 diseases share 8 healthy donors processed differently from the cases. '
             'Left: as page 1, panel A; right: each disease against the cases of the other five.')
    eff, scgt = d['eff'], d['scgt']
    prim = eff[eff.analysis.eq('primary') & eff.study.eq('SCGT00') & eff.reason.eq('estimated')]
    dxs = [x for x in DX if x in set(scgt.disease)]
    E = prim.set_index(['feature', 'disease'])
    S = scgt.set_index(['feature', 'disease'])
    r1 = np.array([[E.partial_r.get((f, x), np.nan) for x in dxs] for f in ALL])
    q1 = np.array([[E.q.get((f, x), np.nan) for x in dxs] for f in ALL])
    r2 = np.array([[S.partial_r.get((f, x), np.nan) for x in dxs] for f in ALL])
    q2 = np.array([[S.q.get((f, x), np.nan) for x in dxs] for f in ALL])
    n, rh, cw = len(ALL), .094, .34
    h = rh * n
    top = TOP + .62
    x0 = MARGIN + label_column(C, ALL) + .03 + .11
    st = class_strip(C, x0 - .11, top, h, ALL)
    grouped_labels(C, st, ALL, top, rh, MARGIN)
    for j, (r, q, lab) in enumerate(((r1, q1, 'vs 8 healthy donors'), (r2, q2, 'vs the other SCGT00 diseases'))):
        ax = C.ax(x0 + j * (cw * len(dxs) + .45), top, cw * len(dxs), h)
        im = heat_grid(ax, r, .6)
        small_dots(ax, q < .05, size=4)
        sep_rows(ax, ALL)
        ax.set_yticks([])
        ax.set_xticks(range(len(dxs)), [DX[x] for x in dxs], rotation=60, ha='right', rotation_mode='anchor', fontsize=5.5)
        ax.set_title(lab, fontsize=6, color=NAVY, weight='bold', loc='left', pad=4)
    yk = top + h + .55
    hcolorbar(C, im, MARGIN + .13, yk, .85, [-.6, 0, .6], ['≤ −0.6', '0', '≥ 0.6'], 'partial r')
    class_legend(C, MARGIN + 1.3, yk - .1)
    hits = int((q1 < .05).sum())
    held = int(((q1 < .05) & (q2 < .05) & (np.sign(r1) == np.sign(r2))).sum())
    C.text(MARGIN + 5.0, yk - .12, f'Dot: BH q < 0.05 within each family (all 85 states).\n{hits} hits against the healthy donors; '
           f'{held} also\nagainst the other diseases. {int((q2 < .05).sum())} differences between\nSCGT00 diseases '
           '(not from the shared controls).', fontsize=5, color=GRAY, linespacing=1.3)
    return C


# ------------------------------------------------------------------------------------------------ pages 3-4
def forest_hits(d):
    comb = d['comb']
    hits = comb[comb.q < .05].copy()
    hits['dorder'] = hits.disease.map(list(DX).index)
    hits = hits.sort_values(['dorder', 'q'])
    half = len(hits) / 2
    cut = min({i for i in range(1, len(hits)) if hits.disease.iloc[i] != hits.disease.iloc[i - 1]}, key=lambda i: abs(i - half))
    return hits, cut


def p_forest(k, d, part):
    hits, cut = forest_hits(d)
    comb = d['comb']
    sel = hits.iloc[:cut] if part == 0 else hits.iloc[cut:]
    dis = ', '.join(dict.fromkeys(DX[x] for x in sel.disease))
    C = page(k, f'Cross-study combination of disease effects · {dis}',
             f'The {len(hits)} state × disease results with combined BH q < 0.05 ({len(comb)} combined tests, all 85 states); '
             f'{"rows " + str(1) + "–" + str(cut) if part == 0 else "rows " + str(cut + 1) + "–" + str(len(hits))}. '
             'Effects in percentage points of the population.')
    prim = d['eff'][d['eff'].analysis.eq('primary') & d['eff'].reason.eq('estimated')].set_index(['feature', 'disease']).sort_index()
    y0 = TOP + .3
    cols = ((MARGIN, 'State'), (2.25, 'Disease'), (3.6, 'Effect by study (HC3 95% CI)'), (5.75, 'Combined (pp)'),
            (6.85, 'I²'), (7.2, 'same\nsign'), (7.62, 'q'))
    for x, t in cols:
        C.text(x, y0, t, fontsize=6, weight='bold', color=NAVY, linespacing=1.0)
    rh = min(.665, (BOTTOM - (y0 + .36) - .5) / len(sel))   # tighter rows when a page has > 12 (2026-11-29: SLE has 15)
    for i, v in enumerate(sel.itertuples()):
        y = y0 + .36 + i * rh
        it = names.at[v.feature, 'interpretation']
        C.text(MARGIN, y, short(v.feature), fontsize=6, color=lineage_color(v.feature), weight='bold')
        nl = text_lines(C, MARGIN, y + .13, wrap_text(C, state_name(v.feature), 2.25 - MARGIN - .12, 5), fontsize=5, color=GRAY)
        C.text(MARGIN, y + .25 + (nl - 1) * .085, INTERP_SHORT[it], fontsize=5,
               color=INTERP_COLOR[it] if it != 'cell program' else GRAY)
        C.text(2.25, y + .1, DX[v.disease], fontsize=6, color=NAVY)
        st = prim.loc[(v.feature, v.disease)]
        st = st if isinstance(st, pd.DataFrame) else st.to_frame().T
        ax = C.ax(3.6, y, 1.95, .34)
        lim = 1.15 * max(np.abs(st[['ci_low', 'ci_high']].to_numpy(float)).max(), abs(v.effect_pp) + 1.96 * v.se)
        for j, s in enumerate(st.itertuples()):
            col = POS if s.effect_pp > 0 else NEG
            ax.plot([s.ci_low, s.ci_high], [j, j], color=col, lw=.8)
            ax.plot(s.effect_pp, j, 'o', color=col, ms=2.6, mfc=col if s.q < .05 else 'white', mew=.6)
        kk = len(st)
        lo, hi = v.effect_pp - 1.96 * v.se, v.effect_pp + 1.96 * v.se
        ax.plot([lo, hi], [kk, kk], color=NAVY, lw=1.0)
        ax.plot(v.effect_pp, kk, 'D', color=NAVY, ms=3)
        ax.axvline(0, color=MUTED, lw=.5, ls=(0, (3, 2)))
        ax.set_xlim(-lim, lim)
        ax.set_ylim(kk + .6, -.6)
        ax.set_yticks(range(kk + 1), [STUDY.get(s, s) for s in st.study] + ['combined'], fontsize=5)
        ax.tick_params(axis='x', labelsize=5, length=1.5, pad=1)
        ax.tick_params(axis='y', length=0, pad=2)
        ax.xaxis.set_major_locator(plt.MaxNLocator(5, symmetric=True))
        light_spines(ax)
        C.text(5.75, y + .1, f'{mn(v.effect_pp, 1)} ({mn(lo, 1)} to {mn(hi, 1)})', fontsize=5.5, color=NAVY)
        C.text(6.85, y + .1, f'{100 * v.I2:.0f}%', fontsize=5.5, color=NAVY)
        C.text(7.2, y + .1, f'{int(v.same_sign)}/{int(v.studies)}', fontsize=5.5,
               color=NAVY if v.same_sign == v.studies else '#c0392b')
        C.text(7.62, y + .1, f'{v.q:.1e}' if v.q < .001 else f'{v.q:.3f}', fontsize=5.5, color=NAVY)
    yk = y0 + .36 + len(sel) * rh + .05
    key_legend(C, MARGIN, yk, 7.6, .2,
               [dot("study's own BH q < 0.05", GRAY), dot('not significant in the study', GRAY, open_=True),
                Line2D([0], [0], ls='-', lw=1, color=POS, label='positive effect'),
                Line2D([0], [0], ls='-', lw=1, color=NEG, label='negative effect'),
                dot('combined (fixed effect) ± 1.96 SE', NAVY, marker='D')], ncol=5)
    C.text(MARGIN, yk + .2, 'Red "same sign" fraction: the studies disagree in direction. I²: share of variation between the studies '
           'beyond chance.', fontsize=5, color=GRAY)
    return C


# ------------------------------------------------------------------------------------------------ page 5
def p_coverage(k, d):
    eff, elig = d['eff'], d['elig']
    C = page(k, 'Coverage of every disease contrast and the Perez batch sensitivity')
    prim = eff[eff.analysis.eq('primary')]
    interp = prim.interpretation.isin(INTERP)
    rows = []
    for (dd, s), g in prim.groupby(['disease', 'study']):
        e = elig[elig.disease.eq(dd) & elig.study.eq(s)]
        est = g.reason.eq('estimated')
        why = g.loc[~est, 'reason'].value_counts()
        rows.append(dict(disease=dd, study=s, linked=f'{int(e.linked_cases.max())}/{int(e.linked_controls.max())}',
                         eligible=f'{int(e.eligible_cases.max())}/{int(e.eligible_controls.max())}',
                         tests=f'{int(est.sum())} ({int((est & interp[g.index]).sum())})',
                         hits=f'{int((g.q < .05).sum())} ({int(((g.q < .05) & interp[g.index]).sum())})',
                         reason='' if est.all() else (why.index[0] if not est.any() else f'{int((~est).sum())} states: {why.index[0]}')))
    tab = pd.DataFrame(rows)
    tab['o'] = tab.disease.map(list(DX).index)
    tab = tab.sort_values(['o', 'study'])
    C.panel(MARGIN, TOP, 'A', 'Every within-study disease contrast')
    C.text(MARGIN, TOP + .2, 'Cases / controls linked to the clinical table and eligible after cell depth (≥ 30 cells) and state '
           'coverage (≥ 0.5), complete age and sex, shared assay strata and age bands (largest population).', fontsize=5.5,
           color=GRAY)
    cols = [(MARGIN, 'Disease'), (1.1, 'Study'), (2.05, 'Linked'), (2.55, 'Eligible'), (3.1, 'Tests (65)'),
            (3.75, 'q < 0.05 (65)'), (4.55, 'Main reason when not estimable')]
    y0 = TOP + .45
    for x, t in cols:
        C.text(x, y0, t, fontsize=5.8, weight='bold', color=NAVY)
    rh = .165
    rule = C.ax(MARGIN, y0 + .16, 7.6, .001)
    rule.axhline(0, color='#c5cfd4', lw=.5)
    rule.axis('off')
    for i, v in enumerate(tab.itertuples()):
        y = y0 + .23 + i * rh
        active = not v.reason or v.tests != '0 (0)'
        for (x, _), t in zip(cols, (DX[v.disease], STUDY.get(v.study, v.study), v.linked, v.eligible, v.tests, v.hits, v.reason)):
            C.text(x, y, t, fontsize=5.5, color=NAVY if active else MUTED)
    yb = y0 + .23 + len(tab) * rh + .25
    a = eff[eff.study.eq('Perez_SLE') & eff.reason.eq('estimated')]
    m = a[a.analysis.eq('primary')].merge(a[a.analysis.eq('known_batch')], on='feature', suffixes=('', '_kb'))
    C.panel(MARGIN, yb, 'B', f'Perez_SLE with the known processing batch · {len(m)} states estimable in both models')
    ax = C.ax(MARGIN + .45, yb + .35, 2.7, 2.7)
    sig = m.q < .05
    ax.scatter(m.partial_r[~sig], m.partial_r_kb[~sig], s=6, color='#aab6bb', lw=0)
    ax.scatter(m.partial_r[sig], m.partial_r_kb[sig], s=10, color=TEAL, lw=0)
    lim = 1.1 * np.nanmax(np.abs(m[['partial_r', 'partial_r_kb']].to_numpy(float)))
    ax.plot([-lim, lim], [-lim, lim], color=MUTED, lw=.5, ls=(0, (3, 2)))
    ax.axhline(0, color=MUTED, lw=.4)
    ax.axvline(0, color=MUTED, lw=.4)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel('partial r, primary model (all Perez donors)', fontsize=5.5, color=GRAY)
    ax.set_ylabel('partial r, with known processing batch', fontsize=5.5, color=GRAY)
    light_spines(ax, ('left', 'bottom'))
    ax.tick_params(labelsize=5)
    n_kb = int(a.analysis.eq('known_batch').sum())
    key_legend(C, MARGIN + 3.5, yb + .4, 3.5, .3, [dot(f'primary BH q < 0.05 ({int(sig.sum())})', TEAL),
                                                   dot('not significant', '#aab6bb')])
    C.text(MARGIN + 3.5, yb + .8, f'Of the {int(sig.sum())} primary hits, {int((sig & (m.partial_r * m.partial_r_kb > 0)).sum())} keep '
           f'their sign and\n{int((sig & (m.q_kb < .05)).sum())} keep q < 0.05 with the batch term ({n_kb} known-batch tests,\n'
           'BH within the sensitivity family).', fontsize=5.5, color=GRAY, linespacing=1.3)
    return C


# ------------------------------------------------------------------------------------------------ page 6
def p_profiles(k, d):
    prof = d['prof']
    C = page(k, 'Disease × disease across states',
             'Spearman ρ between disease profiles over shared states (≥ 10); each disease takes the median over its studies.')
    measures = [('raw_case_mean', 'All eligible cases'), ('case_mean_matched', 'Cases on model support'),
                ('effect_pp', 'Adjusted case − control')]
    sets = [('all', 'All 85 states'), ('interpretable', '65 interpretable states')]
    dxs = [x for x in DX if x in set(prof['first']) | set(prof['second'])]
    s, gap = 2.6, .14
    x0, y0 = MARGIN + .72, TOP + .5
    for i, (meas, mlab) in enumerate(measures):
        yy = y0 + i * (s + gap)
        C.text(MARGIN, yy + s / 2, mlab, fontsize=6.5, color=NAVY, weight='bold', rotation=90, va='center', ha='left')
        for j, (key, lab) in enumerate(sets):
            sub = prof[prof.state_set.eq(key) & prof.measure.eq(meas)]
            M = np.full((len(dxs), len(dxs)), np.nan)
            for v in sub.itertuples():
                a, b = dxs.index(v.first), dxs.index(v.second)
                M[a, b] = M[b, a] = v.rho
            ax = C.ax(x0 + j * (s + gap), yy, s, s)
            im = heat_grid(ax, M, 1, lw=.35)
            ax.set_xticks(range(len(dxs)), [DX[x] for x in dxs] if i == 2 else [], rotation=60, ha='right',
                          rotation_mode='anchor', fontsize=5)
            ax.set_yticks(range(len(dxs)), [DX[x] for x in dxs] if j == 0 else [], fontsize=5)
            if i == 0:
                ax.set_title(lab, fontsize=6.5, color=NAVY, weight='bold', loc='left', pad=4)
    xc = x0 + 2 * (s + gap) + .15
    cb = C.ax(xc, y0, .06, 1.0)
    bar = plt.colorbar(im, cax=cb, orientation='vertical', ticks=[-1, 0, 1])
    bar.ax.tick_params(labelsize=5, length=1.5, pad=1)
    bar.outline.set_linewidth(.4)
    cb.set_title('ρ', fontsize=5.5, color=GRAY, pad=2)
    C.text(xc, y0 + 1.25, 'Adjusted profiles of\ndiseases tested against\nthe same controls\n(SCGT00) are similar\npartly '
           'for that reason.\n\nGray: fewer than 10\nshared states.', fontsize=5, color=GRAY, linespacing=1.3)
    return C


# ------------------------------------------------------------------------------------------------ page 7
def p_cases(k, d):
    perf, conf = d['perf'], d['conf']
    C = page(k, 'Which disease does a case have? (case vs case)',
             'Case-versus-case classification within one study; no healthy donors, so the SCGT00 tasks are free of the shared controls.')
    tasks = sorted(t for t in perf.task.unique() if ' diseases · ' in t)
    C.panel(MARGIN, TOP + .25, 'A', 'Balanced accuracy by feature set (dashed line: chance)')
    for kk, t in enumerate(tasks):
        z = perf[perf.task.eq(t)].set_index('feature_set').reindex(list(SETS))
        x = MARGIN + .4 + kk * 3.85
        ax = C.ax(x, TOP + 1.05, 3.1, 1.75)
        for j, fs in enumerate(SETS):
            v = z.loc[fs]
            ax.bar(j, v.value, color=SETS[fs][1], edgecolor=SETS[fs][2], lw=.6, width=.68)
            ax.plot([j, j], [v.low, v.high], color=NAVY, lw=.6)
        k_cls = len(z.classes.iloc[0].split(','))
        ax.axhline(1 / k_cls, color=MUTED, lw=.6, ls=(0, (3, 2)))
        ax.set_ylim(0, 1)
        ax.set_xticks(range(len(SETS)), ['base', '+ 65 states', 'states only', f'+ {d["n_stable"]} stable',
                                         f'+ {d["n_unstable"]} unstable'], rotation=35,
                      ha='right', rotation_mode='anchor', fontsize=5.5)
        light_spines(ax, ('left', 'bottom'))
        ax.tick_params(labelsize=5)
        if kk == 0:
            ax.set_ylabel('balanced accuracy', fontsize=5.5, color=GRAY)
        dxs = [DXF.get(c, c) for c in z.classes.iloc[0].split(',')]
        st = t.split(' · ')[1]
        C.text(x, TOP + .6, f'{STUDY.get(st, st)} · {len(dxs)} diseases · {int(z.n.iloc[0])} cases', fontsize=6, color=NAVY,
               weight='bold')
        C.text(x, TOP + .78, ', '.join(dxs), fontsize=5, color=GRAY)
    yb = TOP + 3.35
    C.panel(MARGIN, yb, 'B', 'Confusion matrices (rows: true diagnosis; columns: predicted; % of the row, out of fold)')
    for row, (key, size, yy) in enumerate((('COMBAT', 1.45, yb + .5), ('SCGT00', 2.45, yb + 2.75))):
        t = [t for t in tasks if key in t][0]
        for kk, fs in enumerate(('base', 'base+states')):
            z = conf[conf.task.eq(t) & conf.feature_set.eq(fs)]
            cls = list(dict.fromkeys(z.true))
            M = z.pivot(index='true', columns='predicted', values='fraction').reindex(index=cls, columns=cls).to_numpy()
            ax = C.ax(MARGIN + .65 + kk * (size + .5) + (1.0 if key == 'COMBAT' else 0), yy, size, size)
            ax.imshow(M, cmap='Blues', vmin=0, vmax=1)
            for (i, j), v in np.ndenumerate(M):
                ax.text(j, i, f'{100 * v:.0f}', ha='center', va='center', fontsize=5.5, color='white' if v > .55 else NAVY)
            labels = [DXF.get(c, c) for c in cls]
            ax.set_xticks(range(len(cls)), labels, rotation=40, ha='right', rotation_mode='anchor', fontsize=5.5)
            ax.set_yticks(range(len(cls)), labels if kk == 0 else [], fontsize=5.5)
            ax.tick_params(length=0)
            for sp in ax.spines.values():
                sp.set_linewidth(.4)
            ax.set_title(f'{key} · {"base" if fs == "base" else "base + 65 states"}', fontsize=6, color=NAVY, loc='left', pad=3)
    return C


# ------------------------------------------------------------------------------------------------ page 8
def task_short(t):
    if ' diseases · ' in t:
        nd, st = t.split(' · ')
        return f'{nd} · {STUDY.get(st, st)}'
    return task_label(t)


def stable_rows(perf, tf):
    rows = []
    for t, g in perf.groupby('task', sort=False):
        z = g.set_index('feature_set').delta_base
        rows.append((task_short(t) + ' (CV)', z.get('base+stable'), z.get('base+unstable'), z.get('base+states'), 'cv'))
    for (dx, tr, te), g in tf.groupby(['disease', 'train', 'test'], sort=False):
        z = g.set_index('feature_set').delta_base
        rows.append((f'{DXF.get(dx, dx)} {STUDY.get(tr, tr)} → {STUDY.get(te, te)}', z.get('base+stable'), z.get('base+unstable'),
                     z.get('base+states'), 'transfer'))
    return rows


def p_prediction(k, d):
    perf, tf, imp, eff = d['perf'], d['tf'], d['imp'], d['eff']
    C = page(k, 'Which states carry the diagnostic information, and are they stable?')
    # A: most important states (Figure 4D before 2026-11-29)
    y = TOP
    C.panel(MARGIN, y, 'A', 'Which states carry the information?')
    C.text(MARGIN, y + .2, 'Permutation importance in the base + 65 states models: mean drop of the held-out AUROC or balanced '
           'accuracy when one state is shuffled (12 states with the largest drop in any task).', fontsize=5.5, color=GRAY)
    w = imp.pivot_table(index='feature', columns='task', values='mean')
    top = w.max(axis=1).sort_values(ascending=False).head(12).index.tolist()
    tasks = sorted(w.columns, key=lambda t: (' diseases' in t, list(DX).index(t.split(' vs ')[0]) if ' vs ' in t else 99, t))
    M = w.loc[top, tasks].to_numpy()
    hits = eff[eff.analysis.eq('primary') & (eff.q < .05)]
    assoc = {}
    for f in top:
        h = hits[hits.feature.eq(f)].sort_values('q')
        assoc[f] = (', '.join(dict.fromkeys(f'{DXF.get(x, x)} {"↑" if r > 0 else "↓"}' for x, r in zip(h.disease, h.partial_r)))
                    or '–', len(h))
    # label column: population + state id, the full state name and the associations, one line each
    wl = max(max(text_width(C, short(f), 5.3, True), text_width(C, state_name(f), 5), text_width(C, assoc[f][0], 5))
             for f in top)
    # marker columns sized by the full gene names (2026-11-29: names were cut to 9 characters before)
    markers = {f: own_markers(f, 4) for f in top}
    ncol = max(len(m) for m in markers.values())
    gw = [max(text_width(C, m[j][0], 5, style='italic') for m in markers.values() if len(m) > j) for j in range(ncol)]
    mpad, mbar, mgap = .04, .2, .07          # name to bar, bar width, between columns
    mx = [sum(gw[:j]) + j * (mpad + mbar + mgap) for j in range(ncol)]
    need = mx[-1] + gw[-1] + mpad + mbar
    n, rh = len(top), .29
    x0 = MARGIN + wl + .12
    cw = min(.15, (RIGHT - x0 - .72 - need) / len(tasks))
    ty = y + 1.32
    ax = C.ax(x0, ty, cw * len(tasks), rh * n)
    im = heat_grid(ax, M, .1, lw=.4)
    ax.set_yticks([])
    ax.set_xticks(range(len(tasks)), [('† ' if t.endswith('vs healthy · SCGT00') else '') + task_short(t) for t in tasks],
                  rotation=55, ha='left', rotation_mode='anchor', fontsize=5)
    ax.xaxis.tick_top()
    for tl, t in zip(ax.get_xticklabels(), tasks):
        if t.endswith('vs healthy · SCGT00'):
            tl.set_color(SCGT)
    C.text(MARGIN, ty - .2, 'State · association in Figure 5A (q < 0.05)', fontsize=5.3, color=GRAY)
    for i, f in enumerate(top):
        yc = ty + rh * (i + .5)
        C.text(MARGIN, yc - .085, short(f), fontsize=5.3, color=lineage_color(f), weight='bold', va='center')
        C.text(MARGIN, yc, state_name(f), fontsize=5, color=GRAY, va='center')
        txt, nh = assoc[f]
        C.text(MARGIN, yc + .085, txt, fontsize=5, color=NAVY if nh else MUTED, va='center')
    xs = x0 + cw * len(tasks) + .12
    stab = imp.drop_duplicates('feature').set_index('feature').icc
    bx = C.ax(xs, ty, .5, rh * n)
    bx.barh(range(n), [stab.get(f, np.nan) for f in top], height=.55,
            color=[('#2b6f9e' if stab.get(f, 0) >= .5 else '#d07a2e' if stab.get(f, 1) < .1 else '#9aa5ab') for f in top])
    bx.axvline(0, color=MUTED, lw=.5)
    bx.set_xlim(-.2, 1)
    bx.set_ylim(n - .5, -.5)
    bx.set_yticks([])
    bx.set_xticks([0, 1])
    light_spines(bx)
    bx.tick_params(labelsize=5)
    C.text(xs, ty - .2, 'ICC', fontsize=5.3, color=GRAY)
    xm = xs + .6
    C.text(xm, ty - .2, 'Top 4 markers · fraction of donors with Δ > 0', fontsize=5.3, color=GRAY)
    for i, f in enumerate(top):
        yy = ty + rh * i
        for j, (gene, frac) in enumerate(markers[f]):
            xx = xm + mx[j]
            C.text(xx, yy + rh / 2, gene, fontsize=5, color=NAVY, style='italic', va='center')
            sb = C.ax(xx + gw[j] + mpad, yy + rh / 2 - .03, mbar, .06)
            sb.barh(0, 1, color='#e3e9ec', height=1)
            sb.barh(0, frac, color=NAVY if frac >= .7 else '#b07d10' if frac >= .5 else '#c0392b', height=1)
            sb.set_xlim(0, 1)
            sb.axis('off')
    yk = ty + rh * n + .22
    hcolorbar(C, im, x0, yk + .1, .9, [-.1, 0, .1], ['≤ −0.1', '0', '≥ 0.1'], 'importance')
    key_legend(C, x0 + 1.25, yk, RIGHT - x0 - 1.25, .3,
               [Line2D([0], [0], marker='s', ls='', ms=3, color='#2b6f9e', label='ICC ≥ 0.5 (stable)'),
                Line2D([0], [0], marker='s', ls='', ms=3, color='#d07a2e', label='ICC < 0.1 (unstable)'),
                Line2D([0], [0], marker='s', ls='', ms=3, color=NAVY, label='marker support ≥ 0.7'),
                Line2D([0], [0], marker='s', ls='', ms=3, color='#b07d10', label='0.5–0.69'),
                Line2D([0], [0], marker='s', ls='', ms=3, color='#c0392b', label='< 0.5'),
                Line2D([0], [0], marker='s', ls='', ms=3, color=SCGT, label='† SCGT00 vs healthy task')], ncol=3)
    # B: stable vs unstable states (Figure 4E before 2026-11-29)
    yb = yk + .62
    C.panel(MARGIN, yb, 'B', 'Stable or unstable?')
    rows = stable_rows(perf, tf)
    pts = pd.DataFrame([(r[0], r[2], r[1], r[4]) for r in rows], columns=['task', 'unstable', 'stable', 'kind']).dropna()
    ax = C.ax(MARGIN + .4, yb + .45, 2.3, 2.3)
    for kind, mk, col in (('cv', 'o', TEAL), ('transfer', 'D', '#2b6f9e')):
        z = pts[pts.kind.eq(kind)]
        ax.scatter(z.unstable, z.stable, s=8, marker=mk, c=col, lw=0, alpha=.9)
    lim = (-.35, .35)
    ax.plot(lim, lim, color=MUTED, lw=.5, ls=(0, (3, 2)))
    ax.axhline(0, color=MUTED, lw=.4)
    ax.axvline(0, color=MUTED, lw=.4)
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ax.set_xlabel(f'Δ with the {d["n_unstable"]} unstable states', fontsize=5.5, color=GRAY)
    ax.set_ylabel(f'Δ with the {d["n_stable"]} stable states', fontsize=5.5, color=GRAY)
    light_spines(ax, ('left', 'bottom'))
    ax.tick_params(labelsize=5)
    ax.legend(handles=[dot('within study (CV)', TEAL), dot('transfer', '#2b6f9e', marker='D', ms=2.5)], fontsize=5,
              frameon=False, loc='upper left', handletextpad=.1, borderaxespad=.2)
    above = int((pts.stable > pts.unstable).sum())
    C.text(MARGIN + .4, yb + 3.15, f'Stable > unstable in {above} of {len(pts)} tasks;\nmedian gain {mn(pts.stable.median())} '
           f'(stable) vs {mn(pts.unstable.median())} (unstable).', fontsize=5.3, color=GRAY, linespacing=1.3)
    # C: every task (old S3 page 7)
    xc = MARGIN + 3.0
    C.panel(xc, yb, 'C', 'Every task')
    nr = len(rows)
    rr = .148
    ax = C.ax(xc + 1.35, yb + .45, 3.15, rr * nr)
    for i, (lab, s, u, a, _) in enumerate(rows):
        ax.plot([s, u], [i, i], color='#d5dde1', lw=.8)
        ax.scatter(s, i, s=7, color=SETS['base+stable'][1], zorder=3, lw=0)
        ax.scatter(u, i, s=7, color=SETS['base+unstable'][1], zorder=3, lw=0)
        ax.scatter(a, i, s=10, marker='|', color=NAVY, zorder=4, lw=.8)
    ax.set_yticks(range(nr), [r[0] for r in rows], fontsize=5)
    ax.tick_params(axis='y', length=0, pad=2)
    ax.axvline(0, color=MUTED, lw=.5, ls=(0, (3, 2)))
    ax.set_ylim(nr - .5, -.5)
    ax.set_xlim(-.45, .45)
    light_spines(ax)
    ax.tick_params(axis='x', labelsize=5)
    ax.set_xlabel('Δ AUROC or balanced accuracy vs base', fontsize=5.5, color=GRAY)
    ax.legend(handles=[dot(f'+ {d["n_stable"]} stable', SETS['base+stable'][1]),
                       dot(f'+ {d["n_unstable"]} unstable', SETS['base+unstable'][1]),
                       Line2D([0], [0], marker='|', ls='', color=NAVY, ms=4, label='+ all 65')],
              fontsize=5, frameon=False, loc='lower left', bbox_to_anchor=(0, 1.0), ncol=3, handletextpad=.2, borderaxespad=.2)
    return C


# ------------------------------------------------------------------------------------------------ page 9
def volcano(ax, x, p, color, s=1.2, alpha=.35):
    ax.scatter(x, -np.log10(p), s=s, c=color, alpha=alpha, lw=0, rasterized=True)
    light_spines(ax, ('left', 'bottom'))
    ax.tick_params(labelsize=5)


def sepsis_note(hits):
    """How many sepsis donors the between-group hits rest on (replaces the fixed 'Both ... 16 donors', 2026-11-29)."""
    ns = ' or '.join(str(n) for n in sorted({int(v) for v in hits.n_b}))
    lead = {1: 'The sepsis side of the pair rests', 2: 'Both pairs rest'}.get(len(hits), f'All {len(hits)} pairs rest')
    return f'{lead} on {ns} sepsis donors.'


def p_plasma(k, d):
    plasma, within, between, pcover = d['plasma'], d['within'], d['between'], d['pcover']
    C = page(k, 'State × plasma protein')
    y = TOP
    C.panel(MARGIN, y, 'A', 'Summary of the plasma screens')
    n_pool, n_within = int((plasma.q_global < .05).sum()), int((within.q < .05).sum())
    C.text(MARGIN, y + .2, 'Same-draw partial rank correlations; ' + (
        'no pair passes BH q < 0.05 in the pooled or within-group screens.' if not n_pool + n_within else
        f'{n_pool} pairs pass BH q < 0.05 in the pooled screen, {n_within} in the within-group screens.'),
        fontsize=5.5, color=GRAY)
    vx = C.ax(MARGIN + .35, y + .65, 2.75, 1.75)
    for pl, col in PLATFORM_COLOR.items():
        z = plasma[plasma.platform.eq(pl)]
        volcano(vx, z.rho, z.p, col, s=.8)
    top3 = plasma.nsmallest(3, 'p')
    for i, v in enumerate(top3.itertuples(), 1):
        vx.annotate(str(i), (v.rho, -np.log10(v.p)), xytext=(2, 1), textcoords='offset points', fontsize=5, color=NAVY,
                    weight='bold')
        C.text(MARGIN + .35, y + 2.75 + (i - 1) * .13, f'{i}  {v.protein} × {short(v.state)} ({v.platform.split(" · ")[0]})  '
               f'ρ {mn(v.rho)}, P {sci(v.p)}, q {v.q_global:.2f}', fontsize=5, color=NAVY)
    vx.set_xlim(-.62, .62)
    vx.set_xlabel('partial ρ', fontsize=5.5, color=GRAY)
    vx.set_ylabel('−log₁₀ P', fontsize=5.5, color=GRAY)
    vx.set_title(f'Pooled screen · {len(plasma):,} tests · smallest q {plasma.q_global.min():.2f}', fontsize=6, loc='left',
                 color=NAVY, weight='bold', pad=3)
    vx.legend(handles=[dot(kk, c) for kk, c in PLATFORM_COLOR.items()], fontsize=5, frameon=False, loc='upper left',
              handletextpad=.1, borderaxespad=0)
    cv = pcover.set_index('platform')
    tx = MARGIN + 3.65
    rows = [('Screen', 'donors', 'tests', 'q < 0.05')]
    for pl in PLATFORM_COLOR:
        z = plasma[plasma.platform.eq(pl)]
        rows.append((f'Pooled · {pl}', f'{int(cv.at[pl, "paired_donors"])}', f'{len(z):,}', f'{int((z.q_global < .05).sum())}'))
    for pl in ('COMBAT · Luminex', 'COMBAT · timsTOF'):
        for grp in ('COVID-19', 'Sepsis'):
            z = within[within.platform.eq(pl) & within.group.eq(grp)]
            if len(z):
                rows.append((f'{grp} only · {pl.split(" · ")[1]}', f'{int(z.n.max())}', f'{len(z):,}', f'{int((z.q < .05).sum())}'))
    rows.append(('COVID-19 vs sepsis (Δρ)', '', f'{len(between):,}', f'{int((between.q < .05).sum())}'))
    for i, row in enumerate(rows):
        for v, dx in zip(row, (0, 1.75, 2.3, 2.95)):
            C.text(tx + dx, y + .5 + i * .16, v, fontsize=5.5, color=NAVY if i else GRAY, weight='bold' if i == 0 else 'normal')
    hits = between[between.q < .05].sort_values('q')
    yb = y + .5 + len(rows) * .16 + .18
    C.text(tx, yb, 'Pairs passing the between-group screen' + ('' if len(hits) else ': none'), fontsize=6, color=NAVY,
           weight='bold')
    for i, v in enumerate(hits.itertuples()):
        pooled = plasma[plasma.platform.eq(v.platform) & plasma.state.eq(v.state) & plasma.assay.eq(v.assay)]
        pr = mn(pooled.rho.iloc[0]) if len(pooled) else '–'
        C.text(tx, yb + .2 + i * .3, f'{short(v.state)} × {v.protein.split("/")[0]}', fontsize=5.5, color=NAVY)
        C.text(tx, yb + .33 + i * .3, f'COVID-19 ρ {mn(v.rho_a)} (n {v.n_a}) · sepsis {mn(v.rho_b)} (n {v.n_b}) · all {pr} · '
               f'q {v.q:.3f}', fontsize=5, color=GRAY)
    C.text(tx, yb + .3 + len(hits) * .3, 'Covariates: Sound Life age, sex, CMV (earliest draw; ≥ 80% of draws\nabove LOD); '
           'COMBAT diagnosis, age band, sex. Each test: ≥ 20 donors\n(≥ 15 within a group) with ≥ 30 cells of the population and '
           'state\ncoverage ≥ 0.5 in the draw.' + (f'\n{sepsis_note(hits)}' if len(hits) else ''), fontsize=5, color=GRAY,
           linespacing=1.3)
    # B: pooled screen by platform (old S3 page 11)
    yp = y + 3.3
    C.panel(MARGIN, yp, 'B', 'Pooled screen by platform: all tests and the ten proteins with the smallest P')
    for i, pl in enumerate(PLATFORM_COLOR):
        z = plasma[plasma.platform.eq(pl)]
        x = MARGIN + i * 2.6
        C.text(x, yp + .3, pl, fontsize=6, color=NAVY, weight='bold')
        C.text(x, yp + .45, f'{int(cv.at[pl, "paired_donors"])} donors · {z.assay.nunique():,} assays · {len(z):,} tests · '
               f'min q {z.q_global.min():.2f}', fontsize=5, color=GRAY)
        ax = C.ax(x + .3, yp + .72, 2.0, 1.85)
        volcano(ax, z.rho, z.p, PLATFORM_COLOR[pl], s=1.2)
        ax.set_xlim(-.7, .7)
        ax.set_xlabel('partial ρ', fontsize=5.5, color=GRAY)
        if i == 0:
            ax.set_ylabel('−log₁₀ P', fontsize=5.5, color=GRAY)
        best = z.sort_values('p').drop_duplicates('protein').head(10)
        # full protein names (2026-11-29: cut to 15 characters before); Luminex assays carry synonym lists
        # ('CXCL10/IP-10/CRG-2'), of which the first name is shown, as elsewhere on these pages. The bars start right of
        # the longest label and narrow (from 0.85 in) when the labels need the room.
        labels = [f'{p.split("/")[0]} × {short(s)}' for p, s in zip(best.protein, best.state)]
        bl = x + max(1.12, .05 + max(text_width(C, s, 5) for s in labels) + .06)
        bw = min(.85, x + 2.6 - .45 - bl)
        bx = C.ax(bl, yp + 3.05, bw, .19 * len(best))
        bx.barh(range(len(best)), best.rho, color=[POS if v > 0 else NEG for v in best.rho], height=.62)
        bx.set_yticks(range(len(best)), labels, fontsize=5)
        bx.set_ylim(len(best) - .5, -.5)
        for kk, v in enumerate(best.itertuples()):
            bx.text(1.04, kk, f'P {sci(v.p)}', va='center', fontsize=5, color=GRAY, transform=bx.get_yaxis_transform(),
                    clip_on=False)
        bx.set_xlim(-.7, .7)
        bx.set_xticks([-.5, 0, .5], ['−0.5', '0', '+0.5'])
        bx.axvline(0, color=NAVY, lw=.5)
        bx.set_xlabel('partial ρ', fontsize=5.5, color=GRAY)
        light_spines(bx, ('bottom',))
        bx.tick_params(axis='y', length=0, pad=2)
        bx.tick_params(labelsize=5)
    return C


# ------------------------------------------------------------------------------------------------ page 10
def p_plasma_groups(k, d):
    within, between = d['within'], d['between']
    C = page(k, 'Plasma proteins · within COMBAT diagnosis groups and COVID-19 vs sepsis',
             f'Within-group screens: {len(within):,} tests, BH over all ({int((within.q < .05).sum())} with q < 0.05). '
             f'Between-group differences (Fisher z): {len(between):,} tests ({int((between.q < .05).sum())} with q < 0.05).')
    y = TOP + .3
    C.panel(MARGIN, y, 'A', 'Within-group screens')
    ctx = within.groupby(['platform', 'group']).size().index.tolist()
    for i, (pl, grp) in enumerate(ctx):
        z = within[within.platform.eq(pl) & within.group.eq(grp)]
        x = MARGIN + .35 + i * 2.55
        ax = C.ax(x, y + .62, 2.0, 1.75)
        volcano(ax, z.rho, z.p, PLATFORM_COLOR[pl], s=1.4, alpha=.4)
        ax.set_xlim(-1, 1)
        ax.set_xlabel('partial ρ', fontsize=5.5, color=GRAY)
        if i == 0:
            ax.set_ylabel('−log₁₀ P', fontsize=5.5, color=GRAY)
        ax.set_title(f'{grp} · {pl.split(" · ")[1]} · n ≤ {int(z.n.max())}\n{len(z):,} tests · smallest q {z.q.min():.2f}',
                     fontsize=5.5, loc='left', color=NAVY, pad=3)
    yb = y + 2.85
    C.panel(MARGIN, yb, 'B', 'COVID-19 vs sepsis (Luminex)')
    bx = C.ax(MARGIN + .35, yb + .4, 2.35, 2.4)
    volcano(bx, between.delta_rho, between.p, '#8a9ba3', s=2, alpha=.5)
    hit = between[between.q < .05]
    bx.scatter(hit.delta_rho, -np.log10(hit.p), s=10, color=TEAL, lw=0)
    for v in hit.itertuples():
        bx.annotate(f'{v.protein.split("/")[0]} × {short(v.state)}', (v.delta_rho, -np.log10(v.p)), xytext=(-3, 2),
                    textcoords='offset points', fontsize=5, color=NAVY, ha='right')
    bx.set_xlim(-2, 2)
    bx.set_xlabel('ρ COVID-19 − ρ sepsis', fontsize=5.5, color=GRAY)
    bx.set_ylabel('−log₁₀ P', fontsize=5.5, color=GRAY)
    bx.set_title(f'{len(between):,} tests' + ('' if len(hit) else ' · none with q < 0.05'), fontsize=5.5, loc='left',
                 color=NAVY, pad=3)
    pops = list(dict.fromkeys(s.split('/')[0] for s in between.state))
    C.text(MARGIN, yb + 3.3, 'Tested: populations with ≥ 15 sepsis donors whose draws have the population\'s states '
           f'(≥ 30 cells, state coverage ≥ 0.5): {", ".join(pop_name(g) for g in pops)}.', fontsize=5, color=GRAY)
    if not len(hit):    # 2026-11-29: no between-group pair passes after the coverage rule; panel C only with pairs
        return C
    words = {1: 'The between-group pair', 2: 'The two between-group pairs'}
    C.panel(MARGIN + 3.0, yb, 'C', f'{words.get(len(hit), f"The {len(hit)} between-group pairs")}, by group')
    lu, lum = combat_luminex()
    for i, v in enumerate(hit.sort_values('q').itertuples()):
        for j, (grp, n_exp, rho_exp, col) in enumerate((('COVID-19', v.n_a, v.rho_a, '#6d8fb3'), ('Sepsis', v.n_b, v.rho_b, '#c0392b'))):
            dd = lu[lu.group.eq(grp)][[v.state, 'Age', 'Sex']].join(lum[v.assay]).dropna()
            e = residual_ranks(dd, [v.state, v.assay])
            rho = float(np.corrcoef(e.T)[0, 1])
            assert len(dd) == n_exp and np.isclose(rho, rho_exp, atol=1e-6), (v.state, grp, len(dd), n_exp, rho, rho_exp)
            ax = C.ax(MARGIN + 3.4 + j * 2.25, yb + .4 + i * 2.55, 1.85, 1.85)
            ax.scatter(e[:, 0], e[:, 1], s=6, color=col, alpha=.75, lw=0)
            ax.set_xlabel(f'{short(v.state)} (adjusted rank)', fontsize=5.5, color=GRAY)
            ax.set_ylabel(f'{v.protein.split("/")[0]} (adjusted rank)', fontsize=5.5, color=GRAY)
            light_spines(ax, ('left', 'bottom'))
            ax.tick_params(labelsize=5)
            ax.set_title(f'{grp} · ρ {mn(rho)} · n = {len(dd)}', fontsize=5.8, loc='left', color=NAVY, weight='bold', pad=3)
    C.text(MARGIN, yb + .4 + max(2, len(hit)) * 2.55 + .05, 'Points: COMBAT donors (one draw each); axes: within-group ranks '
           'after regressing age band and sex, scaled to unit variance. ' + sepsis_note(hit), fontsize=5, color=GRAY)
    return C


# ------------------------------------------------------------------------------------------------ build
def load():
    eff = pd.read_table(RES / 'study_effects.tsv.gz')
    return dict(eff=eff, prim=eff[eff.analysis.eq('primary')], comb=pd.read_table(RES / 'disease_combined.tsv'),
                elig=pd.read_table(RES / 'eligibility.tsv'), prof=pd.read_table(RES / 'disease_profile_correlations.tsv.gz'),
                plasma=pd.read_table(RES / 'plasma_associations.tsv.gz'), pcover=pd.read_table(RES / 'plasma_coverage.tsv'),
                within=pd.read_table(RES / 'plasma_within.tsv.gz'), between=pd.read_table(RES / 'plasma_between.tsv.gz'),
                scgt=pd.read_table(RES / 'scgt00_vs_other_diseases.tsv'), perf=pd.read_table(RES5 / 'performance.tsv'),
                tf=pd.read_table(RES5 / 'transfer.tsv'), conf=pd.read_table(RES5 / 'confusion.tsv'),
                imp=pd.read_table(RES5 / 'importance.tsv'), **stable_counts())


def stable_counts():
    """Sizes of the stable (ICC >= 0.5) and unstable (ICC < 0.1) interpretable-state sets of f5_models.py, from the same
    traits/results/stability.tsv (replaces the fixed 16 / 29 of the labels, 2026-11-29)."""
    icc = pd.read_table(BASE / 'traits' / 'results' / 'stability.tsv').set_index('feature').icc.reindex(FEATURES)
    return dict(n_stable=int((icc >= .5).sum()), n_unstable=int((icc < .1).sum()))


MAKERS = [p_disease, p_scgt, lambda k, d: p_forest(k, d, 0), lambda k, d: p_forest(k, d, 1), p_coverage, p_profiles, p_cases,
          p_prediction, p_plasma, p_plasma_groups]
assert len(MAKERS) == N_PAGES


def build(makers, load_data, name, which=None, preview=None):
    """Draw the pages of a paged figure (makers: functions (k, d) -> LetterCanvas), report check_page for each, and save
    figures/letter/<name>.pdf + <name>_p<k>.png; with preview (a folder), only the pages in which, as single PNGs."""
    d = load_data()
    pages, clean = [], True
    for k, make in enumerate(makers, 1):
        if which and k not in which:
            continue
        C = make(k, d)
        probs = check_page(C)
        clean &= not probs
        print(f'page {k}: check_page', probs or 'clean', flush=True)
        if preview:
            preview.mkdir(exist_ok=True)
            C.fig.savefig(preview / f'{name}_p{k}.png', dpi=200)
            plt.close(C.fig)
        else:
            pages.append(C)
    if not preview:
        save_pages(pages, name)
        print(f'{name.replace("_", " ")} (letter) written:', len(pages), 'pages', flush=True)
    return clean


# build_pages() (the writer of the retired 10-page figures/letter/Figure_S4) was removed on 2026-11-29 so that nothing
# here can overwrite the combined Figure S4 of letter_disease.py.
NOTE = ('letter_s4.py writes nothing: its pages are pages 3-12 of Figure S4, built by letter_disease.py '
        '(plasma atlas: letter_s4_atlas.py).')

if __name__ == '__main__':
    print(NOTE, flush=True)
