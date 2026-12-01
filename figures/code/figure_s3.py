"""Figure S3: supplementary pages for Figure 4 (states and disease; former Figures 3 and 5), all 85 states.

usage: figure_s3.py [pages] [atlas]      (default: both)

pages: figures/Figure_S3.pdf (+ Figure_S3_p<k>.png)
  1 state x disease for all 85 states, with the interpretation class
  2 SCGT00: case vs healthy (Figure 4A) next to each disease against the other SCGT00 diseases
  3 forest plots of every cross-study combined result with q < 0.05
  4 coverage of every disease x study contrast; Perez_SLE known-batch sensitivity
  5 disease x disease for the three profile measures, all 85 and the 65 interpretable states
  6 case vs case classification (former Figure 5C)
  7 stable or unstable states, every task (former Figure 5D)
  8 state x state for the 65 interpretable states with the supported pairs (former Figure 3C)
  9 state x state for all 85 states, pooled and within-study combined
  10 plasma proteins summary (former Figure 3B)
  11 pooled plasma screen per platform
  12 within-group and COVID-19 vs sepsis plasma screens, with the two between-group pairs
atlas: figures/Figure_S3_plasma_atlas.pdf, every state x assay estimate of every plasma screen.
Inputs: figure3/results/; the scatter plots of page 7 read private/figure3/sample_abundance.tsv.gz and
the COMBAT pairing files (aggregate display only).
"""
import io
import re
import sys
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from scipy.stats import rankdata

from figures import BASE, GRAY, INTERP_COLOR, INTERP_SHORT, MUTED, NAVY, OUT, TEAL, Canvas
from figure3 import (DX, FEATURES, NEG, PLATFORM_COLOR, POS, RES, STUDY, dots, feat_sort, group_rows, heat, lineage_color, mn,
                     names, panel_b, panel_c, sci, short)
from figure5 import panel_cases, panel_stability

ALL = sorted(names.index, key=feat_sort)
PAIR = Path('/public/slst/home/wangwl1/immune_cluster_relationship_20261120/immune_five_figures/plasma_pairing')
N_PAGES = 12
CURRENT = {'k': 0}  # page number, set by build_pages
RES5 = BASE / 'figure5' / 'results'


class Page(Canvas):
    """Canvas for main-figure panels reused on a supplementary page: no panel letter or title."""

    def panel(self, x, y, letter, title, size=13):
        pass  # the page title already names the panel


def title(C, k, head, sub):
    C.text(.3, .25, f'FIGURE S3 · {CURRENT["k"]}/{N_PAGES}', color=TEAL, weight='bold', fontsize=12)
    C.text(.3, .5, head, color=NAVY, weight='bold', fontsize=17)
    C.text(.3, .95, sub, fontsize=8.5, color=GRAY)


def class_strip(C, x, y, h, feats, labels=True, fontsize=5.4, width=30):
    """Interpretation-class squares for the rows, carrying the row labels on their left."""
    ax = C.ax(x, y, .13, h)
    ax.imshow([[mcolors.to_rgb(INTERP_COLOR[names.at[f, 'interpretation']])] for f in feats], aspect='auto',
              interpolation='nearest')
    ax.set_xticks([])
    if labels:
        ax.set_yticks(range(len(feats)), [short(f, width) for f in feats], fontsize=fontsize)
        for tl, f in zip(ax.get_yticklabels(), feats):
            tl.set_color(lineage_color(f))
    else:
        ax.set_yticks([])
    ax.tick_params(length=0, pad=2)
    for sp in ax.spines.values():
        sp.set_visible(False)
    return ax


def class_legend(C, x, y):
    for i, (k, c) in enumerate(INTERP_COLOR.items()):
        sw = C.ax(x + (i % 3) * 2.2, y + (i // 3) * .2, .14, .1)
        sw.imshow([[mcolors.to_rgb(c)]], aspect='auto')
        sw.axis('off')
        C.text(x + (i % 3) * 2.2 + .2, y + (i // 3) * .2 - .02, INTERP_SHORT[k], fontsize=6.5, color=GRAY)


# ------------------------------------------------------------------------------------------------ pages
def page_disease(eff, comb):
    prim = eff[eff.analysis.eq('primary')]
    est = prim[prim.reason.eq('estimated')]
    contrasts = sorted(est[['disease', 'study']].drop_duplicates().itertuples(index=False, name=None),
                       key=lambda c: (list(DX).index(c[0]), c[1]))
    size = est.groupby(['disease', 'study'])[['cases', 'controls']].max()
    E = prim.set_index(['feature', 'disease', 'study'])
    n = len(ALL)
    r = np.array([[E.partial_r.get((f, d, s), np.nan) for d, s in contrasts] for f in ALL])
    q = np.array([[E.q.get((f, d, s), np.nan) for d, s in contrasts] for f in ALL])
    multi = [d for d in DX if comb.disease.eq(d).any()]
    Cb = comb.set_index(['feature', 'disease'])
    cr = np.array([[Cb.partial_r_median.get((f, d), np.nan) for d in multi] for f in ALL])
    cq = np.array([[Cb.q.get((f, d), np.nan) for d in multi] for f in ALL])
    agree = np.array([[Cb.same_sign.get((f, d), 0) == Cb.studies.get((f, d), -1) for d in multi] for f in ALL])
    h = .13 * n
    C = Canvas(11.5, h + 4.3)
    title(C, 1, 'State × disease · all 85 states',
          'Figure 4A with every state. Square left of each row: interpretation class. Dot: BH q < 0.05 over all 85 states.')
    top = 2.05
    x0 = 3.75
    class_strip(C, x0 - .2, top, h, ALL)
    ax = C.ax(x0, top, .27 * len(contrasts), h)
    im = heat(ax, r, vmax=.6)
    dots(ax, q < .05)
    group_rows(ax, ALL)
    ax.set_yticks([])
    ax.set_xticks(range(len(contrasts)), [f'{STUDY.get(s, s)}  {int(size.at[(d, s), "cases"])}/{int(size.at[(d, s), "controls"])}'
                                          for d, s in contrasts], rotation=62, ha='right', fontsize=5.8)
    dl = [d for d, _ in contrasts]
    for d in dict.fromkeys(dl):
        ix = [i for i, v in enumerate(dl) if v == d]
        ax.text(np.mean(ix), -1.0, DX[d], rotation=55, ha='left', va='bottom', fontsize=7, color=NAVY, clip_on=False)
        if ix[0]:
            ax.axvline(ix[0] - .5, color='#7a8a92', lw=.8)
    xm = x0 + .27 * len(contrasts) + .3
    ax2 = C.ax(xm, top, .32 * len(multi), h)
    heat(ax2, cr, vmax=.6)
    dots(ax2, (cq < .05) & agree, size=11)
    yy, xx = np.where((cq < .05) & ~agree)
    ax2.scatter(xx, yy, s=11, facecolors='none', edgecolors='#132c37', linewidths=.7, zorder=3)
    group_rows(ax2, ALL)
    ax2.set_yticks([])
    ax2.set_xticks(range(len(multi)), [DX[d] for d in multi], rotation=62, ha='right', fontsize=6.3)
    ax2.text(-.5, -1.0, 'Across\nstudies', ha='left', va='bottom', fontsize=7, color=NAVY, weight='bold', clip_on=False)
    yb = top + h + 1.0
    cb = C.ax(.45, yb, 1.4, .08)
    plt.colorbar(im, cax=cb, orientation='horizontal', ticks=[-.6, 0, .6]).ax.tick_params(labelsize=6)
    cb.set_title('partial r (saturates at ±0.6)', fontsize=6.4, color=GRAY, pad=2)
    class_legend(C, 2.3, yb)
    C.text(2.3, yb + .5, 'Across studies: filled = combined q < 0.05, same sign in both studies; ring = combined q < 0.05, signs differ.',
           fontsize=6.4, color=GRAY)
    return C


def page_forest(eff, comb):
    hits = comb[comb.q < .05].copy()
    hits['dorder'] = hits.disease.map(list(DX).index)
    hits = hits.sort_values(['dorder', 'q'])
    prim = eff[eff.analysis.eq('primary') & eff.reason.eq('estimated')].set_index(['feature', 'disease']).sort_index()
    rh = .58
    C = Canvas(13.2, 2.3 + rh * len(hits) + .9)
    title(C, 2, 'Cross-study combination of disease effects',
          f'All {len(hits)} state × disease results with fixed-effect combined BH q < 0.05 (of {len(comb)} combined tests, all 85 '
          'states). Per study: effect in percentage points with HC3 95% CI; diamond: combined ± 1.96 SE.')
    y0 = 1.65
    for x, t in ((.3, 'State'), (4.15, 'Disease'), (5.55, 'Effect by study (percentage points of the population)'),
                 (9.75, 'Combined (pp)'), (11.25, 'I²'), (11.8, 'same sign'), (12.6, 'q')):
        C.text(x, y0, t, fontsize=7.5, weight='bold', color=NAVY)
    for i, v in enumerate(hits.itertuples()):
        y = y0 + .3 + i * rh
        C.text(.3, y + .06, short(v.feature, 34), fontsize=6.8, color=lineage_color(v.feature), weight='bold')
        C.text(.3, y + .23, INTERP_SHORT[names.at[v.feature, 'interpretation']], fontsize=5.8,
               color=INTERP_COLOR[names.at[v.feature, 'interpretation']] if names.at[v.feature, 'interpretation'] != 'cell program' else GRAY)
        C.text(4.15, y + .12, DX[v.disease], fontsize=7, color=NAVY)
        st = prim.loc[(v.feature, v.disease)]
        st = st if isinstance(st, pd.DataFrame) else st.to_frame().T
        ax = C.ax(5.95, y, 3.4, rh * .72)
        lim = 1.15 * max(np.abs(st[['ci_low', 'ci_high']].to_numpy(float)).max(), abs(v.effect_pp) + 1.96 * v.se)
        for k, s in enumerate(st.itertuples()):
            col = POS if s.effect_pp > 0 else NEG
            ax.plot([s.ci_low, s.ci_high], [k, k], color=col, lw=1.1)
            ax.plot(s.effect_pp, k, 'o', color=col, ms=3.6, mfc=col if s.q < .05 else 'white', mew=.9)
        kk = len(st)
        ax.plot([v.effect_pp - 1.96 * v.se, v.effect_pp + 1.96 * v.se], [kk, kk], color=NAVY, lw=1.4)
        ax.plot(v.effect_pp, kk, 'D', color=NAVY, ms=4.2)
        ax.axvline(0, color=MUTED, lw=.6, ls=(0, (3, 2)))
        ax.set_xlim(-lim, lim)
        ax.set_ylim(kk + .6, -.6)
        ax.set_yticks(range(kk + 1), [STUDY.get(s, s) for s in st.study] + ['combined'], fontsize=5.4)
        ax.tick_params(axis='x', labelsize=5.4, length=1.5, pad=1)
        ax.tick_params(axis='y', length=0, pad=1)
        for sp in ('top', 'right', 'left'):
            ax.spines[sp].set_visible(False)
        lo, hi = v.effect_pp - 1.96 * v.se, v.effect_pp + 1.96 * v.se
        C.text(9.75, y + .12, f'{mn(v.effect_pp, 1)} ({mn(lo, 1)} to {mn(hi, 1)})', fontsize=6.6, color=NAVY)
        C.text(11.25, y + .12, f'{100 * v.I2:.0f}%', fontsize=6.6, color=NAVY)
        C.text(11.8, y + .12, f'{int(v.same_sign)}/{int(v.studies)}', fontsize=6.6,
               color=NAVY if v.same_sign == v.studies else '#c0392b')
        C.text(12.6, y + .12, f'{v.q:.1e}' if v.q < .001 else f'{v.q:.3f}', fontsize=6.6, color=NAVY)
    C.text(.3, 2.0 + rh * len(hits) + .15, 'Filled study dot: that study\'s own test has BH q < 0.05. Combined estimates assume a common '
           'effect; I² gives the share of variation between the two studies beyond chance. Red “same sign”: the studies disagree '
           'in direction.', fontsize=6.6, color=GRAY)
    return C


def page_coverage(eff, elig):
    prim = eff[eff.analysis.eq('primary')]
    interp = prim.interpretation.isin(['cell program', 'activation / immediate-early', 'interferon response'])
    rows = []
    for (d, s), g in prim.groupby(['disease', 'study']):
        e = elig[elig.disease.eq(d) & elig.study.eq(s)]
        est = g.reason.eq('estimated')
        why = g.loc[~est, 'reason'].value_counts()
        rows.append(dict(disease=d, study=s, linked=f'{int(e.linked_cases.max())}/{int(e.linked_controls.max())}',
                         eligible=f'{int(e.eligible_cases.max())}/{int(e.eligible_controls.max())}',
                         tests=f'{int(est.sum())} ({int((est & interp[g.index]).sum())})',
                         hits=f'{int((g.q < .05).sum())} ({int(((g.q < .05) & interp[g.index]).sum())})',
                         reason='' if est.all() else (why.index[0] if not est.any() else f'{int((~est).sum())} states: {why.index[0]}')))
    tab = pd.DataFrame(rows)
    tab['o'] = tab.disease.map(list(DX).index)
    tab = tab.sort_values(['o', 'study'])
    C = Canvas(17, 2.4 + .2 * len(tab) + .6)
    title(C, 3, 'Coverage of every disease contrast and the Perez batch sensitivity',
          'Left: each within-study contrast. Cases / controls linked to the clinical table, and eligible after cell depth (≥30 cells), '
          'complete age and sex, shared assay strata and age bands (largest population). Right: Perez_SLE with and without the known-batch term.')
    cols = [(.3, 'Disease'), (1.35, 'Study'), (2.6, 'Linked'), (3.35, 'Eligible'), (4.15, 'Tests (65)'), (5.0, 'q < 0.05 (65)'),
            (6.0, 'Main reason when not estimable')]
    y0 = 1.6
    for x, t in cols:
        C.text(x, y0, t, fontsize=7.4, weight='bold', color=NAVY)
    for i, v in enumerate(tab.itertuples()):
        y = y0 + .27 + i * .2
        for (x, _), t in zip(cols, (DX[v.disease], STUDY.get(v.study, v.study), v.linked, v.eligible, v.tests, v.hits, v.reason)):
            C.text(x, y, t, fontsize=6.6, color=NAVY if not v.reason or v.tests != '0 (0)' else GRAY)
    # Perez known-batch sensitivity.
    a = eff[eff.study.eq('Perez_SLE') & eff.reason.eq('estimated')]
    m = a[a.analysis.eq('primary')].merge(a[a.analysis.eq('known_batch')], on='feature', suffixes=('', '_kb'))
    ax = C.ax(11.6, 2.0, 4.6, 4.6)
    sig = m.q < .05
    ax.scatter(m.partial_r[~sig], m.partial_r_kb[~sig], s=10, color='#aab6bb', lw=0)
    ax.scatter(m.partial_r[sig], m.partial_r_kb[sig], s=16, color=TEAL, lw=0)
    lim = 1.1 * np.nanmax(np.abs(m[['partial_r', 'partial_r_kb']].to_numpy(float)))
    ax.plot([-lim, lim], [-lim, lim], color=MUTED, lw=.7, ls=(0, (3, 2)))
    ax.axhline(0, color=MUTED, lw=.5)
    ax.axvline(0, color=MUTED, lw=.5)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel('partial r, primary model (all Perez donors)', fontsize=7, color=GRAY)
    ax.set_ylabel('partial r, with known processing batch', fontsize=7, color=GRAY)
    ax.tick_params(labelsize=6)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    n_kb = int(a.analysis.eq('known_batch').sum())
    ax.set_title(f'Perez_SLE · {len(m)} states estimable in both models', fontsize=7.6, loc='left', color=NAVY, weight='bold')
    C.text(11.6, 7.05, f'Teal: primary BH q < 0.05 ({int(sig.sum())}); {int((sig & (m.partial_r * m.partial_r_kb > 0)).sum())} keep '
           f'their sign and {int((sig & (m.q_kb < .05)).sum())} keep q < 0.05 with the batch term\n({n_kb} known-batch tests, BH within '
           'the sensitivity family).', fontsize=6.6, color=GRAY)
    return C


def square(pairs, field, feats):
    M = pd.DataFrame(np.nan, index=feats, columns=feats)
    for v in pairs.dropna(subset=[field]).itertuples():
        if v.state1 in M.index and v.state2 in M.index:
            M.at[v.state1, v.state2] = M.at[v.state2, v.state1] = getattr(v, field)
    return M.to_numpy()


def page_states(pairs, cover):
    s = 6.6
    C = Canvas(17.4, s + 3.2)
    title(C, 4, 'State × state across donors · all 85 states',
          f'{int(cover.donors_with_eligible_population.sum()):,} study–donor records in {len(cover)} studies; states in population '
          'order. Left: all donors pooled (≥20 shared donors). Right: within-study correlations combined with n − 1 weights (≥2 studies).')
    gs = [f.split('/')[0] for f in ALL]
    bounds = [i for i in range(1, len(gs)) if gs[i] != gs[i - 1]]
    for j, (field, head) in enumerate((('rho_pooled', 'Pooled Spearman ρ'), ('rho_stratified', 'Within-study ρ, combined'))):
        x = 2.25 + j * (s + 1.55)
        if j == 0:
            class_strip(C, x - .17, 1.7, s, ALL, fontsize=4.3, width=22)
        else:
            class_strip(C, x - .17, 1.7, s, ALL, labels=False)
        ax = C.ax(x, 1.7, s, s)
        im = heat(ax, square(pairs, field, ALL), vmax=.4, grid=False)
        for b in bounds:
            ax.axhline(b - .5, color='white', lw=.8)
            ax.axvline(b - .5, color='white', lw=.8)
        ax.set_xticks(range(len(ALL)), [short(f) for f in ALL], rotation=90, fontsize=4.3)
        for tl, f in zip(ax.get_xticklabels(), ALL):
            tl.set_color(lineage_color(f))
        ax.set_yticks([])
        ax.set_title(head, fontsize=8.5, color=NAVY, weight='bold', loc='left')
    cb = C.ax(2.25, s + 2.75, 1.4, .08)
    plt.colorbar(im, cax=cb, orientation='horizontal', ticks=[-.4, 0, .4]).ax.tick_params(labelsize=6)
    cb.set_title('ρ (saturates at ±0.4)', fontsize=6.4, color=GRAY, pad=2)
    class_legend(C, 4.1, s + 2.72)
    C.text(10.4, s + 2.72, 'White lines: population boundaries. States of one population share a denominator, which favours\n'
           'negative correlations within a block. Gray: fewer donors than required.', fontsize=6.6, color=GRAY)
    return C


def page_profiles(prof):
    measures = [('raw_case_mean', 'All eligible cases'), ('case_mean_matched', 'Cases on model support'),
                ('effect_pp', 'Adjusted case − control')]
    sets = [('all', 'all 85 states'), ('interpretable', '65 interpretable states')]
    dxs = [d for d in DX if d in set(prof['first']) | set(prof['second'])]
    s = 3.9
    C = Canvas(15.2, 2.0 + 2 * (s + 1.45) + .4)
    title(C, 5, 'Disease × disease across states',
          'Spearman ρ between disease profiles over shared states (≥10); each disease takes the median over its studies. '
          'Rows: state set. Columns: profile.')
    for i, (key, lab) in enumerate(sets):
        for j, (meas, mlab) in enumerate(measures):
            sub = prof[prof.state_set.eq(key) & prof.measure.eq(meas)]
            M = np.full((len(dxs), len(dxs)), np.nan)
            for v in sub.itertuples():
                a, b = dxs.index(v.first), dxs.index(v.second)
                M[a, b] = M[b, a] = v.rho
            x, y = 1.3 + j * (s + 1.05), 1.75 + i * (s + 1.45)
            ax = C.ax(x, y, s, s)
            im = heat(ax, M, vmax=1)
            ax.set_xticks(range(len(dxs)), [DX[d] for d in dxs], rotation=60, ha='right', fontsize=5.4)
            ax.set_yticks(range(len(dxs)), [DX[d] for d in dxs] if j == 0 else [], fontsize=5.4)
            ax.set_title(f'{mlab} · {lab}', fontsize=7.6, color=NAVY, weight='bold', loc='left')
    cb = C.ax(1.3, 2.0 + 2 * (s + 1.45) - .25, 1.4, .08)
    plt.colorbar(im, cax=cb, orientation='horizontal', ticks=[-1, 0, 1]).ax.tick_params(labelsize=6)
    C.text(3.0, 2.0 + 2 * (s + 1.45) - .3, 'Adjusted profiles of diseases tested against the same controls (SCGT00) are similar partly '
           'for that reason.', fontsize=6.6, color=GRAY)
    return C


def page_plasma_pooled(plasma, cover):
    cv = cover.set_index('platform')
    C = Canvas(13.5, 1.6 + 3 * 3.1 + .5)
    title(C, 6, 'Plasma proteins · pooled screen by platform',
          f'{len(plasma):,} state × assay tests; BH over all tests (q_global). No test reaches q < 0.05; bars show the ten '
          'distinct proteins with the smallest P on each platform.')
    for i, pl in enumerate(PLATFORM_COLOR):
        z = plasma[plasma.platform.eq(pl)]
        y = 1.6 + i * 3.1
        ax = C.ax(1.0, y + .3, 4.2, 2.3)
        ax.scatter(z.rho, -np.log10(z.p), s=2, color=PLATFORM_COLOR[pl], alpha=.35, lw=0, rasterized=True)
        ax.set_xlim(-.7, .7)
        ax.set_xlabel('partial ρ', fontsize=7, color=GRAY)
        ax.set_ylabel('−log₁₀ P', fontsize=7, color=GRAY)
        ax.tick_params(labelsize=6)
        for sp in ('top', 'right'):
            ax.spines[sp].set_visible(False)
        ax.set_title(f'{pl} · {int(cv.at[pl, "paired_donors"])} donors · {z.assay.nunique():,} assays · {len(z):,} tests · '
                     f'smallest q {z.q_global.min():.2f}', fontsize=7.6, loc='left', color=NAVY, weight='bold')
        best = z.sort_values('p').drop_duplicates('protein').head(10).iloc[::-1]
        bx = C.ax(9.2, y + .3, 3.6, 2.3)
        bx.barh(range(len(best)), best.rho, color=[POS if v > 0 else NEG for v in best.rho], height=.62)
        bx.set_yticks(range(len(best)), [f'{p.split("/")[0][:18]} × {short(s)}' for p, s in zip(best.protein, best.state)],
                      fontsize=5.8)
        for k, v in enumerate(best.itertuples()):
            bx.text(.62, k, f'P {sci(v.p)}', va='center', fontsize=5.4, color=GRAY)
        bx.set_xlim(-.7, .9)
        bx.axvline(0, color=NAVY, lw=.6)
        bx.set_xlabel('partial ρ', fontsize=7, color=GRAY)
        bx.tick_params(labelsize=6)
        for sp in ('top', 'right'):
            bx.spines[sp].set_visible(False)
    return C


def combat_luminex():
    s = pd.read_table(BASE / 'private' / 'figure3' / 'sample_abundance.tsv.gz', dtype={'study': str, 'donor': str, 'sample': str}
                      ).set_index(['study', 'donor', 'sample'])
    feats = [c for c in s.columns if not c.endswith('/cells')]
    clin = pd.read_table(PAIR / 'f3_clinvar.tsv').dropna(subset=['scRNASeq_sample_ID'])
    clin = clin[~clin.duplicated('COMBAT_ID', keep=False)].copy()
    clin['donor'] = clin.COMBAT_ID
    clin['visit'] = clin.COMBAT_participant_timepoint_ID
    y = s.loc['COMBAT2022', feats].reset_index()
    y['donor'] = y.donor.str.split('::').str[-1]
    y = y[~y.duplicated('donor', keep=False)].merge(clin, on='donor', validate='one_to_one').set_index('visit')
    y['group'] = y.Source.map(lambda v: 'COVID-19' if v.startswith('COVID') else {'HV': 'Healthy', 'Flu': 'Influenza'}.get(v, v))
    with tarfile.open(PAIR / 'f3_luminex.tgz') as tar:
        book = pd.ExcelFile(io.BytesIO(tar.extractfile('CBD-KEY-LUMINEX/Oxford data_output_combined_FI.xlsx').read()))
    sheets = [k for k in book.sheet_names if k.endswith('(plasma)') and not re.search(r' (fe)?male ', k)]
    fluor = pd.concat([book.parse(k) for k in sheets]).dropna(subset=['Row']).set_index('Row')
    lu = y.loc[y.COMBAT_Luminex_sample_ID.isin(fluor.index)].copy()
    lum = fluor.loc[lu.COMBAT_Luminex_sample_ID].iloc[:, 5:].apply(pd.to_numeric, errors='coerce')
    lum.index = lu.index
    return lu.dropna(subset=['Age', 'Sex']), lum


def residual_ranks(d, cols):
    X = np.column_stack([np.ones(len(d)), pd.get_dummies(d[['Age', 'Sex']].astype(str), drop_first=True, dtype=float).to_numpy()])
    v = rankdata(d[cols].to_numpy(float), axis=0)
    e = v - X @ np.linalg.lstsq(X, v, rcond=None)[0]
    return e / e.std(axis=0, ddof=1)


def page_plasma_groups(within, between):
    C = Canvas(13.5, 10.4)
    title(C, 7, 'Plasma proteins · within COMBAT diagnosis groups and COVID-19 vs sepsis',
          f'Within-group screens: {len(within):,} tests, BH over all ({int((within.q < .05).sum())} with q < 0.05). '
          f'Between-group differences (Fisher z): {len(between):,} tests ({int((between.q < .05).sum())} with q < 0.05).')
    ctx = within.groupby(['platform', 'group']).size().index.tolist()
    for i, (pl, grp) in enumerate(ctx):
        z = within[within.platform.eq(pl) & within.group.eq(grp)]
        ax = C.ax(.9 + i * 3.15, 1.75, 2.55, 2.1)
        ax.scatter(z.rho, -np.log10(z.p), s=2, color=PLATFORM_COLOR[pl], alpha=.4, lw=0, rasterized=True)
        ax.set_xlim(-1, 1)
        ax.set_xlabel('partial ρ', fontsize=6.8, color=GRAY)
        if i == 0:
            ax.set_ylabel('−log₁₀ P', fontsize=6.8, color=GRAY)
        ax.tick_params(labelsize=6)
        for sp in ('top', 'right'):
            ax.spines[sp].set_visible(False)
        ax.set_title(f'{grp} · {pl.split(" · ")[1]} · n ≤ {int(z.n.max())}\n{len(z):,} tests · smallest q {z.q.min():.2f}',
                     fontsize=7, loc='left', color=NAVY)
    bx = C.ax(.9, 4.85, 3.7, 2.6)
    bx.scatter(between.delta_rho, -np.log10(between.p), s=3, color='#8a9ba3', alpha=.5, lw=0, rasterized=True)
    hit = between[between.q < .05]
    bx.scatter(hit.delta_rho, -np.log10(hit.p), s=16, color=TEAL)
    for v in hit.itertuples():
        bx.annotate(f'{v.protein.split("/")[0]} × {short(v.state)}', (v.delta_rho, -np.log10(v.p)), xytext=(-4, 3),
                    textcoords='offset points', fontsize=6, color=NAVY, ha='right')
    bx.set_xlim(-2, 2)
    bx.set_xlabel('ρ COVID-19 − ρ sepsis', fontsize=6.8, color=GRAY)
    bx.set_ylabel('−log₁₀ P', fontsize=6.8, color=GRAY)
    bx.tick_params(labelsize=6)
    for sp in ('top', 'right'):
        bx.spines[sp].set_visible(False)
    bx.set_title(f'COVID-19 vs sepsis (Luminex) · {len(between):,} tests', fontsize=7.4, loc='left', color=NAVY, weight='bold')
    lu, lum = combat_luminex()
    for i, v in enumerate(hit.sort_values('q').itertuples()):
        for j, (grp, n_exp, rho_exp, col) in enumerate((('COVID-19', v.n_a, v.rho_a, '#6d8fb3'), ('Sepsis', v.n_b, v.rho_b, '#c0392b'))):
            d = lu[lu.group.eq(grp)][[v.state, 'Age', 'Sex']].join(lum[v.assay]).dropna()
            e = residual_ranks(d, [v.state, v.assay])
            rho = float(np.corrcoef(e.T)[0, 1])
            assert len(d) == n_exp and np.isclose(rho, rho_exp, atol=1e-6), (v.state, grp, len(d), n_exp, rho, rho_exp)
            ax = C.ax(5.4 + j * 3.95, 4.85 + i * 2.75, 3.1, 2.05)
            ax.scatter(e[:, 0], e[:, 1], s=14, color=col, alpha=.75, lw=0)
            ax.set_xlabel(f'{short(v.state)} (age/sex-adjusted rank)', fontsize=6.4, color=GRAY)
            ax.set_ylabel(f'{v.protein.split("/")[0]} (adjusted rank)', fontsize=6.4, color=GRAY)
            ax.tick_params(labelsize=5.8)
            for sp in ('top', 'right'):
                ax.spines[sp].set_visible(False)
            ax.set_title(f'{grp} · ρ {mn(rho)} · n = {len(d)}', fontsize=7, loc='left', color=NAVY, weight='bold')
    C.text(.9, 10.0, 'Points are COMBAT donors (one draw each); both axes are within-group ranks after regressing age band and sex, '
           'scaled to unit variance. Both differences rest on 16 sepsis donors.', fontsize=6.6, color=GRAY)
    return C


def page_scgt00(eff, scgt):
    prim = eff[eff.analysis.eq('primary') & eff.study.eq('SCGT00') & eff.reason.eq('estimated')]
    dxs = [d for d in DX if d in set(scgt.disease)]
    E = prim.set_index(['feature', 'disease'])
    S = scgt.set_index(['feature', 'disease'])
    r1 = np.array([[E.partial_r.get((f, d), np.nan) for d in dxs] for f in ALL])
    q1 = np.array([[E.q.get((f, d), np.nan) for d in dxs] for f in ALL])
    r2 = np.array([[S.partial_r.get((f, d), np.nan) for d in dxs] for f in ALL])
    q2 = np.array([[S.q.get((f, d), np.nan) for d in dxs] for f in ALL])
    h = .13 * len(ALL)
    C = Canvas(10.5, h + 4.0)
    title(C, 0, 'SCGT00: against the shared healthy donors and against each other',
          'The six SCGT00 diseases share 8 healthy donors processed differently from the cases (Figure 5I). Left: Figure 4A; '
          'right: each disease against the\ncases of the other five SCGT00 diseases (same donor rules and model). Dot: BH q < 0.05 '
          'within each family (all 85 states).')
    top, x0, cw = 2.25, 3.75, .32
    class_strip(C, x0 - .2, top, h, ALL)
    for k, (r, q, lab) in enumerate(((r1, q1, 'vs 8 healthy donors'), (r2, q2, 'vs the other SCGT00 diseases'))):
        ax = C.ax(x0 + k * (cw * len(dxs) + .6), top, cw * len(dxs), h)
        im = heat(ax, r, vmax=.6)
        dots(ax, q < .05)
        group_rows(ax, ALL)
        ax.set_yticks([])
        ax.set_xticks(range(len(dxs)), [DX[d] for d in dxs], rotation=55, ha='right', fontsize=6.3)
        ax.set_title(lab, fontsize=7.5, color=NAVY, weight='bold', loc='left')
    yb = top + h + 1.0
    cb = C.ax(.45, yb, 1.4, .08)
    plt.colorbar(im, cax=cb, orientation='horizontal', ticks=[-.6, 0, .6]).ax.tick_params(labelsize=6)
    cb.set_title('partial r (saturates at ±0.6)', fontsize=6.4, color=GRAY, pad=2)
    hits = int((q1 < .05).sum())
    held = int(((q1 < .05) & (q2 < .05) & (np.sign(r1) == np.sign(r2))).sum())
    C.text(2.3, yb - .1, f'{hits} associations reach q < 0.05 against the healthy donors; {held} of them also against the other '
           f'diseases. Against each other, {int((q2 < .05).sum())} SCGT00\ndisease differences reach q < 0.05: they cannot come '
           'from the shared controls.', fontsize=6.4, color=GRAY)
    class_legend(C, 2.3, yb + .45)
    return C


def page_cases(perf, conf):
    C = Page(10.5, 8.9)
    title(C, 0, 'Which disease does a case have? (former Figure 5C)',
          'Case-versus-case classification within one study; no healthy donors, so the SCGT00 tasks are free of the shared '
          'controls.')
    panel_cases(C, .3, 1.3, perf, conf)
    return C


def page_stable(perf, tf):
    n_d = perf.task.nunique() + tf.groupby(['disease', 'train', 'test']).ngroups
    C = Page(9.0, 1.3 + .95 + .2 * n_d + 1.4)
    title(C, 0, 'Stable or unstable states? (former Figure 5D)',
          'Gain over base when only the 16 stable states (ICC ≥ 0.5, Figure 3) or only the 29 unstable states (ICC < 0.1) '
          'are added; every task.')
    panel_stability(C, .3, 1.3, perf, tf)
    return C


def page_state_pairs(pairs):
    C = Page(17.5, 1.3 + 1.25 + 6.2 + 1.9)
    title(C, 0, 'State × state across donors · 65 interpretable states (former Figure 3C)',
          'Within-study Spearman correlations of state abundance across donors, combined over studies; the strongest supported '
          'cross-population pairs.')
    panel_c(C, 1.3, FEATURES, pairs, 17.5)
    return C


def page_plasma_summary(plasma, within, between, pcover):
    C = Page(9.0, 6.0)
    title(C, 0, 'State × plasma protein (former Figure 3B)',
          'Summary of the plasma screens of pages 11 and 12.')
    panel_b(C, .3, 1.3, 8.4, plasma, within, between, pcover)
    return C


def build_pages():
    eff = pd.read_table(RES / 'study_effects.tsv.gz')
    comb = pd.read_table(RES / 'disease_combined.tsv')
    elig = pd.read_table(RES / 'eligibility.tsv')
    pairs = pd.read_table(RES / 'state_pairs.tsv.gz')
    cover = pd.read_table(RES / 'all_donor_coverage.tsv')
    prof = pd.read_table(RES / 'disease_profile_correlations.tsv.gz')
    plasma = pd.read_table(RES / 'plasma_associations.tsv.gz')
    pcover = pd.read_table(RES / 'plasma_coverage.tsv')
    within = pd.read_table(RES / 'plasma_within.tsv.gz')
    between = pd.read_table(RES / 'plasma_between.tsv.gz')
    scgt = pd.read_table(RES / 'scgt00_vs_other_diseases.tsv')
    perf = pd.read_table(RES5 / 'performance.tsv')
    tf = pd.read_table(RES5 / 'transfer.tsv')
    conf = pd.read_table(RES5 / 'confusion.tsv')
    makers = [lambda: page_disease(eff, comb), lambda: page_scgt00(eff, scgt), lambda: page_forest(eff, comb),
              lambda: page_coverage(eff, elig), lambda: page_profiles(prof), lambda: page_cases(perf, conf),
              lambda: page_stable(perf, tf), lambda: page_state_pairs(pairs), lambda: page_states(pairs, cover),
              lambda: page_plasma_summary(plasma, within, between, pcover), lambda: page_plasma_pooled(plasma, pcover),
              lambda: page_plasma_groups(within, between)]
    assert len(makers) == N_PAGES
    with PdfPages(OUT / 'Figure_S3.pdf') as pdf:
        for k, make in enumerate(makers, 1):
            CURRENT['k'] = k
            C = make()
            pdf.savefig(C.fig)
            C.fig.savefig(OUT / f'Figure_S3_p{k}.png', dpi=110)
            plt.close(C.fig)
            print('page', k, flush=True)


def build_atlas():
    plasma = pd.read_table(RES / 'plasma_associations.tsv.gz')
    within = pd.read_table(RES / 'plasma_within.tsv.gz')
    between = pd.read_table(RES / 'plasma_between.tsv.gz')
    blocks = []
    for pl in PLATFORM_COLOR:
        z = plasma[plasma.platform.eq(pl)]
        blocks.append(('Pooled screen', 'all paired donors', pl, z.assign(est=z.rho, qq=z.q_global), 1, 'partial ρ'))
    for (pl, grp), z in within.groupby(['platform', 'group']):
        blocks.append(('Within-group screen', grp, pl, z.assign(est=z.rho, qq=z.q), 1, 'partial ρ'))
    for (pl, ga, gb), z in between.groupby(['platform', 'group_a', 'group_b']):
        blocks.append(('Between-group screen', f'{ga} minus {gb}', pl, z.assign(est=z.delta_rho, qq=z.q), 2, 'difference in ρ'))
    page = 0
    with PdfPages(OUT / 'Figure_S3_plasma_atlas.pdf') as pdf:
        C = Canvas(13, 9)
        C.text(.4, .4, 'FIGURE S3 · PLASMA ATLAS', color=TEAL, weight='bold', fontsize=12)
        C.text(.4, .7, 'Every state × assay estimate of every plasma screen', color=NAVY, weight='bold', fontsize=18)
        lines = ['All 85 states (rows, population order) against every tested assay (columns, protein-name order; 44 per page).',
                 'Colour: partial ρ (pooled and within-group screens) or the COVID-19 − sepsis difference in ρ; gray: not tested.',
                 'Dot: BH q < 0.05 within the screen family (pooled screen: over all platforms).', '']
        for name, ctx, pl, z, lim, lab in blocks:
            lines.append(f'{name} · {ctx} · {pl}: {len(z):,} tests, {z.assay.nunique():,} assays, {int((z.qq < .05).sum())} with q < 0.05')
        for i, t in enumerate(lines):
            C.text(.4, 1.4 + i * .28, t, fontsize=9, color=NAVY if i > 3 else GRAY)
        pdf.savefig(C.fig)
        plt.close(C.fig)
        for name, ctx, pl, z, lim, lab in blocks:
            m = z.pivot_table(index='state', columns='assay', values='est', aggfunc='first').reindex(index=ALL)
            q = z.pivot_table(index='state', columns='assay', values='qq', aggfunc='first').reindex(index=ALL, columns=m.columns)
            pname = z.drop_duplicates('assay').set_index('assay').protein
            assays = sorted(m.columns, key=lambda a: (str(pname[a]).casefold(), a))
            for start in range(0, len(assays), 44):
                keys = assays[start:start + 44]
                C = Canvas(13, 12.6)
                C.text(.4, .3, f'{name} · {ctx} · {pl}', color=NAVY, weight='bold', fontsize=13)
                C.text(.4, .62, f'Assays {start + 1}–{start + len(keys)} of {len(assays):,}. Colour: {lab}; dot: BH q < 0.05; gray: not tested.',
                       fontsize=8, color=GRAY)
                class_strip(C, 2.35, 1.2, 9.3, ALL, fontsize=4.6)
                ax = C.ax(2.52, 1.2, 10.1, 9.3)
                im = heat(ax, m.loc[:, keys].to_numpy(float), vmax=lim, grid=False)
                dots(ax, q.loc[:, keys].to_numpy(float) < .05, size=10)
                group_rows(ax, ALL)
                labels = [f'{pname[k]} · {k}' if pl.endswith('Olink') else str(k).split(' (')[0][:28] for k in keys]
                ax.set_xticks(range(len(keys)), labels, rotation=62, ha='right', fontsize=5.4)
                ax.set_yticks([])
                cb = C.ax(.4, 12.2, 1.5, .08)
                plt.colorbar(im, cax=cb, orientation='horizontal', ticks=[-lim, 0, lim]).ax.tick_params(labelsize=6)
                pdf.savefig(C.fig)
                plt.close(C.fig)
                page += 1
    print('atlas pages', page + 1, flush=True)


if __name__ == '__main__':
    which = set(sys.argv[1:]) or {'pages', 'atlas'}
    if 'pages' in which:
        build_pages()
    if 'atlas' in which:
        build_atlas()
