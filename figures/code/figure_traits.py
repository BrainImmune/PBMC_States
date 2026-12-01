"""Figure 3 (formerly the proposed Figure 4): azimuth18 states as donor traits (stability, vaccination, age, sex, CMV).

usage: figure_traits.py

Inputs: traits/results/ (tr_stability.py, tr_clusters.py, tr_host.py); the example panels read the
private per-draw and per-donor abundance (private/figure3/) and phenotype tables and plot them without
identifiers. Rows of panel A are the 65 interpretable states.
Output: figures/Figure_3.{pdf,png}.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from figures import BASE, DISPLAY, GRAY, LINEAGE, LINEAGE_COLOR, MUTED, NAVY, ORDER, OUT, TEAL, Canvas
from figure3 import CM, FEATURES, dots, group_rows, heat, lineage_color, mn, names, short

RES = BASE / 'traits' / 'results'
PHEN = Path('/public/slst/home/wangwl1/population_single_cell_atlases/disease_pbmc_20261120/analysis')
COHORT = {'OneK1K': 'OneK1K', 'CIMA': 'CIMA', 'AIDA': 'AIDA', 'Allen_Sound_Life': 'Sound Life', 'Perez_SLE': 'Perez',
          'Terekhova2023': 'Terekhova'}
COHORT_COLOR = {'OneK1K': '#2b6f9e', 'CIMA': '#e07b39', 'AIDA': '#3a9a8a', 'Allen_Sound_Life': '#a05195',
                'Perez_SLE': '#b8a23a', 'Terekhova2023': '#d45d6e'}


def spines(ax, keep=('left', 'bottom')):
    for sp in ('top', 'right', 'left', 'bottom'):
        ax.spines[sp].set_visible(sp in keep)
    ax.tick_params(labelsize=6)


def panel_atlas(C, y, stab, day7, host, comb):
    feats = FEATURES
    n = len(feats)
    h = .125 * n
    top = y + 1.55
    C.panel(.3, y, 'A', 'Each state as a donor trait')
    C.text(.3, y + .42, 'Rows: the 65 interpretable states. Stability and day-7 change: Sound Life repeated draws. Age, sex, CMV: '
           'healthy donors of six cohorts.', fontsize=7, color=GRAY)
    x0 = 2.75
    # Stability: ICC with bootstrap interval; year-to-year rho.
    S = stab.set_index('feature').reindex(feats)
    ax = C.ax(x0, top, 1.55, h)
    yy = np.arange(n)
    ax.hlines(yy, S.icc_low, S.icc_high, color='#b9c3c8', lw=1.1)
    ax.scatter(S.icc, yy, s=9, color=[lineage_color(f) for f in feats], zorder=3)
    ax.scatter(S.year_to_year_rho, yy, s=10, marker='D', facecolors='none', edgecolors=TEAL, linewidths=.6, zorder=3)
    ax.axvline(0, color=MUTED, lw=.6, ls=(0, (3, 2)))
    ax.set_xlim(-.45, 1.02)
    ax.set_ylim(n - .5, -.5)
    group_rows(ax, feats)
    ax.set_yticks(yy, [short(f, 22) for f in feats], fontsize=5.4)
    for tl, f in zip(ax.get_yticklabels(), feats):
        tl.set_color(lineage_color(f))
    ax.set_xticks([0, .5, 1])
    spines(ax, ('bottom',))
    ax.tick_params(axis='y', length=0)
    ax.set_title('Within-donor ICC', fontsize=7, color=NAVY, weight='bold', loc='left', pad=14)
    ax.text(0, -1.0, '●  ICC (95% CI)   ◇  year to year', fontsize=5.6, color=GRAY, clip_on=False)
    # Heat columns.
    cw = .27
    blocks = []
    D7 = day7.set_index(['series', 'feature'])
    d7 = np.array([[D7.median_change_pp.get((s, f), np.nan) for s in ('flu vaccine', 'immune variation')] for f in feats])
    q7 = np.array([[D7.q.get((s, f), np.nan) for s in ('flu vaccine', 'immune variation')] for f in feats])
    blocks.append(('Day 7 (pp)', ['flu vaccine', 'immune variation'], d7, q7, 3, None))
    H = host.set_index(['term', 'cohort', 'feature'])
    Cb = comb.set_index(['term', 'feature'])
    for term, head, cohorts in (('age_per_decade', 'Age (partial r)', ['OneK1K', 'CIMA', 'Allen_Sound_Life', 'Perez_SLE', 'Terekhova2023']),
                                ('female', 'Female vs male (partial r)', ['OneK1K', 'CIMA', 'AIDA', 'Allen_Sound_Life', 'Perez_SLE', 'Terekhova2023']),
                                ('cmv_positive', 'CMV+', ['Allen_Sound_Life'])):
        r = np.array([[H.partial_r.get((term, c, f), np.nan) for c in cohorts] for f in feats])
        q = np.array([[H.q_cohort.get((term, c, f), np.nan) for c in cohorts] for f in feats])
        labels = [COHORT[c] for c in cohorts]
        comb_col = None
        if len(cohorts) > 1:
            cr = np.array([Cb.partial_r_median.get((term, f), np.nan) for f in feats])
            cq = np.array([Cb.q.get((term, f), np.nan) for f in feats])
            agree = np.array([Cb.same_sign.get((term, f), 0) == Cb.cohorts.get((term, f), -1) for f in feats])
            comb_col = (cr, cq, agree)
        blocks.append((head, labels, r, q, .4, comb_col))
    x = x0 + 1.55 + .35
    ims = []
    for head, labels, val, qq, vmax, comb_col in blocks:
        ncol = len(labels) + (1 if comb_col is not None else 0)
        bx = C.ax(x, top, cw * ncol, h)
        full = val if comb_col is None else np.column_stack([val, comb_col[0]])
        im = heat(bx, full, vmax=vmax)
        ims.append(im)
        dots(bx, np.column_stack([qq < .05, np.zeros((n, 1), bool)]) if comb_col is not None else qq < .05, size=6)
        if comb_col is not None:
            cr, cq, agree = comb_col
            k = len(labels)
            sel = (cq < .05) & agree
            bx.scatter(np.full(sel.sum(), k), np.flatnonzero(sel), s=10, c='#132c37', edgecolors='white', linewidths=.3, zorder=3)
            sel = (cq < .05) & ~agree
            bx.scatter(np.full(sel.sum(), k), np.flatnonzero(sel), s=10, facecolors='none', edgecolors='#132c37',
                       linewidths=.6, zorder=3)
            bx.axvline(k - .5, color='white', lw=2.2)
        group_rows(bx, feats)
        bx.set_yticks([])
        bx.set_xticks(range(ncol), labels + (['combined'] if comb_col is not None else []), rotation=62, ha='right', fontsize=5.8)
        bx.set_title(head, fontsize=7, color=NAVY, weight='bold', loc='left', pad=14)
        x += cw * ncol + .3
    yb = top + h + .95
    for k, (im, lab) in enumerate(((ims[0], 'median change, pp (±3)'), (ims[1], 'partial r (±0.4)'))):
        cb = C.ax(x0 + 1.9 + k * 2.1, yb, 1.4, .08)
        plt.colorbar(im, cax=cb, orientation='horizontal').ax.tick_params(labelsize=6)
        cb.set_title(lab, fontsize=6.3, color=GRAY, pad=2)
    C.text(.3, yb + .45, '\n'.join([
        'ICC: one-way random-effects intraclass correlation of the arcsine-root proportion over steady-state draws (all draws except day 7;',
        'donors with ≥2 draws), 1,000 donor bootstraps; year to year: Spearman ρ between flu year 1 and year 2 day-0 draws. Day 7: median',
        'per-donor change; Wilcoxon, BH over states. Host terms: HC3 OLS per cohort (age per decade + sex; + CMV in Sound Life; + country in',
        'AIDA, which has no age); small dot: cohort BH q < 0.05; combined: inverse-variance fixed effect, filled = q < 0.05 with every cohort',
        'of the same sign, ring = q < 0.05 with mixed signs.']), fontsize=6.1, color=GRAY)
    return x


def panel_clusters(C, x, y, stab, clu):
    C.panel(x, y, 'B', 'Unstable states sit in unstable clusters')
    C.text(x, y + .42, 'Median within-donor ICC per population (Sound Life, steady-state draws).', fontsize=7, color=GRAY)
    st = stab.assign(group=stab.feature.str.split('/').str[0]).groupby('group').icc.median()
    cl = clu.groupby('group').icc.median()
    ax = C.ax(x + .55, y + .8, 2.9, 2.9)
    ax.plot([-.2, 1], [-.2, 1], color=MUTED, lw=.6, ls=(0, (3, 2)))
    ax.axhline(0, color='#dde3e6', lw=.6)
    ax.axvline(0, color='#dde3e6', lw=.6)
    for g in ORDER:
        if g in st.index and g in cl.index:
            col = LINEAGE_COLOR[LINEAGE[g]]
            ax.scatter(cl[g], st[g], s=22, color=col, zorder=3)
            if cl[g] > .15 or st[g] > .25:
                ax.annotate(DISPLAY[g], (cl[g], st[g]), xytext=(4, -2), textcoords='offset points', fontsize=6, color=col)
    ax.set_xlim(-.2, .75)
    ax.set_ylim(-.2, .95)
    ax.set_xlabel('upstream Leiden clusters', fontsize=6.8, color=GRAY)
    ax.set_ylabel('states', fontsize=6.8, color=GRAY)
    spines(ax)
    low = [DISPLAY[g] for g in ORDER if g in cl.index and cl[g] < 0]
    C.text(x + 3.65, y + .85, '\n'.join([
        'Populations with unstable states',
        'already have unstable clusters:',
        f'{len(low)} of {len(cl)} populations have a median',
        'cluster ICC below 0, i.e. single draws',
        'differ more within a donor than',
        'between donors. Effector populations',
        '(Memory CD8 T, CD4 TEM / CTL, NK, γδ T)',
        'are stable at both levels.']), fontsize=6.3, color=GRAY)


def load_draws():
    ab = pd.read_table(BASE / 'private' / 'figure3' / 'sample_abundance.tsv.gz', dtype={'study': str, 'donor': str, 'sample': str})
    ab = ab[ab.study.eq('Allen_Sound_Life')].copy()
    ab['sample'] = ab['sample'].str.split('::').str[-1]
    ph = pd.read_table(PHEN / 'private_sample_phenotypes.tsv.gz', low_memory=False)
    ph = ph[ph.study.eq('Allen_Sound_Life')][['donor', 'sample', 'visit']]
    return ab.merge(ph, on=['donor', 'sample'], how='left')


def panel_year(C, x, y, stab, draws):
    C.panel(x, y, 'C', 'The same donors one year apart')
    S = stab.set_index('feature')
    y1 = draws[draws.visit.eq('Flu Year 1 Day 0')].set_index('donor')
    y2 = draws[draws.visit.eq('Flu Year 2 Day 0')].set_index('donor')
    for k, f in enumerate(('CD8_memory/S1', 'CD4_TCM/S3')):
        ax = C.ax(x + .55 + k * 3.1, y + .8, 2.1, 2.1)
        z = y1[[f]].join(y2[[f]], rsuffix='_2', how='inner').dropna()
        lim = 1.05 * float(np.nanmax(z.to_numpy()))
        ax.plot([0, lim], [0, lim], color=MUTED, lw=.6, ls=(0, (3, 2)))
        ax.scatter(z[f], z[f + '_2'], s=10, color=lineage_color(f), alpha=.75, lw=0)
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
        ax.set_xlabel('year 1, day 0 (%)', fontsize=6.5, color=GRAY)
        ax.set_ylabel('year 2, day 0 (%)', fontsize=6.5, color=GRAY)
        spines(ax)
        ax.set_title(f'{short(f)} · ρ {mn(S.at[f, "year_to_year_rho"])} · ICC {S.at[f, "icc"]:.2f}', fontsize=7, color=NAVY,
                     weight='bold', loc='left', pad=12)
        ax.text(0, 1.01, f'{names.at[f, "suggested_name"][:40]} · {len(z)} donors', transform=ax.transAxes, fontsize=5.8,
                color=GRAY, va='bottom')


def load_donors():
    ph = pd.read_table(PHEN / 'private_donor_phenotypes.tsv.gz', low_memory=False)
    ph = ph[ph.study.isin(COHORT) & (ph.diagnosis.isna() | ph.diagnosis.eq('healthy'))].copy()
    ph['sex'] = ph.sex.str.lower()
    ab = pd.read_table(BASE / 'private' / 'figure3' / 'donor_abundance.tsv.gz', dtype={'study': str, 'donor': str})
    return ph.merge(ab, on=['study', 'donor'], how='inner')


def panel_cmv(C, x, y, donors, host):
    C.panel(x, y, 'D', 'CMV expands cytotoxic states')
    z = donors[donors.study.eq('Allen_Sound_Life')]
    H = host[host.term.eq('cmv_positive')].set_index('feature')
    rng = np.random.default_rng(5)
    for k, f in enumerate(('CD4_TEM_CTL/S2', 'CD8_memory/S1', 'NK/S1')):
        ax = C.ax(x + .55 + k * 1.75, y + .8, 1.3, 2.0)
        g = z[[f, 'cmv']].dropna()
        for j, c in enumerate(('negative', 'positive')):
            v = g.loc[g.cmv.eq(c), f]
            ax.boxplot(v, positions=[j], widths=.5, showfliers=False, medianprops=dict(color=NAVY, lw=1.1),
                       boxprops=dict(color=MUTED, lw=.7), whiskerprops=dict(color=MUTED, lw=.7), capprops=dict(color=MUTED, lw=.7))
            ax.scatter(j + rng.uniform(-.17, .17, len(v)), v, s=6, color=lineage_color(f), alpha=.6, lw=0, zorder=3)
        ax.set_xticks([0, 1], ['CMV−', 'CMV+'], fontsize=6.3)
        if k == 0:
            ax.set_ylabel('% of the population', fontsize=6.5, color=GRAY)
        spines(ax)
        ax.set_title(short(f), fontsize=7, color=NAVY, weight='bold', loc='left')
        ax.text(0, -.2, f'r {mn(H.at[f, "partial_r"])}\nq {H.at[f, "q_cohort"]:.0e}', transform=ax.transAxes, fontsize=5.8, color=GRAY,
                va='top')


def panel_age(C, x, y, donors, comb):
    C.panel(x, y, 'E', 'Age effects replicate across cohorts')
    f = 'CD8_memory/S1'
    ax = C.ax(x + .6, y + .8, 3.6, 2.0)
    for c, col in COHORT_COLOR.items():
        z = donors[donors.study.eq(c)][['age', f]].dropna()
        if len(z) < 20:
            continue
        ax.scatter(z.age, z[f], s=3, color=col, alpha=.25, lw=0, rasterized=True)
        b = np.polyfit(z.age, z[f], 1)
        xs = np.array([z.age.min(), z.age.max()])
        ax.plot(xs, np.polyval(b, xs), color=col, lw=1.4, label=f'{COHORT[c]} (n {len(z)})')
    ax.set_xlabel('age (years)', fontsize=6.5, color=GRAY)
    ax.set_ylabel('% of memory CD8 T', fontsize=6.5, color=GRAY)
    spines(ax)
    ax.legend(fontsize=5.4, frameon=False, loc='upper left', ncol=2, handlelength=1.2, columnspacing=.8)
    r = comb[(comb.term.eq('age_per_decade')) & comb.feature.eq(f)].iloc[0]
    ax.set_title(f'{short(f, 30)}', fontsize=7, color=NAVY, weight='bold', loc='left')
    C.text(x + .6, y + 3.25, f'Combined: {mn(r.coef, 1)} pp per decade, {int(r.same_sign)}/{int(r.cohorts)} cohorts with that sign, '
           f'q {r.q:.0e}. Lines: within-cohort least squares (no covariates).', fontsize=6.1, color=GRAY)


def panel_day7(C, x, y, day7):
    C.panel(x, y, 'F', 'Day 7 after flu vaccination')
    I = ['cell program', 'activation / immediate-early', 'interferon response']
    flu = day7[day7.series.eq('flu vaccine') & day7.interpretation.isin(I) & (day7.q < .05)].sort_values('median_change_pp')
    iv = day7[day7.series.eq('immune variation')].set_index('feature')
    ax = C.ax(x + 1.9, y + .8, 1.9, .2 * max(1, len(flu)))
    yy = np.arange(len(flu))
    for i, v in enumerate(flu.itertuples()):
        o = iv.median_change_pp.get(v.feature, np.nan)
        ax.plot([o, v.median_change_pp], [i, i], color='#c5cfd4', lw=1)
        ax.scatter(v.median_change_pp, i, s=14, color=lineage_color(v.feature), zorder=3)
        ax.scatter(o, i, s=14, facecolors='white', edgecolors=MUTED, linewidths=.7, zorder=3)
    ax.axvline(0, color=MUTED, lw=.6, ls=(0, (3, 2)))
    ax.set_yticks(yy, [short(f) for f in flu.feature], fontsize=5.8)
    for tl, f in zip(ax.get_yticklabels(), flu.feature):
        tl.set_color(lineage_color(f))
    ax.set_ylim(len(flu) - .5, -.5)
    ax.set_xlabel('median change, day 7 − day 0 (pp)', fontsize=6.5, color=GRAY)
    spines(ax, ('bottom',))
    ax.tick_params(axis='y', length=0)
    C.text(x + 4.1, y + .85, '\n'.join([
        '●  flu vaccine visits',
        '○  immune variation visits',
        '    (same states, same spacing)',
        '',
        f'Interpretable states with',
        f'q < 0.05 in the flu series: {len(flu)}.',
        f'Immune variation series:',
        f'{int((day7.series.eq("immune variation") & (day7.q < .05)).sum())} states (all 85).']), fontsize=6.2, color=GRAY)
    return y + .8 + .2 * max(1, len(flu))


def figure_traits():
    stab = pd.read_table(RES / 'stability.tsv')
    day7 = pd.read_table(RES / 'day7_change.tsv')
    host = pd.read_table(RES / 'host_effects.tsv')
    comb = pd.read_table(RES / 'host_combined.tsv')
    clu = pd.read_table(RES / 'cluster_stability.tsv')
    cohorts = pd.read_table(RES / 'host_cohorts.tsv')
    draws = load_draws()
    donors = load_donors()
    W = 17.5
    h_a = .125 * len(FEATURES)
    y_low = 1.3 + 1.55 + h_a + 2.05
    H = y_low + 3.9
    C = Canvas(W, H)
    C.text(.3, .25, 'FIGURE 3', color=TEAL, weight='bold', fontsize=12)
    C.text(.3, .5, 'Which cell states behave as donor traits', color=NAVY, weight='bold', fontsize=22)
    n_h = int(cohorts.with_abundance.sum())
    C.text(.3, 1.02, f'Within-donor stability and day-7 change in 96 Sound Life donors (868 draws)  ·  age, sex and CMV in {n_h:,} '
           f'healthy donors of {len(cohorts)} cohorts', fontsize=10, color=GRAY)
    xr = panel_atlas(C, 1.3, stab, day7, host, comb)
    xb = max(xr + .2, 11.0)
    panel_clusters(C, xb, 1.3, stab, clu)
    C.rule(5.45, x0=xb)
    panel_year(C, xb, 5.6, stab, draws)
    C.rule(8.95, x0=xb)
    panel_day7(C, xb, 9.1, day7)
    C.rule(y_low - .2)
    panel_cmv(C, .3, y_low, donors, host)
    panel_age(C, 6.6, y_low, donors, comb)
    for fmt in ('pdf', 'png'):
        C.fig.savefig(OUT / f'Figure_3.{fmt}', dpi=160 if fmt == 'png' else None)
    plt.close(C.fig)
    print('Figure 3 (traits) written', flush=True)


if __name__ == '__main__':
    figure_traits()
