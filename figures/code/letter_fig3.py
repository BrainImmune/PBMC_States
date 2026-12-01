"""Figure 3 on one US-letter page: azimuth18 states as donor traits (stability, vaccination, age, sex, CMV).

usage: letter_fig3.py

Letter-size re-layout (2026-11-28) of figure_traits.py, which stays untouched together with figures/Figure_3.*.
Same inputs: traits/results/ (stability, day-7 change, host effects); the example panels read the private
per-draw and per-donor abundance (private/figure3/) and phenotype tables and plot donors without identifiers.
Panel code is copied from figure_traits.py and resized for the letter page (figstyle_letter.py).
Rows of panel A are the 65 interpretable states.
Output: figures/letter/Figure_3.{pdf,png}.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from figures import DISPLAY, GRAY, LINEAGE, LINEAGE_COLOR, MUTED, NAVY, ORDER, TEAL
from figure3 import FEATURES, dots, group_rows, heat, lineage_color, mn, names, sci, short
from figure_traits import COHORT, COHORT_COLOR, RES, load_donors, load_draws
from figstyle_letter import FS, MARGIN, PAGE_W, TOP, LetterCanvas, apply_letter_rc, check_page, save_pages

apply_letter_rc()

RIGHT = PAGE_W - MARGIN          # right edge of the content box
XR = 5.95                        # left edge of the right column (B, C, F); B's heading needs 2.08 in
ROW = .084                       # panel A row pitch (in)
LABW = 2.55                      # panel A row-label column: complete state names, widest 2.51 in at 5 pt
ICCW = .74                       # panel A ICC dot-plot width (in)
ICCGAP = .13                     # panel A gap after the ICC plot (room for its title)
CW = .104                        # panel A heat-cell width (in)
BGAP = .05                       # panel A gap between heat blocks (in); .1 after 'Day 7', whose title is wider than its block
DARK = '#132c37'
SEP = '#e3e8eb'


def state_label(f):
    """Short state id plus the complete suggested name (never shortened)."""
    return f'{short(f)}  {names.at[f, "suggested_name"]}'


def spines(ax, keep=('left', 'bottom')):
    for sp in ('top', 'right', 'left', 'bottom'):
        ax.spines[sp].set_visible(sp in keep)


def title(ax, s, pad=3, size=None):
    return ax.set_title(s, fontsize=size or FS['text'], color=NAVY, weight='bold', loc='left', pad=pad)


def panel_atlas(C, x, y, stab, day7, host, comb):
    """A: per-state ICC, day-7 change and host effects; returns the bottom edge (in)."""
    feats = FEATURES
    n = len(feats)
    h = ROW * n
    top = y + .5
    C.panel(x, y, 'A', 'Each state as a donor trait')
    x0 = x + LABW
    S = stab.set_index('feature').reindex(feats)
    ax = C.ax(x0, top, ICCW, h)
    yy = np.arange(n)
    gs = [f.split('/')[0] for f in feats]
    for i in range(1, n):
        if gs[i] != gs[i - 1]:
            ax.axhline(i - .5, color=SEP, lw=.5)
    ax.hlines(yy, S.icc_low, S.icc_high, color='#b9c3c8', lw=.7)
    ax.scatter(S.icc, yy, s=5, color=[lineage_color(f) for f in feats], lw=0, zorder=3)
    ax.scatter(S.year_to_year_rho, yy, s=5, marker='D', facecolors='none', edgecolors=TEAL, linewidths=.45, zorder=3)
    ax.axvline(0, color=MUTED, lw=.5, ls=(0, (3, 2)))
    ax.set_xlim(-.45, 1.02)
    ax.set_ylim(n - .5, -.5)
    ax.set_yticks(yy, [state_label(f) for f in feats], fontsize=FS['small'])
    for tl, f in zip(ax.get_yticklabels(), feats):
        tl.set_color(lineage_color(f))
    ax.set_xticks([0, .5, 1], ['0', '0.5', '1'])
    spines(ax, ('bottom',))
    ax.tick_params(axis='y', length=0, pad=1)
    title(ax, 'Within-donor ICC', pad=9)
    # Heat columns: day-7 change, then age, sex and CMV partial r (per cohort + combined).
    blocks = []
    D7 = day7.set_index(['series', 'feature'])
    d7 = np.array([[D7.median_change_pp.get((s, f), np.nan) for s in ('flu vaccine', 'immune variation')] for f in feats])
    q7 = np.array([[D7.q.get((s, f), np.nan) for s in ('flu vaccine', 'immune variation')] for f in feats])
    blocks.append(('Day 7', ['flu vaccine', 'immune var.'], d7, q7, 3, None))
    H = host.set_index(['term', 'cohort', 'feature'])
    Cb = comb.set_index(['term', 'feature'])
    for term, head, cohorts in (('age_per_decade', 'Age', ['OneK1K', 'CIMA', 'Allen_Sound_Life', 'Perez_SLE', 'Terekhova2023']),
                                ('female', 'Female vs male', ['OneK1K', 'CIMA', 'AIDA', 'Allen_Sound_Life', 'Perez_SLE',
                                                              'Terekhova2023']),
                                ('cmv_positive', 'CMV+', ['Allen_Sound_Life'])):
        r = np.array([[H.partial_r.get((term, c, f), np.nan) for c in cohorts] for f in feats])
        q = np.array([[H.q_cohort.get((term, c, f), np.nan) for c in cohorts] for f in feats])
        comb_col = None
        if len(cohorts) > 1:
            cr = np.array([Cb.partial_r_median.get((term, f), np.nan) for f in feats])
            cq = np.array([Cb.q.get((term, f), np.nan) for f in feats])
            agree = np.array([Cb.same_sign.get((term, f), 0) == Cb.cohorts.get((term, f), -1) for f in feats])
            comb_col = (cr, cq, agree)
        blocks.append((head, [COHORT[c] for c in cohorts], r, q, .4, comb_col))
    xb = x0 + ICCW + ICCGAP
    ims, spans = [], []
    for head, labels, val, qq, vmax, comb_col in blocks:
        ncol = len(labels) + (1 if comb_col is not None else 0)
        bx = C.ax(xb, top, CW * ncol, h)
        full = val if comb_col is None else np.column_stack([val, comb_col[0]])
        ims.append(heat(bx, full, vmax=vmax))
        sig = qq < .05
        dots(bx, np.column_stack([sig, np.zeros((n, 1), bool)]) if comb_col is not None else sig, size=2.2)
        if comb_col is not None:
            cr, cq, agree = comb_col
            k = len(labels)
            sel = (cq < .05) & agree
            bx.scatter(np.full(sel.sum(), k), np.flatnonzero(sel), s=5, c=DARK, edgecolors='white', linewidths=.25, zorder=3)
            sel = (cq < .05) & ~agree
            bx.scatter(np.full(sel.sum(), k), np.flatnonzero(sel), s=5, facecolors='none', edgecolors=DARK,
                       linewidths=.45, zorder=3)
            bx.axvline(k - .5, color='white', lw=1.4)
        group_rows(bx, feats)
        bx.set_yticks([])
        bx.set_xticks(range(ncol), labels + (['combined'] if comb_col is not None else []), rotation=90,
                      fontsize=FS['small'])
        title(bx, head, pad=9)
        spans.append((xb, xb + CW * ncol))
        xb += CW * ncol + (.1 if head == 'Day 7' else BGAP)
    # Keys: significance markers under the row labels, ICC markers under the ICC plot, colour bars under the heat blocks.
    yk = top + h + .16
    lx = C.ax(x0, yk, ICCW, .2)
    lx.axis('off')
    lx.legend(handles=[Line2D([], [], marker='o', ls='', ms=2.6, color=MUTED, label='ICC (95% CI)'),
                       Line2D([], [], marker='D', ls='', ms=2.3, mfc='none', mec=TEAL, mew=.5, label='year to year')],
              loc='upper left', fontsize=FS['small'], frameon=False, handletextpad=.3, borderaxespad=0, borderpad=0,
              labelspacing=.25, handlelength=1)
    kx = C.ax(x, yk, x0 - x - .1, .3)
    kx.axis('off')
    kx.legend(handles=[Line2D([], [], marker='o', ls='', ms=1.4, color=DARK, label='BH q < 0.05 (series or cohort)'),
                       Line2D([], [], marker='o', ls='', ms=2.7, color=DARK, mec='white', mew=.25,
                              label='combined q < 0.05, same sign'),
                       Line2D([], [], marker='o', ls='', ms=2.7, mfc='none', mec=DARK, mew=.45,
                              label='combined q < 0.05, mixed signs')],
              loc='upper left', fontsize=FS['small'], frameon=False, handletextpad=.3, borderaxespad=0, borderpad=0,
              labelspacing=.25, handlelength=1)
    yc = top + h + .62
    a1 = spans[1][0] + .45
    for im, a, w, lab, ticks in ((ims[0], spans[0][0], .5, 'day 7 change (pp)', [-2, 0, 2]),
                                 (ims[1], a1, spans[-1][1] - .06 - a1, 'partial r (age, sex, CMV)',
                                  [-.4, -.2, 0, .2, .4])):
        cb = C.ax(a, yc, w, .06)
        bar = plt.colorbar(im, cax=cb, orientation='horizontal', ticks=ticks)
        bar.outline.set_linewidth(.3)
        bar.ax.tick_params(labelsize=FS['small'], length=1.5, pad=1)
        cb.set_title(lab, fontsize=FS['small'], color=GRAY, pad=2)
    return yc + .25


def panel_clusters(C, x, y, w, stab, clu):
    C.panel(x, y, 'B', 'Unstable states, unstable clusters')
    st = stab.assign(group=stab.feature.str.split('/').str[0]).groupby('group').icc.median()
    cl = clu.groupby('group').icc.median()
    side = w - .36
    ax = C.ax(x + .34, y + .3, side, side)
    ax.plot([-.2, 1], [-.2, 1], color=MUTED, lw=.5, ls=(0, (3, 2)))
    ax.axhline(0, color='#dde3e6', lw=.5)
    ax.axvline(0, color='#dde3e6', lw=.5)
    off = {'Memory CD8 T': (-3, -1, 'right'), 'NK': (3, 1, 'left'), 'γδ T': (3, -4, 'left')}
    for g in ORDER:
        if g in st.index and g in cl.index:
            col = LINEAGE_COLOR[LINEAGE[g]]
            ax.scatter(cl[g], st[g], s=11, color=col, lw=0, zorder=3)
            if cl[g] > .15 or st[g] > .25:
                dx, dy, ha = off.get(DISPLAY[g], (3, -1.5, 'left'))
                ax.annotate(DISPLAY[g], (cl[g], st[g]), xytext=(dx, dy), textcoords='offset points', fontsize=FS['small'],
                            color=col, ha=ha, va='center')
    ax.set_xlim(-.2, .75)
    ax.set_ylim(-.2, .95)
    ax.set_xticks([0, .25, .5], ['0', '0.25', '0.5'])
    ax.set_xlabel('Leiden clusters (median ICC)', color=GRAY)
    ax.set_ylabel('states (median ICC)', color=GRAY)
    spines(ax)
    return y + .3 + side


def panel_year(C, x, y, w, stab, draws):
    C.panel(x, y, 'C', 'The same donors one year apart')
    S = stab.set_index('feature')
    y1 = draws[draws.visit.eq('Flu Year 1 Day 0')].set_index('donor')
    y2 = draws[draws.visit.eq('Flu Year 2 Day 0')].set_index('donor')
    side = 1.36
    for k, f in enumerate(('CD8_memory/S1', 'CD4_TCM/S3')):
        yk = y + .55 + k * (side + .66)
        ax = C.ax(x + .34, yk, side, side)
        z = y1[[f]].join(y2[[f]], rsuffix='_2', how='inner').dropna()
        lim = 1.05 * float(np.nanmax(z.to_numpy()))
        ax.plot([0, lim], [0, lim], color=MUTED, lw=.5, ls=(0, (3, 2)))
        ax.scatter(z[f], z[f + '_2'], s=4, color=lineage_color(f), alpha=.75, lw=0)
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
        ax.set_xlabel('year 1, day 0 (%)', color=GRAY)
        ax.set_ylabel('year 2, day 0 (%)', color=GRAY)
        spines(ax)
        title(ax, f'{short(f)} · ρ {mn(S.at[f, "year_to_year_rho"])} · ICC {S.at[f, "icc"]:.2f}'.replace('-', '−'), pad=8)
        ax.text(0, 1.02, names.at[f, 'suggested_name'], transform=ax.transAxes, fontsize=FS['small'], color=GRAY,
                va='bottom')
        ax.text(.98, .03, f'{len(z)} donors', transform=ax.transAxes, fontsize=FS['small'], color=GRAY, ha='right')
    return y + .55 + 2 * side + .66


def panel_cmv(C, x, y, h, donors, host):
    C.panel(x, y, 'D', 'CMV expands cytotoxic states')
    z = donors[donors.study.eq('Allen_Sound_Life')]
    H = host[host.term.eq('cmv_positive')].set_index('feature')
    rng = np.random.default_rng(5)
    for k, f in enumerate(('CD4_TEM_CTL/S2', 'CD8_memory/S1', 'NK/S1')):
        ax = C.ax(x + .34 + k * .86, y + .45, .58, h)
        g = z[[f, 'cmv']].dropna()
        for j, c in enumerate(('negative', 'positive')):
            v = g.loc[g.cmv.eq(c), f]
            ax.boxplot(v, positions=[j], widths=.55, showfliers=False, medianprops=dict(color=NAVY, lw=.9),
                       boxprops=dict(color=MUTED, lw=.5), whiskerprops=dict(color=MUTED, lw=.5), capprops=dict(color=MUTED, lw=.5))
            ax.scatter(j + rng.uniform(-.17, .17, len(v)), v, s=2.5, color=lineage_color(f), alpha=.6, lw=0, zorder=3)
        ax.set_xticks([0, 1], ['CMV−', 'CMV+'])
        ax.set_xlim(-.5, 1.5)
        ax.set_ylim(bottom=-.04 * g[f].max())
        if k == 0:
            ax.set_ylabel('% of the population', color=GRAY)
        spines(ax)
        title(ax, short(f), pad=8)
        ax.text(0, 1.02, f'r {mn(H.at[f, "partial_r"])} · q {sci(H.at[f, "q_cohort"])}', transform=ax.transAxes,
                fontsize=FS['small'], color=GRAY, va='bottom')


def panel_age(C, x, y, w, h, donors, comb):
    C.panel(x, y, 'E', 'Age effects replicate across cohorts')
    f = 'CD8_memory/S1'
    ax = C.ax(x + .34, y + .45, w - .34, h)
    for c, col in COHORT_COLOR.items():
        z = donors[donors.study.eq(c)][['age', f]].dropna()
        if len(z) < 20:
            continue
        ax.scatter(z.age, z[f], s=1.2, color=col, alpha=.25, lw=0, rasterized=True)
        b = np.polyfit(z.age, z[f], 1)
        xs = np.array([z.age.min(), z.age.max()])
        ax.plot(xs, np.polyval(b, xs), color=col, lw=1.1, label=f'{COHORT[c]} ({len(z)})')
    ax.set_xlabel('age (years)', color=GRAY)
    ax.set_ylabel('% of memory CD8 T', color=GRAY)
    ax.set_ylim(-2, 92)
    spines(ax)
    ax.legend(fontsize=FS['small'], frameon=False, loc='upper left', ncol=2, handlelength=1, columnspacing=.7,
              handletextpad=.3, borderaxespad=.1, labelspacing=.2)
    r = comb[(comb.term.eq('age_per_decade')) & comb.feature.eq(f)].iloc[0]
    t = title(ax, short(f), pad=8)
    ax.annotate(names.at[f, 'suggested_name'], (1, 0), xycoords=t, xytext=(4, 0), textcoords='offset points',
                fontsize=FS['small'], color=GRAY, va='bottom')
    ax.text(0, 1.02, f'combined {mn(r.coef, 1)} pp/decade · {int(r.same_sign)}/{int(r.cohorts)} cohorts same sign · '
            f'q {sci(r.q)}', transform=ax.transAxes, fontsize=FS['small'], color=GRAY, va='bottom')


def panel_day7(C, x, y, w, h, day7):
    C.panel(x, y, 'F', 'Day 7 after flu vaccination')
    I = ['cell program', 'activation / immediate-early', 'interferon response']
    flu = day7[day7.series.eq('flu vaccine') & day7.interpretation.isin(I) & (day7.q < .05)].sort_values('median_change_pp')
    iv = day7[day7.series.eq('immune variation')].set_index('feature')
    lab = .58
    ax = C.ax(x + lab, y + .45, w - lab, h)
    for i, v in enumerate(flu.itertuples()):
        o = iv.median_change_pp.get(v.feature, np.nan)
        ax.plot([o, v.median_change_pp], [i, i], color='#c5cfd4', lw=.7)
        ax.scatter(v.median_change_pp, i, s=7, color=lineage_color(v.feature), lw=0, zorder=3)
        ax.scatter(o, i, s=7, facecolors='white', edgecolors=MUTED, linewidths=.5, zorder=3)
    ax.axvline(0, color=MUTED, lw=.5, ls=(0, (3, 2)))
    ax.set_yticks(np.arange(len(flu)), [short(f) for f in flu.feature], fontsize=FS['small'])
    for tl, f in zip(ax.get_yticklabels(), flu.feature):
        tl.set_color(lineage_color(f))
    ax.set_ylim(len(flu) - .5, -.5)
    ax.set_xlabel('day 7 − day 0, median (pp)', color=GRAY)
    spines(ax, ('bottom',))
    ax.tick_params(axis='y', length=0, pad=1)
    ax.legend(handles=[Line2D([], [], marker='o', ls='', ms=2.8, color=MUTED, label='flu vaccine'),
                       Line2D([], [], marker='o', ls='', ms=2.8, mfc='white', mec=MUTED, mew=.5, label='immune variation')],
              loc='upper right', fontsize=FS['small'], frameon=False, handletextpad=.2, borderaxespad=.1, labelspacing=.25)


def figure3_letter():
    stab = pd.read_table(RES / 'stability.tsv')
    day7 = pd.read_table(RES / 'day7_change.tsv')
    host = pd.read_table(RES / 'host_effects.tsv')
    comb = pd.read_table(RES / 'host_combined.tsv')
    clu = pd.read_table(RES / 'cluster_stability.tsv')
    draws = load_draws()
    donors = load_donors()

    C = LetterCanvas()
    C.header('Figure 3', 'Which cell states behave as donor traits')
    ya = panel_atlas(C, MARGIN, TOP, stab, day7, host, comb)
    xr, wr = XR, RIGHT - XR
    yb = panel_clusters(C, xr, TOP, wr, stab, clu)
    panel_year(C, xr, yb + .42, wr, stab, draws)
    yl = max(ya, 7.72) + .12
    h = 10.55 - .24 - (yl + .45)
    panel_cmv(C, MARGIN, yl, h, donors, host)
    panel_age(C, 3.2, yl, xr - .3 - 3.2, h, donors, comb)
    panel_day7(C, xr, yl, wr, h, day7)
    pages = [C]
    for k, P in enumerate(pages, 1):
        probs = check_page(P)
        print(f'page {k}: {len(probs)} problems', *probs, sep='\n  ', flush=True)
    save_pages(pages, 'Figure_3')
    print('letter Figure 3 written', flush=True)


if __name__ == '__main__':
    figure3_letter()
