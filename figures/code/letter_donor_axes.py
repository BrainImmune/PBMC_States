"""Donor axes of state abundance vs cell-type proportions: panels for Figure 3 (main) and Figure S3 (detail).

usage: imported by letter_s3.py (Figure S3 pages 4-5, panels H-N; 2026-11-29 the user chose S3 only, main Figure 3
unchanged); preview_donor_axes.py draws every panel on standalone preview pages.

Inputs, written by traits/code/tr_donor_axes.py: traits/results/donor_axes_*.tsv (aggregates) and, for the donor
scatter and the year-to-year scatters only, the private scores private/figure3/donor_axes_scores.tsv.gz (one row per
healthy donor) and donor_axes_draws.tsv.gz (Sound Life Flu Year 1 / Year 2 Day 0 draws). Donors are plotted without
identifiers. load_donor_axes() reads everything into the dict `data` that every panel takes.

Panels. Each draws its own letter with C.panel(...), takes its position (x, y = top-left corner, inches) and size, and
returns its bottom edge (inches). State names are always complete (state_label from letter_fig3).
  panel_donor_axes(C, x, y, w, h, data, letter='G')    Figure 3, about 3.6 x 2.3 in. Left: every donor on state
      PC1 x PC2 (Sound Life donors coloured by CMV, the other cohorts grey); numbered arrows = the two largest
      loadings of PC1 and of PC2, named in full under the panel. Right: cross-validated performance within each cohort of the 18
      cell-type proportions, the 14 states and both (age R2; female sex and CMV AUROC; mean of 10 repeats).
  panel_axes_loadings(C, x, y, data, letter='H')       S3: state loadings of PC1-PC3; partial r of PC1-PC3 of the
      states, the stable states and the cell types with age, female sex (combined over cohorts) and CMV (Sound Life);
      dots: BH q < 0.05 over the cells shown.
  panel_axes_replication(C, x, y, w, data, letter='I')  S3: congruence |cos| of each cohort's own PC1 with the pooled
      PC1; grey band: 95th percentile for random directions.
  panel_axes_clusters(C, x, y, data, letter='J')       S3: k-means clusters in state space (mean z of each state,
      cohort mix, age, sex, CMV) and silhouette by k (states; stable states, complete-case donors; cell types)
      against the 95th percentile of the one-cluster Gaussian null (dashed); grey line: silhouette 0.25.
  panel_axes_prediction(C, x, y, w, data, letter='M')  S3: gain over cell types of every feature set (states, stable
      states, states of every cell type covered in the cohort, each alone and with cell types; `sets` keeps a subset,
      e.g. the sensitivity sets only when panel_donor_axes shows states and both); mean and SD of the 10 repeats.
  panel_axes_stability(C, x, y, w, data, letter='K')   S3: PC1 one year apart in Sound Life (states, cell types)
      and the year-to-year rho of PC1-PC3 of the three spaces with the median of their single features.
  panel_axes_neighbours(C, x, y, w, data, letter='L')  S3: how often the 15 nearest donors share sex or CMV status
      (above random) and the correlation of age with the neighbours' mean age; 95% bootstrap intervals.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import patheffects as pe
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from statsmodels.stats.multitest import multipletests

from figures import BASE, GRAY, MUTED, NAVY, TEAL
from figure3 import NEG, POS, group_rows, heat, lineage_color, mn, short
from figure_traits import COHORT, COHORT_COLOR
from figure_traits import RES as TRAITS
from letter_fig3 import state_label
from letter_fig4 import hcolorbar, light_spines, text_width
from letter_s4 import dot, key_legend
from figstyle_letter import FS, apply_letter_rc

apply_letter_rc()
PRIVATE = BASE / 'private' / 'figure3'
SET_STYLE = {'cell types': dict(marker='o', color=MUTED, mfc='white', ms=4, label='cell types'),
             'states': dict(marker='o', color=TEAL, ms=3.4, label='states'),
             'both': dict(marker='D', color=NAVY, ms=2.7, label='both')}
SPACE_COLOR = {'states': TEAL, 'stable states': '#7fbab4', 'cell types': MUTED}
SPACE_LABEL = {'states': 'states', 'stable states': 'stable states', 'cell types': 'cell types'}
TERM_LABEL = {'age_per_decade': 'age', 'female': 'female', 'cmv_positive': 'CMV+'}
HALO = [pe.withStroke(linewidth=1.6, foreground='white')]
MIN_SL = 10                     # clusters with fewer Sound Life donors: CMV+ share not estimable ('n.e.')


def load_donor_axes():
    """Results tables (aggregates) and the private donor and draw scores of tr_donor_axes.py."""
    data = {k: pd.read_table(TRAITS / f'donor_axes_{k}.tsv') for k in
            ('features', 'variance', 'loadings', 'associations', 'replication', 'stability', 'cluster_k',
             'cluster_profiles', 'prediction', 'neighbours')}
    data['scores'] = pd.read_table(PRIVATE / 'donor_axes_scores.tsv.gz')
    data['draws'] = pd.read_table(PRIVATE / 'donor_axes_draws.tsv.gz')
    return data


def _title(ax, s, pad=3):
    return ax.set_title(s, fontsize=FS['small'] + .5, color=NAVY, weight='bold', loc='left', pad=pad)


def _var(data, space, pc):
    v = data['variance']
    return float(v[v.space.eq(space) & v.pc.eq(pc)].variance_explained.iloc[0])


def _state_loadings(data, space='states'):
    L = data['loadings']
    return L[L.space.eq(space)].set_index('feature')


def top_loadings(data, n=2, space='states'):
    """The n largest |loadings| of PC1 and of PC2 of a state space (in that order, without repeats)."""
    L = _state_loadings(data, space)
    out = []
    for pc in ('PC1', 'PC2'):
        for f in L[pc].abs().sort_values(ascending=False).index[:n]:
            if f not in [g for g, _ in out]:
                out.append((f, pc))
    return out


def _keep_inside(C, ax, t, pad=2):
    """Shift a data-coordinate text horizontally so that it stays inside its axes (pad in pixels)."""
    r = C.fig.canvas.get_renderer()
    bb, ab = t.get_window_extent(r), ax.get_window_extent(r)
    dx = (ab.x0 + pad - bb.x0) if bb.x0 < ab.x0 + pad else (ab.x1 - pad - bb.x1) if bb.x1 > ab.x1 - pad else 0
    if dx:
        px, py = ax.transData.transform(t.get_position())
        t.set_position(ax.transData.inverted().transform((px + dx, py)))


# ------------------------------------------------------------------------------------------------ Figure 3 panel
def panel_donor_axes(C, x, y, w, h, data, letter='G', title='Donor axes: states vs cell types', space='states'):
    """Main Figure 3 panel (about 3.6 x 2.3 in); space = 'states' (14 states of the 3 well-covered cell types) or
    'stable states' (the 5 with Sound Life ICC >= 0.5) for the scatter. Returns the bottom edge (in)."""
    C.panel(x, y, letter, title)
    S, L = data['scores'], _state_loadings(data, space)
    tag = {'states': 'state', 'stable states': 'stable'}[space]
    S = S.rename(columns={f'{tag}_PC1': 'sx', f'{tag}_PC2': 'sy'})
    picks = top_loadings(data, space=space)
    lh = .085
    ykey = y + h - len(picks) * lh - .01
    top = y + .38
    side = ykey - .28 - top
    # Left: donors on state PC1 x PC2.
    ax = C.ax(x + .27, top, side, side)
    sl = S.study.eq('Allen_Sound_Life')
    ax.scatter(S.loc[~sl, 'sx'], S.loc[~sl, 'sy'], s=.8, color='#c9d1d5', lw=0, alpha=.7, rasterized=True)
    for status, col in (('negative', NEG), ('positive', POS)):
        m = sl & S.cmv.eq(status)
        ax.scatter(S.loc[m, 'sx'], S.loc[m, 'sy'], s=4, color=col, lw=.2, edgecolors='white', zorder=3)
    lim = float(np.nanquantile(np.abs(S[['sx', 'sy']].to_numpy()), .995)) * 1.05
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    scale = .78 * lim / max(np.hypot(L.at[f, 'PC1'], L.at[f, 'PC2']) for f, _ in picks)
    for k, (f, _) in enumerate(picks, 1):
        u, v = L.at[f, 'PC1'] * scale, L.at[f, 'PC2'] * scale
        col = lineage_color(f)
        ax.annotate('', (u, v), (0, 0), arrowprops=dict(arrowstyle='-|>', color=col, lw=.7, mutation_scale=5), zorder=4)
        th = np.arctan2(v, u)
        t = ax.text(u + .09 * lim * np.cos(th), v + .09 * lim * np.sin(th), str(k), fontsize=FS['small'] + .5,
                    color=col, weight='bold', ha='center', va='center', path_effects=HALO, zorder=5)
        _keep_inside(C, ax, t)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel(f'{tag} PC1 ({_var(data, space, "PC1"):.0%})', color=GRAY, fontsize=FS['small'] + .5, labelpad=2)
    ax.set_ylabel(f'{tag} PC2 ({_var(data, space, "PC2"):.0%})', color=GRAY, fontsize=FS['small'] + .5, labelpad=2)
    light_spines(ax, ('left', 'bottom'))
    key_legend(C, x + .27, y + .24, side, .1, [dot('CMV+', POS, ms=2.4), dot('CMV−', NEG, ms=2.4),
                                              dot('other cohorts', '#c9d1d5', ms=2.4)], ncol=3)
    # Under the panel: the numbered arrows, states named in full.
    for i, (f, pc) in enumerate(picks):
        C.text(x, ykey + i * lh, str(i + 1), fontsize=FS['small'], color=lineage_color(f), weight='bold')
        C.text(x + .1, ykey + i * lh, f'{pc} {mn(L.at[f, pc])}', fontsize=FS['small'], color=GRAY)
        C.text(x + .52, ykey + i * lh, state_label(f), fontsize=FS['small'], color=lineage_color(f))
    # Right: cross-validated performance.
    P = data['prediction'].set_index(['cohort', 'trait', 'features'])['mean']
    xa = x + w - 1.12
    rows_age = [c for c in ('OneK1K', 'CIMA', 'Allen_Sound_Life', 'Perez_SLE') if (c, 'age', 'states') in P.index]
    rows_auc = [(c, 'female') for c in ('OneK1K', 'CIMA', 'AIDA', 'Allen_Sound_Life') if (c, 'female', 'states') in P.index]
    rows_auc += [('Allen_Sound_Life', 'cmv')]
    rh = .1
    ya = top + .1
    yb = ya + rh * len(rows_age) + .36
    key_legend(C, xa - .62, y + .24, 1.8, .1, [Line2D([], [], ls='', **v) for v in SET_STYLE.values()], ncol=3,
               )
    for yy, rows, xl, ticks, head in ((ya, [(c, 'age') for c in rows_age], (0, .7), [0, .2, .4, .6], 'Age (R²)'),
                                      (yb, rows_auc, (.5, 1), [.5, .6, .7, .8, .9, 1], 'Female sex, CMV (AUROC)')):
        bx = C.ax(xa, yy, w - (xa - x), rh * len(rows))
        for i, (c, t) in enumerate(rows):
            vals = [P.get((c, t, s), np.nan) for s in SET_STYLE]
            bx.plot([np.nanmin(vals), np.nanmax(vals)], [i, i], color='#dfe5e8', lw=1.6, zorder=1, solid_capstyle='round')
            for s, st in SET_STYLE.items():
                bx.plot(P.get((c, t, s), np.nan), i, ls='', zorder=3 if s != 'both' else 4,
                        **{'mew': .6 if s == 'cell types' else .3, 'mec': st['color'] if s == 'cell types' else 'white', **st})
        labels = [COHORT[c] if t != 'cmv' else f'CMV · {COHORT[c]}' for c, t in rows]
        bx.set_yticks(range(len(rows)), labels, fontsize=FS['small'])
        bx.set_ylim(len(rows) - .5, -.5)
        bx.set_xlim(*xl)
        bx.set_xticks(ticks, [f'{v:g}' for v in ticks], fontsize=FS['small'])
        bx.tick_params(axis='y', length=0, pad=2)
        if any(t == 'cmv' for _, t in rows):
            bx.axhline(len(rows) - 1.5, color='#c5cfd4', lw=.4)
        light_spines(bx)
        _title(bx, head, pad=2)
    return y + h


# ------------------------------------------------------------------------------------------------ S3 panels
def panel_axes_loadings(C, x, y, data, letter='H', title='State axes and what they track'):
    """State loadings of PC1-PC3 (rows: states, named in full) and PC associations; returns the bottom edge (in)."""
    C.panel(x, y, letter, title)
    L = _state_loadings(data)
    feats = L.index.tolist()
    n, rh, cw = len(feats), .112, .25
    lw = max(text_width(C, state_label(f), 5) for f in feats) + .06
    top = y + .5
    ax = C.ax(x + lw, top, cw * 3, rh * n)
    im = heat(ax, L[['PC1', 'PC2', 'PC3']].to_numpy(), vmax=.6)
    group_rows(ax, feats)
    ax.set_yticks(range(n), [state_label(f) for f in feats], fontsize=FS['small'])
    for tl, f in zip(ax.get_yticklabels(), feats):
        tl.set_color(lineage_color(f))
    ax.xaxis.tick_top()
    ax.set_xticks(range(3), [f'PC{k}\n{_var(data, "states", f"PC{k}"):.0%}' for k in (1, 2, 3)], fontsize=FS['small'])
    hcolorbar(C, im, x + lw, top + rh * n + .12, cw * 3, [-.6, 0, .6], ['−0.6', '0', '0.6'], 'loading')
    # PC associations.
    A = data['associations']
    A = A[A.cohort.eq('combined')]
    spaces = ['states', 'stable states', 'cell types']
    rows = [(sp, f'PC{k}') for sp in spaces for k in (1, 2, 3)]
    terms = list(TERM_LABEL)
    R = np.array([[A[(A.space.eq(sp)) & A.pc.eq(pc) & A.term.eq(t)].partial_r.mean() for t in terms] for sp, pc in rows])
    Pv = np.array([[A[(A.space.eq(sp)) & A.pc.eq(pc) & A.term.eq(t)].p.mean() for t in terms] for sp, pc in rows])
    q = multipletests(Pv.ravel(), method='fdr_bh')[1].reshape(Pv.shape)
    lab = [f'{SPACE_LABEL[sp]} {pc}' for sp, pc in rows]
    lw2 = max(text_width(C, s, 5) for s in lab) + .06
    x2 = x + lw + cw * 3 + .3 + lw2
    bx = C.ax(x2, top, cw * 3, rh * len(rows))
    im2 = heat(bx, R, vmax=.5)
    yy, xx = np.where(q < .05)
    bx.scatter(xx, yy, s=4, c='#132c37', edgecolors='white', linewidths=.25, zorder=3)
    for i in (3, 6):
        bx.axhline(i - .5, color='white', lw=1.8)
    bx.set_yticks(range(len(rows)), lab, fontsize=FS['small'])
    for tl, (sp, _) in zip(bx.get_yticklabels(), rows):
        tl.set_color(SPACE_COLOR[sp] if sp != 'cell types' else GRAY)
    bx.xaxis.tick_top()
    bx.set_xticks(range(3), [TERM_LABEL[t] for t in terms], fontsize=FS['small'])
    yc = top + rh * len(rows) + .12
    hcolorbar(C, im2, x2, yc, cw * 3, [-.5, 0, .5], ['−0.5', '0', '0.5'], 'partial r')
    key_legend(C, x2 - lw2, yc + .32, lw2 + cw * 3, .1, [dot('BH q < 0.05', '#132c37', ms=2.2)])
    return max(top + rh * n + .45, yc + .45)


def panel_axes_replication(C, x, y, w, data, letter='I', title='PC1 in each cohort on its own'):
    """|cos| between each cohort's own PC1 and the pooled PC1, states vs cell types; returns the bottom edge (in)."""
    C.panel(x, y, letter, title)
    R = data['replication']
    pairs = R[R.kind.eq('pair') & R.a.eq('pooled') & R.pc.eq('PC1')]
    cohorts = [c for c in COHORT if c in set(pairs.b)]
    q95 = R[R.kind.eq('random_q95')].set_index('space').congruence
    lw = max(text_width(C, COHORT[c], 5) for c in cohorts) + .08
    top = y + .5
    rh = .14
    ax = C.ax(x + lw, top, w - lw - .05, rh * len(cohorts))
    ax.axvspan(0, float(q95[['states', 'cell types']].max()), color='#eef1f3', lw=0, zorder=0)
    for sp, off in (('cell types', .12), ('states', -.12)):
        v = pairs[pairs.space.eq(sp)].set_index('b').congruence.reindex(cohorts)
        ax.plot(v, np.arange(len(cohorts)) + off, ls='', marker='o', ms=3.4, color=SPACE_COLOR[sp], mec='white', mew=.3,
                zorder=3)
    ax.set_yticks(range(len(cohorts)), [COHORT[c] for c in cohorts], fontsize=FS['small'])
    ax.set_ylim(len(cohorts) - .5, -.5)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, .5, 1], ['0', '0.5', '1'], fontsize=FS['small'])
    ax.set_xlabel('|cos| with the pooled PC1', color=GRAY, fontsize=FS['small'] + .5)
    ax.tick_params(axis='y', length=0, pad=2)
    light_spines(ax)
    key_legend(C, x, y + .28, w, .1, [dot('states', TEAL), dot('cell types', MUTED),
                                      Line2D([], [], ls='', marker='s', ms=4, color='#e3e8eb', label='random (95%)')],
               ncol=3)
    return top + rh * len(cohorts) + .32


def panel_axes_clusters(C, x, y, data, letter='J', title='Donor groups: a gradient, not types'):
    """k-means cluster profiles in state space with cohort mix and traits, and silhouette vs the Gaussian null;
    returns the bottom edge (in)."""
    C.panel(x, y, letter, title)
    P = data['cluster_profiles'].sort_values('cluster')
    feats = _state_loadings(data).index.tolist()
    k = len(P)
    n, rh, cw = len(feats), .112, .3
    lw = max(text_width(C, state_label(f), 5) for f in feats) + .06
    xh = x + lw
    # Annotation rows above the heatmap: cohort mix (stacked bar), then age z, female share, CMV+ share.
    ya = y + .5
    mix = C.ax(xh, ya, cw * k, .32)
    bottom = np.zeros(k)
    for c in COHORT:
        v = P[f'share_{c}'].to_numpy()
        mix.bar(np.arange(k), v, bottom=bottom, width=.86, color=COHORT_COLOR[c], lw=0)
        bottom += v
    mix.set_xlim(-.5, k - .5)
    mix.set_ylim(0, 1)
    mix.axis('off')
    for i, v in enumerate(P.itertuples()):
        mix.text(i, 1.04, f'{v.cluster}', ha='center', va='bottom', fontsize=FS['small'], color=NAVY, weight='bold',
                 transform=mix.transData)
    C.text(xh - .05, ya + .16, 'cohort mix', fontsize=FS['small'], color=GRAY, ha='right', va='center')
    ann = [('donors', P.donors.to_numpy(float), None, '{:.0f}'),
           ('age (within-cohort z)', P.age_z_mean.to_numpy(), .3, '{:+.2f}'),
           ('female', P.female_share.to_numpy(), None, '{:.2f}'),
           ('CMV+ (Sound Life)', np.where(P.sl_donors.to_numpy() >= MIN_SL, P.cmv_positive_share.to_numpy(), np.nan),
            None, '{:.2f}')]
    yr = ya + .38
    for j, (lab, v, vmax, fmt) in enumerate(ann):
        a = C.ax(xh, yr + j * .11, cw * k, .1)
        if vmax:
            heat(a, v[None, :], vmax=vmax)
        else:
            a.imshow(np.zeros((1, k)), cmap='Greys', vmin=0, vmax=1, aspect='auto')
            a.axis('off')
        for i, val in enumerate(v):
            a.text(i, 0, fmt.format(val).replace('-', '−') if np.isfinite(val) else 'n.e.', ha='center', va='center',
                   fontsize=FS['small'], color=NAVY if np.isfinite(val) else GRAY)
        a.set_xticks([])
        a.set_yticks([])
        C.text(xh - .05, yr + j * .11 + .05, lab, fontsize=FS['small'], color=GRAY, ha='right', va='center')
    top = yr + len(ann) * .11 + .06
    ax = C.ax(xh, top, cw * k, rh * n)
    im = heat(ax, P[feats].to_numpy().T, vmax=1)
    group_rows(ax, feats)
    ax.set_yticks(range(n), [state_label(f) for f in feats], fontsize=FS['small'])
    for tl, f in zip(ax.get_yticklabels(), feats):
        tl.set_color(lineage_color(f))
    ax.set_xticks([])
    hcolorbar(C, im, xh, top + rh * n + .1, cw * k, [-1, 0, 1], ['−1', '0', '1'], 'mean z')
    key_legend(C, x, top + rh * n + .1, lw - .1, .3, [dot(COHORT[c], COHORT_COLOR[c], marker='s', ms=3) for c in COHORT],
               ncol=2)
    # Silhouette by k against the one-cluster Gaussian null.
    K = data['cluster_k']
    xs = xh + cw * k + .55
    sx = C.ax(xs, ya + .12, 1.25, 1.05)
    for sp, col, lab in (('states', TEAL, 'states'), ('stable states (complete cases)', NAVY, 'stable states*'),
                         ('cell types', MUTED, 'cell types')):
        z = K[K.space.eq(sp)].sort_values('k')
        if z.empty:
            continue
        sx.plot(z.k, z.null_q95, color=col, lw=.6, ls=(0, (2, 1.5)))
        sx.plot(z.k, z.silhouette, color=col, lw=.9, marker='o', ms=2.2, label=lab)
    sx.set_xlabel('k (k-means)', color=GRAY, fontsize=FS['small'] + .5)
    sx.set_ylabel('silhouette', color=GRAY, fontsize=FS['small'] + .5)
    sx.set_ylim(0, .4)
    sx.tick_params(labelsize=FS['small'])
    light_spines(sx, ('left', 'bottom'))
    sx.legend(fontsize=FS['small'], frameon=False, loc='upper right', handlelength=1.2, borderaxespad=.1, labelspacing=.25)
    sx.axhline(.25, color='#c5cfd4', lw=.5)
    sx.text(0, -.36, 'dashed: Gaussian null (q95)', transform=sx.transAxes, fontsize=FS['small'], color=GRAY)
    sx.text(0, -.46, '* complete-case donors', transform=sx.transAxes, fontsize=FS['small'], color=GRAY)
    return top + rh * n + .45


def panel_axes_stability(C, x, y, w, data, letter='K', title='The same donors one year apart'):
    """Sound Life Flu Year 1 vs Year 2 Day 0 PC1 scores (states, cell types) and the year-to-year rho of PC1-PC3;
    returns the bottom edge (in)."""
    C.panel(x, y, letter, title)
    D, St = data['draws'], data['stability']
    y1 = D[D.visit.eq('Flu Year 1 Day 0')].set_index('donor')
    y2 = D[D.visit.eq('Flu Year 2 Day 0')].set_index('donor')
    side = (w - .3 - .45) / 2
    top = y + .55
    for j, (col, sp) in enumerate((('state_PC1', 'states'), ('celltype_PC1', 'cell types'))):
        z = y1[[col]].join(y2[[col]], rsuffix='_2', how='inner').dropna()
        ax = C.ax(x + .3 + j * (side + .45), top, side, side)
        lo, hi = float(z.to_numpy().min()), float(z.to_numpy().max())
        pad = .06 * (hi - lo)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=MUTED, lw=.5, ls=(0, (3, 2)))
        ax.scatter(z[col], z[col + '_2'], s=4, color=SPACE_COLOR[sp] if sp == 'states' else GRAY, alpha=.75, lw=0)
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(lo - pad, hi + pad)
        ax.tick_params(labelsize=FS['small'])
        ax.set_xlabel('year 1', color=GRAY, fontsize=FS['small'] + .5)
        if j == 0:
            ax.set_ylabel('year 2', color=GRAY, fontsize=FS['small'] + .5)
        light_spines(ax, ('left', 'bottom'))
        rho = St[St.space.eq(sp) & St.kind.eq('pc') & St.feature.eq('PC1')].rho.iloc[0]
        _title(ax, f'{SPACE_LABEL[sp]} PC1 · ρ {mn(rho)}', pad=3)
        ax.text(.98, .03, f'{len(z)} donors', transform=ax.transAxes, fontsize=FS['small'], color=GRAY, ha='right')
    # rho of PC1-PC3 per space, with the median of the space's single features.
    spaces = ['states', 'stable states', 'cell types']
    yb = top + side + .42
    lw = max(text_width(C, SPACE_LABEL[s], 5) for s in spaces) + .08
    bx = C.ax(x + lw, yb, w - lw - .05, .14 * len(spaces))
    marks = {'PC1': 'o', 'PC2': 's', 'PC3': '^'}
    for i, sp in enumerate(spaces):
        z = St[St.space.eq(sp)]
        med = z[z.kind.eq('feature_median')].rho.iloc[0]
        bx.plot([med, med], [i - .3, i + .3], color=NAVY, lw=1.1, zorder=2)
        for pc, m in marks.items():
            v = z[z.kind.eq('pc') & z.feature.eq(pc)].rho.iloc[0]
            bx.plot(v, i, ls='', marker=m, ms=3, color=SPACE_COLOR[sp] if sp != 'cell types' else GRAY, mec='white',
                    mew=.3, zorder=3)
    bx.axvline(0, color=MUTED, lw=.5, ls=(0, (3, 2)))
    bx.set_yticks(range(len(spaces)), [SPACE_LABEL[s] for s in spaces], fontsize=FS['small'])
    bx.set_ylim(len(spaces) - .5, -.5)
    bx.set_xlim(-.6, 1)
    bx.set_xticks([-.5, 0, .5, 1], ['−0.5', '0', '0.5', '1'], fontsize=FS['small'])
    bx.set_xlabel('year-to-year ρ', color=GRAY, fontsize=FS['small'] + .5)
    bx.tick_params(axis='y', length=0, pad=2)
    light_spines(bx)
    key_legend(C, x, yb - .2, w, .1, [Line2D([], [], ls='', marker=m, ms=3, color=GRAY, label=pc) for pc, m in marks.items()]
               + [Line2D([], [], color=NAVY, lw=1.1, label='median single feature')], ncol=4)
    return yb + .14 * len(spaces) + .32


def panel_axes_neighbours(C, x, y, w, data, letter='L', title='What the 15 nearest donors share'):
    """Within each cohort: same sex / same CMV share among the 15 nearest donors above random, and r between age and
    the neighbours' mean age, for cell types, states and both (95% bootstrap intervals); returns the bottom edge."""
    C.panel(x, y, letter, title)
    N = data['neighbours']
    N = N[N.features.isin(SET_STYLE)]
    blocks = [('same sex', 'same sex · share above random'), ('same CMV', 'same CMV · share above random'),
              ('age', 'age · r with the neighbours\' mean age')]
    top = y + .48
    key_legend(C, x, y + .27, w, .1, [Line2D([], [], ls='', **v) for v in SET_STYLE.values()], ncol=3)
    cohorts_all = [c for c in COHORT if c in set(N.cohort)]
    lw = max(text_width(C, COHORT[c], 5) for c in cohorts_all) + .08
    yy = top
    for trait, head in blocks:
        z = N[N.trait.eq(trait)]
        cohorts = [c for c in COHORT if c in set(z.cohort)]
        if not cohorts:
            continue
        ax = C.ax(x + lw, yy + .12, w - lw - .05, .13 * len(cohorts))
        for i, c in enumerate(cohorts):
            for j, (s, st) in enumerate(SET_STYLE.items()):
                r = z[z.cohort.eq(c) & z.features.eq(s)]
                if r.empty:
                    continue
                r = r.iloc[0]
                ref = r.random_expectation if trait != 'age' else 0.
                off = (j - 1) * .22
                ax.plot([r.low - ref, r.high - ref], [i + off, i + off], color=st['color'], lw=.6, zorder=2)
                ax.plot(r.value - ref, i + off, ls='', zorder=3, mew=.6 if s == 'cell types' else .3,
                        mec=st['color'] if s == 'cell types' else 'white', **st)
        ax.axvline(0, color=MUTED, lw=.5, ls=(0, (3, 2)))
        ax.set_yticks(range(len(cohorts)), [COHORT[c] for c in cohorts], fontsize=FS['small'])
        ax.set_ylim(len(cohorts) - .5, -.5)
        ax.tick_params(axis='y', length=0, pad=2)
        ax.tick_params(axis='x', labelsize=FS['small'])
        if trait != 'age':
            ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v * 100:+.0f} pp'.replace('-', '−')
                                                           if v else '0'))
        light_spines(ax)
        _title(ax, head, pad=2)
        yy += .12 + .13 * len(cohorts) + .32
    return yy - .05


PRED_SETS = {'states': dict(marker='o', color=TEAL), 'both': dict(marker='D', color=TEAL),
             'stable states': dict(marker='o', color=NAVY), 'cell types + stable states': dict(marker='D', color=NAVY),
             'cohort states': dict(marker='o', color='#d07a2e'),
             'cell types + cohort states': dict(marker='D', color='#d07a2e')}
PRED_LABEL = {'states': 'states', 'both': '+ cell types', 'stable states': 'stable states',
              'cell types + stable states': '+ cell types', 'cohort states': 'states, all covered cell types',
              'cell types + cohort states': '+ cell types'}


def panel_axes_prediction(C, x, y, w, data, letter='M', title='Gain over cell types, every feature set', sets=None):
    """Cross-validated performance minus that of the 18 cell types (paired repeats; mean and SD of 10 repeats) for
    each state feature set alone (circles) and with the cell types (diamonds); returns the bottom edge (in)."""
    C.panel(x, y, letter, title)
    P = data['prediction']
    show = {k: v for k, v in PRED_SETS.items() if sets is None or k in sets}
    hand = [Line2D([], [], ls='', ms=3, label=PRED_LABEL[k], mec='white', mew=.3, **v) for k, v in show.items()]
    key_legend(C, x, y + .24, w, .2, hand, ncol=(len(hand) + 1) // 2)
    tasks_age = [('OneK1K', 'age'), ('CIMA', 'age'), ('Allen_Sound_Life', 'age'), ('Perez_SLE', 'age')]
    tasks_auc = [('OneK1K', 'female'), ('CIMA', 'female'), ('AIDA', 'female'), ('Allen_Sound_Life', 'female'),
                 ('Allen_Sound_Life', 'cmv')]
    lw = max(text_width(C, f'CMV · {COHORT[c]}', 5) for c in COHORT) + .08
    yy = y + .62
    for tasks, head, xl, ticks in ((tasks_age, 'Age · ΔR²', (-.75, .1), [-.6, -.4, -.2, 0]),
                                   (tasks_auc, 'Female sex, CMV · ΔAUROC', (-.2, .2), [-.2, -.1, 0, .1, .2])):
        tasks = [t for t in tasks if ((P.cohort == t[0]) & (P.trait == t[1])).any()]
        ax = C.ax(x + lw, yy, w - lw - .05, .16 * len(tasks))
        for i, (c, t) in enumerate(tasks):
            z = P[P.cohort.eq(c) & P.trait.eq(t)].set_index('features')
            sets_i = [s for s in show if s in z.index]
            for j, s in enumerate(sets_i):
                off = (j - (len(sets_i) - 1) / 2) * .12
                v, sd = z.at[s, 'diff_vs_cell_types'], z.at[s, 'diff_sd']
                ax.plot([v - sd, v + sd], [i + off] * 2, color=PRED_SETS[s]['color'], lw=.5, zorder=2)
                ax.plot(v, i + off, ls='', ms=2.8, mec='white', mew=.25, zorder=3, **PRED_SETS[s])
        ax.axvline(0, color=MUTED, lw=.6, ls=(0, (3, 2)))
        ax.set_yticks(range(len(tasks)), [COHORT[c] if t != 'cmv' else f'CMV · {COHORT[c]}' for c, t in tasks],
                      fontsize=FS['small'])
        ax.set_ylim(len(tasks) - .5, -.5)
        ax.set_xlim(*xl)
        ax.set_xticks(ticks, [f'{v:+.1f}'.replace('-', '−') if v else '0' for v in ticks], fontsize=FS['small'])
        ax.tick_params(axis='y', length=0, pad=2)
        for i in range(1, len(tasks)):
            ax.axhline(i - .5, color='#eef1f3', lw=.5, zorder=0)
        light_spines(ax)
        _title(ax, head, pad=2)
        yy += .16 * len(tasks) + .42
    return yy - .1
