"""Revised Figure 5: do azimuth18 cell states add diagnostic information beyond cell types?

usage: figure5.py

Inputs: figure5/results/ (f5_models.py), results*/<group>/function/marker_consistency.tsv for the markers
of the most predictive states. Superseded on 2026-11-26 by figure4.py (merged with former Figure 3), which reuses these panels;
figure5() now writes the old layout to figures/archive_20261126/Figure_5_v1.{pdf,png}.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from figures import BASE, GRAY, MUTED, NAVY, OUT, TEAL, Canvas, res_dir
from figure3 import CM, DX, STUDY, heat, lineage_color, mn, names, short

RES = BASE / 'figure5' / 'results'
DXF = {**DX, 'COVID': 'COVID-19'}
SETS = {'base': ('Age, sex, 18 populations', 'white', GRAY), 'base+states': ('+ 65 states', TEAL, TEAL),
        'states': ('States only', '#8fcfc6', '#8fcfc6'), 'base+stable': ('+ 16 stable states', '#2b6f9e', '#2b6f9e'),
        'base+unstable': ('+ 29 unstable states', '#d07a2e', '#d07a2e')}


def spines(ax, keep=('bottom',)):
    for sp in ('top', 'right', 'left', 'bottom'):
        ax.spines[sp].set_visible(sp in keep)
    ax.tick_params(labelsize=6)


def task_label(t):
    if ' vs healthy · ' in t:
        dx, study = t.split(' vs healthy · ')
        return f'{DXF.get(dx, dx)} · {STUDY.get(study, study)}'
    return t


def forest(C, x, y, rows, w_auc=2.6, w_d=1.7, row_h=.27, xlim=(.4, 1.02)):
    """rows: list of (label, sub, base(value, low, high), states(value, low, high), delta(value, low, high))."""
    n = len(rows)
    a1 = C.ax(x + 2.55, y, w_auc, row_h * n)
    a2 = C.ax(x + 2.55 + w_auc + .3, y, w_d, row_h * n)
    for i, (lab, sub, b, s, d) in enumerate(rows):
        a1.plot([b[1], b[2]], [i + .14, i + .14], color='#b9c3c8', lw=1)
        a1.plot(b[0], i + .14, 'o', ms=4.2, mfc='white', mec=GRAY, mew=.8)
        a1.plot([s[1], s[2]], [i - .14, i - .14], color=TEAL, lw=1)
        a1.plot(s[0], i - .14, 'o', ms=4.4, color=TEAL)
        col = TEAL if d[1] > 0 else ('#c0392b' if d[2] < 0 else MUTED)
        a2.plot([d[1], d[2]], [i, i], color=col, lw=1.2)
        a2.plot(d[0], i, 'D', ms=3.8, color=col)
        C.text(x, y + row_h * (i + .5) - .07, lab, fontsize=6.6, color=NAVY)
        C.text(x, y + row_h * (i + .5) + .06, sub, fontsize=5.4, color=GRAY)
    for a, lim in ((a1, xlim), (a2, (-.5, .5))):
        a.set_ylim(n - .5, -.5)
        a.set_xlim(*lim)
        a.set_yticks([])
        spines(a)
    a1.axvline(.5, color=MUTED, lw=.6, ls=(0, (3, 2)))
    a2.axvline(0, color=MUTED, lw=.6, ls=(0, (3, 2)))
    a1.set_xlabel('AUROC', fontsize=6.6, color=GRAY)
    a2.set_xlabel('Δ AUROC (+ states − base)', fontsize=6.6, color=GRAY)
    return a1, a2


def panel_within(C, y, perf):
    C.panel(.3, y, 'A', 'Case versus healthy donors within each study')
    C.text(.3, y + .42, 'Stratified 5-fold cross-validation, 10 repeats; 95% intervals from 1,000 donor bootstraps.', fontsize=7, color=GRAY)
    p = perf[perf.task.str.contains(' vs healthy · ')]
    order = sorted(p.task.unique(), key=lambda t: (list(DX).index(t.split(' vs ')[0]), t))
    P = p.set_index(['task', 'feature_set'])
    rows = []
    for t in order:
        b, s = P.loc[(t, 'base')], P.loc[(t, 'base+states')]
        cases, controls = s.counts.split(',')[::-1]
        rows.append((task_label(t), f'{cases} cases / {controls} controls', (b.value, b.low, b.high), (s.value, s.low, s.high),
                     (s.delta_base, s.delta_low, s.delta_high)))
    a1, _ = forest(C, .3, y + .95, rows)
    a1.legend(handles=[Line2D([0], [0], marker='o', ls='', mfc='white', mec=GRAY, ms=4.5, label=SETS['base'][0]),
                       Line2D([0], [0], marker='o', ls='', color=TEAL, ms=4.5, label='+ 65 states')],
              fontsize=5.8, frameon=False, loc='lower left', bbox_to_anchor=(0, 1.0), ncol=2, handletextpad=.2)
    return y + .95 + .27 * len(rows)


def panel_transfer(C, x, y, tf):
    C.panel(x, y, 'B', 'Transfer to the other study')
    C.text(x, y + .42, 'Fit on every donor of one study, evaluate on the other study of the same disease.', fontsize=7, color=GRAY)
    T = tf.set_index(['disease', 'train', 'test', 'feature_set'])
    rows = []
    for (dx, tr, te), _ in tf.groupby(['disease', 'train', 'test'], sort=False):
        b, s = T.loc[(dx, tr, te, 'base')], T.loc[(dx, tr, te, 'base+states')]
        rows.append((f'{DXF.get(dx, dx)} · {STUDY.get(tr, tr)} → {STUDY.get(te, te)}',
                     f'test {int(s.test_cases)} / {int(s.test_controls)}, train {int(s.train_cases)} / {int(s.train_controls)}',
                     (b.auroc, b.low, b.high), (s.auroc, s.low, s.high), (s.delta_base, s.delta_low, s.delta_high)))
    forest(C, x, y + .95, rows)
    return y + .95 + .27 * len(rows)


def panel_cases(C, x, y, perf, conf):
    C.panel(x, y, 'C', 'Which disease does a case have?')
    C.text(x, y + .42, 'Case-versus-case classification within one study (balanced accuracy; dashed line: chance).', fontsize=7,
           color=GRAY)
    tasks = [t for t in perf.task.unique() if ' diseases · ' in t]
    for k, t in enumerate(sorted(tasks)):
        z = perf[perf.task.eq(t)].set_index('feature_set').reindex(list(SETS))
        ax = C.ax(x + .25 + k * 2.55, y + 1.0, 2.0, 1.55)
        for j, fs in enumerate(SETS):
            v = z.loc[fs]
            ax.bar(j, v.value, color=SETS[fs][1], edgecolor=SETS[fs][2], lw=.8, width=.7)
            ax.plot([j, j], [v.low, v.high], color=NAVY, lw=.8)
        k_cls = len(z.classes.iloc[0].split(','))
        ax.axhline(1 / k_cls, color=MUTED, lw=.7, ls=(0, (3, 2)))
        ax.set_ylim(0, 1)
        ax.set_xticks(range(len(SETS)), ['base', '+ states', 'states', '+ stable', '+ unstable'], rotation=40, ha='right', fontsize=5.8)
        spines(ax, ('left', 'bottom'))
        dxs = [DXF.get(d, d) for d in z.classes.iloc[0].split(',')]
        ax.set_title(f'{STUDY.get(t.split(" · ")[1], t.split(" · ")[1])} · {len(dxs)} diseases · {int(z.n.iloc[0])} cases',
                     fontsize=7, color=NAVY, weight='bold', loc='left', pad=13)
        ax.text(0, 1.01, ', '.join(dxs), transform=ax.transAxes, fontsize=5.6, color=GRAY, va='bottom')
    # Confusion matrices: COMBAT (3 diseases) and SCGT00 (6 diseases), base and base + states.
    for row, (key, size, yy) in enumerate((('COMBAT', 1.05, y + 3.3), ('SCGT00', 1.6, y + 5.0))):
        t = [t for t in tasks if key in t][0]
        for k, fs in enumerate(('base', 'base+states')):
            z = conf[conf.task.eq(t) & conf.feature_set.eq(fs)]
            cls = list(dict.fromkeys(z.true))
            M = z.pivot(index='true', columns='predicted', values='fraction').reindex(index=cls, columns=cls).to_numpy()
            ax = C.ax(x + .75 + k * (size + .7), yy, size, size)
            ax.imshow(M, cmap='Blues', vmin=0, vmax=1)
            for (i, j), v in np.ndenumerate(M):
                ax.text(j, i, f'{100 * v:.0f}', ha='center', va='center', fontsize=5.6, color='white' if v > .55 else NAVY)
            labels = [DXF.get(c, c) for c in cls]
            ax.set_xticks(range(len(cls)), labels, rotation=40, ha='right', fontsize=5.6)
            ax.set_yticks(range(len(cls)), labels if k == 0 else [], fontsize=5.6)
            ax.tick_params(length=0)
            ax.set_title(f'{key} · {"base" if fs == "base" else "base + 65 states"}', fontsize=6.4, color=NAVY, loc='left')
    C.text(x + 4.9, y + 3.35, 'Rows: true diagnosis; columns: predicted;\n% of the row (out-of-fold, averaged over\nrepeats).',
           fontsize=6, color=GRAY)
    return y + 5.0 + 1.6 + .55


def panel_stability(C, x, y, perf, tf):
    C.panel(x, y, 'D', 'Stable or unstable states?')
    C.text(x, y + .42, 'Gain over base when only the stable (ICC ≥ 0.5) or only the unstable (ICC < 0.1) states are added.',
           fontsize=7, color=GRAY)
    rows = []
    for t, g in perf.groupby('task', sort=False):
        z = g.set_index('feature_set').delta_base
        rows.append((task_label(t) + ' (CV)', z.get('base+stable'), z.get('base+unstable'), z.get('base+states')))
    for (dx, tr, te), g in tf.groupby(['disease', 'train', 'test'], sort=False):
        z = g.set_index('feature_set').delta_base
        rows.append((f'{DXF.get(dx, dx)} {STUDY.get(tr, tr)} → {STUDY.get(te, te)}', z.get('base+stable'), z.get('base+unstable'),
                     z.get('base+states')))
    n = len(rows)
    ax = C.ax(x + 2.6, y + .95, 2.6, .2 * n)
    for i, (lab, s, u, a) in enumerate(rows):
        ax.plot([s, u], [i, i], color='#d5dde1', lw=1)
        ax.scatter(s, i, s=16, color=SETS['base+stable'][1], zorder=3)
        ax.scatter(u, i, s=16, color=SETS['base+unstable'][1], zorder=3)
        ax.scatter(a, i, s=18, marker='|', color=NAVY, zorder=4)
        C.text(x, y + .95 + .2 * (i + .5) - .07, lab, fontsize=5.8, color=NAVY)
    ax.axvline(0, color=MUTED, lw=.6, ls=(0, (3, 2)))
    ax.set_ylim(n - .5, -.5)
    ax.set_xlim(-.45, .45)
    ax.set_yticks([])
    spines(ax)
    ax.set_xlabel('Δ AUROC or balanced accuracy vs base', fontsize=6.5, color=GRAY)
    ax.legend(handles=[Line2D([0], [0], marker='o', ls='', color=SETS['base+stable'][1], ms=4.5, label='+ 16 stable'),
                       Line2D([0], [0], marker='o', ls='', color=SETS['base+unstable'][1], ms=4.5, label='+ 29 unstable'),
                       Line2D([0], [0], marker='|', ls='', color=NAVY, ms=6, label='+ all 65')],
              fontsize=5.8, frameon=False, loc='lower left', bbox_to_anchor=(0, 1.0), ncol=3, handletextpad=.2)
    s = np.array([r[1] for r in rows], float)
    u = np.array([r[2] for r in rows], float)
    C.text(x, y + .95 + .2 * n + .45, f'Stable states add more than unstable states in {int((s > u).sum())} of {n} tasks; the median gain is '
           f'{mn(np.nanmedian(s))} (stable) and {mn(np.nanmedian(u))} (unstable).', fontsize=6.3, color=GRAY)
    return y + .95 + .2 * n + .7


def own_markers(feature, k=4):
    g, s = feature.split('/')
    mc = pd.read_table(res_dir(g) / 'function' / 'marker_consistency.tsv')
    own = mc[mc.state.eq(s) & mc.marker_of.eq(s)].head(k)
    return list(zip(own.gene, own.fraction_up))


def figure5():
    perf = pd.read_table(RES / 'performance.tsv')
    tf = pd.read_table(RES / 'transfer.tsv')
    conf = pd.read_table(RES / 'confusion.tsv')
    imp = pd.read_table(RES / 'importance.tsv')
    eff = pd.read_table(BASE / 'figure3' / 'results' / 'study_effects.tsv.gz')
    n_within = perf.task.str.contains(' vs healthy · ').sum() // perf.feature_set.nunique()
    n_d = perf.task.nunique() + tf.groupby(['disease', 'train', 'test']).ngroups
    ya = 1.3 + .95 + .27 * n_within
    yd_end = ya + .8 + .95 + .2 * n_d + .7
    ye = yd_end + .35
    W, H = 17.5, ye + 2.15 + .3 * 12 + 1.3
    C = Canvas(W, H)
    C.text(.3, .25, 'FIGURE 5', color=TEAL, weight='bold', fontsize=12)
    C.text(.3, .5, 'Do cell states add diagnostic information beyond cell types?', color=NAVY, weight='bold', fontsize=22)
    C.text(.3, 1.02, 'Donor-level L2 logistic regression with balanced class weights. Base: age, sex and the proportions of the 18 '
           'Azimuth-l2 populations; states: within-population fractions of the 65 interpretable states.', fontsize=10, color=GRAY)
    panel_within(C, 1.3, perf)
    panel_stability(C, .3, ya + .8, perf, tf)
    yb = panel_transfer(C, 9.15, 1.3, tf)
    C.rule(yb + .75, x0=9.15)
    panel_cases(C, 9.15, yb + .9, perf, conf)
    C.rule(ye - .2)
    panel_importance(C, .3, ye, imp, eff)
    C.text(.3, H - .15, 'All models use the same donors within a task (every donor with a diagnosis and abundance; missing age imputed '
           'within the training folds). The six SCGT00 contrasts share 8 healthy donors. Gains are paired differences on the same '
           'bootstrap resamples.', fontsize=7, color=GRAY, va='bottom')
    for fmt in ('pdf', 'png'):
        C.fig.savefig(OUT / 'archive_20261126' / f'Figure_5_v1.{fmt}', dpi=160 if fmt == 'png' else None)
    plt.close(C.fig)
    print('old Figure 5 layout written to archive_20261126/', flush=True)


def panel_importance(C, x, y, imp, eff):
    """Panel E: the most predictive states, their stability, markers and Figure 3 disease associations."""
    C.panel(x, y, 'E', 'Which states carry the information?')
    C.text(x, y + .42, 'Permutation importance in the base + 65 states models: mean drop of the held-out AUROC or balanced accuracy '
           'when one state is shuffled within the test fold (12 states with the largest drop in any task).', fontsize=7, color=GRAY)
    w = imp.pivot_table(index='feature', columns='task', values='mean')
    top = w.max(axis=1).sort_values(ascending=False).head(12).index.tolist()
    tasks = sorted(w.columns, key=lambda t: (' diseases' in t, list(DX).index(t.split(' vs ')[0]) if ' vs ' in t else 99, t))
    M = w.loc[top, tasks].to_numpy()
    n = len(top)
    rh = .3
    x0 = x + 2.3
    top_y = y + 2.15
    cw = .27
    ax = C.ax(x0, top_y, cw * len(tasks), rh * n)
    im = heat(ax, M, vmax=.1)
    ax.set_yticks(range(n), [short(f, 26) for f in top], fontsize=6.2)
    for tl, f in zip(ax.get_yticklabels(), top):
        tl.set_color(lineage_color(f))
    ax.set_xticks(range(len(tasks)), [task_label(t) for t in tasks], rotation=58, ha='left', fontsize=5.8)
    ax.xaxis.tick_top()
    xs = x0 + cw * len(tasks) + .25
    stab = imp.drop_duplicates('feature').set_index('feature').icc
    bx = C.ax(xs, top_y, .8, rh * n)
    bx.barh(range(n), [stab.get(f, np.nan) for f in top],
            color=[('#2b6f9e' if stab.get(f, 0) >= .5 else '#d07a2e' if stab.get(f, 1) < .1 else '#9aa5ab') for f in top], height=.6)
    bx.axvline(0, color=MUTED, lw=.6)
    bx.set_xlim(-.2, 1)
    bx.set_ylim(n - .5, -.5)
    bx.set_yticks([])
    spines(bx)
    bx.set_title('within-donor ICC', fontsize=6.4, color=GRAY, loc='left')
    xm = xs + 1.1
    C.text(xm, top_y - .22, 'Top markers · donor support (fraction of donors with Δ > 0)', fontsize=6.4, color=GRAY)
    for i, f in enumerate(top):
        yy = top_y + rh * i
        for j, (gene, frac) in enumerate(own_markers(f, 4)):
            xx = xm + j * 1.3
            C.text(xx, yy + .07, gene[:10], fontsize=6, color=NAVY, style='italic')
            sb = C.ax(xx + .66, yy + .11, .5, .09)
            sb.barh(0, 1, color='#e3e9ec', height=1)
            sb.barh(0, frac, color=NAVY if frac >= .7 else '#b07d10' if frac >= .5 else '#c0392b', height=1)
            sb.set_xlim(0, 1)
            sb.axis('off')
    # Disease associations of the same states (Figure 3A, BH q < 0.05).
    xa = xm + 4 * 1.3 + .15
    C.text(xa, top_y - .22, 'Figure 3 association (q < 0.05)', fontsize=6.4, color=GRAY)
    hits = eff[eff.analysis.eq('primary') & (eff.q < .05)]
    for i, f in enumerate(top):
        h = hits[hits.feature.eq(f)].sort_values('q')
        txt = ', '.join(dict.fromkeys(f'{DXF.get(d, d)} {"↑" if r > 0 else "↓"}' for d, r in zip(h.disease, h.partial_r))) or '–'
        C.text(xa, top_y + rh * i + .07, txt, fontsize=6, color=NAVY if len(h) else MUTED)
    cb = C.ax(x0, top_y + rh * n + .3, 1.4, .08)
    plt.colorbar(im, cax=cb, orientation='horizontal', ticks=[-.1, 0, .1]).ax.tick_params(labelsize=6)
    cb.set_title('importance (saturates at ±0.1)', fontsize=6.3, color=GRAY, pad=2)
    C.text(xs, top_y + rh * n + .25, 'ICC bar: blue ≥ 0.5 (stable), orange < 0.1 (unstable), grey in between. Marker bars: max 1, '
           'grey = distance to 1; navy ≥ 0.7, amber 0.5–0.69.', fontsize=6.2, color=GRAY)
    return top_y + rh * n + .75


if __name__ == '__main__':
    figure5()
