"""Panels of the old one-page Figure 4 (immune cell states and disease) on US-letter pages, and shared letter helpers.

Retired as a standalone figure on 2026-11-29: old Figures 4 and 5 were merged into one Figure 4 and one Figure S4, both
built by letter_disease.py. This module writes nothing any more (running it prints a note); its panel functions and
helpers stay importable and draw as before:
  panel_a     state x disease: within-study partial r in the within-study contrasts and the across-study combination
              (COVID-19, sepsis, SLE) -> Figure 4A (the 17 states with >= 1 association, keys_right=True) and Figure S4
              page 1 A (all 65 interpretable states)
  panel_scgt  the SCGT00 hits re-tested against the other SCGT00 diseases -> Figure S4 page 1, under A
  panel_b     disease x disease: correlation of the state profiles (upper: case abundance; lower: adjusted
              case - control) -> Figure S4 page 2 A
  panel_c     diagnostic AUROC, base (age, sex, 18 populations) vs base + 65 states, within study and across studies
              -> Figure S4 page 2 B
  figure4(d)  the retired one-page layout (header 'Figure 4'); kept for reference, saves nothing
Old 4D (most important states) and 4E (stable vs unstable states) are Figure S4 page 10 (letter_s4.p_prediction).
State names are always shown in full, never shortened (2026-11-28): label columns are sized by label_column().
Panel code adapted from figure4.py / figure3.py / figure5.py (positions and font sizes for letter); same inputs:
figure3/results/ and figure5/results/ (load()).
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D

from figures import BASE, DISPLAY, GRAY, MUTED, NAVY, TEAL
from figure3 import DX, FEATURES, RES, SHORT, STUDY, heat, lineage_color, names, short
from figure5 import DXF, task_label
from figstyle_letter import LetterCanvas, MARGIN, TOP, apply_letter_rc, check_page, save_pages

apply_letter_rc()
RES5 = BASE / 'figure5' / 'results'
SCGT = '#d07a2e'
RIGHT = MARGIN + 7.6          # right edge of the content box


# ------------------------------------------------------------------------------------------------ shared helpers
def pop_name(g):
    return SHORT.get(DISPLAY[g], DISPLAY[g])


def state_name(f, width=None):
    """The full state name. State names are never shortened (2026-11-28); width is accepted and ignored."""
    return names.at[f, 'suggested_name']


def text_width(C, s, fs, bold=False, style='normal'):
    """Rendered width (in) of a one-line string at fontsize fs, measured with the page's own renderer."""
    fp = FontProperties(family=plt.rcParams['font.family'], size=fs, weight='bold' if bold else 'normal', style=style)
    return C.fig.canvas.get_renderer().get_text_width_height_descent(s, fp, ismath=False)[0] / C.fig.dpi


def wrap_text(C, s, width, fs, bold=False):
    """s broken at spaces into lines no wider than width (in), as one '\\n'-joined string; nothing is cut.
    Two-line results are balanced (the break that makes the longer line shortest)."""
    words = s.split()
    lines, cur = [], ''
    for wd in words:
        t = f'{cur} {wd}' if cur else wd
        if cur and text_width(C, t, fs, bold) > width:
            lines.append(cur)
            cur = wd
        else:
            cur = t
    lines.append(cur)
    if len(lines) == 2:
        best = min(range(1, len(words)), key=lambda k: max(text_width(C, ' '.join(words[:k]), fs, bold),
                                                            text_width(C, ' '.join(words[k:]), fs, bold)))
        lines = [' '.join(words[:best]), ' '.join(words[best:])]
    return '\n'.join(lines)


def row_label(f):
    return f"{f.split('/')[1]}  {state_name(f)}"


def groups_of(feats):
    """[(population, first row, last row)] in row order."""
    gs = [f.split('/')[0] for f in feats]
    out, i = [], 0
    while i < len(gs):
        j = i
        while j + 1 < len(gs) and gs[j + 1] == gs[i]:
            j += 1
        out.append((gs[i], i, j))
        i = j + 1
    return out


def label_column(C, feats, fs=5, pop_fs=5.2, gap=.06):
    """Width (in) that grouped_labels needs left of the axis: the longest full row label, and in every population
    the population name beside the shortest row label of its group."""
    w = [text_width(C, row_label(f), fs) for f in feats]
    need = max(w)
    for g, i, j in groups_of(feats):
        need = max(need, text_width(C, pop_name(g), pop_fs, True) + gap + min(w[i:j + 1]))
    return need + .005


def grouped_labels(C, ax, feats, top, rh, x_pop, width=None, fs=5, pop_fs=5.2, gap=.06, rules=True):
    """Row labels 'S3  full state name' (lineage colour) on the axis, right-aligned; population names (bold) at x_pop,
    on the row (or pair of rows) nearest the centre of their group where they clear the row labels; light hairlines
    between populations across the label column. Size the column with label_column(). width is ignored."""
    ax.set_yticks(range(len(feats)), [row_label(f) for f in feats], fontsize=fs)
    for tl, f in zip(ax.get_yticklabels(), feats):
        tl.set_color(lineage_color(f))
    tk = ax.yaxis.get_major_ticks()[0]
    right = ax.get_position().x0 * C.w - (tk.get_pad() + tk.get_tick_padding()) / 72
    left = [right - text_width(C, row_label(f), fs) for f in feats]
    for g, i, j in groups_of(feats):
        wp = text_width(C, pop_name(g), pop_fs, True)
        mid = (i + j) / 2
        cands = sorted((c / 2 for c in range(2 * i, 2 * j + 1)), key=lambda c: (abs(c - mid), c))
        fits = [c for c in cands if x_pop + wp + gap <= min(left[int(np.floor(c)):int(np.ceil(c)) + 1])]
        if not fits:
            print(f'grouped_labels: no room for "{pop_name(g)}"; widen the label column (label_column())', flush=True)
        c = fits[0] if fits else mid
        C.text(x_pop, top + rh * (c + .5), pop_name(g), fontsize=pop_fs, color=lineage_color(feats[i]), weight='bold',
               va='center')
        if rules and i:
            C.fig.add_artist(Line2D([x_pop / C.w, right / C.w], [1 - (top + rh * i) / C.h] * 2, lw=.35, color='#d5dde1'))


def sep_rows(ax, feats, lw=.9, color='white'):
    """White separators between populations (thinner than figure3.group_rows for letter size)."""
    gs = [f.split('/')[0] for f in feats]
    for i in range(1, len(gs)):
        if gs[i] != gs[i - 1]:
            ax.axhline(i - .5, color=color, lw=lw)


def small_dots(ax, mask, size=3.2, color='#132c37'):
    yy, xx = np.where(mask)
    ax.scatter(xx, yy, s=size, c=color, edgecolors='white', linewidths=.2, zorder=3)


def light_spines(ax, keep=('bottom',)):
    for sp in ('top', 'right', 'left', 'bottom'):
        ax.spines[sp].set_visible(sp in keep)


def hcolorbar(C, im, x, y, w, ticks, ticklabels, title):
    cb = C.ax(x, y, w, .055)
    bar = plt.colorbar(im, cax=cb, orientation='horizontal', ticks=ticks)
    bar.ax.set_xticklabels(ticklabels)
    bar.ax.tick_params(labelsize=5, length=1.5, pad=1)
    bar.outline.set_linewidth(.4)
    cb.set_title(title, fontsize=5.5, color=GRAY, pad=2)
    return cb


def contrast_setup(prim, feats):
    est = prim[prim.reason.eq('estimated') & prim.feature.isin(feats)]
    contrasts = sorted(est[['disease', 'study']].drop_duplicates().itertuples(index=False, name=None),
                       key=lambda c: (list(DX).index(c[0]), c[1]))
    size = est.groupby(['disease', 'study'])[['cases', 'controls']].max()
    return contrasts, size


# ------------------------------------------------------------------------------------------------ panel A
def panel_a(C, x, y, prim, comb, scgt, feats=FEATURES, rh=.088, cw=.11, letter='A', title='Which states change with disease?',
            keys_right=False):
    """Full state names: the label column is as wide as the names need (label_column), the cells are narrower.
    letter / title / keys_right (2026-11-29, for letter_disease.py): keys_right=True puts the colour bar and the key in one
    column right of the 'Across studies' column instead of under the heatmap (the defaults draw Figure 4A as before)."""
    contrasts, size = contrast_setup(prim, feats)
    E = prim.set_index(['feature', 'disease', 'study'])
    r = np.array([[E.partial_r.get((f, d, s), np.nan) for d, s in contrasts] for f in feats])
    q = np.array([[E.q.get((f, d, s), np.nan) for d, s in contrasts] for f in feats])
    S = scgt.set_index(['feature', 'disease'])
    persist = np.array([[s == 'SCGT00' and np.sign(S.partial_r.get((f, d), np.nan)) == np.sign(r[i, j])
                         and S.q.get((f, d), 1) < .05 for j, (d, s) in enumerate(contrasts)] for i, f in enumerate(feats)])
    multi = [d for d in DX if (comb.disease.eq(d) & comb.feature.isin(feats)).any()]
    Cb = comb.set_index(['feature', 'disease'])
    cr = np.array([[Cb.partial_r_median.get((f, d), np.nan) for d in multi] for f in feats])
    cq = np.array([[Cb.q.get((f, d), np.nan) for d in multi] for f in feats])
    agree = np.array([[Cb.same_sign.get((f, d), 0) == Cb.studies.get((f, d), -1) for d in multi] for f in feats])
    n = len(feats)
    h = rh * n
    C.panel(x, y, letter, title)
    top = y + .78
    x0 = x + label_column(C, feats) + .03
    ax = C.ax(x0, top, cw * len(contrasts), h)
    im = heat(ax, r, vmax=.6, grid=False)
    ax.set_xticks(np.arange(-.5, len(contrasts)), minor=True)
    ax.set_yticks(np.arange(-.5, n), minor=True)
    ax.grid(which='minor', lw=.3, color='white')
    small_dots(ax, q < .05)
    yy, xx = np.where(persist & (q < .05))
    ax.scatter(xx, yy, s=14, facecolors='none', edgecolors=SCGT, linewidths=.6, zorder=4)
    sep_rows(ax, feats)
    grouped_labels(C, ax, feats, top, rh, x)
    ax.set_xticks(range(len(contrasts)), [f'{STUDY.get(s, s)} {int(size.at[(d, s), "cases"])}/{int(size.at[(d, s), "controls"])}'
                                          for d, s in contrasts], rotation=60, ha='right', rotation_mode='anchor', fontsize=5)
    for tl, (d, s) in zip(ax.get_xticklabels(), contrasts):
        if s == 'SCGT00':
            tl.set_color(SCGT)
            tl.set_weight('bold')
    dl = [d for d, _ in contrasts]
    for d in dict.fromkeys(dl):
        ix = [i for i, v in enumerate(dl) if v == d]
        ax.text(np.mean(ix) - .25, -.9, DX[d], rotation=65, ha='left', va='bottom', rotation_mode='anchor', fontsize=5.5,
                color=NAVY, clip_on=False)
        if ix[0]:
            ax.axvline(ix[0] - .5, color='#7a8a92', lw=.6)
    xm = x0 + cw * len(contrasts) + .1
    ax2 = C.ax(xm, top, cw * len(multi), h)
    heat(ax2, cr, vmax=.6, grid=False)
    ax2.set_xticks(np.arange(-.5, len(multi)), minor=True)
    ax2.set_yticks(np.arange(-.5, n), minor=True)
    ax2.grid(which='minor', lw=.3, color='white')
    small_dots(ax2, (cq < .05) & agree, size=5)
    yy, xx = np.where((cq < .05) & ~agree)
    ax2.scatter(xx, yy, s=5, facecolors='none', edgecolors='#132c37', linewidths=.5, zorder=3)
    sep_rows(ax2, feats)
    ax2.set_yticks([])
    ax2.set_xticks(range(len(multi)), [DX[d] for d in multi], rotation=60, ha='right', rotation_mode='anchor', fontsize=5)
    ax2.text(-.5, -.9, 'Across\nstudies', ha='left', va='bottom', fontsize=5.5, color=NAVY, weight='bold', clip_on=False)
    keys = [Line2D([0], [0], marker='o', ls='', color='#132c37', ms=2.6, label='BH q < 0.05'),
            Line2D([0], [0], marker='o', ls='', mfc='white', mec='#132c37', ms=2.6, label='across studies: q < 0.05, signs differ'),
            Line2D([0], [0], marker='s', ls='', color=SCGT, ms=3, label='SCGT00: 8 shared healthy controls'),
            Line2D([0], [0], marker='s', ls='', color='#dde3e6', ms=3, label='not estimable')]
    if keys_right:
        kx0 = xm + cw * len(multi) + .4
        hcolorbar(C, im, kx0, top + .14, .85, [-.6, 0, .6], ['≤ −0.6', '0', '≥ 0.6'], 'partial r')
        kx = C.ax(kx0, top + .45, 2.0, .6)
        kx.axis('off')
        kx.legend(handles=keys, loc='upper left', ncol=1, fontsize=5, frameon=False, handletextpad=.3, borderaxespad=0,
                  labelspacing=.45)
        return top + h + .66
    # keys under the heatmap
    yk = top + h + .78
    hcolorbar(C, im, x + .13, yk, .85, [-.6, 0, .6], ['≤ −0.6', '0', '≥ 0.6'], 'partial r')
    kx = C.ax(x + 1.3, yk - .14, 3.0, .32)
    kx.axis('off')
    kx.legend(handles=[Line2D([0], [0], marker='o', ls='', color='#132c37', ms=2.6, label='BH q < 0.05'),
                       Line2D([0], [0], marker='o', ls='', mfc='white', mec='#132c37', ms=2.6,
                              label='across studies: q < 0.05, signs differ'),
                       Line2D([0], [0], marker='s', ls='', color=SCGT, ms=3, label='SCGT00: 8 shared healthy controls'),
                       Line2D([0], [0], marker='s', ls='', color='#dde3e6', ms=3, label='not estimable')],
              loc='upper left', ncol=2, fontsize=5, frameon=False, handletextpad=.3, columnspacing=1.0, borderaxespad=0,
              labelspacing=.35)
    return yk + .26


def panel_scgt(C, x, y, prim, scgt, feats=FEATURES, rh=.15):
    """Part of A: each SCGT00 hit against the 8 healthy donors, refitted against the other SCGT00 diseases."""
    hv = prim[prim.study.eq('SCGT00') & prim.reason.eq('estimated') & prim.q.lt(.05) & prim.feature.isin(feats)]
    hv = hv.merge(scgt[['feature', 'disease', 'partial_r', 'q']], on=['feature', 'disease'], how='left', suffixes=('', '_other'))
    hv = hv.sort_values(['feature', 'disease'])
    n = len(hv)
    held = int(((hv.q_other < .05) & (np.sign(hv.partial_r) == np.sign(hv.partial_r_other))).sum())
    C.text(x, y, f'SCGT00 hits re-tested against the other SCGT00 diseases: {held} of {n} hold', fontsize=5.8, color=NAVY,
           weight='bold')
    ax = C.ax(x + 1.52, y + .25, 1.75, rh * n)
    for i, r in enumerate(hv.itertuples()):
        ax.plot([r.partial_r, r.partial_r_other], [i, i], color='#c9d1d5', lw=.8, zorder=1)
        ax.scatter(r.partial_r, i, s=10, color=SCGT, zorder=3, lw=0)
        sig = r.q_other < .05
        ax.scatter(r.partial_r_other, i, s=9, marker='D', facecolors=NAVY if sig else 'white', edgecolors=NAVY, lw=.6, zorder=3)
    ax.axvline(0, color=MUTED, lw=.5, ls=(0, (3, 2)))
    ax.set_ylim(n - .5, -.5)
    ax.set_xlim(-.75, .75)
    ax.set_xticks([-.5, 0, .5], ['−0.5', '0', '+0.5'])
    ax.set_yticks(range(n), [f'{short(r.feature)} · {DX[r.disease]}' for r in hv.itertuples()], fontsize=5)
    for tl, r in zip(ax.get_yticklabels(), hv.itertuples()):
        tl.set_color(lineage_color(r.feature))
    ax.tick_params(axis='y', length=0)
    light_spines(ax)
    ax.set_xlabel('partial r', fontsize=5.5, color=GRAY)
    ax.legend(handles=[Line2D([0], [0], marker='o', ls='', color=SCGT, ms=3, label='vs 8 healthy donors'),
                       Line2D([0], [0], marker='D', ls='', mfc='white', mec=NAVY, ms=2.8, label='vs other SCGT00 diseases'),
                       Line2D([0], [0], marker='D', ls='', color=NAVY, ms=2.8, label='same, q < 0.05')],
              fontsize=5, frameon=False, loc='upper left', bbox_to_anchor=(1.03, 1.0), handletextpad=.2, borderaxespad=0)
    return y + .25 + rh * n + .3


# ------------------------------------------------------------------------------------------------ panel B
def profile_matrix(prof):
    pr = prof[prof.state_set.eq('interpretable')]
    wide = pr.pivot_table(index=['first', 'second'], columns='measure', values='rho', dropna=False)
    dxs = [d for d in DX if d in set(pr.loc[pr.rho.notna(), 'first']) | set(pr.loc[pr.rho.notna(), 'second'])]
    nd = len(dxs)
    D = np.full((nd, nd), np.nan)
    extra = np.zeros((nd, nd), bool)
    for (a, b), row in wide.iterrows():
        if a not in dxs or b not in dxs:
            continue
        i, j = sorted((dxs.index(a), dxs.index(b)))
        same = np.isfinite(row.get('case_mean_matched', np.nan)) and np.isfinite(row.get('effect_pp', np.nan))
        up = row['case_mean_matched'] if same else row.get('raw_case_mean', np.nan)
        D[i, j], D[j, i] = up, row.get('effect_pp', np.nan)
        extra[i, j] = np.isfinite(up) and not same
    return dxs, D, extra


def panel_b(C, x, y, prof, s=2.05, letter='B'):
    C.panel(x, y, letter, 'Which diseases look alike?')
    dxs, D, extra = profile_matrix(prof)
    nd = len(dxs)
    xa, ya = x + .52, y + .32
    ax = C.ax(xa, ya, s, s)
    im = heat(ax, D, vmax=1, grid=False)
    ax.set_xticks(np.arange(-.5, nd), minor=True)
    ax.set_yticks(np.arange(-.5, nd), minor=True)
    ax.grid(which='minor', lw=.35, color='white')
    yy, xx = np.where(extra)
    ax.scatter(xx, yy, marker='.', c='#182e34', s=1.5, lw=0)
    ax.plot([-.5, nd - .5], [-.5, nd - .5], color='white', lw=1.1)
    ax.set_xticks(range(nd), [DX[d] for d in dxs], rotation=60, ha='right', rotation_mode='anchor', fontsize=5)
    ax.set_yticks(range(nd), [DX[d] for d in dxs], fontsize=5)
    cb = C.ax(xa + s + .1, ya + .05, .055, .8)
    bar = plt.colorbar(im, cax=cb, orientation='vertical', ticks=[-1, 0, 1])
    bar.ax.tick_params(labelsize=5, length=1.5, pad=1)
    bar.outline.set_linewidth(.4)
    cb.set_title('ρ', fontsize=5.5, color=GRAY, pad=2)
    C.text(xa + s + .08, ya + 1.05, 'upper:\ncase\nprofiles', fontsize=5, color=GRAY, linespacing=1.15)
    C.text(xa + s + .08, ya + 1.5, 'lower:\ncase −\ncontrol', fontsize=5, color=GRAY, linespacing=1.15)
    C.text(xa + s + .08, ya + 1.95, '• case\nonly', fontsize=5, color=GRAY, linespacing=1.15)
    return ya + s + .45


# ------------------------------------------------------------------------------------------------ panel C
def forest(C, x, y, rows, w_lab=1.1, w_auc=1.12, w_d=.7, rh=.205, xlim=(.4, 1.02), xlabels=True):
    """rows: (label, sub, base(v, lo, hi), states(v, lo, hi), delta(v, lo, hi)); figure5.forest at letter size."""
    n = len(rows)
    a1 = C.ax(x + w_lab, y, w_auc, rh * n)
    a2 = C.ax(x + w_lab + w_auc + .12, y, w_d, rh * n)
    for i, (lab, sub, b, s, d) in enumerate(rows):
        a1.plot([b[1], b[2]], [i + .17, i + .17], color='#b9c3c8', lw=.7)
        a1.plot(b[0], i + .17, 'o', ms=2.6, mfc='white', mec=GRAY, mew=.6)
        a1.plot([s[1], s[2]], [i - .17, i - .17], color=TEAL, lw=.7)
        a1.plot(s[0], i - .17, 'o', ms=2.7, color=TEAL)
        col = TEAL if d[1] > 0 else ('#c0392b' if d[2] < 0 else MUTED)
        a2.plot([d[1], d[2]], [i, i], color=col, lw=.8)
        a2.plot(d[0], i, 'D', ms=2.4, color=col)
        yc = y + rh * (i + .5)
        C.text(x, yc - .047, lab, fontsize=5.5, color=NAVY, va='center')
        C.text(x, yc + .05, sub, fontsize=5, color=GRAY, va='center')
    for a, lim in ((a1, xlim), (a2, (-.5, .5))):
        a.set_ylim(n - .5, -.5)
        a.set_xlim(*lim)
        a.set_yticks([])
        light_spines(a)
        a.tick_params(labelsize=5)
    a1.set_xticks([.4, .6, .8, 1.0])
    a2.set_xticks([-.4, 0, .4], ['−0.4', '0', '+0.4'])
    a1.axvline(.5, color=MUTED, lw=.5, ls=(0, (3, 2)))
    a2.axvline(0, color=MUTED, lw=.5, ls=(0, (3, 2)))
    if xlabels:
        a1.set_xlabel('AUROC', fontsize=5.5, color=GRAY)
        a2.set_xlabel('Δ AUROC', fontsize=5.5, color=GRAY)
    return a1, a2, y + rh * n


def within_rows(perf):
    p = perf[perf.task.str.contains(' vs healthy · ')]
    order = sorted(p.task.unique(), key=lambda t: (list(DX).index(t.split(' vs ')[0]), t))
    P = p.set_index(['task', 'feature_set'])
    rows = []
    for t in order:
        b, s_ = P.loc[(t, 'base')], P.loc[(t, 'base+states')]
        cases, controls = s_.counts.split(',')[::-1]
        lab = ('† ' if t.endswith('· SCGT00') else '') + task_label(t)
        rows.append((lab, f'{cases} cases, {controls} controls', (b.value, b.low, b.high), (s_.value, s_.low, s_.high),
                     (s_.delta_base, s_.delta_low, s_.delta_high)))
    return rows


def transfer_rows(tf):
    T = tf.set_index(['disease', 'train', 'test', 'feature_set'])
    rows = []
    for (dx, tr, te), _ in tf.groupby(['disease', 'train', 'test'], sort=False):
        b, s_ = T.loc[(dx, tr, te, 'base')], T.loc[(dx, tr, te, 'base+states')]
        lab = ('† ' if 'SCGT00' in (tr, te) else '') + f'{DXF.get(dx, dx)} · {STUDY.get(tr, tr)} → {STUDY.get(te, te)}'
        rows.append((lab, f'test {int(s_.test_cases)}/{int(s_.test_controls)}, train {int(s_.train_cases)}/'
                          f'{int(s_.train_controls)}', (b.auroc, b.low, b.high), (s_.auroc, s_.low, s_.high),
                     (s_.delta_base, s_.delta_low, s_.delta_high)))
    return rows


def panel_c(C, x, y, perf, tf, letter='C'):
    C.panel(x, y, letter, 'Do states add information beyond cell types?')
    kx = C.ax(x, y + .26, 3.0, .2)
    kx.axis('off')
    kx.legend(handles=[Line2D([0], [0], marker='o', ls='', mfc='white', mec=GRAY, ms=3, label='base: age, sex, 18 populations'),
                       Line2D([0], [0], marker='o', ls='', color=TEAL, ms=3, label='base + 65 states'),
                       Line2D([0], [0], marker='D', ls='', color=TEAL, ms=2.6, label='Δ: 95% CI above 0'),
                       Line2D([0], [0], marker='D', ls='', color='#c0392b', ms=2.6, label='Δ: 95% CI below 0')],
              loc='upper left', ncol=2, fontsize=5, frameon=False, handletextpad=.2, columnspacing=1.2, borderaxespad=0,
              labelspacing=.3)
    C.text(x, y + .58, 'Within study · case vs healthy', fontsize=5.8, color=NAVY, weight='bold')
    _, _, yb = forest(C, x, y + .76, within_rows(perf), w_auc=1.0)
    yt = yb + .42
    C.text(x, yt, 'Across studies · train → test', fontsize=5.8, color=NAVY, weight='bold')
    _, _, yb = forest(C, x, yt + .18, transfer_rows(tf), w_auc=1.0)
    C.text(x, yb + .36, '† SCGT00 (8 shared healthy controls)', fontsize=5, color=GRAY)
    return yb + .5


# ------------------------------------------------------------------------------------------------ page
def load():
    eff = pd.read_table(RES / 'study_effects.tsv.gz')
    return dict(eff=eff, prim=eff[eff.analysis.eq('primary')], comb=pd.read_table(RES / 'disease_combined.tsv'),
                prof=pd.read_table(RES / 'disease_profile_correlations.tsv.gz'),
                scgt=pd.read_table(RES / 'scgt00_vs_other_diseases.tsv'),
                perf=pd.read_table(RES5 / 'performance.tsv'), tf=pd.read_table(RES5 / 'transfer.tsv'))


def figure4(d):
    C = LetterCanvas()
    C.header('Figure 4', 'Immune cell states and disease: association and prediction')
    ya = panel_a(C, MARGIN, TOP, d['prim'], d['comb'], d['scgt'])
    ys = panel_scgt(C, MARGIN, ya + .12, d['prim'], d['scgt'])
    xr = 5.1
    yb = panel_b(C, xr, TOP, d['prof'])
    yc = panel_c(C, xr, yb + .12, d['perf'], d['tf'])
    print(f'A ends {ys:.2f} in, C ends {yc:.2f} in (content bottom {MARGIN + 10.1:.2f})')
    return C


if __name__ == '__main__':      # retired 2026-11-29: writing Figure_4 here would overwrite the merged Figure 4
    print('letter_fig4.py writes nothing: Figure 4 and Figure S4 are built by letter_disease.py.', flush=True)
