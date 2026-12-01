"""Figure 3: azimuth18 cell states, diseases and plasma proteins.

usage: figure3.py

Inputs: figure3/results/ (f3_disease.py, f3_states.py, f3_plasma.py), summary/state_names.tsv.
Main panels show the 65 interpretable states (cell program, activation / immediate-early, interferon);
all statistics were computed for all 85 states and every FDR family includes all 85.
Superseded on 2026-11-26 by figure4.py (merged with former Figure 5), which reuses these panels;
figure3() now writes the old layout to figures/archive_20261126/Figure_3_v1.{pdf,png}.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.cluster.hierarchy import dendrogram, leaves_list

from figures import BASE, DISPLAY, GRAY, LINEAGE, LINEAGE_COLOR, MUTED, NAVY, ORDER, OUT, TEAL, Canvas

RES = BASE / 'figure3' / 'results'
INTERPRETABLE = ['cell program', 'activation / immediate-early', 'interferon response']
DX = {'COVID': 'COVID-19', 'flu': 'Influenza', 'sepsis': 'Sepsis', 'HIV': 'HIV', 'HBV': 'HBV', 'SLE': 'SLE', 'RA': 'RA',
      'PSA': 'PsA', 'PS': 'Psoriasis', 'CD': "Crohn's", 'UC': 'UC', 'asthma': 'Asthma', 'COPD': 'COPD', 'MS': 'MS',
      'AD': 'AD', 'cirrhosis': 'Cirrhosis', 'HNSCC': 'HNSCC', 'BRCA': 'BRCA', 'CRC': 'CRC', 'NPC': 'NPC'}
STUDY = {'COMBAT2022': 'COMBAT', 'Perez_SLE': 'Perez', 'Ren2021': 'Ren', 'Cillo2020': 'Cillo', 'Reyes2020': 'Reyes'}
SHORT = {'Naive CD4 T': 'Naive CD4', 'Memory CD8 T': 'Mem CD8', 'Naive CD8 T': 'Naive CD8', 'CD4 TEM / CTL': 'CD4 TEM',
         'NK CD56bright': 'NK bright', 'Intermediate B': 'Int B', 'Memory B': 'Mem B', 'CD14 monocytes': 'CD14 mono',
         'CD16 monocytes': 'CD16 mono', 'Plasmablast': 'PB'}
PLATFORM_COLOR = {'Sound Life · Olink': '#5b8fd1', 'COMBAT · Luminex': '#d07a2e', 'COMBAT · timsTOF': '#3a9a8a'}
POS, NEG = '#a04b3e', '#287b89'
CM = plt.get_cmap('RdBu_r').copy()
CM.set_bad('#dde3e6')

names = pd.read_table(BASE / 'summary' / 'state_names.tsv')
names[['group', 'state']] = names.label.str.extract(r'^(.*)_QC\d+_(S\d+)$')
names['feature'] = names.group + '/' + names.state
names = names.set_index('feature')


def feat_sort(f):
    g, s = f.split('/')
    return ORDER.index(g), int(s[1:])


FEATURES = sorted([f for f in names.index if names.at[f, 'interpretation'] in INTERPRETABLE], key=feat_sort)


def short(f, width=None):
    g, s = f.split('/')
    lab = f'{SHORT.get(DISPLAY[g], DISPLAY[g])} {s}'
    if width:
        nm = names.at[f, 'suggested_name']
        lab = f'{lab}  {nm if len(nm) <= width else nm[:width - 1] + "…"}'
    return lab


def lineage_color(f):
    return LINEAGE_COLOR[LINEAGE[f.split('/')[0]]]


def mn(v, digits=2):
    """Signed number with a typographic minus."""
    return f'{v:+.{digits}f}'.replace('-', '−')


SUP = str.maketrans('-0123456789', '⁻⁰¹²³⁴⁵⁶⁷⁸⁹')


def sci(p):
    """P value as 7×10⁻⁶."""
    m, e = f'{p:.0e}'.split('e')
    return f'{m}×10{str(int(e)).translate(SUP)}'


def heat(ax, z, vmax=1, grid=True):
    im = ax.imshow(np.ma.masked_invalid(z), cmap=CM, vmin=-vmax, vmax=vmax, aspect='auto', interpolation='nearest')
    if grid:
        ax.set_xticks(np.arange(-.5, z.shape[1]), minor=True)
        ax.set_yticks(np.arange(-.5, z.shape[0]), minor=True)
        ax.grid(which='minor', lw=.5, color='white')
    ax.tick_params(which='both', length=0, pad=2)
    for sp in ax.spines.values():
        sp.set_visible(False)
    return im


def dots(ax, mask, size=8, color='#132c37'):
    yy, xx = np.where(mask)
    ax.scatter(xx, yy, s=size, c=color, edgecolors='white', linewidths=.3, zorder=3)


def group_rows(ax, feats):
    gs = [f.split('/')[0] for f in feats]
    for i in range(1, len(gs)):
        if gs[i] != gs[i - 1]:
            ax.axhline(i - .5, color='white', lw=1.8)


def available_linkage(matrix):
    """Average linkage on observed 1 - rho distances, each available pair counted once (previous Figure 3)."""
    n = len(matrix)
    total = np.zeros((2 * n - 1, 2 * n - 1))
    count = np.zeros_like(total)
    valid = np.isfinite(matrix)
    np.fill_diagonal(valid, False)
    total[:n, :n] = np.where(valid, 1 - matrix, 0)
    count[:n, :n] = valid
    active, rows, size = list(range(n)), [], np.ones(2 * n - 1, dtype=int)
    for parent in range(n, 2 * n - 1):
        idx = np.ix_(active, active)
        score = np.divide(total[idx], count[idx], out=np.full(total[idx].shape, np.inf), where=count[idx] > 0)
        score[np.tril_indices(len(active))] = np.inf
        i, j = np.unravel_index(score.argmin(), score.shape)
        if not np.isfinite(score[i, j]):
            raise ValueError('no measured pair connects the remaining clusters')
        a, b = active[i], active[j]
        size[parent] = size[a] + size[b]
        rows.append([a, b, score[i, j], size[parent]])
        for arr in (total, count):
            arr[parent, :parent] = arr[a, :parent] + arr[b, :parent]
            arr[:parent, parent] = arr[parent, :parent]
        active = [k for k in active if k not in (a, b)] + [parent]
    return np.array(rows)


def panel_a(C, y, feats, prim, comb):
    est = prim[prim.reason.eq('estimated') & prim.feature.isin(feats)]
    contrasts = sorted(est[['disease', 'study']].drop_duplicates().itertuples(index=False, name=None),
                       key=lambda c: (list(DX).index(c[0]), c[1]))
    size = est.groupby(['disease', 'study'])[['cases', 'controls']].max()
    E = prim.set_index(['feature', 'disease', 'study'])
    r = np.array([[E.partial_r.get((f, d, s), np.nan) for d, s in contrasts] for f in feats])
    q = np.array([[E.q.get((f, d, s), np.nan) for d, s in contrasts] for f in feats])
    multi = [d for d in DX if (comb.disease.eq(d) & comb.feature.isin(feats)).any()]
    Cb = comb.set_index(['feature', 'disease'])
    cr = np.array([[Cb.partial_r_median.get((f, d), np.nan) for d in multi] for f in feats])
    cq = np.array([[Cb.q.get((f, d), np.nan) for d in multi] for f in feats])
    agree = np.array([[Cb.same_sign.get((f, d), 0) == Cb.studies.get((f, d), -1) for d in multi] for f in feats])
    n = len(feats)
    h = .125 * n
    C.panel(.3, y, 'A', 'State × disease')
    C.text(.3, y + .42, 'Within-study partial correlation of state abundance with case status (age, sex and assay adjusted; HC3).',
           fontsize=7, color=GRAY)
    top = y + 1.55
    x0, cw = 2.95, .27
    ax = C.ax(x0, top, cw * len(contrasts), h)
    im = heat(ax, r, vmax=.6)
    dots(ax, q < .05)
    group_rows(ax, feats)
    ax.set_yticks(range(n), [short(f, 24) for f in feats], fontsize=5.5)
    for tl, f in zip(ax.get_yticklabels(), feats):
        tl.set_color(lineage_color(f))
    ax.set_xticks(range(len(contrasts)), [f'{STUDY.get(s, s)}  {int(size.at[(d, s), "cases"])}/{int(size.at[(d, s), "controls"])}'
                                          for d, s in contrasts], rotation=62, ha='right', fontsize=5.8)
    dl = [d for d, _ in contrasts]
    for d in dict.fromkeys(dl):
        ix = [i for i, v in enumerate(dl) if v == d]
        ax.text(np.mean(ix), -1.0, DX[d], rotation=55, ha='left', va='bottom', fontsize=7, color=NAVY, clip_on=False)
        if ix[0]:
            ax.axvline(ix[0] - .5, color='#7a8a92', lw=.8)
    xm = x0 + cw * len(contrasts) + .3
    ax2 = C.ax(xm, top, .32 * len(multi), h)
    heat(ax2, cr, vmax=.6)
    dots(ax2, (cq < .05) & agree, size=11)
    yy, xx = np.where((cq < .05) & ~agree)
    ax2.scatter(xx, yy, s=11, facecolors='none', edgecolors='#132c37', linewidths=.7, zorder=3)
    group_rows(ax2, feats)
    ax2.set_yticks([])
    ax2.set_xticks(range(len(multi)), [DX[d] for d in multi], rotation=62, ha='right', fontsize=6.3)
    ax2.text(-.5, -1.0, 'Across\nstudies', ha='left', va='bottom', fontsize=7, color=NAVY, weight='bold', clip_on=False)
    yb = top + h + 1.05
    cb = C.ax(.45, yb, 1.4, .08)
    plt.colorbar(im, cax=cb, orientation='horizontal', ticks=[-.6, 0, .6]).ax.tick_params(labelsize=6)
    cb.set_title('partial r (saturates at ±0.6)', fontsize=6.4, color=GRAY, pad=2)
    none = [DX[d] for d in DX if d not in set(dl)]
    C.text(2.2, yb - .12, '\n'.join([
        'Labels: study and cases / controls. Dot: BH q < 0.05 over all tests of all 85 states.',
        'Across studies (two studies each): median r; filled dot = fixed-effect combined q < 0.05 with the same sign in',
        'both studies; ring = combined q < 0.05, signs differ. The six SCGT00 contrasts share the same 8 healthy donors.',
        f'No estimable contrast (too few within-study controls): {", ".join(none)}.']), fontsize=6.2, color=GRAY)
    return contrasts, est, top + h


def panel_b(C, x, y, w, plasma, within, between, cover):
    C.panel(x, y, 'B', 'State × plasma protein')
    C.text(x, y + .42, 'Same-draw partial rank correlations; no pair passes BH q < 0.05 in the pooled or within-disease screens.',
           fontsize=7, color=GRAY)
    # Volcano of the pooled screen.
    vx = C.ax(x + .45, y + .95, 2.9, 2.1)
    for pl, col in PLATFORM_COLOR.items():
        z = plasma[plasma.platform.eq(pl)]
        vx.scatter(z.rho, -np.log10(z.p), s=1.2, c=col, alpha=.35, lw=0, rasterized=True)
    top = plasma.nsmallest(3, 'p')
    for i, v in enumerate(top.itertuples(), 1):
        vx.annotate(str(i), (v.rho, -np.log10(v.p)), xytext=(3, 1), textcoords='offset points', fontsize=6, color=NAVY,
                    weight='bold')
        C.text(x + .45, y + 3.42 + (i - 1) * .16, f'{i}  {v.protein} × {short(v.state)}  ({v.platform.split(" · ")[0]})   '
               f'ρ {mn(v.rho)}, P {sci(v.p)}, q {v.q_global:.2f}', fontsize=6, color=NAVY)
    vx.set_xlim(-.62, .62)
    vx.set_xlabel('partial ρ', fontsize=6.8, color=GRAY)
    vx.set_ylabel('−log₁₀ P', fontsize=6.8, color=GRAY)
    vx.tick_params(labelsize=6)
    for sp in ('top', 'right'):
        vx.spines[sp].set_visible(False)
    vx.set_title(f'Pooled screen · {len(plasma):,} tests · smallest q {plasma.q_global.min():.2f}', fontsize=7, loc='left',
                 color=NAVY, weight='bold')
    vx.legend(handles=[Line2D([0], [0], marker='o', ls='', color=c, ms=3.5, label=k) for k, c in PLATFORM_COLOR.items()],
              fontsize=5.6, frameon=False, loc='upper left', handletextpad=.2, borderaxespad=0)
    # Screen table.
    cv = cover.set_index('platform')
    tx = x + 3.75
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
        for j, (v, dx) in enumerate(zip(row, (0, 2.0, 2.55, 3.15))):
            C.text(tx + dx, y + 1.0 + i * .19, v, fontsize=6.3, color=NAVY if i else GRAY, weight='bold' if i == 0 else 'normal',
                   ha='left' if j == 0 else 'left')
    # The between-group hits.
    hits = between[between.q < .05].sort_values('q')
    yb = y + 1.0 + len(rows) * .19 + .35
    C.text(tx, yb, 'Pairs passing the between-group screen', fontsize=7, color=NAVY, weight='bold')
    for i, v in enumerate(hits.itertuples()):
        pooled = plasma[plasma.platform.eq(v.platform) & plasma.state.eq(v.state) & plasma.assay.eq(v.assay)]
        pr = f'{pooled.rho.iloc[0]:+.2f}' if len(pooled) else '–'
        C.text(tx, yb + .22 + i * .36, f'{short(v.state)} × {v.protein.split("/")[0]}', fontsize=6.5, color=NAVY)
        C.text(tx, yb + .39 + i * .36, f'COVID-19 ρ {mn(v.rho_a)} (n {v.n_a}) · sepsis {mn(v.rho_b)} (n {v.n_b}) · all '
               f'{pr.replace("-", "−")} · q {v.q:.3f}', fontsize=6, color=GRAY)
    C.text(x, y + 4.2, 'Covariates: Sound Life age, sex, CMV (earliest draw; ≥80% of draws above LOD); COMBAT diagnosis, age band, sex.\n'
           'Each test: ≥20 donors (≥15 within a group) with ≥30 cells of the population per draw. Both sepsis pairs rest on 16 donors.',
           fontsize=6.2, color=GRAY)


def panel_d(C, x, y, prof):
    C.panel(x, y, 'D', 'Disease × disease across states')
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
    s = 4.2
    ax = C.ax(x + 1.0, y + .85, s, s)
    im = heat(ax, D, vmax=1)
    yy, xx = np.where(extra)
    ax.scatter(xx, yy, marker='.', c='#182e34', s=4)
    ax.plot([-.5, nd - .5], [-.5, nd - .5], color='white', lw=1.6)
    ax.set_xticks(range(nd), [DX[d] for d in dxs], rotation=55, ha='right', fontsize=6.3)
    ax.set_yticks(range(nd), [DX[d] for d in dxs], fontsize=6.3)
    C.text(x, y + .42, 'Upper: case abundance profiles. Lower: adjusted case − control profiles.', fontsize=7, color=GRAY)
    cb = C.ax(x + 1.0 + s + .2, y + .85, .08, 1.2)
    plt.colorbar(im, cax=cb, orientation='vertical', ticks=[-1, 0, 1]).ax.tick_params(labelsize=6)
    cb.set_title('ρ', fontsize=6.6, color=GRAY, pad=3)
    C.text(x, y + .85 + s + .75, '\n'.join([
        'Spearman ρ across ≥10 shared interpretable states; each disease takes the median over its studies.',
        'Small dot: case-only profile (no estimable control comparison). Diseases tested against the same',
        'SCGT00 controls have similar adjusted profiles partly for that reason.']), fontsize=6.2, color=GRAY)


def panel_c(C, y, feats, pairs, W):
    C.panel(.3, y, 'C', 'State × state across donors')
    C.text(.3, y + .42, 'Within-study Spearman correlations of state abundance across donors, combined over studies (n − 1 weights); '
           'average-linkage order.', fontsize=7, color=GRAY)
    sub = pairs[pairs.state1.isin(feats) & pairs.state2.isin(feats)]
    M = pd.DataFrame(np.nan, index=feats, columns=feats)
    for v in sub.dropna(subset=['rho_stratified']).itertuples():
        M.at[v.state1, v.state2] = M.at[v.state2, v.state1] = v.rho_stratified
    measured = M.notna().sum()
    ids = measured[measured > 0].index
    tree = available_linkage(M.loc[ids, ids].to_numpy())
    order = list(ids[leaves_list(tree)])
    s = 6.2
    x = 1.35
    tx = C.ax(x, y + .75, s, .45)
    with plt.rc_context({'lines.linewidth': .5}):
        dendrogram(tree, ax=tx, no_labels=True, color_threshold=0, above_threshold_color='#47616c')
    tx.set_axis_off()
    ax = C.ax(x, y + 1.25, s, s)
    im = heat(ax, M.loc[order, order].to_numpy(), vmax=.4, grid=False)
    ax.set_yticks(range(len(order)), [short(f) for f in order], fontsize=4.9)
    for tl, f in zip(ax.get_yticklabels(), order):
        tl.set_color(lineage_color(f))
    ax.set_xticks([])
    cb = C.ax(x, y + 1.25 + s + .2, 1.3, .08)
    plt.colorbar(im, cax=cb, orientation='horizontal', ticks=[-.4, 0, .4]).ax.tick_params(labelsize=6)
    cb.set_title('combined ρ (saturates at ±0.4)', fontsize=6.4, color=GRAY, pad=2)
    # Strongest supported cross-population pairs.
    sup = sub[sub.supported & sub.cross_group]
    sel = pd.concat([sup[sup.rho_stratified > 0].nlargest(7, 'rho_stratified'),
                     sup[sup.rho_stratified < 0].nsmallest(7, 'rho_stratified')])
    xl = x + s + .5
    C.text(xl, y + 1.0, 'Strongest supported cross-population pairs', fontsize=8, weight='bold', color=NAVY)
    C.text(xl + 5.0, y + 1.0, 'ρ · studies same sign', fontsize=6.4, color=GRAY)
    step = .36
    fx = C.ax(xl + 3.55, y + 1.3, 1.3, step * len(sel))
    fx.set_xlim(-.45, .45)
    fx.set_ylim(len(sel) - .5, -.5)
    fx.axvline(0, color=MUTED, lw=.7)
    for i, v in enumerate(sel.itertuples()):
        col = POS if v.rho_stratified > 0 else NEG
        fx.plot([v.loo_min, v.loo_max], [i, i], color=col, lw=1.5, solid_capstyle='butt')
        fx.plot(v.rho_stratified, i, 'o', color=col, ms=4.2, mec='white', mew=.4)
        yy = y + 1.3 + step * (i + .5) - .07
        for k, st in enumerate((v.state1, v.state2)):
            nm = names.at[st, 'suggested_name']
            C.text(xl, yy + .15 * k, short(st), fontsize=6.4, color=lineage_color(st), weight='bold')
            C.text(xl + .95, yy + .15 * k, nm if len(nm) <= 40 else nm[:39] + '…', fontsize=5.6, color=GRAY)
        C.text(xl + 5.0, yy + .07, f'{v.rho_stratified:+.2f} · {int(v.studies_same_direction)}/{int(v.n_studies)}', fontsize=6.4,
               color=col)
    fx.set_yticks([])
    fx.set_xticks([-.4, 0, .4], ['−0.4', '0', '+0.4'], fontsize=6)
    for sp in ('top', 'right', 'left'):
        fx.spines[sp].set_visible(False)
    xs = sub[sub.cross_group & sub.q_stratified.notna()]
    sp_ = xs[xs.supported]
    C.text(xl, y + 1.3 + step * len(sel) + .45, '\n'.join([
        f'{len(xs):,} cross-population pairs of the 65 states are estimable; {int((xs.q_stratified < .05).sum())} have BH q < 0.05',
        f'(BH over all 85 states) and {len(sp_)} are supported ({int((sp_.rho_stratified > 0).sum())} positive, '
        f'{int((sp_.rho_stratified < 0).sum())} negative): ≥100 donors, ≥3 studies,',
        '≥75% of studies with the same sign and the sign unchanged when any one study is left out.',
        'Dot: combined ρ; line: range when each study is left out in turn.',
        'Pairs within one population share a denominator, which favours negative correlations.']), fontsize=6.2, color=GRAY)
    return y + 1.25 + s + .7


def figure3():
    eff = pd.read_table(RES / 'study_effects.tsv.gz')
    prim = eff[eff.analysis.eq('primary')]
    comb = pd.read_table(RES / 'disease_combined.tsv')
    plasma = pd.read_table(RES / 'plasma_associations.tsv.gz')
    within = pd.read_table(RES / 'plasma_within.tsv.gz')
    between = pd.read_table(RES / 'plasma_between.tsv.gz')
    pcover = pd.read_table(RES / 'plasma_coverage.tsv')
    pairs = pd.read_table(RES / 'state_pairs.tsv.gz')
    prof = pd.read_table(RES / 'disease_profile_correlations.tsv.gz')
    cover = pd.read_table(RES / 'all_donor_coverage.tsv')
    feats = FEATURES
    W = 17.5
    h_a = .125 * len(feats)
    y_c = 1.3 + 1.55 + h_a + 1.75
    H = y_c + 1.25 + 6.2 + 1.2
    C = Canvas(W, H)
    C.text(.3, .25, 'FIGURE 3', color=TEAL, weight='bold', fontsize=12)
    C.text(.3, .5, 'Immune cell states, diseases and plasma proteins', color=NAVY, weight='bold', fontsize=22)
    contrasts, est, _ = panel_a(C, 1.3, feats, prim, comb)
    C.text(.3, 1.02, f'Human PBMC  ·  {len(feats)} interpretable states in {len(set(f.split("/")[0] for f in feats))} Azimuth-l2 '
           f'populations  ·  {len(set(d for d, _ in contrasts))} diseases in {len(contrasts)} within-study contrasts  ·  '
           f'{int(cover.donors_with_eligible_population.sum()):,} study–donor records in {len(cover)} studies',
           fontsize=10, color=GRAY)
    panel_b(C, 9.55, 1.3, W - 9.85, plasma, within, between, pcover)
    C.rule(5.95, x0=9.55)
    panel_d(C, 9.55, 6.1, prof)
    C.rule(y_c - .2)
    panel_c(C, y_c, feats, pairs, W)
    for fmt in ('pdf', 'png'):
        C.fig.savefig(OUT / 'archive_20261126' / f'Figure_3_v1.{fmt}', dpi=160 if fmt == 'png' else None)
    plt.close(C.fig)
    print('old Figure 3 layout written to archive_20261126/', flush=True)


if __name__ == '__main__':
    figure3()
