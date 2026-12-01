"""Figure 7 and Figure S7 on US-letter pages: figures/letter/Figure_7.{pdf,png} and Figure_S7.{pdf,png}.
(Figure 7 and S7 until 2026-11-29, when the old Figures 4 and 5 were merged into Figure 4 by letter_disease.py; the
functions keep their names figure7 / figure_s7.)

usage (from figures/): python code/letter_fig7.py

Figure 7 (one page; old panel of the 17.5-in Figure 7 in brackets):
  A states versus all cells (7A), B a state versus its siblings and all cells (7C), C state-specific immune-disease
  colocalizations (7F), D how often a state colocalizes alone, with SuSiE (7G), E three loci (7H).
Figure S7 (one page): A by trait (7B), B shared, cell-type-unique and state-specific eQTLs (7D), C at matched eQTL
  strength (7E).
Explanatory captions of the 17.5-in version go to the legends. Data, colours and class rules come from
figure_coloc.py, which is imported, not modified.
"""
# renumbered 2026-11-29 (scATAC = Figure 4)
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import MaxNLocator

import figure_coloc as fc
from figures import DISPLAY, GRAY, LINEAGE, LINEAGE_COLOR, MUTED, NAVY
from figure3 import lineage_color, short
from figstyle_letter import (FS, MARGIN, PAGE_H, PAGE_W, TOP, LetterCanvas, _texts, apply_letter_rc, check_page,
                             save_pages)

apply_letter_rc()
plt.rcParams['hatch.linewidth'] = .35
RIGHT = PAGE_W - MARGIN      # 8.05
BOTTOM = PAGE_H - MARGIN     # 10.55
SC = fc.FULL['state-specific']


def spines(ax, keep=('left', 'bottom')):
    for sp in ('top', 'right', 'left', 'bottom'):
        ax.spines[sp].set_visible(sp in keep)
    ax.tick_params(labelsize=FS['tick'])


def check_box(C, pad=.03):
    """Text or axes outside the 7.6 x 10.1 in content box (check_page only tests the page edge)."""
    fig = C.fig
    fig.canvas.draw()
    r, dpi = fig.canvas.get_renderer(), fig.dpi
    x0, x1 = (MARGIN - pad) * dpi, (RIGHT + pad) * dpi
    y0, y1 = (MARGIN - pad) * dpi, (BOTTOM + pad) * dpi     # display y runs upward; margins are symmetric
    out = []
    hidden = {id(t) for ax in fig.axes if not ax.axison for t in ax.get_xticklabels() + ax.get_yticklabels()}
    for t in _texts(fig):
        if id(t) in hidden:     # tick labels of axes drawn with axis('off') are not drawn
            continue
        bb = t.get_window_extent(r)
        if bb.x0 < x0 or bb.x1 > x1 or bb.y0 < y0 or bb.y1 > y1:
            out.append(f'outside content box: "{t.get_text()[:40]}"')
    for ax in fig.axes:
        bb = ax.get_window_extent(r)
        if bb.x0 < x0 or bb.x1 > x1 or bb.y0 < y0 or bb.y1 > y1:
            out.append(f'axes outside content box at ({bb.x0 / dpi:.2f}, {PAGE_H - bb.y1 / dpi:.2f}) in')
    return out


# =========================================================================================== Figure 7
def class_key(C, x, y, pairs, w=3.6):
    """Colour key of the class bars with the counts over all populations (figure_coloc.class_key, compact)."""
    rh = .135
    h = rh * 5.1
    ax = C.ax(x, y, w, h)
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.axis('off')
    cols, tot = [1.42, 1.98, 2.54], 3.12
    for cx, lab in zip(cols + [tot], ['one state\n(siblings < 0.5)', 'a sibling\n0.5–0.8', '≥ 2\nstates', 'all']):
        ax.text(cx, rh * 1.0, lab, fontsize=FS['small'], color=GRAY, va='bottom', linespacing=1.05)
    rows = [('states only', 'states only (all cells < 0.5)', fc.FULL),
            ('states and all cells', 'states and all cells (≥ 0.8)', fc.PALE),
            ('all cells 0.5-0.8', 'all cells 0.5–0.8', None), ('all cells only', 'all cells only (no state ≥ 0.8)', 'ref')]
    for j, (vs, lab, pal) in enumerate(rows):
        yc = rh * (1.55 + j)
        bold = 'bold' if j == 0 else 'normal'
        ax.text(0, yc, lab, fontsize=FS['tick'], color=NAVY, va='center', weight=bold)
        d = pairs[pairs.vs_all_cells.eq(vs)]
        ax.text(tot + .2, yc, f'{len(d)}', fontsize=FS['tick'], color=NAVY, va='center', weight=bold)
        if pal == 'ref':
            ax.add_patch(Rectangle((tot, yc - .03), .16, .06, color=fc.REF_COLOR))
            continue
        for cx, c in zip(cols, fc.STATE_CLS):
            sw = dict(fc.HATCH) if pal is None else dict(color=pal[c], lw=0)
            ax.add_patch(Rectangle((cx, yc - .042), .16, .084, **sw))
            ax.text(cx + .2, yc, f'{int(d["class"].eq(c).sum())}', fontsize=FS['tick'], color=NAVY, va='center',
                    weight=bold)
        if j == 0:
            ax.add_patch(Rectangle((cols[0] - .04, yc - .062), cols[-1] + .5 - cols[0], .124, fill=False,
                                   edgecolor=NAVY, lw=.45))
    return y + h


def p_groups(C, x, y, pairs, letter='A'):
    C.panel(x, y, letter, 'GWAS colocalizations in states and in all cells')
    yb = class_key(C, x + .05, y + .27, pairs) + .2
    order = [g for g in fc.GROUPS if g in set(pairs.group)]
    rows = [pairs[pairs.group.eq(g)] for g in order]
    ax = C.ax(x + .78, yb, 2.45, .19 * len(order))
    fc.class_bars(ax, rows, [DISPLAY[g] for g in order], height=.64, gap=4)
    ax.set_xlim(0, max(len(d[d.vs_all_cells.ne('other')]) for d in rows) + 6)
    ax.tick_params(labelsize=FS['tick'])
    tr = ax.get_yaxis_transform()
    ax.text(1.03, -.6, 'states only\n(one state)', transform=tr, fontsize=FS['small'], color=GRAY, va='bottom',
            linespacing=1.05)
    for i, (g, d) in enumerate(zip(order, rows)):
        so = d[d.vs_all_cells.eq('states only')]
        txt = f'{len(so)} ({int(so["class"].eq("state-specific").sum())})' if g != 'CD14_Mono' else 'no states'
        ax.text(1.03, i, txt, transform=tr, fontsize=FS['tick'], color=NAVY, va='center')
    for t, g in zip(ax.get_yticklabels(), order):
        t.set_color(LINEAGE_COLOR[LINEAGE[g]])
    ax.set_xlabel('gene × trait pairs', fontsize=FS['label'], color=GRAY)
    return yb + .19 * len(order) + .3


def p_scatter(C, x, y, pairs, letter='B'):
    C.panel(x, y, letter, 'A state versus its siblings and all cells')
    d = pairs[pairs.PP4_best_sibling.notna()]
    ss = d[d['class'].eq('state-specific')]
    rest = d[~d['class'].eq('state-specific')]
    s = 1.42
    for k, (col, xlab) in enumerate((('PP4_best_sibling', 'best sibling state'), ('PP4_all_cells', 'all cells'))):
        ax = C.ax(x + .4 + k * 1.82, y + .32, s, s)
        if k == 0:
            ax.scatter(rest[col], rest.PP4_best_state, s=1.2, c='#c9d1d5', lw=0, rasterized=True)
            for k_, c_ in fc.SIB.items():
                z = ss[ss.sibling_eqtl_at_variant.eq(k_)]
                ax.scatter(z[col], z.PP4_best_state, s=4, c=c_, lw=0, alpha=.95)
        else:
            ax.scatter(rest[col].fillna(0), rest.PP4_best_state, s=1.6, facecolors='none', edgecolors='#c9d1d5',
                       lw=.25, rasterized=True)
            ax.scatter(ss[col].fillna(0), ss.PP4_best_state, s=5, facecolors='none', edgecolors=SC, lw=.4)
        for v in (fc.LO, fc.HI):
            ax.axvline(v, color=MUTED, lw=.35, ls=(0, (2, 2)))
            ax.axhline(v, color=MUTED, lw=.35, ls=(0, (2, 2)))
        ax.set_xlim(-.02, 1.02)
        ax.set_ylim(-.02, 1.02)
        ax.set_xticks([0, .5, .8, 1], ['0', '0.5', '0.8', '1'])
        ax.set_yticks([0, .5, .8, 1], ['0', '0.5', '0.8', '1'])
        ax.set_xlabel(f'PP.H4, {xlab}', fontsize=FS['label'], color=GRAY)
        if k == 0:
            ax.set_ylabel('PP.H4, best state', fontsize=FS['label'], color=GRAY)
        spines(ax)
    lx = C.ax(x + .05, y + .32 + s + .3, 3.5, .3)
    lx.axis('off')
    lx.legend(handles=[Line2D([0], [0], marker='o', ls='', color=c_, ms=3, label=fc.SIB_LABEL[k_])
                       for k_, c_ in fc.SIB.items()]
              + [Line2D([0], [0], marker='o', ls='', mfc='none', mec=SC, ms=3, label='state-specific, all cells')],
              loc='upper left', ncol=1, fontsize=FS['small'], frameon=False, handletextpad=.2, borderaxespad=0,
              labelspacing=.25)
    return y + .32 + s + .65


def p_dots(C, x, y, ss, su, letter='C'):
    C.panel(x, y, letter, 'State-specific colocalizations with immune-disease GWAS')
    d = ss[ss.trait.isin(fc.DISEASE)].merge(su[['group', 'state', 'gene_id', 'trait', 'susie_class']],
                                            left_on=['group', 'best_state', 'gene_id', 'trait'],
                                            right_on=['group', 'state', 'gene_id', 'trait'], how='left')
    interp = np.array([fc.INTERP_OF.get((g, s_), '') in fc.INTERP for g, s_ in zip(d.group, d.best_state)])
    d = d[interp].copy()
    d['confirmed'] = d.susie_class.eq('state-specific')
    d['o'] = [(fc.GROUPS.index(g), int(s_[1:]), t) for g, s_, t in zip(d.group, d.best_state, d.gene_symbol)]
    a = d.PP4_all_cells.fillna(0)
    parts = [(d[a < fc.LO], 'all cells < 0.5'), (d[a >= fc.LO], 'all cells ≥ 0.5')]
    nmax = max(len(p) for p, _ in parts)
    rh, y0 = .125, y + .45
    for k, (p, title) in enumerate(parts):
        p = p.sort_values('o')
        x0 = x + 1.67 + k * 2.5
        ax = C.ax(x0, y0, .72, rh * nmax)
        yy = np.arange(len(p))
        ax.hlines(yy, p.PP4_best_sibling, p.PP4_best_state, color='#d5dde1', lw=.6, zorder=1)
        ax.scatter(p.PP4_all_cells.fillna(0), yy, s=15, facecolors='none', edgecolors=NAVY, lw=.45, zorder=3)
        ax.scatter(p.PP4_best_sibling, yy, s=5, c=MUTED, lw=0, zorder=2)
        for conf, mk in ((True, 'D'), (False, 'o')):
            z = p.confirmed.to_numpy() == conf
            ax.scatter(p.PP4_best_state[z], yy[z], s=8, marker=mk, c=SC, lw=0, zorder=4)
        for v in (fc.LO, fc.HI):
            ax.axvline(v, color=MUTED, lw=.35, ls=(0, (2, 2)), zorder=0)
        ax.set_xlim(-.05, 1.05)
        ax.set_ylim(nmax - .5, -.5)
        ax.set_yticks([])
        ax.set_xticks([0, .5, 1], ['0', '0.5', '1'])
        ax.set_xlabel('PP.H4', fontsize=FS['label'], color=GRAY)
        spines(ax, ('bottom',))
        C.text(x0 - 1.62, y0 - .1, f'{title} ({len(p)})', fontsize=FS['tick'], color=NAVY, weight='bold', va='bottom')
        for i, r in enumerate(p.itertuples()):
            f = f'{r.group}/{r.best_state}'
            yc = y0 + rh * (i + .5)
            C.text(x0 - 1.62, yc, r.gene_symbol, fontsize=FS['tick'], color=NAVY, style='italic', weight='bold',
                   va='center')
            C.text(x0 - 1.14, yc, fc.TRAIT_ABBR.get(r.trait, r.trait), fontsize=FS['small'], color=GRAY, va='center')
            C.text(x0 - .04, yc, short(f), fontsize=FS['small'], color=lineage_color(f), ha='right', va='center')
    yl = y0 + rh * nmax + .3
    lx = C.ax(x + .05, yl, 4.7, .15)
    lx.axis('off')
    lx.legend(handles=[Line2D([0], [0], marker='o', ls='', color=SC, ms=3, label='state'),
                       Line2D([0], [0], marker='D', ls='', color=SC, ms=2.8, label='state, SuSiE-confirmed'),
                       Line2D([0], [0], marker='o', ls='', color=MUTED, ms=2.4, label='best sibling'),
                       Line2D([0], [0], marker='o', ls='', mfc='none', mec=NAVY, ms=4, label='all cells')],
              loc='center left', ncol=4, fontsize=FS['small'], frameon=False, handletextpad=.2, columnspacing=1,
              borderaxespad=0)
    return yl + .2


def p_calibration(C, x, y, cal, su, letter='D'):
    C.panel(x, y, letter, 'How often a state colocalizes alone')
    c = cal.copy()
    c['order'] = [(fc.GROUPS.index(g) if g in fc.GROUPS else 99, int(s_[1:])) for g, s_ in zip(c.group, c.state)]
    c = c.sort_values('order').reset_index(drop=True)
    lx = C.ax(x + .05, y + .22, 2.5, .25)
    lx.axis('off')
    lx.legend(handles=[Patch(color=fc.CLS['state-specific'], label='no sibling ≥ 0.5'),
                       Patch(color=fc.CLS['between'], label='a sibling 0.5–0.8'),
                       Patch(color=fc.CLS['shared across states'], label='a sibling ≥ 0.8'),
                       Line2D([0], [0], marker='o', ls='', mfc='white', mec=NAVY, ms=3, label='missed by all cells')],
              loc='upper left', ncol=2, fontsize=FS['small'], frameon=False, handlelength=.9, handletextpad=.3,
              columnspacing=.6, borderaxespad=0, labelspacing=.25)
    rh = .088
    h = rh * len(c)
    yb = y + .55
    ax = C.ax(x + .62, yb, .98, h)
    for i, r in c.iterrows():
        left = 0
        for col, n_ in ((fc.CLS['state-specific'], r['state_specific']), (fc.CLS['between'], r['between']),
                        (fc.CLS['shared across states'], r['shared_with_sibling'])):
            ax.barh(i, n_, left=left, color=col, height=.72)
            left += n_
    ax.scatter(c.missed_by_all_cells, np.arange(len(c)), s=5, facecolors='white', edgecolors=NAVY, lw=.45, zorder=4)
    lab = [short(f'{g}/{s_}') + ('' if it in fc.INTERP else ' †') for g, s_, it in zip(c.group, c.state, c.interpretation)]
    ax.set_yticks(range(len(c)), lab)
    ax.tick_params(axis='y', labelsize=FS['small'], length=0)
    for t, g in zip(ax.get_yticklabels(), c.group):
        t.set_color(LINEAGE_COLOR[LINEAGE[g]])
    ax.set_ylim(len(c) - .5, -.5)
    spines(ax, ('bottom',))
    ax.tick_params(axis='y', labelsize=FS['small'], length=0)
    ax.set_xlabel('colocalized pairs', fontsize=FS['label'], color=GRAY)
    # SuSiE outcomes of the state-specific pairs: one stacked bar with labels on the right
    bx = C.ax(x + 1.72, yb, .16, h)
    status = su.apply(fc.susie_status, axis=1).value_counts()
    short_lab = {'confirmed': 'state-specific', 'sibling': 'sibling', 'nocoloc': 'sets differ',
                 'nostate': 'no state set', 'nogwas': 'no GWAS set'}
    bottom, mids = 0, []
    for k_, col, _ in fc.SUSIE:
        n_ = int(status.get(k_, 0))
        bx.bar(0, n_, bottom=bottom, color=col, width=1)
        mids.append((bottom + n_ / 2, f'{short_lab[k_]} {n_}'))
        bottom += n_
    bx.set_xlim(-.5, .5)
    bx.set_ylim(0, bottom)
    bx.axis('off')
    gap = bottom * .075 / h     # about 0.075 in between label centres
    pos = []
    for m, _ in mids:
        pos.append(max(m, pos[-1] + gap) if pos else m)
    if pos[-1] > bottom:
        shift = pos[-1] - bottom
        pos = [p - shift for p in pos]
    for (m, txt), p in zip(mids, pos):
        bx.annotate(txt, (.5, m), xytext=(.85, p), textcoords='data', fontsize=FS['small'], color=NAVY, va='center',
                    arrowprops=dict(arrowstyle='-', color=MUTED, lw=.3, shrinkA=0, shrinkB=0) if abs(p - m) > 1e-9
                    else None, annotation_clip=False)
    C.text(x + 1.66, yb - .04, f'SuSiE ({len(su)})', fontsize=FS['tick'], color=NAVY, va='bottom', weight='bold')
    return yb + h + .3


def track(ax, pos, p, r2, ylabel, open_marks=False):
    lp = -np.log10(np.clip(p, 1e-300, 1))
    cols = [fc.r2_color(v) for v in r2]
    if open_marks:
        ax.scatter(pos / 1e6, lp, s=1.8, facecolors='none', edgecolors=cols, lw=.25, rasterized=True)
    else:
        ax.scatter(pos / 1e6, lp, s=1.2, c=cols, lw=0, rasterized=True)
    ax.set_ylabel(ylabel, fontsize=FS['small'], color=GRAY, rotation=0, ha='right', va='center', labelpad=2,
                  linespacing=1.05)
    spines(ax)
    ax.tick_params(labelsize=FS['small'])
    top = max(lp.max() * 1.3 if len(lp) else 2, 2)
    ax.set_ylim(0, top)
    ax.locator_params(axis='y', nbins=2)


def p_examples(C, x, y, idx, su, letter='E'):
    C.panel(x, y, letter, 'GWAS loci that only one state colocalizes')
    n = len(idx)
    slot = (RIGHT - x) / n
    h, gap = .37, .06
    yt = y + .78
    for k, e in enumerate(idx.itertuples()):
        t = pd.read_table(fc.RES / 'examples' / e.file)
        pos = t.pos37.to_numpy()
        top = int(np.argmax(t.snp_pp_h4.to_numpy()))
        sib = e.sibling if isinstance(e.sibling, str) else ''
        rows = [('GWAS', t.gwas_p), ('eQTL\nstate', t.eqtl_p_state)]
        if sib and t.eqtl_p_sibling.notna().any():
            rows.append((f'eQTL\nsibling {sib}', t.eqtl_p_sibling))
        if t.eqtl_p_all.notna().any():
            rows.append(('eQTL\nall cells', t.eqtl_p_all))
        if t.partner_p.notna().any():
            rows.append(('caQTL', t.partner_p))
        sx = x + k * slot
        x0, w = sx + .5, slot - .58
        lo, hi = pos.min() / 1e6, pos.max() / 1e6
        span = hi - lo
        xl = (lo - .02 * span, hi + .02 * span)       # same x range on every track of the locus
        xt = [v for v in MaxNLocator(5).tick_values(lo, hi) if lo <= v <= hi - .04 * span]
        for j, (lab, p) in enumerate(rows):
            ax = C.ax(x0, yt + j * (h + gap), w, h)
            pv = p.to_numpy()
            ok = np.isfinite(pv)
            track(ax, pos[ok], pv[ok], t.r2_top.to_numpy()[ok], lab, open_marks=lab.endswith('all cells'))
            if np.isfinite(pv[top]):
                ax.scatter(pos[top] / 1e6, -np.log10(max(pv[top], 1e-300)), s=9, marker='D', c='#7b3294',
                           edgecolor='white', lw=.3, zorder=4)
            if xl[0] <= e.tss / 1e6 <= xl[1]:
                ax.axvline(e.tss / 1e6, color=NAVY, lw=.35, ls=(0, (1, 1.5)))
            ax.set_xlim(xl)
            ax.set_xticks(xt)
            if j < len(rows) - 1:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel(f'chr{e.chr} (Mb, GRCh37)', fontsize=FS['small'], color=GRAY)
        f = f'{e.group}/{e.state}'
        nm = e.state_name if isinstance(e.state_name, str) else ''
        C.text(sx + .05, y + .24, f'{e.gene_symbol} · {fc.TRAIT_NAME.get(e.trait, e.trait)}', fontsize=FS['text'],
               color=NAVY, weight='bold')
        C.text(sx + .05, y + .37, f'{short(f)}  {nm}', fontsize=FS['small'], color=lineage_color(f))
        lines = [f'coloc.abf: state {fc.fmt_pp(e.PP4)} · sibling {sib} {fc.fmt_pp(e.PP4_sibling)} · '
                 f'all cells {fc.fmt_pp(e.PP4_all_cells)}']
        sr = su[su.group.eq(e.group) & su.state.eq(e.state) & su.gene_symbol.eq(e.gene_symbol) & su.trait.eq(e.trait)]
        if len(sr) and np.isfinite(sr.susie_PP4_state.iloc[0]):
            lines.append(f'SuSiE: state {fc.fmt_pp(sr.susie_PP4_state.iloc[0])} · sibling '
                         f'{fc.fmt_pp(sr.susie_PP4_best_sibling.iloc[0])} · all cells '
                         f'{fc.fmt_pp(sr.susie_PP4_all_cells.iloc[0])}')
        else:
            lines.append('SuSiE: no credible set for the state eQTL')
        pg = getattr(e, 'pp4_gwas_partner', np.nan)
        if np.isfinite(e.pp4_qtl):
            lines.append(f'caQTL {e.partner_cell_type.replace("_", " ")}: {e.pp4_qtl:.2f} with eQTL'
                         + (f', {pg:.2f} with GWAS' if np.isfinite(pg) else ''))
        C.text(sx + .05, y + .49, '\n'.join(lines), fontsize=FS['small'], color=GRAY, linespacing=1.15)
    yl = yt + 5 * (h + gap) + .2
    lx = C.ax(x + .05, yl, 6, .14)
    lx.axis('off')
    lx.legend(handles=[Patch(color=fc.r2_color(v), label=lab) for v, lab in ((.9, 'r² ≥ 0.8'), (.7, '0.6–0.8'),
                                                                           (.5, '0.4–0.6'), (.3, '0.2–0.4'), (.1, '< 0.2'))]
              + [Line2D([0], [0], marker='D', ls='', color='#7b3294', ms=3, label='top SNP under H4'),
                 Line2D([0], [0], marker='o', ls='', mfc='none', mec=GRAY, ms=3, label='all cells (open)')],
              loc='center left', ncol=7, fontsize=FS['small'], frameon=False, handlelength=.9, handletextpad=.3,
              columnspacing=.8, borderaxespad=0)
    return yl + .15


# =========================================================================================== Figure S7
def p_traits(C, x, y, pairs, meta, letter='A'):
    C.panel(x, y, letter, 'GWAS colocalizations by trait')
    order = [t for t in fc.TRAIT_ORDER if t in set(meta.trait)]
    loci = meta.set_index('trait').loci
    yy = y + .35
    for k, grp in enumerate(([t for t in order if t in fc.DISEASE], [t for t in order if t not in fc.DISEASE])):
        h = .13 * len(grp)
        ax = C.ax(x + 1.42, yy, 2.2, h)
        fc.class_bars(ax, [pairs[pairs.trait.eq(t)] for t in grp], [fc.TRAIT_NAME.get(t, t) for t in grp], height=.7)
        ax.tick_params(labelsize=FS['tick'])
        ax.tick_params(axis='y', labelsize=FS['small'])
        tr = ax.get_yaxis_transform()
        for i, t in enumerate(grp):
            ax.text(1.02, i, f'{int(loci[t])}', transform=tr, fontsize=FS['small'], color=GRAY, va='center')
        if k == 0:
            ax.text(1.02, -1.2, 'loci', transform=tr, fontsize=FS['small'], color=GRAY)
        yy += h + .32
    ax.set_xlabel('gene × trait pairs', fontsize=FS['label'], color=GRAY)
    class_key(C, x + 4.1, y + .35, pairs, w=3.45)
    return yy + .05


def p_classes(C, x, y, rates, models, letter='B'):
    C.panel(x, y, letter, 'Shared, cell-type-unique and state-specific eQTLs')
    outs = [o for o in fc.OUTCOME_NAME if o in set(rates.outcome)]
    r = rates[rates.level.eq('pooled')]
    w, gx = 1.6, .27
    for k, o in enumerate(outs):
        ax = C.ax(x + .38 + k * (w + gx), y + .62, w, 1.45)
        top = 0
        for j, (comp, test, lab) in enumerate(fc.PAIRS):
            d = r[r.comparison.eq(comp) & r.outcome.eq(o)].set_index('cls')
            for i, c in enumerate(('shared', test)):
                if c not in d.index or d.at[c, 'n'] == 0:
                    continue
                xp = j * 2.6 + i
                v, lo, hi = d.at[c, 'rate'], d.at[c, 'lo'], d.at[c, 'hi']
                ax.bar(xp, v, width=.8, color=fc.CLASS_COLOR[c])
                ax.plot([xp, xp], [lo, hi], color=NAVY, lw=.6)
                ax.text(xp, -.03, f'{int(d.at[c, "k"])}/\n{int(d.at[c, "n"])}', fontsize=FS['small'], color=GRAY,
                        ha='center', va='top', transform=ax.get_xaxis_transform(), linespacing=1)
                top = max(top, hi)
            ax.text(j * 2.6 + .5, -.24, lab, fontsize=FS['small'], color=NAVY, ha='center', va='top',
                    transform=ax.get_xaxis_transform())
            txt = fc.or_lines(models, comp, o)
            if txt:
                txt = '\n'.join(l.replace('adj. ', 'adj ').replace(' (', '\n(') for l in txt.split('\n'))
                ax.text(j * 2.6 + .5, 1.0, txt, fontsize=FS['small'], color=NAVY, ha='center', va='top',
                        transform=ax.get_xaxis_transform(), linespacing=1.05)
        ax.set_ylim(0, max(top * 2.3, .02))
        ax.set_xlim(-.7, 4.3)
        ax.set_xticks([])
        ax.set_title(fc.OUTCOME_NAME[o], fontsize=FS['tick'], color=NAVY, loc='left', pad=2, linespacing=1.05)
        if k == 0:
            ax.set_ylabel('share of eGenes', fontsize=FS['label'], color=GRAY)
        spines(ax)
    lx = C.ax(x + .38, y + .62 + 1.45 + .52, 6, .15)
    lx.axis('off')
    lx.legend(handles=[Patch(color=fc.CLASS_COLOR[c], label=lab) for c, lab in (
        ('shared', 'shared'), ('state-specific', 'state-specific (no sibling state)'),
        ('cell-type unique', 'cell-type unique (all cells only)'))],
        loc='center left', ncol=3, fontsize=FS['small'], frameon=False, handlelength=.9, borderaxespad=0)
    return y + .62 + 1.45 + .75


def p_strength(C, x, y, strat, letter='C'):
    C.panel(x, y, letter, 'At matched eQTL strength (tertiles of lead |z|)')
    outs = [o for o in ('gwas', 'caqtl') if o in set(strat.outcome)]
    w, gx = 1.6, .27
    k = 0
    for o in outs:
        for comp, test, lab in fc.PAIRS:
            ax = C.ax(x + .38 + k * (w + gx), y + .42, w, .85)
            d = strat[strat.comparison.eq(comp) & strat.outcome.eq(o)]
            for i, c in enumerate(('shared', test)):
                z = d[d.cls.eq(c) & (d.n >= 10)]
                ax.errorbar(z.tertile + (i - .5) * .18, z.rate, yerr=[z.rate - z.lo, z.hi - z.rate], fmt='o', ms=2,
                            color=fc.CLASS_COLOR[c], lw=.6, capsize=0)
            t = d.drop_duplicates('tertile').sort_values('tertile')
            ax.set_xticks(t.tertile, [f'{a:.0f}–{b:.0f}' for a, b in zip(t.z_lo, t.z_hi)])
            ax.set_xlim(.5, 3.5)
            ax.set_ylim(bottom=0)
            ax.set_title(f'{fc.OUTCOME_NAME[o].splitlines()[0]}\n{lab}', fontsize=FS['small'], color=NAVY, loc='left',
                         pad=2, linespacing=1.05)
            if k == 0:
                ax.set_ylabel('share', fontsize=FS['label'], color=GRAY)
            ax.set_xlabel('lead |z|', fontsize=FS['small'], color=GRAY)
            spines(ax)
            k += 1
    return y + .42 + .85 + .35


def load():
    R = fc.RES
    return dict(pairs=pd.read_table(R / 'gwas_pairs.tsv.gz', dtype={'chr': str}),
                ss=pd.read_table(R / 'gwas_state_specific.tsv'),
                cal=pd.read_table(R / 'state_specific_calibration.tsv'),
                su=pd.read_table(R / 'susie_state_specific.tsv'),
                meta=pd.concat([pd.read_table(f) for f in sorted((fc.WORK / 'gwas').glob('*_meta.tsv'))],
                               ignore_index=True),
                rates=pd.read_table(R / 'classes_rates.tsv'), models=pd.read_table(R / 'classes_models.tsv'),
                strat=pd.read_table(R / 'classes_rates_by_strength.tsv'),
                idx=pd.read_table(R / 'examples' / 'index.tsv'))


def figure7(D):
    C = LetterCanvas()
    C.header('Figure 7', 'State-level eQTLs, disease GWAS and the regulatory layers above expression')
    ya = p_groups(C, MARGIN, TOP, D['pairs'])
    yb = p_scatter(C, 4.4, TOP, D['pairs'])
    y2 = max(ya, yb) + .12
    yc = p_dots(C, MARGIN, y2, D['ss'], D['su'])
    yd = p_calibration(C, 5.45, y2, D['cal'], D['su'])
    y3 = max(yc, yd) + .12
    ye = p_examples(C, MARGIN, y3, D['idx'], D['su'])
    return C, ye


def figure_s7(D):
    C = LetterCanvas()
    C.header('Figure S7', 'Colocalization by trait and by eQTL class (supplement to Figure 7)')
    ya = p_traits(C, MARGIN, TOP, D['pairs'], D['meta'])
    yb = p_classes(C, MARGIN, ya + .12, D['rates'], D['models'])
    yc = p_strength(C, MARGIN, yb + .1, D['strat'])
    return C, yc


if __name__ == '__main__':
    D = load()
    pages = {}
    for name, fn in (('Figure_7', figure7), ('Figure_S7', figure_s7)):
        C, bottom = fn(D)
        probs = check_page(C) + check_box(C)
        print(name, f'content ends at {bottom:.2f} in (limit {BOTTOM:.2f});', 'problems:', len(probs), flush=True)
        for p in probs:
            print('  ', p)
        pages[name] = C
    for name, C in pages.items():
        save_pages([C], name)
        print('written', fc.BASE / 'figures' / 'letter' / name, flush=True)
