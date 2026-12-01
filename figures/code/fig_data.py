"""Figure data for one azimuth18 group (Figures 1, 2 and S2).

usage: FIT_MIN=<M, default 50> fig_data.py <azimuth18 base> <group> [cell sample size]

1. Refits the primary state model (deterministic seeds) and checks that it reproduces the
   published training-node labels exactly.
2. Projects every node of the projection set (>=20 cells, retained clusters, >=2 nodes per donor)
   on the fitted basis, keeps the nodes with a published state, and writes a cosine node UMAP
   and a state-ordered similarity matrix binned to at most 1,600 positions (bin means of unit
   vectors, so each cell is the mean cosine between the two bins' nodes).
3. Collects each full-data state's held-out evidence: the matched fold state (one-to-one
   Jaccard on held-out nodes) and its held-out-gene direction (raw and cluster adjusted, filtered
   arm, own assigned nodes) with bootstrap interval and gene-permuted null.
4. With a cell sample size, embeds that many randomly chosen labelled cells from the group's
   Harmony coordinates (UMAP).
5. State separation in the two representations, on unit vectors (cosine geometry): silhouette
   (cosine distance; at most 20,000 points) and the share of variance explained by state
   (between-state sum of squares / total). Nodes: the projected node vectors behind the
   similarity matrix. Cells: Harmony coordinates of the sampled cells (needs a cell sample size).
Writes <base>/figures/data/<group>/ (node_vectors.npy is row-aligned with nodes.tsv.gz;
separation.json holds the step-5 numbers).
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import umap
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import pdist
from sklearn.metrics import silhouette_score

sys.path.insert(0, '/public/slst/home/wangwl1/PBMC/revision1/node50/code')
from lib import RESOLUTION, Model, holdout, load, project, select_nodes  # noqa: E402


def separation(X, k, seed):
    """Silhouette (cosine) on at most 20,000 points and variance explained by the labels k, on unit rows."""
    X = np.asarray(X, dtype='f8')
    X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    mu = X.mean(0)
    total = ((X - mu) ** 2).sum()
    between = sum((k == s).sum() * ((X[k == s].mean(0) - mu) ** 2).sum() for s in np.unique(k))
    sub = np.random.default_rng(seed).choice(len(X), size=min(20000, len(X)), replace=False)
    return dict(points=len(X), silhouette=float(silhouette_score(X[sub], k[sub], metric='cosine')),
                silhouette_points=len(sub), variance_explained=float(between / total))


base, g = Path(sys.argv[1]), sys.argv[2]
n_cells = int(sys.argv[3]) if len(sys.argv) > 3 else 0
M = int(os.environ.get('FIT_MIN', '50'))
res = base / ('results' if M == 50 else f'results_fit{M}') / g
out = base / 'figures' / 'data' / g
out.mkdir(parents=True, exist_ok=True)

n, x, genes = load(base / 'private', g)
hold = holdout(len(genes))
t = n.loc[select_nodes(n, M, 8)].reset_index(drop=True)
m = Model(x, t, hold, RESOLUTION)
full = pd.read_table(res / 'nodes.tsv.gz', usecols=['node', 'state', 'role', 'fit_state'])
chk = t[['node']].assign(refit=m.labels).merge(full, on='node', how='left')
assert np.array_equal(chk.refit.to_numpy(), chk.fit_state.fillna(0).astype(int).to_numpy()), \
    'refit does not reproduce the published labels'

p = n.loc[select_nodes(n, 20, 0, allowed=set(t.cluster))].reset_index(drop=True)
P = project(x, p, m.genes, m.basis)
p = p.merge(full[['node', 'state', 'role']], on='node', how='left')
keep = (p.state.notna() & p.state.ne('Unassigned')).to_numpy()
p, P = p.loc[keep].reset_index(drop=True), P[keep]
p['k'] = p.state.str[1:].astype(int)
print(g, 'fit_min', M, 'nodes shown', len(p), 'states', p.k.nunique(), flush=True)

emb = umap.UMAP(n_neighbors=15, min_dist=.3, metric='cosine', random_state=7).fit_transform(P)
p['umap1'], p['umap2'] = emb[:, 0], emb[:, 1]

states = np.sort(p.k.unique())
cent = np.stack([P[p.k.to_numpy() == s].mean(0) for s in states])
order = states[leaves_list(linkage(pdist(cent, 'cosine'), 'average'))] if len(states) > 2 else states
idx = []
for s in order:  # within a state, order nodes along the state's leading axis
    ix = np.flatnonzero(p.k.to_numpy() == s)
    if len(ix) > 2:
        sub = P[ix] - P[ix].mean(0)
        axis = np.linalg.svd(sub, full_matrices=False)[2][0]
        ix = ix[np.argsort(sub @ axis, kind='stable')]
    idx.append(ix)
idx = np.concatenate(idx)
bounds = np.linspace(0, len(idx), min(1600, len(idx)) + 1).astype(int)
binned = np.stack([P[idx[bounds[i]:bounds[i + 1]]].mean(0) for i in range(len(bounds) - 1)])
center = (bounds[:-1] + bounds[1:] - 1) // 2
np.savez_compressed(out / 'similarity.npz', sim=(binned @ binned.T).astype(np.float16),
                    bin_state=p.k.to_numpy()[idx[center]], state_order=order, n_nodes=len(idx))
p.drop(columns=['row']).to_csv(out / 'nodes.tsv.gz', sep='\t', index=False, float_format='%.5g')
np.save(out / 'node_vectors.npy', P.astype(np.float32))
sep = dict(group=g, fit_min=M, nodes=separation(P, p.k.to_numpy(), 11))
print(g, 'node separation', sep['nodes'], flush=True)

rows = []
folds = []
if (res / 'folds.tsv').exists() and (res / 'folds.tsv').stat().st_size:
    folds = pd.read_table(res / 'folds.tsv', header=None)[1].tolist()
for f in folds:
    d = res / f'rna_{f}'
    if not (d / 'full_label_matches.tsv').exists():
        continue
    mm = pd.read_table(d / 'full_label_matches.tsv').set_index('full_state')
    r = pd.read_table(d / 'RNA_states.tsv')
    r = r[r.arm.eq(f'filtered{M}') & r.scope.eq('native')].set_index(['domain', 'state'])
    for s in states:
        rec = dict(state=f'S{s}', heldout=f, matched=np.nan, match_J=np.nan)
        if s in mm.index:
            h = int(mm.loc[s, 'heldout_state'])
            rec.update(matched=h, match_J=float(mm.loc[s, 'jaccard']))
            for dom, key in (('raw', 'raw'), ('cluster_adjusted', 'adj')):
                if (dom, h) in r.index and r.loc[(dom, h), 'estimates'] > 0:
                    v = r.loc[(dom, h)]
                    rec.update({f'{key}_cosine': v.mean_donor_cosine, f'{key}_lower': v.lower,
                                f'{key}_upper': v.upper, f'{key}_null': v.shuffle_cosine,
                                f'{key}_test_donors': int(v.test_donors)})
        rows.append(rec)
pd.DataFrame(rows).to_csv(out / 'evidence.tsv', sep='\t', index=False, float_format='%.5g')

if n_cells:
    tag = '' if M == 50 else f'_fit{M}'
    cells = pd.read_parquet(base / 'private' / g / f'cell_states{tag}.parquet', columns=['cluster', 'label'])
    harm = np.load(base / 'run' / 'states' / g / 'harmony.npy', mmap_mode='r')
    valid = cells.cluster.to_numpy() >= 0
    assert valid.sum() == len(harm), (valid.sum(), len(harm))
    lab = cells.label.astype(str).to_numpy()
    labelled = np.flatnonzero(valid & ~np.isin(lab, ['', 'nan']))
    sel = np.sort(np.random.default_rng(4242).choice(labelled, size=min(n_cells, len(labelled)), replace=False))
    rows_h = np.searchsorted(np.flatnonzero(valid), sel)
    H = np.asarray(harm[rows_h], dtype='f')
    z = umap.UMAP(n_neighbors=15, min_dist=.3, random_state=7).fit_transform(H)
    np.save(out / 'cell_umap.npy', z.astype(np.float32))
    pd.DataFrame(dict(label=lab[sel], cluster=cells.cluster.to_numpy()[sel])).to_csv(
        out / 'cell_umap_meta.tsv.gz', sep='\t', index=False)
    (out / 'cell_umap.json').write_text(json.dumps(dict(sampled=len(sel), labelled=len(labelled),
                                                        valid=int(valid.sum()), total=len(cells))) + '\n')
    print(g, 'cell UMAP', len(sel), 'of', len(labelled), 'labelled cells', flush=True)
    kc = pd.Series(lab[sel]).str.rsplit('_', n=1).str[-1].str[1:].astype(int).to_numpy()
    sep['cells'] = separation(H, kc, 12)
    sep['cells']['harmony_dims'] = int(H.shape[1])
    print(g, 'cell separation', sep['cells'], flush=True)
(out / 'separation.json').write_text(json.dumps(sep, indent=1) + '\n')
print(g, 'figure data done', flush=True)
