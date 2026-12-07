"""Tune DBSCAN, HDBSCAN and K-Means separately for each feature set, with ONE scoring rule.
Written with Claude, 3 Dec 2026. Reproduces the table in
'Presentation 2026-12-03/9_effect_of_adding_T/README.md'. Takes ~2-3 min.

Feature sets (same construction as cluster.py build_X, with ABS_T = True):
    geom   = abs_d_x, d_y, stack_dist (standardised) + cos_twist (unscaled)
    Thabs  = geom + |MOO_h| - |CP_h|, |CP_h|        (standardised)
    Theabs = Thabs + the same two electron columns

Score = silhouette (noise excluded) x fraction of dimers clustered.
    Penalises runs that discard dimers as noise. K-Means has no noise -> score = silhouette.
    Does NOT penalise extra clusters, so it says which feature set clusters best,
    not how many dimer types there are.

Output: best settings per (method, feature set), and all results in tune_clustering_results.csv.
Nothing is written to clusters.csv; re-run the chosen settings in cluster.py to get plots.
"""
import os
import warnings
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN, HDBSCAN, KMeans
from sklearn.metrics import silhouette_score
warnings.filterwarnings('ignore')

RUN = 'Y6_20000ps_5A'
run_dir = os.path.expanduser(f'~/MSci/runs/{RUN}')
ids = ['init', 'fin', 'fin_lattice']
d = pd.read_csv(os.path.join(run_dir, 'Ts_compare.csv')).merge(
    pd.read_csv(os.path.join(run_dir, 'Ts_features.csv')).drop(columns='dist'), on=ids)


def build_X(carriers):
    cols = []
    for c in carriers:
        moo, cp = d[f'T{c}_MOO_meV'].abs(), d[f'T{c}_CP_meV'].abs()
        cols += [moo - cp, cp]
    cols += [d['abs_d_x'], d['d_y'], d['stack_dist']]
    scaled = StandardScaler().fit_transform(np.column_stack(cols))
    return np.column_stack([scaled, np.cos(np.radians(d['twist']))])


rows = []


def score(feat, x, labels, method, settings):
    real = labels != -1
    k = len(set(labels[real]))
    if k < 2:
        return
    sil = silhouette_score(x[real], labels[real])
    rows.append(dict(feat=feat, method=method, settings=settings, k=k,
                     noise=int((~real).sum()), sil=round(sil, 3),
                     score=round(sil * real.mean(), 3)))


for feat, carriers in [('geom', []), ('Thabs', ['h']), ('Theabs', ['h', 'e'])]:
    x = build_X(carriers)
    for ms in [5, 8, 10, 12, 15, 20]:
        for eps in np.round(np.arange(0.2, 2.0, 0.02), 2):
            lab = DBSCAN(eps=eps, min_samples=ms).fit_predict(x)
            score(feat, x, lab, 'dbscan', f'eps={eps}, min_samples={ms}')
    for sel in ['eom', 'leaf']:
        for mcs in [5, 8, 10, 12, 15, 20, 25, 30, 40]:
            for ms in [None, 3, 5, 10]:
                lab = HDBSCAN(min_cluster_size=mcs, min_samples=ms,
                              cluster_selection_method=sel).fit_predict(x)
                score(feat, x, lab, 'hdbscan',
                      f'min_cluster_size={mcs}, min_samples={ms}, method={sel}')
    for k in range(2, 11):
        lab = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(x)
        score(feat, x, lab, 'kmeans', f'n_clusters={k}')

res = pd.DataFrame(rows)
res.to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        'tune_clustering_results.csv'), index=False)
best = res.sort_values('score', ascending=False).groupby(['method', 'feat']).head(1)
best = best.assign(o=best.feat.map({'geom': 0, 'Thabs': 1, 'Theabs': 2})).sort_values(['method', 'o'])
pd.set_option('display.width', 200)
print(best.drop(columns='o').to_string(index=False))
