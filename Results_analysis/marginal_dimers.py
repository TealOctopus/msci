"""Find marginal dimers: ones that sit between clusters, excluding very weak couplings.
Written with Claude, 3 Dec 2026.

Usage in a notebook:
    from marginal_dimers import load, marginal
    df, X = load('dbscan_eps0.5_ms12_geom', run_dir='../runs/Y6_20000ps_5A')   # geometry features, as in cluster.py
    m = marginal(df, X, 'dbscan_eps0.5_ms12_geom', min_T=0.1, carrier='h')
    m.head(20)

Two kinds of marginal dimer:
  'boundary' : clustered dimers whose own silhouette value is low (default < 0.3).
               silhouette = (b - a) / max(a, b), with a = mean distance to its own cluster and
               b = mean distance to the nearest other cluster. Near 0 = on the boundary between
               two clusters; < 0 = closer to another cluster than to its own.
  'noise'    : noise dimers (-1) whose nearest clustered neighbour is close (default within the
               20th-percentile nearest-neighbour distance of noise points), i.e. just outside
               a cluster rather than far from everything.
Distances are measured in the same scaled feature space the clustering used (X).
For dbscan_eps0.5_ms12_geom the lowest clustered silhouette is 0.20 (median 0.59), so
sil_cut=0.3 picks out the ~8 weakest members; raise it to see more.

min_T (meV) drops dimers with |T_CP| < min_T, so near-zero couplings don't flood the list.
carrier: 'h', 'e', or 'either' (keep if either |Th_CP| or |Te_CP| >= min_T).
"""
import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_samples, pairwise_distances

RUN = 'Y6_20000ps_5A'
run_dir = os.path.expanduser(f'~/MSci/runs/{RUN}')
ids = ['init', 'fin', 'fin_lattice']


def load(col, carriers=(), abs_T=True, run_dir=run_dir):
    """Data merged with the cluster column, and the feature matrix X.
    carriers must match the column's tag: () for _geom, ('h',) for _Thabs, ('h','e') for _Theabs."""
    both = pd.read_csv(os.path.join(run_dir, 'Ts_compare.csv'))
    feats = pd.read_csv(os.path.join(run_dir, 'Ts_features.csv'))
    cl = pd.read_csv(os.path.join(run_dir, 'clusters.csv'))[ids + [col]]
    df = both.merge(feats.drop(columns='dist'), on=ids).merge(cl, on=ids).reset_index(drop=True)
    cols = []
    for c in carriers:
        moo, cp = df[f'T{c}_MOO_meV'], df[f'T{c}_CP_meV']
        if abs_T:
            moo, cp = moo.abs(), cp.abs()
        cols += [moo - cp, cp]
    cols += [df['abs_d_x'], df['d_y'], df['stack_dist']]
    X = np.column_stack([StandardScaler().fit_transform(np.column_stack(cols)),
                         np.cos(np.radians(df['twist']))])
    return df, X


def marginal(df, X, col, min_T=0.1, carrier='h', sil_cut=0.3, noise_pct=20):
    lab = df[col].values
    real = lab != -1
    out = df[ids + ['abs_d_x', 'd_y', 'stack_dist', 'twist',
                    'Th_CP_meV', 'Te_CP_meV', 'frac_diff_h', 'frac_diff_e', col]].copy()

    # boundary: per-dimer silhouette (clustered dimers only)
    out['silhouette'] = np.nan
    out.loc[real, 'silhouette'] = silhouette_samples(X[real], lab[real])

    # nearest other cluster (for clustered) / nearest cluster (for noise), via mean distance
    D = pairwise_distances(X, X[real])
    names = np.unique(lab[real])
    mean_d = np.column_stack([D[:, lab[real] == g].mean(axis=1) for g in names])
    own = np.where(real[:, None], names[None, :] == lab[:, None], False)
    out['nearest_other_cluster'] = names[np.where(own, np.inf, mean_d).argmin(axis=1)]
    out['dist_to_nearest_clustered'] = D.min(axis=1)        # 0 for clustered dimers (self)

    boundary = real & (out['silhouette'] < sil_cut)
    noise_d = out.loc[~real, 'dist_to_nearest_clustered']
    near_noise = (~real) & (out['dist_to_nearest_clustered'] <= np.percentile(noise_d, noise_pct))
    out['kind'] = np.select([boundary, near_noise], ['boundary', 'noise'], '')

    # drop very weak couplings
    if carrier == 'either':
        strong = (df['Th_CP_meV'].abs() >= min_T) | (df['Te_CP_meV'].abs() >= min_T)
    else:
        strong = df[f'T{carrier}_CP_meV'].abs() >= min_T
    res = out[(out['kind'] != '') & strong]
    return res.sort_values(['kind', 'silhouette', 'dist_to_nearest_clustered']).reset_index(drop=True)


if __name__ == '__main__':
    col = 'dbscan_eps0.5_ms12_geom'
    df, X = load(col)
    m = marginal(df, X, col, min_T=0.1, carrier='h')
    pd.set_option('display.width', 220)
    print(m.round(2).to_string())
    print(m['kind'].value_counts())
