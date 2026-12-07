"""
cluster.py  -  group the Y6 dimers with DBSCAN, HDBSCAN or K-Means and see how
CP and MOO compare within each group.

Run cell by cell in VS Code (# %% cells). Order:
    1. settings        - which run, which coupling columns go into the clustering
    2. data + features  - builds `data` (everything, one row per dimer) and `X` (what the model sees)
    3. functions       - model choice, saving, summary, plots
    4. runs            - one cell per method; change the numbers and re-run that cell

Tables:
    both, feats : the two CSVs as read in. Only passed on to feat_comparison, never changed.
    data        : both + feats merged, one row per dimer. Cluster labels are added here.
    X           : the scaled columns given to the clustering model (same rows, same order as data).
Saved labels: one column per (method, settings, feature set) in runs/<RUN>/clusters.csv.
The old file is kept as cluster_v1.py. Its column 'eps0.89_ms12' (best DBSCAN so far)
used holes only, signed T: same as  T_CARRIERS = ['h'], ABS_T = False  here.
"""

#%% imports
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from itertools import combinations
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN, HDBSCAN, KMeans
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import silhouette_score
from gen_graphs import feat_comparison
pd.set_option('display.width', 200)        # print the summary tables without '...'
pd.set_option('display.max_columns', 20)

#%% 1. settings
RUN = 'Y6_20000ps_5A'
run_dir = os.path.expanduser(f'~/MSci/runs/{RUN}')
clusters_path = os.path.join(run_dir, 'clusters.csv')
id_cols = ['init', 'fin', 'fin_lattice']

# Which carriers' couplings go into the clustering as features:
#   []          -> geometry only
#   ['h']       -> + T_diff_h and Th_CP_meV         (what eps0.89_ms12 used)
#   ['h', 'e']  -> + the hole and the electron columns
T_CARRIERS = ['h']
ABS_T = False      # True: use |T| (|MOO| - |CP| and |CP|). The T columns are signed, and the sign of a
                   # coupling is largely a phase convention, so True is probably the better choice.
                   # False reproduces the runs made so far.

GEOM_SCALED = ['abs_d_x', 'd_y', 'stack_dist']   # standardised (mean 0, std 1)
GEOM_RAW    = ['cos_twist']                      # already between -1 and 1, left as is
PLOT_FEATS  = ['abs_d_x', 'd_y', 'stack_dist', 'twist']   # x axes in feat_comparison
MARK        = {(116, 162, 0)}   # dimers (init, fin, fin_lattice) shown as a red star on every plot; set() for none

#%% 2. data + features
both  = pd.read_csv(os.path.join(run_dir, 'Ts_compare.csv'))
feats = pd.read_csv(os.path.join(run_dir, 'Ts_features.csv'))
print(f"{len(both)} dimers in compare, {len(feats)} in features")

data = both.merge(feats.drop(columns='dist'), on=id_cols, how='inner')
data['cos_twist']  = np.cos(np.radians(data['twist']))
data['twist_fold'] = np.minimum(data['twist'], 360 - data['twist'])   # 0-180, mirror images on top of each other


def build_X(data, carriers=T_CARRIERS, abs_T=ABS_T):
    """The table the clustering model sees. Returns (X, feature-set tag for the column names)."""
    t_cols = []
    for c in carriers:
        moo, cp = data[f'T{c}_MOO_meV'], data[f'T{c}_CP_meV']
        if abs_T:
            moo, cp = moo.abs(), cp.abs()
        data[f'T_diff_{c}'] = moo - cp
        data[f'T{c}_CP_use'] = cp
        t_cols += [f'T_diff_{c}', f'T{c}_CP_use']
    scale_cols = t_cols + GEOM_SCALED
    X = pd.DataFrame(StandardScaler().fit_transform(data[scale_cols]),
                     columns=scale_cols, index=data.index)
    for c in GEOM_RAW:
        X[c] = data[c]
    tag = 'geom' if not carriers else 'T' + ''.join(carriers) + ('abs' if abs_T else '')
    return X, tag


X, X_TAG = build_X(data)
print('X columns:', list(X.columns), '| tag:', X_TAG)
print(X.describe().loc[['mean', 'std', 'min', 'max']].round(2))

#%% 3. functions
def make_model(method, **p):
    """method: 'dbscan', 'hdbscan' or 'kmeans'. Returns (model, short name of the settings).
    dbscan : eps, min_samples
    hdbscan: min_cluster_size, min_samples (default = min_cluster_size),
             cluster_selection_method ('eom' = fewer, bigger clusters; 'leaf' = smaller, finer ones)
    kmeans : n_clusters"""
    if method == 'dbscan':
        m = DBSCAN(eps=p['eps'], min_samples=p['min_samples'])
        name = f"dbscan_eps{p['eps']}_ms{p['min_samples']}"
    elif method == 'hdbscan':
        sel = p.get('cluster_selection_method', 'eom')
        ms = p.get('min_samples', None)
        m = HDBSCAN(min_cluster_size=p['min_cluster_size'], min_samples=ms,
                    cluster_selection_method=sel)
        name = f"hdbscan_mcs{p['min_cluster_size']}" + (f'_ms{ms}' if ms else '') + f'_{sel}'
    elif method == 'kmeans':
        m = KMeans(n_clusters=p['n_clusters'], n_init=10, random_state=0)   # fixed seed: same result every run
        name = f"kmeans_k{p['n_clusters']}"
    else:
        raise ValueError("method must be 'dbscan', 'hdbscan' or 'kmeans'")
    return m, name


def save_labels(data, col, path=clusters_path):
    new = data[id_cols + [col]]
    if os.path.exists(path):
        old = pd.read_csv(path)
        old = old.drop(columns=col, errors='ignore')    # re-running a combo replaces its column
        out = old.merge(new, on=id_cols, how='outer')   # matched on dimer ids, not row order
    else:
        out = new
    out.to_csv(path, index=False)
    print(f'saved {col} to {path}')


def summary(data, X, col):
    """One line on the clustering, then a table: size of each group and its CP-MOO behaviour."""
    lab = data[col]
    real = lab != -1
    n_cl = lab[real].nunique()
    sil = silhouette_score(X[real], lab[real]) if n_cl >= 2 else np.nan   # noise left out
    print(f'{col}: {n_cl} clusters, {(~real).sum()} noise, silhouette {sil:.2f}')
    tab = data.groupby(col).agg(N=('init', 'size'),
                                frac_h_median=('frac_diff_h', 'median'),
                                frac_e_median=('frac_diff_e', 'median'),
                                abs_d_x=('abs_d_x', 'mean'), d_y=('d_y', 'mean'),
                                stack=('stack_dist', 'mean'), twist_fold=('twist_fold', 'mean'))
    print(tab.round(2))
    return tab


def run(method, data=data, X=X, save=True, plot=True, **p):
    """Fit one model, add its labels to data, save, summarise and plot. Returns the column name."""
    model, name = make_model(method, **p)
    col = f'{name}_{X_TAG}'
    data[col] = model.fit_predict(X)
    if save:
        save_labels(data, col)
    summary(data, X, col)
    if plot:
        feat_comparison(both, feats, features=PLOT_FEATS, groups=data, group_col=col,
                        tag=col, mark=MARK, show=True)
    return col


def nearest_centre(data, X, col, save=True):
    """Turn any clustering into nearest-centre (Voronoi) rules: the K-Means rule, but with the
    centres taken from the given clusters (e.g. DBSCAN), so the groups themselves don't change.
    Centre of a cluster = mean of its dimers in X (the scaled features the clustering used;
    noise left out). Every dimer, noise included, is then given the label of its nearest centre.
    A new dimer is classified the same way: scale its features like X, pick the nearest centre.
    Adds column '<col>_nc' to data (saved to clusters.csv if save=True).
    Returns (centres, new column name).
    Pass the X that made `col` (same feature tag as the column name), not just any X in memory."""
    lab = data[col].values
    real = lab != -1
    names = np.sort(np.unique(lab[real]))
    Xv = np.asarray(X, dtype=float)
    C = np.array([Xv[lab == g].mean(axis=0) for g in names])
    d2 = ((Xv[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)      # squared distance to each centre
    nc = names[d2.argmin(axis=1)]
    new_col = f'{col}_nc'
    data[new_col] = nc
    print(f'{new_col}: clustered dimers that keep their cluster: {(nc[real] == lab[real]).mean():.0%}; '
          f'noise dimers ({(~real).sum()}) now in: '
          + ', '.join(f'{g}: {(nc[~real] == g).sum()}' for g in names))
    if save:
        save_labels(data, new_col)
    centres = pd.DataFrame(C, index=pd.Index(names, name=col),
                           columns=X.columns if hasattr(X, 'columns') else None)
    return centres, new_col


def plot_boundaries(data, col, features=('abs_d_x', 'd_y', 'stack_dist', 'twist_fold'),
                    resolution=300, regions='centre', mark=None, show=True):
    """Picture of the clusters, one panel per pair of features. Dots are coloured by `col`.
    regions = 'centre' (default): true Voronoi cells of the cluster centres (crosses) in that
        2D view: each grid point gets the label of the nearest centre, both axes scaled by their
        spread. The boundaries are straight lines. This is the nearest_centre() rule seen in 2D;
        the full rule uses all features of X, so a few dots can sit in a region of another colour.
    regions = 'dimer': the old picture. Each grid point gets the label of its nearest clustered
        dimer in those two features (1-nearest-neighbour, noise left out): wiggly boundaries
        that follow the dimers themselves."""
    mark = MARK if mark is None else mark
    lab = data[col]
    real = lab != -1
    names = sorted(lab[real].unique())
    cmap = plt.get_cmap('tab10' if len(names) <= 10 else 'tab20')
    colour = {g: cmap(i % cmap.N) for i, g in enumerate(names)}
    pairs = list(combinations(features, 2))
    ncols = min(3, len(pairs))
    nrows = int(np.ceil(len(pairs) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.6 * ncols, 4 * nrows), squeeze=False)
    for ax in axes.flat[len(pairs):]:
        ax.set_visible(False)
    for ax, (fx, fy) in zip(axes.flat, pairs):
        P = data[[fx, fy]].values
        mu, sd = P.mean(axis=0), P.std(axis=0)          # scale both axes, so 'nearest' is fair
        if regions == 'centre':
            cent2d = np.array([(P[(lab == g).values].mean(axis=0) - mu) / sd for g in names])
        elif regions == 'dimer':
            knn = KNeighborsClassifier(n_neighbors=1).fit((P[real] - mu) / sd, lab[real])
        else:
            raise ValueError("regions must be 'centre' or 'dimer'")
        lo, hi = P.min(axis=0), P.max(axis=0)
        pad = 0.05 * (hi - lo)
        xx, yy = np.meshgrid(np.linspace(lo[0] - pad[0], hi[0] + pad[0], resolution),
                             np.linspace(lo[1] - pad[1], hi[1] + pad[1], resolution))
        grid = (np.c_[xx.ravel(), yy.ravel()] - mu) / sd
        if regions == 'centre':
            Z = np.array(names)[((grid[:, None, :] - cent2d[None]) ** 2).sum(axis=2).argmin(axis=1)]
            Z = Z.reshape(xx.shape)
        else:
            Z = knn.predict(grid).reshape(xx.shape)
        idx = np.searchsorted(names, Z)                 # labels -> 0..n-1 for the colours
        ax.contourf(xx, yy, idx, levels=np.arange(len(names) + 1) - 0.5,
                    colors=[colour[g] for g in names], alpha=0.25)
        ax.contour(xx, yy, idx, levels=np.arange(len(names)) + 0.5, colors='k', linewidths=0.6)
        ax.scatter(P[~real, 0], P[~real, 1], s=6, c='lightgrey', zorder=2)
        for g in names:
            m = (lab == g).values
            ax.scatter(P[m, 0], P[m, 1], s=12, color=colour[g], edgecolor='k', lw=0.2, zorder=3,
                       label=f'{g} ({m.sum()})')
        if regions == 'centre' or col.startswith('kmeans'):
            cent = data[real].groupby(col)[[fx, fy]].mean()
            ax.scatter(cent[fx], cent[fy], marker='x', s=80, c='k', lw=2, zorder=4)
        is_marked = pd.Series(list(zip(data['init'], data['fin'], data['fin_lattice'])),
                              index=data.index).isin(mark).values
        if is_marked.any():
            ax.scatter(P[is_marked, 0], P[is_marked, 1], marker='*', s=300, facecolor='none',
                       edgecolor='red', lw=1.8, zorder=5)
            if (fx, fy) == pairs[0]:
                for i, f, _ in data.loc[is_marked, ['init', 'fin', 'fin_lattice']].values:
                    r = data.loc[(data['init'] == i) & (data['fin'] == f)].iloc[0]
                    ax.annotate(f'{i}-{f}', (r[fx], r[fy]), xytext=(8, 6),
                                textcoords='offset points', color='red', fontsize=9)
        ax.set(xlabel=fx, ylabel=fy)
    h, l = axes.flat[0].get_legend_handles_labels()
    if (~real).any():
        h.append(plt.Line2D([], [], ls='', marker='o', ms=3, color='lightgrey'))
        l.append(f'noise ({(~real).sum()})')
    fig.legend(h, l, loc='center right', frameon=False, title=col)
    fig.suptitle(f'{RUN}: {col}')
    fig.tight_layout(rect=(0, 0, 0.86, 1))
    out_png = os.path.join(os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals()
                           else os.getcwd(), f'{RUN}_boundaries_{col}.png')
    fig.savefig(out_png, dpi=150)
    print(f'Wrote {out_png}')
    if show:
        plt.show()
    plt.close(fig)

#%% 4a. DBSCAN
col = run('dbscan', eps=0.89, min_samples=12)
plot_boundaries(data, col)

#%% 4b. HDBSCAN
col = run('hdbscan', min_cluster_size=10, cluster_selection_method='eom')
plot_boundaries(data, col)

#%% 4c. K-Means
col = run('kmeans', n_clusters=5)
plot_boundaries(data, col)

#%% 4d. Nearest-centre rules for a clustering (also assigns noise and new dimers)
# Use the X that made col (check the tag at the end of col matches X_TAG).
centres, nc_col = nearest_centre(data, X, col)
plot_boundaries(data, col)                    # regions = Voronoi cells of the centres (default)
plot_boundaries(data, nc_col)                 # every dimer coloured by its nearest centre, no noise

#%% sweep example (only the one-line summaries; set plot=True to see each)
for eps in [0.8, 0.85, 0.89, 0.95, 1.0]:
    run('dbscan', eps=eps, min_samples=12, plot=False)

# %%
