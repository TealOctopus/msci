"""explain_clusters.py - which features separate the clusters in one label column.

Use from cluster.py (after a run), e.g. in a new cell:
    from explain_clusters import explain_clusters
    explain_clusters(data, X, col, run_name=RUN)
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def explain_clusters(data, X, col, run_name='', out_dir='.', max_depth=3, show=True):
    """Which features separate the clusters in `col`? Noise (-1) is left out. Three views:
    1. profile : each cluster's mean of every feature in X, in X's units (standardised, so
                 0 = average dimer, +-1 = one std away). Big |values| = what makes that cluster distinctive.
    2. eta2    : for each feature, the fraction of its variance that lies BETWEEN clusters
                 (0 = feature is the same in every cluster, 1 = clusters differ only in this feature).
    3. surrogate tree: a small decision tree trained to predict the cluster labels from the features,
                 printed as rules in real units (A, meV). Its accuracy says how far to trust the rules.
                 Plus permutation importance from a random forest (drop in accuracy when a feature is shuffled).
    These describe the result. DBSCAN/HDBSCAN/K-Means themselves weight every column of X equally
    (Euclidean distance), so the scaling in build_X is the only 'weighting' you chose."""
    from sklearn.tree import DecisionTreeClassifier, export_text
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.inspection import permutation_importance
    from sklearn.model_selection import cross_val_score

    real = data[col] != -1
    Xr, y = X[real], data.loc[real, col]
    feats_ = list(X.columns)

    # 1. profile
    prof = Xr.groupby(y).mean()
    prof.insert(0, 'N', y.value_counts().sort_index())
    print(f'\n--- {col}: cluster profile (mean of X, standardised units) ---')
    print(prof.round(2))

    # 2. eta^2 = between-cluster sum of squares / total sum of squares
    tot = ((Xr - Xr.mean())**2).sum()
    between = sum(len(g) * (g.mean() - Xr.mean())**2 for _, g in Xr.groupby(y))
    eta2 = (between / tot).sort_values(ascending=False)
    print('\n--- eta^2: share of each feature\'s variance that is between clusters ---')
    print(eta2.round(2).to_string())

    # 3. surrogate models, trained on the unscaled values so the rules read in real units
    Xu = data.loc[real, feats_]
    tree = DecisionTreeClassifier(max_depth=max_depth, random_state=0)
    acc = cross_val_score(tree, Xu, y, cv=5).mean()
    tree.fit(Xu, y)
    print(f'\n--- decision tree (depth {max_depth}), 5-fold accuracy {acc:.2f} ---')
    print(export_text(tree, feature_names=feats_, decimals=2))

    rf = RandomForestClassifier(n_estimators=300, random_state=0).fit(Xu, y)
    pi = permutation_importance(rf, Xu, y, n_repeats=20, random_state=0)
    imp = pd.Series(pi.importances_mean, index=feats_).sort_values(ascending=False)
    print('--- permutation importance (random forest; drop in accuracy when shuffled) ---')
    print(imp.round(3).to_string())

    # heatmap of the profile
    fig, ax = plt.subplots(figsize=(1.2 * len(feats_) + 2, 0.5 * len(prof) + 1.5))
    P = prof[feats_]
    lim = np.abs(P.values).max()
    im = ax.imshow(P.values, cmap='RdBu_r', vmin=-lim, vmax=lim, aspect='auto')
    ax.set_xticks(range(len(feats_)), feats_, rotation=30, ha='right')
    ax.set_yticks(range(len(P)), [f'{c} (N={n})' for c, n in zip(P.index, prof['N'])])
    for i in range(P.shape[0]):
        for j in range(P.shape[1]):
            ax.text(j, i, f'{P.values[i, j]:.1f}', ha='center', va='center', fontsize=8)
    fig.colorbar(im, ax=ax, label='cluster mean (standardised)')
    ax.set_title(col, fontsize=9)
    fig.tight_layout()
    out_png = os.path.join(out_dir, f'{run_name}_profile_{col}.png')
    fig.savefig(out_png, dpi=150)
    print(f'Wrote {out_png}')
    if show:
        plt.show()
    plt.close(fig)
    return prof, eta2, imp
