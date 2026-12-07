import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


RUN = 'Y6_20000ps_5A' #set this up as arg later
run_dir = os.path.expanduser(f'~/MSci/runs/{RUN}') 

# Where the PNGs are saved: this Results_analysis folder (next to this script).
# The run name is put in front of each file name so different runs don't overwrite each other.
# To go back to saving them in the run folder instead (the original method), use:
#     out_dir = run_dir
# and drop the f'{RUN}_' prefix from the two out_png lines below if you want the old file names.
out_dir = os.path.dirname(os.path.abspath(__file__))

#read in the files

both  = pd.read_csv(os.path.join(run_dir, 'Ts_compare.csv'))
"""['init', 'fin', 'fin_lattice', 'dist',
            'Th_MOO_meV', 'Th_CP_meV', 'frac_diff_h',
            'Te_MOO_meV', 'Te_CP_meV', 'frac_diff_e',
            'time_ps']"""

feats = pd.read_csv(os.path.join(run_dir, 'Ts_features.csv'))
# columns: dist, centroid_dist, plane_angle, long_axis_angle, stack_dist, slip,
#          abs_d_x, d_x, d_y, twist, thick_A, thick_B

print(f"{len(both)} dimers in compare, {len(feats)} in features")

exclude = set()
flag    = {(116, 162, 0)} 
#need a way to read in the rules
#instead of listing dimers by hand, could also do so by creating a rule:
flag_rule = {
    'h': [lambda d: d['Th_CP_meV'].abs() > 150],   # one rule, still inside [ ]
    'e': [],                                       # no rules
}

def find_mask(df, carrier, ids_keep, flag, flag_rule):
    red_cross_set = ids_keep.isin(flag) #ie builds boolean column about which ids have been flagged
    meets_any_rule = pd.Series(False, index=df.index)   # start with nothing flagged
    for rule in flag_rule.get(carrier, []):
        meets_any_rule = meets_any_rule | rule(df)
        #|means or
    is_flagged = red_cross_set | meets_any_rule
    return is_flagged




#def format_plot_nocbar(data, outliers):

def format_plot_cbar(ax, data, cbar_dict, mask, title, min_T=0):
    cvals= cbar_dict["cvals"]
    norm = cbar_dict["norm"]
    label =cbar_dict["label"]
    x, y= data[0], data[1]

    plot_x, plot_y = x[~mask], y[~mask]
    cross_x, cross_y = x[mask], y[mask]
    num_outliers= len(cross_x)

    cvals=cvals[~mask]
    sc = ax.scatter(plot_x, plot_y, c=cvals, s=18, cmap='plasma', norm=norm)
    
    if num_outliers>0:
        ax.scatter(cross_x, cross_y, marker='x', c='red', s=45, lw=1.3, zorder=3,
                label=f'flagged ({num_outliers})')

    pos = pd.concat(data)
    lo, hi = min_T, pos.max() *1.1

    ax.plot([lo, hi], [lo, hi], 'k--', lw=0.8, label='y = x')

    ax.set(xlim=(lo, hi), ylim=(lo, hi),
            xlabel='|T| counterpoise (meV)', ylabel='|T| MOO (meV)',
            title=f"{title}  ( N = {len(x)})")
    
    ax.legend(loc='upper left', frameon=False)
    ax.figure.colorbar(sc, ax=ax, label=label,
                extend = 'both')

def plot_comparison(both, colour_feat='dist', min_T =0, min_dist = None, max_dist = None, exclude =None, flag = None, flag_rule=None, show=True):
    exclude   = exclude   or set()
    flag      = flag      or set()
    flag_rule = flag_rule or {}
    
    colour_label = {'dist': 'closest C–C distance (Å)', 'time_ps': 'time (ps)'}.get(colour_feat, colour_feat)

    ids = pd.Series(list(zip(both.init, both.fin, both.fin_lattice)), index=both.index)
    #array storing our dimer identifying values

    keep = ~ids.isin(exclude) #(~ means not, so keep gives a true/false column that False if we should exclude)
    if min_dist is not None: keep = keep & (both['dist'] >= min_dist)
    if max_dist is not None: keep = keep & (both['dist'] <= max_dist)

    #our filtering stage
    df = both[keep]
    ids_keep = ids[keep] #an array of the kept ids

    # one shared colour scale, built only from the kept points
    cvals = df[colour_feat]
    lo_pct, hi_pct = 5, 95          # ignore the lowest and highest 5% when setting colours
    vmin, vmax = np.percentile(cvals, [lo_pct, hi_pct])
    norm = plt.Normalize(vmin, vmax)

    cbar_dict = {"cvals" : cvals,
                 "norm" : norm,
                 "label" : colour_label
    }

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))

    for ax, carrier, title in zip(axes, ['h', 'e'], ['Holes', 'Electrons']):
        x = df[f'T{carrier}_CP_meV'].abs()
        y = df[f'T{carrier}_MOO_meV'].abs()

        is_flagged_mask = find_mask(df, carrier, ids_keep, flag, flag_rule)
        data=[x,y]

        format_plot_cbar(ax, data, cbar_dict, is_flagged_mask, title, min_T=min_T)

    fig.suptitle(RUN)
    fig.tight_layout()
    out_png = os.path.join(out_dir, f'{RUN}_Ts_compare.png')
    fig.savefig(out_png, dpi=150)
    print(f"Wrote {out_png}")
    if show:
        plt.show()
    plt.close(fig)


def feat_comparison(both, feats, features=None, groups=None, group_col='cluster', diff='frac',
                    use_log=False, min_T=10, min_dist=None, max_dist=None,
                    exclude=None, flag=None, flag_rule=None, tag='', mark=None, show=True):
    """CP-vs-MOO difference against each geometric feature.
    One figure per carrier (holes, electrons), one panel per feature.

    features  : list of feature names to plot, e.g. ['abs_d_x', 'd_y', 'stack_dist', 'twist'].
                None = every feature in Ts_features.csv (the old behaviour).
    groups    : optional DataFrame with columns init, fin, fin_lattice and group_col
                (e.g. your DBSCAN labels). Dots are then coloured by group; label -1
                (DBSCAN noise) is drawn as small grey dots. None = all dots one colour.
    diff      : 'frac' -> (|MOO| - |CP|) / |CP|   (the frac_diff_h / frac_diff_e columns)
                'abs'  -> |MOO| - |CP|  in meV
    tag       : text added to the PNG file name, so e.g. different eps values don't overwrite each other.
    mark      : set of (init, fin, fin_lattice) to highlight with a red star ON TOP of their usual dot,
                so they keep their cluster colour (unlike flag, which replaces the dot with a red x).
                e.g. mark={(116, 162, 0)}. Only shown if the dimer passes min_T / exclude."""
    exclude   = exclude   or set()
    flag      = flag      or set()
    flag_rule = flag_rule or {}
    mark      = mark      or set()

    id_cols = ['init', 'fin', 'fin_lattice']
    if features is None:
        features = [c for c in feats.columns if c not in id_cols]   # every feature in Ts_features.csv

    # both files have 'dist'; drop the features copy so the merge doesn't make dist_x / dist_y
    data = both.merge(feats.drop(columns='dist'), on=id_cols, how='inner')
    if groups is not None:
        # attach the group label to each dimer, matched on the dimer ids (not on row order)
        data = data.merge(groups[id_cols + [group_col]], on=id_cols, how='left')

    missing = [f for f in features if f not in data.columns]
    if missing:
        raise KeyError(f"not in the data: {missing}. Available: {list(data.columns)}")

    ids = pd.Series(list(zip(data.init, data.fin, data.fin_lattice)), index=data.index)
    #array storing our dimer identifying values

    keep = ~ids.isin(exclude) #(~ means not, so keep gives a true/false column that False if we should exclude)
    if min_dist is not None: keep = keep & (data['dist'] >= min_dist)
    if max_dist is not None: keep = keep & (data['dist'] <= max_dist)

    scale = 'log' if use_log else 'linear'

    # one fixed colour per group, the same in every panel and for both carriers
    if groups is not None:
        group_names = sorted(data[group_col].dropna().unique())
        real = [g for g in group_names if g != -1]
        cmap = plt.get_cmap('tab10' if len(real) <= 10 else 'tab20')
        colours = {g: cmap(i % cmap.N) for i, g in enumerate(real)}
        colours[-1] = 'lightgrey'                      # DBSCAN noise

    for carrier, title in zip(['h', 'e'], ['Holes', 'Electrons']):
        keep_c = keep
        # small |T| gives huge fractional differences, so cut on CP (taken as the more accurate method)
        if min_T is not None: keep_c = keep_c & (data[f'T{carrier}_CP_meV'].abs() >= min_T)

        df = data[keep_c]
        ids_keep = ids[keep_c] #an array of the kept ids

        # the flags depend only on the dimer, not the feature, so find them once per carrier
        is_flagged = find_mask(df, carrier, ids_keep, flag, flag_rule)
        is_marked = ids_keep.isin(mark)
        if diff == 'frac':
            y = df[f'frac_diff_{carrier}']
            ylabel = 'fractional difference'
        elif diff == 'abs':
            y = df[f'T{carrier}_MOO_meV'].abs() - df[f'T{carrier}_CP_meV'].abs()
            ylabel = '|T_MOO| - |T_CP| (meV)'
        else:
            raise ValueError("diff must be 'frac' or 'abs'")

        ncols = min(4, len(features))
        nrows = int(np.ceil(len(features) / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3.3 * nrows), squeeze=False)
        for ax in axes.flat[len(features):]:
            ax.set_visible(False)          # hide any empty panels
        for ax, feature in zip(axes.flat, features):
            x = df[feature]

            if groups is None:
                ax.scatter(x[~is_flagged], y[~is_flagged], marker='x', s=18)
            else:
                for g in group_names:
                    m = (df[group_col] == g) & ~is_flagged
                    if not m.any():
                        continue
                    noise = (g == -1)
                    ax.scatter(x[m], y[m], s=8 if noise else 18, color=colours[g],
                               zorder=1 if noise else 2,
                               label=f'noise ({m.sum()})' if noise else f'{g} ({m.sum()})')
            if is_flagged.any():
                ax.scatter(x[is_flagged], y[is_flagged], marker='x', c='red', s=45, lw=1.3, zorder=3,
                           label=f'flagged ({is_flagged.sum()})')
            if is_marked.any():
                ax.scatter(x[is_marked], y[is_marked], marker='*', s=260, facecolor='none',
                           edgecolor='red', lw=1.6, zorder=4,
                           label='marked: ' + ', '.join(f'{a}-{b}' for a, b, _ in ids_keep[is_marked]))

            ax.axhline(0, ls='--', c='k', lw=0.8)
            ax.set(xscale=scale, xlabel=feature, ylabel=ylabel)

        # one legend for the whole figure (taken from the first panel), outside the plots
        handles, labels = axes.flat[0].get_legend_handles_labels()
        if handles:
            fig.legend(handles, labels, loc='center right', frameon=False,
                       title=group_col if groups is not None else None)

        cut = f'|T_CP| >= {min_T} meV' if min_T is not None else 'no |T| cut'
        fig.suptitle(f'{RUN}, {title} (N = {len(df)}, {cut})' + (f', {tag}' if tag else '')
                     + '; > 0 means |T_MOO| > |T_CP|')
        fig.tight_layout(rect=(0, 0, 0.88 if handles else 1, 1))
        name = f'{RUN}_feature_comparison_{title}' + (f'_{diff}' if diff != 'frac' else '') + (f'_{tag}' if tag else '')
        out_png = os.path.join(out_dir, name + '.png')
        fig.savefig(out_png, dpi=150)
        print(f"Wrote {out_png}")
        if show:
            plt.show()
        plt.close(fig)


if __name__ == '__main__':
    # show=False: only save the PNGs. Opening plot windows crashed Python on the Mac (segfault after saving).
    plot_comparison(both, colour_feat='dist', exclude=exclude, flag=flag, flag_rule=flag_rule, show=False)
    feat_comparison(both, feats, use_log=False, min_T=10, exclude=exclude, flag=flag, flag_rule=flag_rule, show=False)
