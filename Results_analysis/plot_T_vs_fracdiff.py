"""
plot_T_vs_fracdiff.py  -  fractional difference between MOO and CP against the size of T.

Usage (Mac, msci env, from this folder):
    python plot_T_vs_fracdiff.py

Reads  ~/MSci/runs/<RUN>/Ts_compare.csv
Saves  <RUN>_T_vs_fracdiff.png in this Results_analysis folder (no plot window).

One figure, 2 x 2 panels:
    rows    holes (h), electrons (e)
    columns |T_CP| on the x-axis, |T_MOO| on the x-axis
    y-axis  fractional difference (|T_MOO| - |T_CP|) / |T_CP|   (frac_diff_h / frac_diff_e)

Set up the same way as gen_graphs.py: same exclude / flag / flag_rule and the same
find_mask(), so flagged dimers show as red crosses here too.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


RUN = 'Y6_20000ps_5A' #set this up as arg later
run_dir = os.path.expanduser(f'~/MSci/runs/{RUN}')

# Where the PNG is saved: this Results_analysis folder (next to this script).
# The run name is put in front of the file name so different runs don't overwrite each other.
# To save it in the run folder instead, use:
#     out_dir = run_dir
out_dir = os.path.dirname(os.path.abspath(__file__))

#read in the files

both  = pd.read_csv(os.path.join(run_dir, 'Ts_compare.csv'))
"""['init', 'fin', 'fin_lattice', 'dist',
            'Th_MOO_meV', 'Th_CP_meV', 'frac_diff_h',
            'Te_MOO_meV', 'Te_CP_meV', 'frac_diff_e',
            't_ps']"""

print(f"{len(both)} dimers in compare")

# same as gen_graphs.py - keep the two in step if you change them
exclude = set()
flag    = {(116, 162, 0)}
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


def T_vs_fracdiff(both, log_x=True, symlog_y=True, min_T=None, min_dist=None, max_dist=None,
                  exclude=None, flag=None, flag_rule=None, show=True):
    """Fractional difference (|MOO| - |CP|) / |CP| against |T_CP| and against |T_MOO|.
    One figure: rows = holes, electrons; columns = |T_CP|, |T_MOO|.
    log_x:    |T| spans ~0.001 to ~200 meV, so a log x-axis is easier to read.
    symlog_y: frac diff is >= -1 but reaches ~350 when |T_CP| is tiny: linear between -1 and 1,
              logarithmic beyond, so the big values don't squash everything else.
    min_T:    e.g. 10 to drop dimers with |T_CP| < 10 meV (as in feat_comparison); None keeps all."""
    exclude   = exclude   or set()
    flag      = flag      or set()
    flag_rule = flag_rule or {}

    ids = pd.Series(list(zip(both.init, both.fin, both.fin_lattice)), index=both.index)
    #array storing our dimer identifying values

    keep = ~ids.isin(exclude) #(~ means not, so keep gives a true/false column that False if we should exclude)
    if min_dist is not None: keep = keep & (both['dist'] >= min_dist)
    if max_dist is not None: keep = keep & (both['dist'] <= max_dist)

    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharey='row')

    for row, (carrier, title) in enumerate(zip(['h', 'e'], ['Holes', 'Electrons'])):
        keep_c = keep
        # small |T| gives huge fractional differences, so optionally cut on CP (taken as the more accurate method)
        if min_T is not None: keep_c = keep_c & (both[f'T{carrier}_CP_meV'].abs() >= min_T)

        df = both[keep_c]
        ids_keep = ids[keep_c] #an array of the kept ids

        # the flags depend only on the dimer, not the axis, so find them once per carrier
        is_flagged = find_mask(df, carrier, ids_keep, flag, flag_rule)
        y = df[f'frac_diff_{carrier}']

        for col, method in enumerate(['CP', 'MOO']):
            ax = axes[row, col]
            x = df[f'T{carrier}_{method}_meV'].abs()

            ax.scatter(x[~is_flagged], y[~is_flagged], marker='x', s=18)
            if is_flagged.any():
                ax.scatter(x[is_flagged], y[is_flagged], marker='x', c='red', s=45, lw=1.3, zorder=3,
                           label=f'flagged ({is_flagged.sum()})')
                ax.legend(loc='upper left', frameon=False)

            ax.axhline(0, ls='--', c='k', lw=0.8)
            if log_x:
                ax.set_xscale('log')
            if symlog_y:
                ax.set_yscale('symlog', linthresh=1)
                ticks = [t for t in [-1, -0.5, 0, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500] if t <= y.max() * 1.5]
                ax.set_yticks(ticks, [f'{t:g}' for t in ticks])     # plain numbers, not 10^0 etc.
            ax.set(xlabel=f'|T_{method}| (meV)', title=f'{title}: against |T_{method}|  (N = {len(df)})')
            if col == 0:
                ax.set_ylabel('fractional difference\n(|T_MOO| − |T_CP|) / |T_CP|')

    cut = f'|T_CP| >= {min_T} meV' if min_T is not None else 'no |T| cut'
    fig.suptitle(f'{RUN} ({cut}); > 0 means |T_MOO| > |T_CP|')
    fig.tight_layout()
    out_png = os.path.join(out_dir, f'{RUN}_T_vs_fracdiff.png')
    fig.savefig(out_png, dpi=150)
    print(f"Wrote {out_png}")
    if show:
        plt.show()
    plt.close(fig)


if __name__ == '__main__':
    # show=False: only save the PNG. Opening plot windows crashed Python on the Mac (segfault after saving).
    T_vs_fracdiff(both, log_x=True, symlog_y=True, min_T=None,
                  exclude=exclude, flag=flag, flag_rule=flag_rule, show=False)
