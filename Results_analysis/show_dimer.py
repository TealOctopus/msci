"""
show_dimer.py  -  draw one dimer with the vectors behind its geometric features.

Usage (Mac, msci env; put this file in ~/MSci/Results_analysis/ next to gen_features.py):
    python ~/MSci/Results_analysis/show_dimer.py Y6_20000ps_5A 140 174 11
    python ~/MSci/Results_analysis/show_dimer.py Y6_20000ps_5A 157 170 0 --top     # look down A's normal
    python ~/MSci/Results_analysis/show_dimer.py Y6_20000ps_5A 140 174 11 --save   # also write a PNG

Draws, for molecules A (init) and B (fin, fin_lattice):
    atoms of A (blue) and B (orange), heavy atoms only - the same atoms the features use
    centroids c_A, c_B
    A's plane normal n_A and both long axes l_A, l_B
    d = c_B - c_A split into its stack part (along n_A) and its slip part (in A's plane)
and prints the feature values. The 3D window can be rotated with the mouse.

The geometry functions are imported from gen_features.py, so what you see is
exactly what went into Ts_features.csv.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_features import read_xyz, frame, orient_pair, geometry      # noqa: E402

BLUE, ORANGE, GREY = '#2b6cb0', '#dd6b20', '#4a5568'
GREEN, PURPLE, RED = '#2f855a', '#6b46c1', '#c53030'


def arrow(ax, start, vec, color, label, lw=2.5):
    """Draw vec from start; the label goes in the legend so it never covers atoms."""
    ax.quiver(*start, *vec, color=color, lw=lw, arrow_length_ratio=0.12, label=label)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run', help='run name, e.g. Y6_20000ps_5A')
    ap.add_argument('init', type=int)
    ap.add_argument('fin', type=int)
    ap.add_argument('fin_lattice', type=int)
    ap.add_argument('--top', action='store_true', help="view straight down A's normal (shows slip)")
    ap.add_argument('--side', action='store_true', help="view along A's long axis (shows stack)")
    ap.add_argument('--save', action='store_true', help='also save a PNG in the run folder')
    ap.add_argument('--run-dir', help='override ~/MSci/runs/<run>')
    a = ap.parse_args()

    run_dir = a.run_dir or os.path.expanduser(f'~/MSci/runs/{a.run}')
    folder = os.path.join(run_dir, 'MoleculesPBC')
    xyzA = read_xyz(os.path.join(folder, f'Mol{a.init}_Lattice0.xyz'))
    xyzB = read_xyz(os.path.join(folder, f'Mol{a.fin}_Lattice{a.fin_lattice}.xyz'))

    (cA, longA, midA, nA), (cB, longB, midB, nB) = orient_pair(frame(xyzA), frame(xyzB))
    g = geometry(run_dir, a.init, a.fin, a.fin_lattice)

    # dist is not computed here: take it from the features file if it exists
    dist = np.nan
    fpath = os.path.join(run_dir, 'Ts_features.csv')
    if os.path.exists(fpath):
        f = pd.read_csv(fpath)
        row = f[(f.init == a.init) & (f.fin == a.fin) & (f.fin_lattice == a.fin_lattice)]
        if len(row):
            dist = row['dist'].iloc[0]

    # d split into the part along n_A (stack) and the part in A's plane (slip)
    d = cB - cA
    nA_toB = nA                                      # orient_pair() already points n_A towards B
    stack_vec = np.dot(d, nA_toB) * nA_toB
    slip_vec = d - stack_vec

    print(f"Dimer Mol{a.init} - Mol{a.fin} (lattice {a.fin_lattice})")
    print(f"  dist            {dist:7.2f} A   closest C-C contact")
    for k, unit, note in [('centroid_dist', 'A', '|d|'),
                          ('stack_dist', 'A', "d along A's normal"),
                          ('slip', 'A', "d within A's plane"),
                          ('abs_d_x', 'A', "|d| along A's long axis"),
                          ('d_x', 'A', "d along A's x (signed)"),
                          ('d_y', 'A', "d along A's y (>0: B on A's convex side)"),
                          ('plane_angle', 'deg', 'between normals'),
                          ('long_axis_angle', 'deg', 'between long axes'),
                          ('twist', 'deg', "B's y relative to A's y, about A's up")]:
        print(f"  {k:<15} {g[k]:7.2f} {unit:<3} {note}")
    print(f"  check: stack^2 + slip^2 = {g['stack_dist']**2 + g['slip']**2:.2f}, "
          f"centroid_dist^2 = {g['centroid_dist']**2:.2f}")

    fig = plt.figure(figsize=(9, 8))
    ax = fig.add_subplot(projection='3d')
    ax.scatter(*xyzA.T, s=28, color=BLUE, alpha=0.55, depthshade=False, label=f'A: Mol{a.init} atoms')
    ax.scatter(*xyzB.T, s=28, color=ORANGE, alpha=0.55, depthshade=False,
               label=f'B: Mol{a.fin} (lattice {a.fin_lattice}) atoms')
    ax.scatter(*cA, s=90, color='k', marker='x')
    ax.scatter(*cB, s=90, color='k', marker='x')
    ax.text(*cA, '  $c_A$', fontsize=12)
    ax.text(*cB, '  $c_B$', fontsize=12)

    L = 6.0                                           # length to draw the unit axes (A)
    arrow(ax, cA, L * nA_toB, GREEN, "$n_A$ (A's plane normal)", lw=1.5)
    arrow(ax, cA - L * longA, 2 * L * longA, BLUE, r"$\ell_A$ (A's long axis)", lw=1.5)
    arrow(ax, cA, L * midA, RED, "$y_A$ (towards the middle of A: convex side)", lw=1.5)
    arrow(ax, cB - L * longB, 2 * L * longB, ORANGE, r"$\ell_B$ (B's long axis)", lw=1.5)
    arrow(ax, cA, d, GREY, '$d = c_B - c_A$', lw=1.5)
    arrow(ax, cA, stack_vec, GREEN, f"stack {g['stack_dist']:.2f} A", lw=3)
    arrow(ax, cA + stack_vec, slip_vec, PURPLE, f"slip {g['slip']:.2f} A", lw=3)

    # equal scaling on all three axes, otherwise angles look wrong
    pts = np.vstack([xyzA, xyzB])
    mid = (pts.max(0) + pts.min(0)) / 2
    half = (pts.max(0) - pts.min(0)).max() / 2 + 1
    ax.set_xlim(mid[0] - half, mid[0] + half)
    ax.set_ylim(mid[1] - half, mid[1] + half)
    ax.set_zlim(mid[2] - half, mid[2] + half)
    ax.set_box_aspect((1, 1, 1))
    ax.set_xlabel('x (A)'); ax.set_ylabel('y (A)'); ax.set_zlabel('z (A)')

    def look_along(v):
        """Set the camera to look along direction v."""
        v = v / np.linalg.norm(v)
        ax.view_init(elev=np.degrees(np.arcsin(v[2])), azim=np.degrees(np.arctan2(v[1], v[0])))

    if a.top:
        look_along(nA_toB)
    elif a.side:
        look_along(longA)

    ax.set_title(f"dist {dist:.2f} A | centroid {g['centroid_dist']:.1f} A | "
                 f"stack {g['stack_dist']:.2f} A | slip {g['slip']:.1f} A\n"
                 f"plane angle {g['plane_angle']:.1f}° | long-axis angle {g['long_axis_angle']:.1f}°",
                 fontsize=11)
    ax.legend(loc='upper left', fontsize=9)
    fig.tight_layout()

    if a.save:
        view = '_top' if a.top else '_side' if a.side else ''
        out = os.path.join(run_dir, f'dimer_{a.init}_{a.fin}_{a.fin_lattice}{view}.png')
        fig.savefig(out, dpi=150)
        print(f"Saved {out}")
    plt.show()


if __name__ == '__main__':
    main()
