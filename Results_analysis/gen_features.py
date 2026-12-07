"""
gen_features.py  -  geometric features for every dimer in one snapshot.

Usage (on CX3 or Mac, in the msci env):
    python ~/MSci/Results_analysis/gen_features.py Y6_20000ps_5A

Reads (all written by prepare_snapshot when the run was set up):
    init.file, fin.file, finlattice.file, dist.txt   the dimer list and closest C-C distance
    MoleculesPBC/Mol*_Lattice*.xyz                   monomer geometries

Output (in the run folder):
    Ts_features.csv   one row per dimer: init, fin, fin_lattice + features
                      (join to Ts_compare.csv on init, fin, fin_lattice)
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

# ---------- geometry: read a monomer and get its plane / long axis ----------

def read_xyz(path, heavy_only=True):
    xyz = pd.read_csv(path, sep=r'\s+', header=None, names=['El', 'X', 'Y', 'Z'])
    if heavy_only:
        xyz = xyz[xyz.El != 'H']        # capping H's would distort the plane fit
    return xyz[['X', 'Y', 'Z']].values


def frame(coords, return_spread=False, mid_frac=0.2):
    """Centroid and the molecule's own right-handed x, y, z axes from an SVD fit.

    The SVD rows vt are ordered by how spread out the atoms are along them:
      x = vt[0]  long axis (along the backbone)
      y = vt[1]  middle axis (in the plane, across the backbone)
      z = vt[2]  plane normal
    The SVD gives each axis only up to a sign, so the signs are fixed from the atoms:
      y points from the centroid towards the middle of the molecule: the mean
        position of the mid_frac (20%) of atoms nearest the centre along x.
        For a curved ('banana') molecule like Y6 this is the convex/outer side,
        because the centroid sits inside the curve.
      z = x cross y, so (x, y, z) is always right-handed.
    The sign of x is still the SVD's arbitrary choice (head/tail; flipping x also
    flips z). Until that is fixed, only use x and z through |.|.

    If return_spread=True, also returns the rms spread of the atoms along
    each axis in Å, [x, y, z] = s / sqrt(N)."""
    centroid = coords.mean(axis=0)
    r = coords - centroid
    _, s, vt = np.linalg.svd(r)
    x, y = vt[0], vt[1]
    along = np.abs(r @ x)                                # distance of each atom from the middle, along x
    middle = along <= np.quantile(along, mid_frac)       # the atoms nearest the middle
    if np.mean(r[middle] @ y) < 0:
        y = -y                          # y points from the centroid to the middle of the molecule
    z = np.cross(x, y)                  # right-handed; equals +/- vt[2]
    if return_spread:
        return centroid, x, y, z, s / np.sqrt(len(coords))
    return centroid, x, y, z

# frame() runs the SVD analysis: x = long axis, y = short (middle) axis, z = plane normal.
# The centroid is the average position of the atoms.

def angle(u, v):
    """Angle between two axes in degrees, 0-90. The sign of an axis from the
    SVD is arbitrary, so we use |u.v|."""
    return np.degrees(np.arccos(np.clip(abs(np.dot(u, v)), 0, 1)))


def orient_pair(A, B):
    """Fix the last sign ambiguity (x and z together) for both molecules of a dimer.
    A, B = (centroid, x, y, z) from frame(); y is already fixed by frame().

    Both molecules get the same 'up' direction, and A is the lower molecule:
      z_A is turned to point from A towards B (so B sits above A),
      z_B is turned to point the same way as z_A.
    Turning z round means also turning x round (a 180 degree rotation about y),
    so each frame stays right-handed and keeps its y.
    Which molecule is A (the base) is decided by the caller; this function only
    orients the two frames once that choice is made."""
    cA, xA, yA, zA = A
    cB, xB, yB, zB = B
    if np.dot(cB - cA, zA) < 0:
        xA, zA = -xA, -zA
    if np.dot(zB, zA) < 0:
        xB, zB = -xB, -zB
    return (cA, xA, yA, zA), (cB, xB, yB, zB)


def geometry(run_dir, init, fin, fin_lattice):
    folder = os.path.join(run_dir, 'MoleculesPBC')
    *fA, spreadA = frame(read_xyz(os.path.join(folder, f'Mol{init}_Lattice0.xyz')), return_spread=True)
    *fB, spreadB = frame(read_xyz(os.path.join(folder, f'Mol{fin}_Lattice{fin_lattice}.xyz')), return_spread=True)
    (cA, longA, midA, nA), (cB, longB, midB, nB) = orient_pair(fA, fB)
    d = cB - cA
    perp = abs(np.dot(d, nA))                     # = d_z, always >= 0 now (B is above A)
    return {
        'centroid_dist':   np.linalg.norm(d),
        'plane_angle':     angle(nA, nB),
        'long_axis_angle': angle(longA, longB),
        'stack_dist':      perp,
        'slip':            np.sqrt(max(np.dot(d, d) - perp**2, 0)),
        'abs_d_x':       abs(np.dot(d, longA)),   # Å, shift along A's backbone (= |d_x|)
        'd_x':             np.dot(d, longA),        # Å, signed shift along A's backbone, in A's
                                                    #   right-handed frame with z_A pointing to B
        'd_y':             np.dot(d, midA),         # Å, signed shift across A's backbone:
                                                    #   > 0 B on A's convex (outer) side
                                                    #   < 0 B on A's concave (inner) side
        'twist':           np.degrees(np.arctan2(np.dot(np.cross(midA, midB), nA),
                                                 np.dot(midA, midB))) % 360,
                                                    # deg, 0..360: rotation of B's y relative to A's y,
                                                    #   anticlockwise about A's up direction (seen from
                                                    #   above). 0 = both curve the same way, 180 =
                                                    #   curving opposite ways, ~115 / ~245 = crossed.
                                                    # Why 0..360 and not atan2's -180..180: twist is an
                                                    #   angle on a circle, so the scale has to be cut
                                                    #   somewhere. -180..180 cuts at 180, right through
                                                    #   the 'opposite ways' cluster, splitting it into
                                                    #   +179 and -179. 0..360 cuts at 0, where (in Y6
                                                    #   so far) there are no dimers. Check this holds
                                                    #   for new runs/molecules.
                                                    # For ML training, use cos(twist) and sin(twist)
                                                    #   as two inputs instead of the angle itself:
                                                    #   they change smoothly all the way round the
                                                    #   circle, so there is no cut anywhere (e.g.
                                                    #   359 and 1 degree become almost the same
                                                    #   point). In pandas:
                                                    #   rad = np.radians(feats['twist'])
                                                    #   feats['cos_twist'] = np.cos(rad)
                                                    #   feats['sin_twist'] = np.sin(rad)
        'thick_A':         spreadA[2],   # Å, rms out-of-plane spread of A
        'thick_B':         spreadB[2],   # Å, rms out-of-plane spread of B
        #spread[2] tells us if the molecule is bent
    }


def load_pairs(run_dir):
    path = os.path.join(run_dir, 'Ts_compare.csv')
    if not os.path.exists(path):
        sys.exit(f"Can't find {path} - run gen_comp_csv.py first")
    return pd.read_csv(path, usecols=['init', 'fin', 'fin_lattice', 'dist'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run', help='run name, e.g. Y6_20000ps_5A')
    a = ap.parse_args()

    run_dir = os.path.expanduser(f'~/MSci/runs/{a.run}')
    pairs = load_pairs(run_dir)

    rows = []
    for p in pairs.itertuples(index=False):
        try:
            g = geometry(run_dir, p.init, p.fin, p.fin_lattice)
        except FileNotFoundError as e:
            print(f"  skipping Mol{p.init} Mol{p.fin} Lattice{p.fin_lattice}: {e}")
            continue
        rows.append({'init': p.init, 'fin': p.fin, 'fin_lattice': p.fin_lattice,
                     'dist': p.dist, **g})

    feats = pd.DataFrame(rows).sort_values('dist')
    out_csv = os.path.join(run_dir, 'Ts_features.csv')
    feats.to_csv(out_csv, index=False, float_format='%.6f')
    print(f"Wrote {len(feats)} of {len(pairs)} dimers to {out_csv}")


if __name__ == '__main__':
    main()