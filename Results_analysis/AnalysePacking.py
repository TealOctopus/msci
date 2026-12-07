# -*- coding: utf-8 -*-
"""
Created on Wed Nov 11 14:14:34 202

@author: Lucy

Classifies the packing motif of every close dimer in one MD snapshot, by comparing
each dimer's 5x5 subunit-distance matrix (plus two angle measures) to reference dimers.

=========================== HOW THE DATA IS STORED ===========================
All distances are in Angstrom. All atom indices are 0-based (GROMACS number - 1).

INPUT FILES
-----------
.gro snapshot (GROMACS), e.g. Structures/Y6/Y6_300K_20000ps.gro
    line 1      title, e.g. "Y6film t= 20000.00000 step= 20000000"
    line 2      total number of atoms (Y6 box: 20196 = 108 molecules x 187 atoms)
    one line per atom:   "1Y6   C00   1   0.129   1.048   1.664"
                         residue number+name | atom name | atom number | x y z (nm)
                         (some GROMACS outputs, e.g. confout.gro, add vx vy vz after
                          x y z - prep.gro_to_atoms assumes they are NOT there)
    last line   box vectors (nm), GROMACS order:
                a_x b_y c_z a_y a_z b_x b_z c_x c_y   (triclinic box)
    Atoms of one molecule are consecutive and always in the same order, which is
    why fixed index lists (molecule_dict.py, the subunit lists below) work.

CheckDimerClassifier.xlsx, sheet 'RefDimers'  (only sheet read by this script)
    one column per reference motif: CT-CT, CC-TT, TT-S, TT-C, TT-W
    rows 0-24   that motif's averaged 5x5 subunit distance matrix, flattened row
                by row (row 0-4 = matrix row 0, etc.); reshape(5,5) rebuilds it
    row 25      that motif's average Amid dot product (see 'dot' below)
    The other sheets are Lucy's earlier classification results, not inputs.

YMethyl-OptGSRef-Vacuum.xyz
    read into ref_mol (X, Y, Z columns only) but not used anywhere in this script.

DATA BUILT IN THE SCRIPT  (pandas DataFrames: one row per atom unless stated)
-------------------------
df            prep.gro_to_atoms output: every atom in the box.
              columns  Mol (GROMACS residue number + 100, so Y6 is 101..208),
                       Symbol (element letter), weight (integer mass: H=1, C=12, ...),
                       X, Y, Z
molecules     prep.truncate_and_cap output: same columns, but each molecule cut down
              to its backbone with the side chains capped as CH3 (Y6: 85 atoms each).
              Index = atom number within the molecule (0..80 backbone, then the cap
              atoms), so it repeats for every molecule - use 'Mol' to tell them apart.
bigmolecules  prep.build_supercell output: 'molecules' copied into all 27 cells of a
              3x3x3 supercell. Extra column Lattice = 0 (original box) .. 26 (shifted
              images). One copy of one molecule = rows with a given (Mol, Lattice).
pairs /       prep.pair_finder output: ONE ROW PER DIMER, not per atom.
neighbours    columns  init (Mol of molecule 1, always in Lattice 0),
                       fin (Mol of molecule 2), fin_lattice (which image of molecule 2),
                       dist (closest C-C distance between the two, A)
              each dimer listed once, with init < fin. neighbours = those with dist < max_dist.
units         five lists of atom indices, splitting the backbone into subunits:
              A1 (end group), D1, Amid (central core), D2, A2 (other end group).
all_dist_mat  list, one 5x5 array per dimer: entry [j, k] = distance between the
              centre of mass of subunit j on molecule 1 and subunit k on molecule 2
              (order A1, D1, Amid, D2, A2).
all_Amid_dot  list, one number per dimer: cosine of the angle between a vector in each
              molecule's central core (from atom 7 towards the midpoint of atoms 1 and 2).
all_coplanar_dot  list, one number per dimer: cosine of the angle between the normals of
              the plane through atoms 1, 2, 7 in each molecule (|value| ~ 1 = parallel planes).
df (final)    reused name! After classification, df is the RESULTS table, one row per dimer:
              name ('Mol101Mol103'), label (best motif), score, runner_up, runner_up_score,
              ambiguous, then dist, dot, dot_coplanar added at the end.
===============================================================================
"""
import os
import sys
import numpy as np
import pandas as pd
from ase import io

#%% Locate the repo folders so imports work on both the Mac and CX3
try:
    _HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:
    _HERE = os.getcwd()
# _HERE is the folder this script sits in (MSci/Results_analysis).
# __file__ isn't defined when running cells interactively (e.g. Jupyter/VS Code),
# so in that case fall back to the current working directory.

_MSCI = os.path.abspath(os.path.join(_HERE, '..'))
# The MSci repo root. Built relative to this file, so it is the same on the Mac
# (~/Documents/Uni/Year 4/Project/MSci) and on CX3 (~/MSci) - no hard-coded paths.

for _p in (_HERE, os.path.join(_MSCI, 'common')):
    if _p not in sys.path:
        sys.path.insert(0, _p)
# Put this folder and MSci/common on Python's search path, so the imports below
# are found wherever the script is launched from.

from classify_packing_motifs import MotifClassifier, build_averaged_template
# Template-matching classifier for the packing motifs (same folder as this script).

from prep import gro_to_atoms, get_box_vectors
# From common/prep.py:
#   gro_to_atoms    - reads a .gro into a DataFrame (Mol, Symbol, weight, X, Y, Z), in Å.
#                     Uses the residue name in common/molecule_dict.py to pick out molecules.
#   get_box_vectors - reads the box (last line of the .gro) into a 3x3 matrix, in Å
#                     (rows = box vectors a, b, c).
# These replace the local copies Lucy had here; ele_to_num now lives inside prep.py too.

from prep import build_supercell, pair_finder, truncate_and_cap
# Also from common/prep.py - together these replace Lucy's gcrys.define_pairs_PBC:
#   build_supercell - copies the capped molecules into all 27 cells of a 3x3x3 supercell,
#                     labelling each copy with a 'Lattice' number (0 = original box).
#   pair_finder     - finds every (init, fin, fin_lattice) dimer whose closest C-C distance
#                     is within `limit` (KD-tree, so much faster than the old double loop).
#                     Each dimer appears once (init < fin); columns: init, fin, fin_lattice, dist.
#   truncate_and_cap - cuts every molecule down to its backbone and caps each side chain
#                     as CH3 (via prep.fix_hydrogens, which uses prep.arb_rotation). The atom indices it uses come from
#                     common/molecule_dict.py, so they match the CP and MOO pipeline.

#%% Functions not defined anywhere else in the repo, so kept here
# save_molecules_to_xyz removed: it wasn't used in this script, and
# write_monomer_xyz in common/gen_dimer_and_mols.py already writes one molecule
# per .xyz file (Symbol X Y Z, tab-separated, 7 d.p.).

def find_centre(atoms):
    return atoms['weight'].to_numpy() @ atoms[['X','Y','Z']].to_numpy() / atoms['weight'].sum()
# Mass-weighted centre (centre of mass) of a group of atoms, as a length-3 array.
# Uses the integer masses in the 'weight' column (H=1, C=12, ...), set by gro_to_atoms.
# Rewritten from archive/generate_crystal_rotations.py - same maths.

def calculate_dist_centres(atoms1, atoms2):
    return np.linalg.norm(find_centre(atoms1) - find_centre(atoms2))
# Distance (Å) between the centres of mass of two groups of atoms.
# Used by get_dist_subunits below to compare subunits of the two molecules in a dimer.
# Rewritten from archive/generate_crystal_rotations.py (the old abs() was redundant: a norm is never negative).

def get_lattice_vectors(cif_file):
    # Read CIF file for the unit cell
    crystal_data = io.read(cif_file)
    unit_cell = crystal_data.cell.cellpar()  # [a, b, c, alpha, beta, gamma]
    # Get the lattice vectors
    # Convert angles from degrees to radians
    unit_cell[3:] = np.deg2rad(unit_cell[3:])
    # Create a 3x3 matrix for the unit cell
    lattice_vectors = np.zeros((3, 3))
    lattice_vectors[0, :] = unit_cell[0] * np.array([1, 0, 0])  # a vector
    lattice_vectors[1, :] = unit_cell[1] * np.array([np.cos(unit_cell[5]), 
                                                     np.sin(unit_cell[5]), 
                                                     0])  # b vector
    lattice_vectors[2, :] = unit_cell[2] * np.array([np.cos(unit_cell[4]), 
                                                     np.sin(unit_cell[4]) * np.cos(unit_cell[3]), 
                                                     np.sin(unit_cell[4]) * np.sin(unit_cell[3])])  # c vector
    return lattice_vectors

def get_dist_subunits(unit1,unit2,atoms1,atoms2):
    dist_U1M1_U1M2 = calculate_dist_centres(atoms1.iloc[unit1], 
                                            atoms2.iloc[unit1])
    dist_U1M1_U2M2 = calculate_dist_centres(atoms1.iloc[unit1], 
                                            atoms2.iloc[unit2])
    dist_U2M1_U1M2 = calculate_dist_centres(atoms1.iloc[unit2], 
                                            atoms2.iloc[unit1])
    dist_U2M1_U2M2 = calculate_dist_centres(atoms1.iloc[unit2], 
                                            atoms2.iloc[unit2])
    return dist_U1M1_U1M2, dist_U1M1_U2M2, dist_U2M1_U1M2, dist_U2M1_U2M2

#%%
rng = np.random.default_rng()
t_ar = np.arange(20000,50001,600)
ref_mol = pd.read_csv('YMethyl-OptGSRef-Vacuum.xyz',
                      sep = '\s+', header = 0, 
                      dtype = float,
                      usecols = [1, 2, 3])
which = 'Y6'

max_dist = 4.0

# The side-chain trimming indices (backbone_stop, carbon_to_keep, atoms_pairs,
# ref_hydrogen, hydrogen_triples) now live only in common/molecule_dict.py.
# Y6 and L8BO are there; Y11 isn't yet - its values are in Lucy's original
# AnalysePacking.py (DimerClassificationForFreja.zip) if you ever need them.

A1 = [30,39,40,41,42,47,48,49,50,52,55,56,62,63,64,65,66]
D1 = [12,13,18,19,20,24,25,26]
Amid = [0,1,2,3,4,5,6,7,8]
D2 = [9,10,15,16,17,21,22,23] 
A2 = [28,35,36,37,38,43,44,45,46,51,53,54,57,58,59,60,61]
units = [A1,D1,Amid,D2,A2]

#%%
gen_ref_pairs = False
#NB: 54 of each type in Y6 crystal 
if gen_ref_pairs:
    ref_pairs = {}
    if which == 'Y6':
        #0=CT-CT
        ref_pairs[0] = [[101,103],[105,107],[141,143],[108,154],[152,198]]
        #1=CC-TT
        ref_pairs[1] = [[112,123],[178,201],[192,203],[103,128],[107,132]]
        #2=TT-S
        ref_pairs[2] = [[120,162],[108,150],[141,159],[105,123],[101,119]]
        #3=TT-C
        ref_pairs[3] = [[179,180],[107,108],[119,120],[103,104],[147,148]]
    elif which == 'L8BO':
        #0=TT-W
        ref_pairs[0] = [[135,144],[106,153],[103,112],[154,201],[231,240]]
else:
    ref_dist_mats = {}  
    ref_Amid_dots = {}
    data = pd.read_excel('CheckDimerClassifier.xlsx',
                         sheet_name = 'RefDimers')
    cols = data.columns
    for i,c in enumerate(cols):
        ref_Amid_dots[cols[i]] = data[cols[i]].iloc[-1]
        dist_mat = data[cols[i]].iloc[:25].to_numpy()
        ref_dist_mats[cols[i]]  = dist_mat.reshape(5,5)
        
#%%  
count = 0
for t in [t_ar[0]]:
    print(count)
    if gen_ref_pairs:
        file = "Z:\home\MD\em{}crystal\confout.gro".format(which)
    else:
        file = r"Z:\home\MD\HeatY6Crystal_v6\600Kto300K\confout_nopbc.gro"
        #file = r"Z:\home\MD\HeatL8BOCrystal_v3\600Kto300K\confout_nopbc.gro"
    #file = "Z:\home\MD\{0}Crystal_300K_grofiles\{0}_300K_{1}ps.gro".format(which,t)
    b_vectors = get_box_vectors(file)
    df = gro_to_atoms(file,which)
    molecules = truncate_and_cap(df, which)
    # Every molecule trimmed to its backbone with CH3-capped side chains
    # (replaces Lucy's loop over molecules, which did the same thing).

    bigmolecules = build_supercell(molecules, b_vectors)
    pairs = pair_finder(bigmolecules, limit=max_dist)
    # Replaces gcrys.define_pairs_PBC from the archive: build the 3x3x3 supercell,
    # then list the dimers within max_dist. Checked against the old function on a Y6
    # snapshot: same dimers, same order, same images (distances agree to 1e-6 Å).
    neighbours = pairs[pairs['dist'] < max_dist]  
    
#%%
    all_dist_mat = []
    all_Amid_dot = []
    all_coplanar_dot = []
    for i in range(len(neighbours)):
        dist_mat = np.zeros((len(units),len(units)))
        mol1 = neighbours.iloc[i]['init']
        mol2 = neighbours.iloc[i]['fin']
        fin_lattice = neighbours.iloc[i]['fin_lattice']
        atoms1 = bigmolecules[(bigmolecules['Mol']==mol1) & 
                              (bigmolecules['Lattice']==0)]
        atoms2 = bigmolecules[(bigmolecules['Mol']==mol2) & 
                              (bigmolecules['Lattice']==fin_lattice)]
        vec1a = atoms1[['X','Y','Z']].iloc[1] - atoms1[['X','Y','Z']].iloc[7]
        vec1b = atoms1[['X','Y','Z']].iloc[2] - atoms1[['X','Y','Z']].iloc[7]
        vec1 = ((vec1a + vec1b)/2).to_numpy()
        normal_vec1 = np.cross(vec1a,vec1b)/np.linalg.norm(np.cross(vec1a,vec1b))
        vec2a = atoms2[['X','Y','Z']].iloc[1] - atoms2[['X','Y','Z']].iloc[7]
        vec2b = atoms2[['X','Y','Z']].iloc[2] - atoms2[['X','Y','Z']].iloc[7]
        vec2 = ((vec2a + vec2b)/2).to_numpy()
        normal_vec2 = np.cross(vec2a,vec2b)/np.linalg.norm(np.cross(vec2a,vec2b))
        dot = np.dot(vec1,vec2)/(np.linalg.norm(vec1)*np.linalg.norm(vec2))
        dot_planar = np.dot(normal_vec1,normal_vec2)/(np.linalg.norm(normal_vec1)*np.linalg.norm(normal_vec2))
        for j in range(len(units)):
            for k in range(len(units)):
                dist_mat[j,j], dist_mat[j,k], dist_mat[k,j], dist_mat[k,k] = get_dist_subunits(units[j],units[k],atoms1,atoms2)       
        all_dist_mat.append(dist_mat)
        all_Amid_dot.append(dot)
        all_coplanar_dot.append(dot_planar)
        
#%%  
if which == 'Y6':
    npairs = 4 
elif which == 'L8BO':
    npairs = 1
minsep_std = np.zeros(npairs)   
    
if gen_ref_pairs:
    ref_dist_mats = {}  
    ref_Amid_dots = np.zeros(npairs)
    for i in range(npairs):
        print(i)
        nsamples = len(ref_pairs[i])
        temp_mat = []
        temp_dot = 0
        for j in range(nsamples):
            init = ref_pairs[i][j][0]
            fin = ref_pairs[i][j][1]
            arg = np.argwhere((neighbours['init']==init) & 
                              (neighbours['fin']==fin))[0][0]
            temp_mat.append(all_dist_mat[arg])
            temp_dot += all_Amid_dot[arg]
            #print(all_Amid_dot[arg])
        min_seps = [mat.flatten()[np.argmin(mat)] for mat in temp_mat]    
        minsep_std[i] = np.std(min_seps)
        av_mat, scores = build_averaged_template(temp_mat, verbose = False)
        ref_dist_mats[i] = av_mat
        ref_Amid_dots[i] = temp_dot/nsamples

#%%
names = ['Mol{}Mol{}'.format(neighbours.init.iloc[i],neighbours.fin.iloc[i]) 
                             for i in range(len(neighbours))]
#0=CT-CT
#1=CC-TT
#2=TT-S
#3=TT-C
#4=TT-W

#These settings work, keep up to score of 0.85
clf = MotifClassifier(ref_dist_mats,
                      dot_templates = ref_Amid_dots,
                      dot_weight = 0.3, dot_tol = 0.15,
                      scale_weight = 0.2, scale_length = 1,
                      scale_metric = 'mean')
# clf2 = MotifClassifier(ref_dist_mats,
#                       dot_templates = ref_Amid_dots,
#                       dot_weight = 0.3, dot_tol = 0.1)
df = clf.classify_batch(all_dist_mat, 
                        dot_products = all_Amid_dot, 
                        names=names)
# df2 = clf2.classify_batch(all_dist_mat, 
#                         dot_products = all_Amid_dot, 
#                         names=names)
seps = np.asarray(neighbours['dist'])
df['dist'] = seps
df['dot'] = all_Amid_dot
#drop pairs which have abs(dot_coplanar) < sqrt(3)/2 i.e., 30 degrees
#sqrt(3)/2 =0.866025...
df['dot_coplanar'] = all_coplanar_dot

         