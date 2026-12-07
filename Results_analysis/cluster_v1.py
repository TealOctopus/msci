#%%
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy as sp
import sklearn as sk
import matplotlib.cm as cm
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN
from gen_graphs import feat_comparison, both, feats
#%%

RUN = 'Y6_20000ps_5A'
run_dir = os.path.expanduser(f'~/MSci/runs/{RUN}')

both  = pd.read_csv(os.path.join(run_dir, 'Ts_compare.csv'))
feats = pd.read_csv(os.path.join(run_dir, 'Ts_features.csv'))


print(f"{len(both)} dimers in compare, {len(feats)} in features")
feature_cols = [c for c in feats.columns]
print (feature_cols)

data = both.merge(feats.drop(columns='dist'), on=['init', 'fin', 'fin_lattice'], how='inner')
full_feats=['init', 'fin', 'fin_lattice', 'dist', 'centroid_dist', 'plane_angle', 'long_axis_angle', 'stack_dist', 
 'slip', 'abs_d_x', 'd_x', 'd_y', 'twist', 'thick_A', 'thick_B']



#%%
data['T_diff_h'] = data['Th_MOO_meV'] - data['Th_CP_meV']
data['T_diff_e'] = data['Te_MOO_meV'] - data['Te_CP_meV']
scale_cols= ['T_diff_h', 'Th_CP_meV', 'abs_d_x', 'd_y', 'stack_dist']
#scale_cols= ['T_diff_h', 'T_diff_e', 'Th_CP_meV', 'Te_CP_meV', 'abs_d_x', 'd_y', 'stack_dist']
cf_df = data[['T_diff_h', 'Th_CP_meV', 'abs_d_x', 'd_y', 'stack_dist']].copy()
#cf_df = data[['T_diff_h', 'T_diff_e', 'Th_CP_meV','Te_CP_meV','abs_d_x', 'd_y', 'stack_dist']].copy()
scaler = StandardScaler()
cf_df[scale_cols] = scaler.fit_transform(cf_df[scale_cols])
cf_df['cos_twist'] = np.cos(np.radians(data['twist']))
#%%
def save_labels(data, col, path):
    new = data[id_cols + [col]]
    if os.path.exists(path):
        old = pd.read_csv(path)
        old = old.drop(columns=col, errors='ignore')    # re-running a combo replaces its column
        out = old.merge(new, on=id_cols, how='outer')   # matched on dimer ids, not row order
    else:
        out = new
    out.to_csv(path, index=False)
    print(f'saved {col} to {path}')

clusters_path = os.path.expanduser('~/MSci/runs/Y6_20000ps_5A/clusters.csv')

id_cols = ['init', 'fin', 'fin_lattice']

#%%
for i in range(0, 4):
    eps = round(0.88 + i*0.01, 2)
    min_samples = 12
    col = f'eps{eps}_ms{min_samples}'          # e.g. 'eps0.7_ms10'
    data[col] = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(cf_df)
    save_labels(data, col, clusters_path)
    clusters = pd.read_csv(clusters_path)
    feat_comparison(both, feats, features=['abs_d_x', 'd_y', 'stack_dist', 'twist'],
                groups=clusters, group_col=f'eps{eps}_ms{min_samples}', tag=f'eps{eps}_ms{min_samples}', show=True)








#%%



#
# %%
print(data[['Th_MOO_meV', col]])
# %%
print(cf_df.columns)
print(cf_df.describe())
# %%
