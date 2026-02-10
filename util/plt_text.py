import os
import pickle

import numpy as np
from matplotlib import pyplot as plt
from sklearn.decomposition import PCA

dir='/media/szcycy/E/adclick/data/defect_512/mvtec_text'
save_dir= '../work_dirs/vi_text'
os.makedirs(save_dir, exist_ok=True)
categories = ['carpet','grid','leather','tile','wood', 'bottle', 'cable', 'capsule','hazelnut', 'metal_nut','pill', 'screw',
        'toothbrush','transistor', 'zipper' ]
texture = ['false_ng', 'cut', 'color', 'hole', 'metal_contamination', 'thread', 'glue', 'fold', 'poke', 'crack', 'glue_strip',
           'gray_stroke', 'oil', 'rough', 'combined', 'liquid', 'scratch', 'broken_large', 'broken_small', 'contamination',
           'bent_wire',  'cut_inner_insulation', 'cut_outer_insulation',  'poke_insulation', 'print',
           'scratch_head', 'scratch_neck', 'thread_side', 'thread_top', 'defective','broken_teeth',
           'fabric_border', 'fabric_interior', 'split_teeth', 'squeezed_teeth']
structure = ['bent','broken','cable_swap','missing_cable','missing_wire', 'faulty_imprint',  'squeeze',
             'flip', 'pill_type', 'manipulated_front', 'bent_lead', 'cut_lead', 'misplaced',  'damaged_case']

all_embeddings = []

for c in categories:
    path = os.path.join(dir,f'{c}_classifier.pkl')
    with open(path, 'rb') as f:
        prompt = pickle.load(f)
        all_embeddings.append(prompt['all_embedding'])
all_embeddings = np.vstack(all_embeddings)
print(all_embeddings.shape)
pca = PCA(n_components=2)
pca.fit(all_embeddings)
for c in categories:
    path = os.path.join(dir,f'{c}_classifier.pkl')
    with open(path, 'rb') as f:
        prompt = pickle.load(f)
        for k,v in prompt.items():
            if k in ['all_embedding']:continue
            k = k.replace('_embedding','')
            v = pca.transform(v)
            if c in ['carpet','grid','leather','tile','wood']:
                plt.scatter(v[:,0],v[:,1],color='red')
            else:

                plt.scatter(v[:,0],v[:,1],color='blue')
    plt.savefig(os.path.join(save_dir,f'{c}_classifier.png'))
    plt.close()
#
# plt.savefig(os.path.join(save_dir,'pca.png'))