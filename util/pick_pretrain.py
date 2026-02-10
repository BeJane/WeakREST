import json
import os
import shutil

import numpy as np
import pandas as pd
import sys
sys.path.append('../')


total_pro = []
data_root = '/media/wjq/F/Dataset/MVTEC/mvtec_anomaly_detection'

def get_path(single_dataset):


    path =f'../work_dirs/pretrain_prompt_lr5e-5_ema_gt_50_10_swin_depths4_222_exp1_{single_dataset}' \
            f'/pretrain_prompt_lr5e-5_ema_gt_50_10_swin_depths4_222_exp1_{single_dataset}' \
            f'_bilinear_metric.csv'
    if single_dataset == '03':
        return path.replace('512_512','384_512')
    if single_dataset == '02':
        return path.replace('0.15','0.03').replace('_fg','')
    return path
sets = ['carpet','grid','leather','tile','wood', 'bottle', 'cable', 'capsule','hazelnut', 'metal_nut','pill', 'screw',
        'toothbrush','transistor', 'zipper' ]
# sets = object_sets
sets =[ 'bottle', 'cable', 'capsule','hazelnut', 'metal_nut','pill', 'screw',
        'toothbrush','transistor', 'zipper']
# sets = ['01', '02', '03']
# sets = ['carpet','grid','leather','tile','wood' ]
# sets = ['KSDD2']
for single_dataset in sets:

    print(single_dataset)
    result = pd.read_csv(get_path(single_dataset))

    score = result['image_auroc']**-0.3*result['ap']
    iterations = result['iteration']

    shutil.copyfile(f'../work_dirs/pretrain_prompt_lr5e-5_ema_gt_50_10_swin_depths4_222_exp1_{single_dataset}/'
                    f'iter-{iterations[np.argmax(score[:10])]}.pth',
                    f'../work_dirs/pretrain_prompt_lr5e-5_ema_gt_50_10_swin_depths4_222_exp1_{single_dataset}/'
                    f'best-1000.pth'
                    )

    shutil.copyfile(f'../work_dirs/pretrain_prompt_lr5e-5_ema_gt_50_10_swin_depths4_222_exp1_{single_dataset}/'
                    f'iter-{iterations[np.argmax(score[10:20])]}.pth',
                    f'../work_dirs/pretrain_prompt_lr5e-5_ema_gt_50_10_swin_depths4_222_exp1_{single_dataset}/'
                    f'best-2000.pth'
                    )
    shutil.copyfile(f'../work_dirs/pretrain_prompt_lr5e-5_ema_gt_50_10_swin_depths4_222_exp1_{single_dataset}/'
                    f'iter-{iterations[np.argmax(score[20:30])]}.pth',
                    f'../work_dirs/pretrain_prompt_lr5e-5_ema_gt_50_10_swin_depths4_222_exp1_{single_dataset}/'
                    f'best-3000.pth'
                    )