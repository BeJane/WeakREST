import glob
import os.path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score

data_dir = '../data/defect_512/btad/02'
our_sir = '../work_dirs/concat_abs_square_pca0.95_glo64s4pca16w4_pos0.03_l123_lr5e-5_ema_gt_50_10_swin_ws8_head32_depths4_alpha0.25_222_exp1_02/prediction'
box2mask_dir = '/media/szcyxy/新加卷/BoxInstSeg/work_dirs/box2mask_r50_coco_ms_50e/02/results/iter_9700/box2mask_prediction'

our_preds = []
box2mask_preds = []
gts = []
our_path_list = sorted([*glob.glob(our_sir + '/*')])
for our_path in our_path_list:
    bsn = our_path.split('/')[-1]
    if not os.path.exists(box2mask_dir + '/' + bsn):continue


    box2mask_pred = np.load(os.path.join(box2mask_dir,bsn))
    box2mask_preds.append(np.max(box2mask_pred))
    our_pred = np.load(our_path)
    our_preds.append(np.max(our_pred))

    if 'ok' in bsn:
        gts.append(0)

        # plt.subplot(1,3,1)
        # plt.title(bsn)
        # img = cv2.imread(os.path.join(data_dir,'test','ok',bsn.replace('.npy','.png')))
        # plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        # plt.subplot(1,3,2)
        # plt.title(f'weakrest:{np.max(our_pred):.2f}')
        # plt.imshow(our_pred)
        # plt.subplot(1,3,3)
        # plt.title(f'box2mask:{np.max(box2mask_pred):.2f}')
        # plt.imshow(box2mask_pred)
        # plt.show()
    else:
        gts.append(1)

gts = np.array(gts)
our_preds = np.array(our_preds)
box2mask_preds = np.array(box2mask_preds)


print(np.min(our_preds[gts==1]),np.max(our_preds[gts==0]))
print(np.min(box2mask_preds[gts==1]),np.max(box2mask_preds[gts==0]))
gts = gts[box2mask_preds < 0.1]
our_preds = our_preds[box2mask_preds < 0.1]
box2mask_preds = box2mask_preds[box2mask_preds < 0.1]

# plt.subplot(1,3,1)
# plt.plot(np.arange(len(our_preds)),gts)
# plt.subplot(1,3,2)
# plt.hist( our_preds)
# plt.subplot(1,3,3)
# plt.plot(np.arange(len(our_preds)), box2mask_preds)

plt.title('box2mask')
plt.hist(box2mask_preds[gts==1],label='ng',bins=20)
plt.hist(box2mask_preds[gts==0],label='ok',alpha=0.5,bins=20)
plt.legend()
plt.show()

plt.title('weakrest')
plt.hist(our_preds[gts==1],label='ng',bins=20)
plt.hist(our_preds[gts==0],label='ok',alpha=0.5,bins=20)
plt.legend()
plt.show()
auc =roc_auc_score(gts, our_preds)
print(auc)
auc = roc_auc_score(gts, box2mask_preds)
print(auc)