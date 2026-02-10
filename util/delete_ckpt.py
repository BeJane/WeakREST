import os.path
from glob import glob

paths = [*glob('../work_dirs/multi_class_medical_pca0.95_pos0.15_l23_lr5e-5_ema_gt_50_10_swin_ws8_head32_depths4_alpha0.25_420*/*.pth')]
for p in paths:
    if '7000' in os.path.basename(p)  :
        continue
    print(p)
    os.remove(p)