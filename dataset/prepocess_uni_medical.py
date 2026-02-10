import glob
import math
# 合并所有操作

import cv2

import os
import numpy as np
import sympy

from tqdm import tqdm

import json

from dataset.config import exp_path
from dataset.generate_anomaly import generate_anomaly
from dataset.utils import get_new_img_size
from util.util import fix_seed

SEED = 0
ref_size = 256
root_dir = '/home/szcyxy-5/data/medical'
out_root_dir = '../data/defect_256/medical'

for single_dataset in sorted(os.listdir(root_dir)):
    fix_seed(SEED)

    if '.' in  single_dataset:continue
    out_dir = f'{out_root_dir}/{single_dataset}'

    input_size = (ref_size,ref_size)

    # if os.path.exists(out_dir):continue
    print(single_dataset)

    origin_paths = {}

    for dset in ['test','train']:
        for category in ['ok','ng','false_ng']:
            if dset == 'test' and category == 'false_ng':continue
            if dset == 'train' and category == 'ng': continue
            os.makedirs(os.path.join(out_dir, dset,category,'binary'),exist_ok=True)
            if category != 'false_ng':
                os.makedirs(os.path.join(out_dir, dset,category,'origin_gt'),exist_ok=True)

            if dset == 'train' :
                path_list = sorted(glob.glob(os.path.join(root_dir,single_dataset, 'train','good','*.png')))
                alpha_list = []

            if dset == 'test' and category == 'ok':
                path_list = sorted(glob.glob(os.path.join(root_dir, single_dataset, 'test', 'good', '*.png')))
                alpha_list = []
            if dset == 'test' and category == 'ng':
                path_list = sorted(glob.glob(os.path.join(root_dir, single_dataset, 'test', 'bad', '*.png')))
                alpha_list =sorted(glob.glob(os.path.join(root_dir, single_dataset, 'ground_truth', 'bad', '*.png')))
            fg_list = []  # path_info[single_dataset][dset][f'{category}_fg']
            image_id = 0
            for i, image_path in tqdm(enumerate(path_list)):
                image_name = image_path.split('/')[-3] + '_' +os.path.basename(image_path).split('.', 1)[0]
                # ref_path = ref_list[i]

                origin_img = cv2.imread(image_path)
                # print(root_dir,image_path,os.path.join('root_dir',image_path))
                if i < len(alpha_list):
                    pha_path = alpha_list[i]
                    # print(image_name,pha_path)
                    origin_pha= cv2.imread(pha_path)
                else:
                    origin_pha = np.zeros_like(origin_img)



                H,W = origin_img.shape[:2]
                # origin_ref = cv2.resize(origin_ref,(W,H),cv2.INTER_NEAREST)
                image_name = f'{dset}_{category}_{image_id}_' + image_name
                image_id += 1
                if input_size is None:
                    input_size = get_new_img_size(H,W,ref_size)
                with open(f'{out_dir}/input_size.txt','w') as f:
                    f.write(f'{input_size[1]},{input_size[0]}')
                crop_image = cv2.resize(origin_img,(input_size[0],input_size[-1]))
                # crop_median_image = cv2.resize(crop_median_image,(input_size[0],input_size[-1]),interpolation=cv2.INTER_NEAREST)
                crop_pha_image = cv2.resize(origin_pha,(input_size[0],input_size[-1]),interpolation=cv2.INTER_NEAREST)


                crop_pha_image = cv2.cvtColor(crop_pha_image, cv2.COLOR_BGR2GRAY)
                if dset == 'train' and category == 'false_ng':

                    while True:
                        crop_image_,m = generate_anomaly(img=crop_image,target_foreground_mask=np.ones_like(crop_pha_image))
                        crop_pha_image = np.uint8(m * 255)
                        if np.max(crop_pha_image) < 255:continue
                        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(crop_pha_image, connectivity=8,)
                        if  np.min(np.array(stats)[:,-1]) > 0:#input_size[0]*input_size[1]*0.005:

                            crop_image =crop_image_
                            break
                # ymin,ymax,xmin,xmax = 16,240,16,240
                # crop_image = crop_image[ymin:ymax, xmin:xmax]  # 裁剪图片

                # crop_pha_image = crop_pha_image[ymin:ymax, xmin:xmax]
                # crop_fg_image = crop_fg_image[ymin:ymax, xmin:xmax]

                crop_pha_image[crop_pha_image >= 127] = 255  # 去除噪声干扰
                crop_pha_image[crop_pha_image < 127] = 0

                # num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(crop_pha_image, connectivity=8)
                # if dset == 'test' and category == 'ng' and np.min(np.array(stats)[:,-1]) < input_size[0]*input_size[1]*0.005 :
                #     print(image_path)
                #     continue

                save_image_name = f'{image_name}.png'

                origin_paths[save_image_name] = image_path
                # save_median_image_name = f'{image_name}_median.png'
                # save_image_name = filter_file_name(save_image_name)
                cv2.imwrite(os.path.join(
                    out_dir,dset,category, save_image_name), crop_image)
                # cv2.imwrite(os.path.join(
                #     out_dir, dset,save_median_image_name), crop_median_image)
                save_pha_image_name = f'{image_name}_pha.png'
                if category != 'false_ng':
                    cv2.imwrite(os.path.join(
                        out_dir, dset, category, 'origin_gt', save_pha_image_name), origin_pha)
                # else:
                cv2.imwrite(os.path.join(
                    out_dir,  dset,category,'binary',save_pha_image_name), crop_pha_image)


    with open(os.path.join(out_dir,'origin_path.json'), 'w', encoding="utf-8") as f:
        json.dump(origin_paths, f, indent=4, ensure_ascii=False)