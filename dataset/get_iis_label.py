import cv2
import cv2 as cv
import numpy as np
import os
import glob

from matplotlib import pyplot as plt


if __name__ == '__main__':
    # CLASS_NAMES = [
    #     'bottle', 'cable', 'capsule', 'carpet', 'grid', 'hazelnut', 'leather', 'metal_nut', 'pill', 'screw', 'tile',
    #     'toothbrush', 'transistor', 'wood', 'zipper'
    # ]
    CLASS_NAMES = ['carpet','grid','leather','tile','wood' ]
    CLASS_NAMES = [
        'bottle', 'cable', 'capsule', 'hazelnut', 'metal_nut', 'pill', 'screw',
        'toothbrush', 'transistor',  'zipper'
    ]
    CLASS_NAMES = ['KSDD2']
    label_source = '/home/hanxi/Downloads/ksdd2_zero_conv_plainvit_base448'
    for click_num in [3, 5]:
        # CLASS_NAMES = ['01','02','03']
        data_root = '../data/defect_512'
        # out_dir = 'out_data/mvtec_anomaly_detection'
        for classname in CLASS_NAMES:
            print(classname)
            # cur_classname_output_dir = os.path.join(out_dir, classname)
            for fold in ['train','test']:
                images = glob.glob(os.path.join(data_root,classname,fold,'ng','binary','*.png'))
                out_dir = os.path.join(data_root,classname,fold,'ng',f'click_{click_num}')
                os.makedirs(out_dir,exist_ok=True)
                for i in images:
                    # print(i)
                    if classname in['KSDD2']:
                        image_name = os.path.basename(i).split('_')[-2]
                        label_path = [*glob.glob(os.path.join(label_source, classname, 'test', 'ng',f'*{image_name}*c{click_num}.npy'))][0]
                        label = np.load(label_path)
                        gt = cv2.imread(i)
                        label = cv2.resize(label,(gt.shape[1],gt.shape[0]))
                    else:
                        label_path = os.path.join(label_source,classname,fold,'ng',os.path.basename(i).replace('pha.png',f'c{click_num}.npy'))
                        label = np.load(label_path)
                    label[label>0.49] = 1
                    label[label<=0.49] = 0

                    plt.subplot(2,1,1)
                    plt.imshow(cv2.imread(i))
                    plt.subplot(2,1,2)
                    plt.imshow(label)
                    plt.show()

                    # print('pause')
                    # cv.imwrite(images[i], out_image)
                    np.save(os.path.join(out_dir,os.path.basename(i).replace('_pha.png','')),label)

