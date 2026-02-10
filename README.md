# WeakREST (IEEE TIP)

The official PyTorch implementation of [Accurate Industrial Anomaly Detection and Localization using Weakly-Supervised Residual Transformers](https://ieeexplore.ieee.org/abstract/document/11372619). This repo is created by Jingqi Wu.


WeakREST is a unified framework for **unsupervised and weakly-supervised industrial anomaly detection and localization**, supporting block-level, bbox-level, and image-level supervision.

## Overview
![overview.png](assets/overview.png)

---

## [Annotation Tool](annotate_tool/ReadMe.md)

---

## Environment Setup

Install all required dependencies:

```bash
pip install -r requirements.txt
```

---

## Data Preparation

### Datasets

* **MVTec AD**
  [https://www.mvtec.com/company/research/datasets/mvtec-ad/](https://www.mvtec.com/company/research/datasets/mvtec-ad/)

* **Describable Textures Dataset (DTD)**
  [https://www.robots.ox.ac.uk/~vgg/data/dtd/](https://www.robots.ox.ac.uk/~vgg/data/dtd/)

After downloading:

1. Configure dataset paths in `dataset/config.py`
2. Preprocess the datasets:

```bash
python dataset/prepoccess.py
```

---

### Weak Annotation Generation

Convert pixel-level ground truth masks into weak annotations (bounding boxes / image-level labels):

```bash
cd dataset
python get_box.py
```


---

## Foreground Extraction

```bash
for item in 'hazelnut' 'transistor' 'toothbrush' 'capsule' 'zipper' 'cable' \
            'bottle' 'metal_nut' 'pill' 'screw'; do
  cd get_foreground
  python get_fg.py \
    --dataset $item \
    --kernel-size 15 \
    --gauss-sigma 15 \
    --local-layers layer2 \
    --target-embed-dimension 512 \
    --global-win 4 \
    --global-pca 16
  cd ..
done
```

---

## PosFAR Feature Construction

### Object Categories

```bash
for item in 'capsule' 'transistor' 'screw' 'hazelnut' 'cable' 'pill' \
            'bottle' 'metal_nut' 'zipper' 'toothbrush'; do
  cd PCA_win_global
  python get_PCR.py \
    --dataset $item \
    --patchcore-add-pos-embed True \
    --pca-com 0.95 \
    --min-global-nn 64 \
    --global-nn-strategy min \
    --local-layers layer1 layer2 layer3 \
    --bank-name pca0.95_minglo64_pos0.15 \
    --save-folder pca0.95_glo64s4pca16w4_pos0.15_l123_residual \
    --target-embed-dimension 1024 \
    --pos-weight 0.15 \
    --global-win 4 \
    --global-pca 16 \
    --global-resize_stride 4
  cd ..
done
```

### Texture Categories

```bash
for item in 'grid' 'wood' 'leather' 'tile' 'carpet'; do
  cd PCA_win_global
  python get_PCR.py \
    --dataset $item \
    --patchcore-add-pos-embed True \
    --pca-com 0.95 \
    --min-global-nn 64 \
    --global-nn-strategy min \
    --local-layers layer1 layer2 layer3 \
    --bank-name pca0.95_minglo64_pos0.03 \
    --save-folder pca0.95_glo64s4pca16w4_pos0.03_l123_residual \
    --target-embed-dimension 1024 \
    --pos-weight 0.03 \
    --global-win 4 \
    --global-pca 16 \
    --global-resize_stride 4
  cd ..
done
```

---

## Unsupervised Training & Evaluation

```shell

for item  in  'capsule'   'transistor'  'screw' 'hazelnut' 'cable'  'pill'  'bottle'  'metal_nut' 'zipper' 'toothbrush'; do
python  train.py --detection-model swin --data-root data/defect_512/mvtec --dataset $item --exp 1 \
--num-heads 32 --depths 4  --feature-channel 1024    --residual-method concat_abs_square  \
--feature-folder  pca0.95_glo64s4pca16w4_pos0.15_l123_residual   \
--window-size 8  --gt-thres1 0.5 --gt-thres2 0.1 --mode unsupervised --lr 5e-5 --ema-decay 0.999 \
--exp-name concat_abs_square_pca0.95_glo64s4pca16w4_pos0.15_l123_lr5e-5_ema_gt_50_10_swin_ws8_head32_depths4_alpha0.25_420 --batch-size-list 420 --focal-loss-alpha 0.25 \
 --num-steps 6000

python  test.py --detection-model swin --data-root data/defect_512/mvtec --dataset $item --exp 1  --num-heads 32 --depths 4 \
 --feature-channel 1024 --feature-folder  pca0.95_glo64s4pca16w4_pos0.15_l123_residual --gt-size 512 512 \
--window-size 8  --mode unsupervised  --gt-resize-mode bilinear  --residual-method concat_abs_square \
--exp-name concat_abs_square_pca0.95_glo64s4pca16w4_pos0.15_l123_lr5e-5_ema_gt_50_10_swin_ws8_head32_depths4_alpha0.25_420  --num-steps 6000 
done
for item  in   'grid'  'wood' 'leather' 'tile' 'carpet' ; do
python  train.py --detection-model swin --data-root data/defect_512/mvtec --dataset $item --exp 1 \
--num-heads 32 --depths 4  --feature-channel 1024    --residual-method concat_abs_square  \
--feature-folder  pca0.95_glo64s4pca16w4_pos0.03_l123_residual   \
--window-size 8  --gt-thres1 0.5 --gt-thres2 0.1 --mode unsupervised --lr 5e-5 --ema-decay 0.999 \
--exp-name concat_abs_square_pca0.95_glo64s4pca16w4_pos0.03_l123_lr5e-5_ema_gt_50_10_swin_ws8_head32_depths4_alpha0.25_420 --batch-size-list 420 --focal-loss-alpha 0.25 \
 --num-steps 6000
python  test.py --detection-model swin --data-root data/defect_512/mvtec --dataset $item --exp 1  --num-heads 32 --depths 4 \
 --feature-channel 1024 --feature-folder  pca0.95_glo64s4pca16w4_pos0.03_l123_residual --gt-size 512 512 \
--window-size 8  --mode unsupervised  --gt-resize-mode bilinear  --residual-method concat_abs_square \
--exp-name concat_abs_square_pca0.95_glo64s4pca16w4_pos0.03_l123_lr5e-5_ema_gt_50_10_swin_ws8_head32_depths4_alpha0.25_420  --num-steps 6000

done
```
- Inference with foreground
```shell
for item  in  'capsule'   'transistor'  'screw' 'hazelnut' 'cable'  'pill'  'bottle'  'metal_nut' 'zipper' 'toothbrush'; do
python  test.py --detection-model swin --data-root data/defect_512/mvtec --dataset $item --exp 1  --num-heads 32 --depths 4 \
 --feature-channel 1024 --feature-folder  pca0.95_glo64s4pca16w4_pos0.15_l123_residual --gt-size 512 512 \
--window-size 8  --mode unsupervised  --gt-resize-mode bilinear  --residual-method concat_abs_square --with-fg True --fg-knn 30 \
--exp-name concat_abs_square_pca0.95_glo64s4pca16w4_pos0.15_l123_lr5e-5_ema_gt_50_10_swin_ws8_head32_depths4_alpha0.25_420  --num-steps 6000 
done
```
- [Checkpoints](https://pan.baidu.com/s/1hhpgDtGNfly3VEg4f1PrrQ?pwd=su4g)

## Weakly-Supervised (Block)
```shell

```shell

for item  in  'capsule'   'transistor'  'screw' 'hazelnut' 'cable'  'pill'  'bottle'  'metal_nut' 'zipper' 'toothbrush'; do
  

python  train.py --detection-model swin --data-root data/defect_512/mvtec --dataset $item --exp 1 \
--num-heads 32 --depths 4  --feature-channel 1024    --residual-method concat_abs_square  \
--feature-folder  pca0.95_glo64s4pca16w4_pos0.15_l123_residual   \
--window-size 8  --gt-thres1 0.5 --gt-thres2 0.1 --mode supervised --lr 5e-5 --ema-decay 0.999 \
--exp-name concat_abs_square_pca0.95_glo64s4pca16w4_pos0.15_l123_lr5e-5_ema_gt_50_10_swin_ws8_head32_depths4_alpha0.25_222 --batch-size-list 222 --focal-loss-alpha 0.25 \
 --num-steps 6000


python  test.py --detection-model swin --data-root data/defect_512/mvtec --dataset $item --exp 1  --num-heads 32 --depths 4 \
 --feature-channel 1024 --feature-folder  pca0.95_glo64s4pca16w4_pos0.15_l123_residual --gt-size 512 512 \
--window-size 8  --mode supervised  --gt-resize-mode bilinear  --residual-method concat_abs_square --with-fg True --fg-knn 30 \
--exp-name concat_abs_square_pca0.95_glo64s4pca16w4_pos0.15_l123_lr5e-5_ema_gt_50_10_swin_ws8_head32_depths4_alpha0.25_222  --num-steps 6000
done

for item  in   'grid'  'wood' 'leather' 'tile' 'carpet' ; do
  
python  train.py --detection-model swin --data-root data/defect_512/mvtec --dataset $item --exp 1 \
--num-heads 32 --depths 4  --feature-channel 1024    --residual-method concat_abs_square  \
--feature-folder  pca0.95_glo64s4pca16w4_pos0.03_l123_residual   \
--window-size 8  --gt-thres1 0.5 --gt-thres2 0.1 --mode supervised --lr 5e-5 --ema-decay 0.999 \
--exp-name concat_abs_square_pca0.95_glo64s4pca16w4_pos0.03_l123_lr5e-5_ema_gt_50_10_swin_ws8_head32_depths4_alpha0.25_222 --batch-size-list 222 --focal-loss-alpha 0.25 \
 --num-steps 5000
python  test.py --detection-model swin --data-root data/defect_512/mvtec --dataset $item --exp 1  --num-heads 32 --depths 4 \
 --feature-channel 1024 --feature-folder  pca0.95_glo64s4pca16w4_pos0.03_l123_residual --gt-size 512 512 \
--window-size 8  --mode supervised  --gt-resize-mode bilinear  --residual-method concat_abs_square \
--exp-name concat_abs_square_pca0.95_glo64s4pca16w4_pos0.03_l123_lr5e-5_ema_gt_50_10_swin_ws8_head32_depths4_alpha0.25_222  --num-steps 5000

done
```


## Weakly-Supervised (RBBox/BBox/Image)
```shell
for label in 'rbbox' 'hbbox' 'image_level' ; do
for item  in  'grid'  'wood' 'leather' 'tile' 'carpet'; do
python train.py --detection-model swin --data-root data/defect_512/mvtec --dataset $item --exp 1 --num-heads 32 --depths 4 \
--feature-channel 1024 --feature-folder pca0.95_glo64s4pca16w4_pos0.03_l123_residual  \
--window-size 8  --mode supervised --mask-ratio 0.25   --residual-method concat_abs_square \
--gt-thres1 0.5 --gt-thres2 0.1 --semi-pos-thres 1.1 --semi-neg-thres 0.5 --lambda-u 5 --lr 5e-5 \
--exp-name ablaRandomNN_concat_abs_square_lr5e-5_${label}_prenoaug_pca0.95_glo64s4pca16w4_pos0.03_l123_lambdau5_gt110_50_50_10_fl_alpha0.25_ualpha0.75_221 --batch-size-list 221 \
--semi-loss focal_loss --k 3 --normal-var 0.2 --semi-label-folder $label \
--mixup-ratio 0.5 --p 1 --semi True --aug True --semi-label True --ema-decay 0.999 \
--pretrained-path work_dirs/concat_abs_square_pca0.95_glo64s4pca16w4_pos0.03_l123_lr5e-5_ema_gt_50_10_swin_ws8_head32_depths4_alpha0.25_420_exp1_$item/iter-4600.pth \
--focal-loss-alpha 0.25 --num-steps 2000
sleep 23
python test.py --detection-model swin --data-root data/defect_512/mvtec --dataset $item --exp 1 --num-heads 32 --depths 4 \
--feature-channel 1024 --feature-folder pca0.95_glo64s4pca16w4_pos0.03_l123_residual --gt-size 512 512 \
--window-size 8  --mode supervised --gt-resize-mode bilinear   --residual-method concat_abs_square \
--exp-name ablaRandomNN_concat_abs_square_lr5e-5_${label}_prenoaug_pca0.95_glo64s4pca16w4_pos0.03_l123_lambdau5_gt110_50_50_10_fl_alpha0.25_ualpha0.75_221  --num-steps 2000
done
for item  in  'transistor'  'screw' 'hazelnut'  'capsule'  'cable'  'pill'  'bottle'  'metal_nut' 'zipper' 'toothbrush'; do
python train.py --detection-model swin --data-root data/defect_512/mvtec --dataset $item --exp 1 --num-heads 32 --depths 4 \
--feature-channel 1024 --feature-folder pca0.95_glo64s4pca16w4_pos0.15_l123_residual  \
--window-size 8  --mode supervised --mask-ratio 0.25   --residual-method concat_abs_square \
--gt-thres1 0.5 --gt-thres2 0.1 --semi-pos-thres 1.1 --semi-neg-thres 0.5 --lambda-u 5 --lr 5e-5 \
--exp-name ablaRandomNN_concat_abs_square_lr5e-5_${label}_prenoaug_pca0.95_glo64s4pca16w4_pos0.15_l123_lambdau5_gt110_50_50_10_fl_alpha0.25_ualpha0.75_221 --batch-size-list 221 \
--semi-loss focal_loss --k 3 --normal-var 0.2  --semi-label-folder $label \
--mixup-ratio 0.5 --p 1 --semi True --aug True --semi-label True --ema-decay 0.999 \
--pretrained-path work_dirs/concat_abs_square_pca0.95_glo64s4pca16w4_pos0.15_l123_lr5e-5_ema_gt_50_10_swin_ws8_head32_depths4_alpha0.25_420_exp1_$item/iter-6000.pth \
--focal-loss-alpha 0.25 --num-steps 2000

python  test.py --detection-model swin --data-root data/defect_512/mvtec --dataset $item --exp 1  --num-heads 32 --depths 4 \
 --feature-channel 1024 --feature-folder pca0.95_glo64s4pca16w4_pos0.15_l123_residual --gt-size 512 512 \
--window-size 8  --mode supervised  --gt-resize-mode bilinear --with-fg True --fg-knn 30  --residual-method concat_abs_square  \
--exp-name ablaRandomNN_concat_abs_square_lr5e-5_${label}_prenoaug_pca0.95_glo64s4pca16w4_pos0.15_l123_lambdau5_gt110_50_50_10_fl_alpha0.25_ualpha0.75_221 --num-steps 2000
done
done
```




## Acknowledgements
We sincerely appreciate [PatchCore](https://github.com/amazon-science/patchcore-inspection) and [DRAEM](https://github.com/VitjanZ/DRAEM) for providing open-source implementations that greatly facilitated our research.

## Citation

If you find this work useful, please cite:

```bibtex
@article{li2026accurate,
  title={Accurate Industrial Anomaly Detection and Localization using Weakly-Supervised Residual Transformers},
  author={Li, Hanxi and Wu, Jingqi and Liu, Deyin and Wu, Lin Yuanbo and Chen, Hao and Shen, Chunhua},
  journal={IEEE Transactions on Image Processing},
  year={2026},
  publisher={IEEE}
}
```


