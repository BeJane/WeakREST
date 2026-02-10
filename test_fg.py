# 参数设定
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from sklearn import metrics

from torch.utils.data import RandomSampler, SequentialSampler, DataLoader
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from tqdm import tqdm

from model.feature_detector import Swin_detector, Unet_detector, Vit_detector, Destseg_detector
from model.images import LabeledImagesDataset, SampleDataset
import logging

from model.patchcore.metrics import compute_ap_torch, compute_pixel_auc_torch, compute_image_auc_torch, \
    compute_pro_torch, compute_pro_original_mvtec
from util.predict import predict_with_coreset_fg
from util.save_code import save_dependencies_files

from util.util import fix_seed, predict, predict_with_fg, weights_init
from adeval import EvalAccumulatorCuda
"""
for item in 'pill'  'screw' 'cable'  'transistor' 'capsule'  'hazelnut'  'bottle'  'metal_nut' 'zipper' 'toothbrush' ; do

python  test_fg.py --detection-model swin --data-root data/defect_512/mvtec --dataset $item --exp 1  --num-heads 32 --depths 4 \
 --feature-channel 1024 --feature-folder  pca0.95_minglo64_pos0.1_l123_residual --gt-size 512 512 \
--window-size 8  --mode unsupervised  --gt-resize-mode bilinear --with-fg True --fg-knn 30 \
--exp-name abla_pca0.95_minglo64_pos0.1_l123_lr5e-5_ema_gt_50_8_swin_ws8_head32_depths4_alpha0.25_420  --num-steps 2700 --eval-step 2700
done
"""
# os.system("set PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:32")
parser = argparse.ArgumentParser()
parser.add_argument('--data-root', type=str, default='data/defect/mvtec')
parser.add_argument('--dataset', type=str, default='bottle')
# parser.add_argument('--patchcore-patchsize', type=int,default=3)
parser.add_argument('--exp', type=int, default=1)
parser.add_argument('--batch-size', type=int, default=1)
parser.add_argument('--exp-name', type=str, default='tmp')
parser.add_argument('--detection-model', type=str, default='swin', choices=['vit', 'swin', 'unet', 'destseg'])
parser.add_argument('--feature-channel', type=int, default=1024)
parser.add_argument('--slide_window', type=int, default=None)
parser.add_argument('--slide_stride', type=int, default=None)
parser.add_argument('--num-heads', type=int, default=32)
parser.add_argument('--depths', type=int, default=4)
parser.add_argument('--num-classes', type=int, default=2)
parser.add_argument('--window-size', type=int, default=4)
parser.add_argument('--num-steps', type=int, default=2000)
parser.add_argument('--eval-step', type=int, default=100)
parser.add_argument('--n-anomaly', type=int, default=10)
parser.add_argument('--feature-folder', nargs='+', type=str)
# parser.add_argument('--gt-size', nargs='+', type=int, default=[512, 512])
parser.add_argument('--gt-resize-mode', type=str)
# parser.add_argument('--aug-feature-folder',type=str)
parser.add_argument('--mode', type=str, default='unsupervised')
parser.add_argument('--gaussian', type=int, default=1)

parser.add_argument('--with-fg', type=bool, default=False)
parser.add_argument('--fg-dir', type=str,
                    default='work_dirs/coreset_boundary_fg_mvtec')
parser.add_argument('--fg-knn', type=int, default=10)
parser.add_argument('--residual-method', type=str, default='square')

parser.add_argument('--image-cls',type=str,default=None)
parser.add_argument('--vi', type=bool, default=False)
parser.add_argument('--unify',type=bool,default=False)
parser.add_argument('--only-image-auc',action='store_true')
args = parser.parse_args()

seed = args.exp - 1
fix_seed(seed)

print(args)

exp_name = f'{args.exp_name}_exp{args.exp}'

for single_dataset in [args.dataset]:
    data_dir = f'{args.data_root}/{single_dataset}'
    work_dir = f'work_dirs/{exp_name}_{single_dataset}'

    save_dependencies_files(os.path.join(work_dir, os.path.join(sys.argv[0])), args)

    logging.basicConfig(filename=f'{work_dir}/log.log', level=logging.INFO)
    with open(f'{data_dir}/input_size.txt', 'r') as f:
        h, w = [int(c) for c in f.readline().split(',')]
        image_size = (3, h, w)
    if args.gt_resize_mode == 'nearest':
        transform_mask = transforms.Compose([
            transforms.Resize((h,w), interpolation=InterpolationMode.NEAREST),
            transforms.ToTensor()])

    if args.gt_resize_mode == 'bilinear':
        transform_mask = transforms.Compose([
            transforms.Resize((h,w), interpolation=InterpolationMode.BILINEAR),
            transforms.ToTensor()])


    train_ng_set = SampleDataset(f'{data_dir}/*/ng', feature_folder=args.feature_folder, mask_transforms=transform_mask,
                                 label=1, seed=seed, split='train', num_anomaly=args.n_anomaly)

    testset = SampleDataset(f'{data_dir}/*/ng', feature_folder=args.feature_folder, mask_transforms=transform_mask,
                            label=1, seed=seed, split='test', num_anomaly=args.n_anomaly)
    testset += LabeledImagesDataset(f'{data_dir}/test/ok', feature_folder=args.feature_folder,
                                    mask_transforms=transform_mask, label=0)

    if args.mode == 'unsupervised':
        print('Unsupervised!')
        testset += train_ng_set

    print(len(testset))

    test_sampler = SequentialSampler(testset)

    test_loader = DataLoader(testset,
                             sampler=test_sampler,
                             batch_size=args.batch_size)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    if args.detection_model == 'swin':
        model = Swin_detector(image_size, stride=8, patch_size=(1, 1), residual_method=args.residual_method,
                              slide_window=args.slide_window, slide_stride=args.slide_stride,
                              in_chans=args.feature_channel,
                              num_classes=args.num_classes, embed_dim=1024, window_size=args.window_size,
                              depths=[args.depths],
                              num_heads=[args.num_heads], image_cls=args.image_cls)


    elif args.detection_model == 'vit':

        model = Vit_detector(image_size, stride=8, patch_size=(1, 1), residual_method=args.residual_method,
                             slide_window=args.slide_window, slide_stride=args.slide_stride,
                             in_chans=args.feature_channel,

                             num_classes=2, embed_dim=1024, depths=args.depths, num_heads=args.num_heads)

    elif args.detection_model == 'unet':
        model = Unet_detector(image_size, stride=8, patch_size=(1, 1), residual_method=args.residual_method,
                              slide_window=args.slide_window, slide_stride=args.slide_stride,
                              in_chans=args.feature_channel,
                              num_classes=2, embed_dim=64)
        model.vit.apply(weights_init)

    elif args.detection_model == 'destseg':
        model = Destseg_detector(image_size, stride=8, patch_size=(1, 1), residual_method=args.residual_method,
                                 slide_window=args.slide_window, slide_stride=args.slide_stride,
                                 in_chans=args.feature_channel,
                                 num_classes=2)

    if args.with_fg:
        f = open(
            f'{work_dir}/{os.path.basename(work_dir)}_{args.eval_step}_{args.gt_resize_mode}_fg_metric.csv',
            'w', encoding='utf-8')
    else:
        f = open(
            f'{work_dir}/{os.path.basename(work_dir)}_{args.eval_step}_{args.gt_resize_mode}_metric.csv',
            'w', encoding='utf-8')

    f.write(
        'iteration,ap,pixel_auroc,pro,image_auroc,test_underkill,test_overkill,train_underkill,train_overkill,image_auroc1\n')
    # outputsize = (h // model.out_stride, w // model.out_stride)
    for iter in range(args.eval_step, args.num_steps + args.eval_step, args.eval_step):
        if args.unify:
            checkpoint = torch.load(f'{work_dir.replace(args.dataset,"unify")}/iter-{iter}.pth', map_location='cpu')

        else:
            checkpoint = torch.load(f'{work_dir}/iter-{iter}.pth', map_location='cpu')

        msg = model.vit.load_state_dict(checkpoint, strict=False)

        print(msg)
        model.to(device)

        model.eval()
        ###################
        if args.dataset in ['carpet', 'grid', 'leather', 'tile', 'wood', '02']: args.with_fg = False
        if args.with_fg:
            # origin_path = f'{data_dir}/origin_path.json'
            # with open(origin_path, 'r', encoding='utf-8') as f1:
            #     path_info = json.load(f1)
            knn_info_path = f'{args.fg_dir}/{args.dataset}/global.json'
            with open(knn_info_path, 'r', encoding='utf-8') as f2:
                knn_info = json.load(f2)
            test_segs, test_gts, test_scores, test_anomaly_label = predict_with_coreset_fg(test_loader, model, knn_info,
                                                                                           args)
        else:
            test_segs, test_gts, test_scores, test_anomaly_label = predict(test_loader, model, args)
        test_gts = test_gts.int().cuda()
        torch.cuda.synchronize()
        start_time = time.time()

        test_gts = test_gts.type(torch.uint8).cuda()

        image_auc = compute_image_auc_torch(test_anomaly_label.cuda(), test_scores)
        if args.only_image_auc:
            print(f'iter: {iter}, image_auc={image_auc}')
            f.write(f'{iter},,,,{image_auc}\n')
            continue
        test_segs = test_segs.cuda()
        # determin the lower & upper bound of image-level score according to your
        #   algorithm design, ensure that the scores of 99% of the eimages fall within
        #   the given lower & upper bound
        score_min, score_max = torch.min(test_scores).item(), torch.max(test_scores).item()
        # also determine the lower & upper bound of values in anomap, or set to
        #   None to reuse bounds of image-level score
        anomap_min, anomap_max = torch.min(test_segs).item(), torch.max(test_segs).item()

        accum = EvalAccumulatorCuda(score_min, score_max, anomap_min, anomap_max)
        accum.add_anomap_batch(test_segs, test_gts * 255)
        accum.add_image(test_scores, test_anomaly_label.cuda())

        metrics = accum.summary()
        # print(metrics)
        ap = metrics['p_aupr']
        pro = metrics['p_aupro']
        pixel_auc = metrics['p_auroc']
        # ap = compute_ap_torch(test_gts, test_segs)
        # ap = average_precision_score(test_gts.cpu().numpy().ravel(), test_segs.cpu().numpy().ravel())
        # print('ap',ap)


        # print(test_gts.shape,test_segs.shape)

        # pro = compute_pro_torch(test_gts, test_segs)
        # pixel_auc = compute_pixel_auc_torch(test_gts, test_segs)
        # image_auc = compute_image_auc_torch(test_anomaly_label.cuda(), test_scores)

        torch.cuda.synchronize()

        print('Metric time=', time.time() - start_time)

        print(f'iter: {iter}, ap={ap},pixel_auc={pixel_auc},pro={pro},image_auc={image_auc}')
        f.write(f'{iter},{ap},{pixel_auc},{pro},{image_auc}\n')

        if args.vi:
            save_dir = os.path.join(work_dir, 'prediction')
            os.makedirs(save_dir, exist_ok=True)
            for i in tqdm(range(test_segs.shape[0])):
                p = test_segs[i].cpu().numpy()
                path = test_loader.dataset[i]['filename'].split('/')[-1].split('.')[0]
                np.save(os.path.join(save_dir, path), p)