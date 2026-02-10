# 参数设定
import argparse
import json
import os
import sys
import time

import torch
from sklearn import metrics
from sklearn.metrics import average_precision_score

from torch.utils.data import RandomSampler, SequentialSampler, DataLoader
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from wandb import sklearn


from model.feature_detector import Swin_detector, Unet_detector, Vit_detector, Destseg_detector, Multi_win_Swin_detector
from model.images import LabeledImagesDataset, SampleDataset
import logging

from model.patchcore.metrics import compute_ap_torch, compute_pixel_auc_torch, compute_image_auc_torch, compute_pro_torch
from util.save_code import save_dependencies_files

from util.util import fix_seed, predict, predict_with_fg, weights_init
from adeval import EvalAccumulatorCuda

parser = argparse.ArgumentParser()
parser.add_argument('--data-root',type=str, default='data/defect/mvtec')
parser.add_argument('--dataset',type=str, default='bottle')
# parser.add_argument('--patchcore-patchsize', type=int,default=3)
parser.add_argument('--exp', type=int,default=1)
parser.add_argument('--batch-size', type=int,default=1)
parser.add_argument('--exp-name', type=str,default='tmp')
parser.add_argument('--detection-model', type=str,default='swin',choices=['vit','swin','unet','destseg','multi_win_swin'])
parser.add_argument('--feature-channel', type=int,default=1024)
parser.add_argument('--slide_window', type=int,default=None)
parser.add_argument('--slide_stride', type=int,default=None)
parser.add_argument('--num-heads', type=int,default=32)
parser.add_argument('--depths', type=int,default=4)
parser.add_argument('--num-classes', type=int,default=2)
parser.add_argument('--window-size', type=int,default=4)
parser.add_argument('--num-steps', type=int,default=2000)
parser.add_argument('--eval-step', type=int,default=100)
parser.add_argument('--n-anomaly', type=int,default=10)
parser.add_argument('--only-ap', type=bool,default=False)
parser.add_argument('--feature-folder', nargs='+',type=str)
parser.add_argument('--gt-size', nargs='+',type=int,default=[256,256])
parser.add_argument('--gt-resize-mode',type=str)
# parser.add_argument('--aug-feature-folder',type=str)
parser.add_argument('--mode', type=str,default='supervised')
parser.add_argument('--gaussian', type=int,default=1)

parser.add_argument('--with-fg', type=bool,default=False)
parser.add_argument('--fg-dir', type=str,
                    default='work_dirs/mvtec_retreival_foreground_12_640_features.denseblock2_features.denseblock2_DensenetPM')
parser.add_argument('--fg-knn', type=int,default=10)
parser.add_argument('--residual-method', type=str,default='square')

parser.add_argument('--image-cls',type=bool,default=False)

args = parser.parse_args()
seed = args.exp - 1
fix_seed(seed)

gt_size = args.gt_size
print(args)
if args.gt_resize_mode == 'nearest':
    transform_mask = transforms.Compose([
    transforms.Resize(gt_size,interpolation=InterpolationMode.NEAREST) ,
    transforms.ToTensor()])

if args.gt_resize_mode == 'bilinear':
    transform_mask = transforms.Compose([
    transforms.Resize(gt_size,interpolation=InterpolationMode.BILINEAR) ,
    transforms.ToTensor()])
os.makedirs('work_dirs/results',exist_ok=True)

exp_name = f'{args.exp_name}_exp{args.exp}'

for single_dataset in [args.dataset]:

    data_dir  = f'{args.data_root}/{single_dataset}'
    work_dir = f'work_dirs/{exp_name}_{single_dataset}'
    save_dependencies_files(os.path.join(work_dir, os.path.join(sys.argv[0])), args)

    logging.basicConfig(filename=f'{work_dir}/log.log',level=logging.INFO)

    train_ng_set = SampleDataset(f'{data_dir}/*/ng', feature_folder=args.feature_folder,mask_transforms=transform_mask,
                                        label=1,seed=seed,split='train',num_anomaly=args.n_anomaly) 
    
    testset = SampleDataset(f'{data_dir}/*/ng', feature_folder=args.feature_folder,mask_transforms=transform_mask,
                                        label=1,seed=seed,split='test',num_anomaly=args.n_anomaly) 
    testset += LabeledImagesDataset(f'{data_dir}/test/ok', feature_folder=args.feature_folder,
                                    mask_transforms=transform_mask, label=0) 
    
    if  args.mode == 'unsupervised':
        print('Unsupervised!')
        testset += train_ng_set

    print(len(testset))
    
    test_sampler = SequentialSampler(testset)

    test_loader = DataLoader(testset,
                            sampler=test_sampler,
                            batch_size=args.batch_size) if testset is not None else None

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    with open(f'{data_dir}/input_size.txt', 'r') as f:
        h, w = [int(c) for c in f.readline().split(',')]
        image_size = (3,h,w)
    if args.detection_model == 'swin':
        model = Swin_detector(image_size, stride=8, patch_size=(1, 1),residual_method=args.residual_method,
                              slide_window=args.slide_window, slide_stride=args.slide_stride,
                              in_chans=args.feature_channel,
                              num_classes=args.num_classes, embed_dim=1024, window_size=args.window_size, depths=[args.depths],
                              num_heads=[args.num_heads],image_cls=args.image_cls)
    elif args.detection_model == 'multi_win_swin':
        model = Multi_win_Swin_detector(image_size, stride=8, patch_size=(1, 1), residual_method=args.residual_method,
                                        slide_window=args.slide_window, slide_stride=args.slide_stride,
                                        in_chans=args.feature_channel,
                                        num_classes=2, embed_dim=1024, window_size=args.window_size,
                                        depths=[args.depths],
                                        num_heads=[args.num_heads], image_cls=args.image_cls)

    elif args.detection_model == 'vit':

        model = Vit_detector(image_size, stride=8, patch_size=(1, 1),residual_method=args.residual_method,

                             slide_window=args.slide_window, slide_stride=args.slide_stride,
                             in_chans=args.feature_channel,

                             num_classes=2, embed_dim=1024, depths=args.depths, num_heads=args.num_heads,image_cls=args.image_cls)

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

    if not args.only_ap:
        f = open(f'{work_dir}/{os.path.basename(work_dir)}_{args.eval_step}_{args.gt_resize_mode}_{gt_size[0]}_{gt_size[1]}_metric.csv', 'w', encoding='utf-8')
    else:
        f = open(f'{work_dir}/{os.path.basename(work_dir)}_{args.gt_resize_mode}_metric.csv', 'w', encoding='utf-8')

    f.write('iteration,ap,pixel_auroc,pro,image_auroc,test_underkill,test_overkill,train_underkill,train_overkill,image_auroc1\n')
    # outputsize = (h // model.out_stride, w // model.out_stride)
    for iter in range(args.eval_step,args.num_steps+args.eval_step,args.eval_step):
        checkpoint = torch.load(f'{work_dir}/iter-{iter}.pth',map_location='cpu')
        msg = model.vit.load_state_dict(checkpoint,strict=False)

        print(msg)
        model.to(device)

        model.eval()
    ###################
        if args.dataset in ['carpet','grid','leather','tile','wood','02']:args.with_fg = False
        if args.with_fg:
            origin_path = f'{data_dir}/origin_path.json'
            with open(origin_path, 'r', encoding='utf-8') as f1:
                path_info = json.load(f1)
            knn_info_path = f'{args.fg_dir}/{args.dataset}/r_result.json'
            with open(knn_info_path,'r', encoding='utf-8') as f2:
                knn_info = json.load(f2)
            test_segs, test_gts, test_scores, test_anomaly_label = predict_with_fg(test_loader, model, path_info, knn_info, args)
        else:
            test_segs, test_gts, test_scores, test_anomaly_label = predict(test_loader, model, args)
        torch.cuda.synchronize()
        start_time = time.time()

        test_gts = test_gts.type(torch.uint8).cuda()
        test_segs = test_segs.cuda()
        # determin the lower & upper bound of image-level score according to your
        #   algorithm design, ensure that the scores of 99% of the images fall within
        #   the given lower & upper bound
        score_min, score_max = torch.min(test_scores).item(), torch.max(test_scores).item()
        # also determine the lower & upper bound of values in anomap, or set to
        #   None to reuse bounds of image-level score
        anomap_min, anomap_max = torch.min(test_segs).item(), torch.max(test_segs).item()
        accum = EvalAccumulatorCuda(score_min, score_max, anomap_min, anomap_max)
        accum.add_anomap_batch(test_segs,test_gts*255)
        accum.add_image(test_scores,test_anomaly_label.cuda())

        metrics = accum.summary()
        # print(metrics)
        ap = metrics['p_aupr']
        pro = metrics['p_aupro']
        pixel_auc = metrics['p_auroc']
        image_auc = compute_image_auc_torch(test_anomaly_label.cuda(), test_scores)
        # ap = compute_ap_torch(test_gts, test_segs)
        # ap = average_precision_score(test_gts.cpu().numpy().ravel(), test_segs.cpu().numpy().ravel())
        # print('ap',ap)
        if args.only_ap:

            f.write(f'{iter},{ap}\n')
            print(f'iter:{iter}, ap:{ap:.4f}')
            continue

        # print(test_gts.shape,test_segs.shape)


        # pro = compute_pro_torch(test_gts, test_segs)
        # pixel_auc = compute_pixel_auc_torch(test_gts, test_segs)
        # image_auc = compute_image_auc_torch(test_anomaly_label.cuda(), test_scores)

        torch.cuda.synchronize()

        print('Metric time=', time.time() - start_time)

        print(f'iter: {iter}, ap={ap},pixel_auc={pixel_auc},pro={pro},image_auc={image_auc}\n')
        f.write(f'{iter},{ap},{pixel_auc},{pro},{image_auc}\n')