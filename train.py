# 参数设定
import argparse
import copy
import glob
import os
import sys

import numpy as np
import torch

from torch.utils.data import RandomSampler, SequentialSampler, DataLoader, WeightedRandomSampler
from torchvision.transforms import transforms, InterpolationMode
from tqdm import tqdm

from sklearn import metrics

from model.feature_detector import Swin_detector, Vit_detector, Unet_detector, Destseg_detector, Multi_win_Swin_detector
from model.images import LabeledImagesDataset, SampleDataset
import model.lr_decay as lrd
from util.save_code import save_dependencies_files

from util.schedule import AverageMeter
import logging

from util.util import fix_seed, BalancedBatchSampler, predict, WeightEMA, weights_init, add_jitter, add_jitter_list

parser = argparse.ArgumentParser()
parser.add_argument('--data-root',type=str, default='data/defect_512/mvtec')

parser.add_argument('--dataset',type=str, default='screw')

parser.add_argument('--semi-label', type=bool,default=False,help='if use bbox annotation')
parser.add_argument('--anomaly-label-num', type=int,default=None)
parser.add_argument('--exp', type=int,default=1)
parser.add_argument('--exp-name', type=str,required=True)
parser.add_argument('--detection-model', type=str,default='swin',choices=['vit','swin','unet','destseg','multi_win_swin'])
parser.add_argument('--focal-loss-alpha', type=float,default=0.25)
parser.add_argument('--u-focal-loss-alpha', type=float,default=0.75)
parser.add_argument('--focal-loss-beta', type=bool,default=False)
parser.add_argument('--semi-loss', type=str,default='focal_loss')
parser.add_argument('--semi-algorithm', type=str,default='mixmatch')
parser.add_argument('--focal-loss-gamma', type=float,default=4)
parser.add_argument('--u-focal-loss-gamma', type=float,default=4)
parser.add_argument('--feature-channel', type=int,default=1024)
parser.add_argument('--num-heads', type=int,default=32)
parser.add_argument('--depths', type=int,default=4)
parser.add_argument('--window-size', type=int,default=8)
parser.add_argument('--slide_window', type=int,default=None) # slide detection
parser.add_argument('--slide_stride', type=int,default=None)
parser.add_argument('--k', type=int,default=3)
parser.add_argument('--T', type=float,default=0.5)
parser.add_argument('--normal-var', type=float)
parser.add_argument('--alpha', type=float,default=0.75)#semi
parser.add_argument('--lambda-u', type=float,default=5)#semi
parser.add_argument('--lambda-e', type=float)#freematch
parser.add_argument('--sat', type=int,default=1)#freematch
parser.add_argument('--p', nargs='+',type=float,help='sample possibility for n near')
parser.add_argument('--sample-patch', type=int,default=None)
parser.add_argument('--block-size', type=int,default=8)
parser.add_argument('--num-steps', type=int,default=2000)
parser.add_argument('--eval-step', type=int,default=999999999999)
parser.add_argument('--save-step', type=int,default=100)
parser.add_argument('--batch-size-list', type=list,default=[3,3,2])# ok:flaseng:ng
parser.add_argument('--lr', type=float,default=None)
parser.add_argument('--gt-thres1', type=float,default=0.25)
parser.add_argument('--gt-thres2', type=float,default=0.08)
parser.add_argument('--semi-pos-thres', type=float,default=0.8)
parser.add_argument('--semi-neg-thres', type=float,default=0.9)
parser.add_argument('--n-anomaly', type=int,default=10)
parser.add_argument('--feature-folder', nargs='+',type=str)

parser.add_argument('--semi-label-folder',type=str,default=None)
parser.add_argument('--mode', type=str,default='supervised')
parser.add_argument('--semi', type=bool,default=False)
parser.add_argument('--mixup-ratio', type=float,default=None)
parser.add_argument('--mask-ratio', type=float,default=None)
parser.add_argument('--ema-decay', type=float,default=None)
parser.add_argument('--weight-decay', type=float,default=0.05)
# parser.add_argument('--semi-plus', type=bool,default=False)
parser.add_argument('--aug', type=bool,default=False)
parser.add_argument('--new-aug', type=float,default=None)
parser.add_argument('--pretrained-path', type=str,default=None)
parser.add_argument('--start-step', type=int,default=0)
parser.add_argument('--residual-method', type=str,default='square')
parser.add_argument('--image-cls',type=str,default=None)

parser.add_argument('--jitter-anomaly',type=int,default=0)
args = parser.parse_args()
print(f'Use semi-supervised label: {args.semi_label}! ')
if args.anomaly_label_num is not None:
    args.semi_label = False
    print(f'{args.anomaly_label_num} gt')
args.batch_size_list = [int(i) for i in args.batch_size_list]
TRAIN_BATCH_SIZE = sum(args.batch_size_list)
gradient_accumulation_steps = 1

LEARNING_RATE =  1e-3*TRAIN_BATCH_SIZE*gradient_accumulation_steps/256 # 3e-3
if args.lr is not None:
    LEARNING_RATE = args.lr
LAYER_DECAY = 0.75 # vit

# 设定种子
seed = args.exp - 1
fix_seed(seed)
exp = args.exp
data_dir  = f'{args.data_root}/{args.dataset}'

work_dir = f'work_dirs/{args.exp_name}_exp{args.exp}_{args.dataset}' if args.dataset != '*' else  f'work_dirs/{args.exp_name}_exp{args.exp}_unify'
save_dependencies_files(os.path.join(work_dir,os.path.join(sys.argv[0])),args)
logging.basicConfig(filename=f'{work_dir}/log.log',level=logging.INFO)
print(args)
logging.info(args)
train_ok_set = LabeledImagesDataset(f'{data_dir}/train/ok',feature_folder=args.feature_folder,
                                    label=0)
if args.dataset == '*':
    train_ng_set=None
    for c in os.listdir(args.data_root):
        ng_set = SampleDataset(f'{args.data_root}/{c}/*/ng', feature_folder=args.feature_folder,
                               label=2, semi_label=args.semi_label, args=args,
                               seed=seed, split='train', num_anomaly=args.n_anomaly)
        if train_ng_set is None:
            train_ng_set = ng_set
        else:
            train_ng_set = train_ng_set + ng_set
else:
    train_ng_set = SampleDataset(f'{data_dir}/*/ng',feature_folder=args.feature_folder,
                                    label=2,semi_label = args.semi_label,args=args,
                             seed=seed,split='train',num_anomaly=args.n_anomaly)



train_false_ng_set = LabeledImagesDataset(f'{data_dir}/train/false_ng', feature_folder=args.feature_folder,
                                              label=1)

trainset = train_ok_set  + train_false_ng_set + train_ng_set

print(len(train_ok_set),len(train_false_ng_set),len(train_ng_set))


idx_list = [np.arange(0,len(train_ok_set)),
                           np.arange(len(train_ok_set),len(train_ok_set)+len(train_false_ng_set)),
            np.arange(len(train_ok_set)+len(train_false_ng_set),len(train_ok_set)+len(train_false_ng_set)+len(train_ng_set))]
# Create sampler, dataset, loader

train_sampler = BalancedBatchSampler(trainset,idx_list,batch_size_list=args.batch_size_list)


train_loader = DataLoader(trainset, batch_sampler=train_sampler,num_workers=1, pin_memory=True)

device = torch.device(f"cuda:0" if torch.cuda.is_available() else "cpu")
with open([*glob.glob(f'{data_dir}/input_size.txt')][0],'r') as f:
    h,w = [ int(c) for c in f.readline().split(',')]
image_size = (3,h,w)
if args.detection_model == 'swin':
    model = Swin_detector(image_size, stride = 8,patch_size=(1,1),residual_method=args.residual_method,
                          slide_window=args.slide_window, slide_stride=args.slide_stride,in_chans=args.feature_channel,
                          num_classes=2,embed_dim=1024,window_size=args.window_size,depths=[args.depths],
                          num_heads=[args.num_heads],image_cls=args.image_cls)
    optimizer = torch.optim.AdamW(model.vit.parameters(), lr=LEARNING_RATE,weight_decay=args.weight_decay)
elif args.detection_model == 'multi_win_swin':
    model = Multi_win_Swin_detector(image_size, stride = 8,patch_size=(1,1),residual_method=args.residual_method,
                          slide_window=args.slide_window, slide_stride=args.slide_stride,in_chans=args.feature_channel,
                          num_classes=2,embed_dim=1024,window_size=args.window_size,depths=[args.depths],
                          num_heads=[args.num_heads],image_cls=args.image_cls)
    optimizer = torch.optim.AdamW(model.vit.parameters(), lr=LEARNING_RATE,weight_decay=args.weight_decay)



elif args.detection_model == 'vit':
    model =  Vit_detector(image_size, stride = 8,patch_size=(1,1),residual_method=args.residual_method,
                          slide_window=args.slide_window, slide_stride=args.slide_stride,in_chans=args.feature_channel,
                          num_classes=2,embed_dim=1024,depths=args.depths,num_heads=args.num_heads,image_cls=args.image_cls)
    param_groups = lrd.param_groups_lrd(model.vit, args.weight_decay,
                                        no_weight_decay_list=model.vit.no_weight_decay(),
                                        layer_decay=LAYER_DECAY
                                        )
    optimizer = torch.optim.AdamW(param_groups, lr=LEARNING_RATE,capturable=True)

elif args.detection_model == 'unet':
    model =  Unet_detector(image_size, stride = 8,patch_size=(1,1),residual_method=args.residual_method,
                          slide_window=args.slide_window, slide_stride=args.slide_stride,in_chans=args.feature_channel,
                          num_classes=2,embed_dim=64)
    model.vit.apply(weights_init)
    print(args.feature_channel)
    optimizer = torch.optim.AdamW(model.vit.parameters(), lr=LEARNING_RATE,weight_decay=args.weight_decay)
elif args.detection_model == 'destseg':
    model =  Destseg_detector(image_size, stride = 8,patch_size=(1,1),residual_method=args.residual_method,
                          slide_window=args.slide_window, slide_stride=args.slide_stride,in_chans=args.feature_channel,
                          num_classes=2)
    optimizer = torch.optim.AdamW(model.vit.parameters(), lr=LEARNING_RATE,weight_decay=args.weight_decay)

if args.pretrained_path is not None:
    model.vit.load_state_dict(torch.load(args.pretrained_path,map_location='cpu'))
if args.ema_decay is not None:
    ema_model = copy.deepcopy(model.vit)
    for param in ema_model.parameters():
        param.detach_()
    ema_model = ema_model.cuda()
    ema_optimizer= WeightEMA(model.vit.cuda(), ema_model,lr=LEARNING_RATE, alpha=args.ema_decay)
model.vit = torch.nn.DataParallel(model.vit).cuda()
model.zero_grad()
losses = AverageMeter()
global_step = args.start_step

if args.semi_algorithm == 'freematch':
    model.freematch_init()
while True:
    model.train()
    epoch_iterator = tqdm(train_loader,
                          desc="Training (X / X Steps) (loss=X.X)",
                          bar_format="{l_bar}{r_bar}",
                          dynamic_ncols=True)
    for step, batch in enumerate(epoch_iterator):
        features = batch['feature'].cuda()

        masks = batch['mask'].cuda()
        label=batch['label'].cuda()
        if args.jitter_anomaly > 0:
            if len(args.feature_folder) > 1:
                jitter_feature = add_jitter_list(
                    list(torch.chunk(features[label == 0], dim=1, chunks=len(args.feature_folder))),
                    scale=args.jitter_anomaly)
                jitter_feature = torch.cat(jitter_feature, dim=1)
            jitter_feature = add_jitter(features[label == 0], scale=args.jitter_anomaly)
            jitter_mask = torch.ones((jitter_feature.shape[0], 1, masks.shape[2], masks.shape[3])).cuda()
            jitter_label = torch.ones((jitter_feature.shape[0],)).cuda()
            features = torch.cat([features, jitter_feature], dim=0)
            masks = torch.cat([masks, jitter_mask], dim=0)
            label = torch.cat([label, jitter_label], dim=0)

        if args.semi:
            loss = model(features[label < 2], masks[label < 2], if_train=True, args=args, iteration=global_step)
            # 真缺陷样本
            if args.semi_algorithm == 'mixmatch':
                mix_loss = model(features[label == 2],masks[label == 2],if_train=True,args=args,iteration=global_step,semi=True,semi_label=args.semi_label)

            loss = loss + mix_loss
        elif not args.semi and args.semi_label:
            loss = model(features[label < 2], masks[label < 2], if_train=True, args=args, iteration=global_step)
            if masks[label == 2].shape[0] > 0:
                # 真缺陷样本
                mix_loss = model(features[label == 2], masks[label == 2], if_train=True, args=args, iteration=global_step,
                                 semi=False, semi_label=True)
                loss = loss + mix_loss
        else:
            loss = model(features, masks, if_train=True, args=args, iteration=global_step)
        loss = loss / gradient_accumulation_steps
        loss.backward()

        if (step + 1) % gradient_accumulation_steps == 0:
            losses.update(loss.item() * gradient_accumulation_steps)
            epoch_iterator.set_description(
                "Training (%d / %d Steps) (loss=%2.5f)  (lr=%.8f)" % (
                    global_step, args.num_steps, losses.val, optimizer.state_dict()['param_groups'][0]['lr'])
            )
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if args.ema_decay is not None: ema_optimizer.step()
            # scheduler.step()
            optimizer.zero_grad()
            global_step += 1

            logging.info(f"Training ({global_step} / {args.num_steps} Steps) (loss={losses.val}) ")
            if global_step % args.save_step == 0:
                if args.ema_decay is not None:
                    torch.save(ema_model.state_dict(), f"{work_dir}/iter-{global_step}.pth")
                else:
                    torch.save(model.vit.module.state_dict(), f"{work_dir}/iter-{global_step}.pth")

        model.train()

        if global_step == args.num_steps:
            break


    losses.reset()
    if global_step == args.num_steps:
        break

