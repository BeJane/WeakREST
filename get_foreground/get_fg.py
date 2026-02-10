# 参数设定
import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch
from matplotlib import pyplot as plt

from torch.utils.data import RandomSampler, DataLoader

from tqdm import tqdm

from model.images import LabeledImagesDataset, IMAGENET_STD, IMAGENET_MEAN, SampleDataset

from model.detection_model import PatchCore_residual

from util.save_code import save_dependencies_files
from util.util import fix_seed


#
parser = argparse.ArgumentParser()
parser.add_argument('--root-dir',type=str, default='../data/defect_512/mvtec')
parser.add_argument('--dataset',type=str, default='bottle')
# parser.add_argument('--context',type=bool, default=False,help='if context position context hist')
# parser.add_argument('--patchcore-add-pos-embed',type=bool, default=False,help='if add sin cos position embedding')
parser.add_argument('--outdir',type=str, default='../work_dirs/coreset_boundary_fg_mvtec')
# parser.add_argument('--save-folder',type=str, default='position_weight0.5_residual')
# parser.add_argument('--method',type=str,default='sub')
parser.add_argument('--target-embed-dimension',type=int, default=512)
# parser.add_argument('--pos-weight',type=float, default=1)
parser.add_argument('--k-ratio',type=float, default=0.1)
# parser.add_argument('--pca-com',type=int)
# parser.add_argument('--train-nn-num',type=int, default=1)
# parser.add_argument('--aug-num',type=int, default=1)
parser.add_argument('--local-layers',nargs='+',default=['layer2'])
parser.add_argument('--mode' ,type=str,default='gpu')
parser.add_argument('--global-pca',type=int,default=32)
parser.add_argument('--global-win',type=int,default=16)
parser.add_argument('--vi', default=False,action='store_true')
parser.add_argument('--kernel-size',type=int,default=15)
parser.add_argument('--gauss-sigma',type=float,default=15)
parser.add_argument('--bank-name')
args = parser.parse_args()
print(args)
TRAIN_BATCH_SIZE = 1

backbone_name = 'wideresnet50'

# 图像简单处理

for single_dataset in [args.dataset]:
    save_dir = os.path.join(args.outdir, single_dataset)
    os.makedirs(save_dir, exist_ok=True)
    save_dependencies_files(os.path.join(save_dir, 'code'), args)

    bank_path = os.path.join(args.root_dir, single_dataset, f'{args.bank_name}.pkl') if args.bank_name is not None else None
    # for single_dataset in sorted(os.listdir('data/mvtec')):#[args.dataset]:
    # 设定种子
    SEED = 0

    fix_seed(SEED)
    data_dir  = f'{args.root_dir}/{single_dataset}'
    bank_set = LabeledImagesDataset(f'{args.root_dir}/{single_dataset}/train/ok', label=0)
    if len(bank_set) > 1000:
        bank_set = SampleDataset(f'{args.root_dir}/{single_dataset}/train/ok',
                                 label=0, seed=SEED, split='train', num_sample=1000)
    train_ok_loader = DataLoader(bank_set, batch_size=8)
    train_ok_set = LabeledImagesDataset(f'{args.root_dir}/{single_dataset}/train/ok',
                                        label=0)
    ok_filenames = []
    for sample in bank_set:
        ok_filenames.append(sample['filename'].split('/')[-1])
    train_ng_set = LabeledImagesDataset(f'{data_dir}/train/ng',  label=1)
    train_false_ng_set = LabeledImagesDataset(f'{data_dir}/train/false_ng',label=1)

    testset = LabeledImagesDataset(f'{data_dir}/test/ng',  label=1) +\
              LabeledImagesDataset(f'{data_dir}/test/ok',  label=0)
    print(f'train ok: {len(train_ok_set)}, train false ng: {len(train_false_ng_set)}, train ng: {len(train_ng_set)}, test: {len(testset)}')

    data_loader = DataLoader(train_ok_set+testset,
                              batch_size=TRAIN_BATCH_SIZE)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    with open(f'{data_dir}/input_size.txt', 'r') as f:
        h, w = [int(c) for c in f.readline().split(',')]
    start_time = time.time()
    model = PatchCore_residual((3,h,w),backbone_name,args.local_layers,device,train_ok_loader=train_ok_loader,
                               mode=args.mode,k_ratio=args.k_ratio,global_pca=args.global_pca,global_win=args.global_win,
                               visible=args.vi,bank_path=bank_path,target_embed_dimension=args.target_embed_dimension,
                               kernel_size=args.kernel_size,gauss_sigma=args.gauss_sigma)
    model.to(device)


    model.eval()
    global_nn_index = {}
    with torch.no_grad():

        with torch.no_grad():
            for batch in tqdm(data_loader):
                images = batch['image']
                filenames = batch['filename']

                fg,idxs = model(images)  # b,2048,32,32
                fg = fg.cpu().numpy()
                # print([ok_filenames[i] for i in idxs])
                for i, path in enumerate(filenames):
                    # print(residual[i].shape,path.split('.')[0])
                    bsn = os.path.basename(path)

                    global_nn_index[bsn] = [ok_filenames[indice] for indice in idxs]

                    os.makedirs(save_dir, exist_ok=True)
                    save_path = os.path.join(save_dir, bsn.split('.')[0])
                    np.save(save_path, fg[i])
                    import matplotlib
                    matplotlib.use('Agg')
                    plt.subplot(1, 2, 1)
                    plt.imshow(images[i].numpy().transpose((1, 2, 0)) * IMAGENET_STD + IMAGENET_MEAN)
                    plt.subplot(1, 2, 2)

                    plt.imshow(fg[i])
                    plt.title('fg')
                    plt.savefig(save_path + '.jpg')
                    plt.close()
        with open(os.path.join(save_dir, 'global.json'), 'w') as f:
            json.dump(global_nn_index, f,indent=4)