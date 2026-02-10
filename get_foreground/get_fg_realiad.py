

import argparse
import glob
import json
import os

import numpy as np
import torch
from PIL import Image
from matplotlib import pyplot as plt

from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from tqdm import tqdm

from model.images import  IMAGENET_STD, IMAGENET_MEAN

from model.detection_model import PatchCore_residual

from util.save_code import save_dependencies_files
from util.util import fix_seed
"""
dir=data/defect_512/realiad
for item in `ls $dir`;do
cd get_foreground
python get_fg_realiad.py --dataset $item
cd ..
sleep 10
done
"""

class ImagesDataset(Dataset):
    def __init__(self, filenames, mode='RGB', transforms=None):
        self.transforms = transforms
        self.mode = mode
        self.filenames = filenames

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        with Image.open(self.filenames[idx]) as img:
            # mode = L : convert img into gray
            img = img.convert(self.mode)

        if self.transforms:
            img = self.transforms(img)

        return {'image': img,'filename': self.filenames[idx]}
#
parser = argparse.ArgumentParser()
parser.add_argument('--root-dir',type=str,
                    default='/media/feng/55db22a0-d01c-4085-b03d-b2007ff04779/ubuntu/wujingqi/Real IAD (CVPR24)/realiad_1024')
parser.add_argument('--index-dir',type=str,
                    default='/media/feng/55db22a0-d01c-4085-b03d-b2007ff04779/ubuntu/wujingqi/Real IAD (CVPR24)/realiad_jsons/realiad_jsons')
parser.add_argument('--dataset',type=str, default='bottle')

parser.add_argument('--outdir',type=str, default='../work_dirs/coreset_boundary_fg_original_resliad')

parser.add_argument('--target-embed-dimension',type=int, default=512)
# parser.add_argument('--pos-weight',type=float, default=1)
parser.add_argument('--k-ratio',type=float, default=0.1)

parser.add_argument('--local-layers',nargs='+',default=['layer2'])
parser.add_argument('--mode' ,type=str,default='gpu')
parser.add_argument('--global-pca',type=int,default=16)
parser.add_argument('--global-win',type=int,default=4)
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
    dataset_info_path = f'{args.index_dir}/{single_dataset}.json'
    if not os.path.exists(dataset_info_path): continue

    print(single_dataset)
    with open(dataset_info_path, 'r') as f:
        dataset_info = json.load(f)
    ok_path_list = []
    for item in dataset_info['train']:
        if item['anomaly_class'] == dataset_info["meta"]["normal_class"]:
            ok_path_list.append(os.path.join(data_dir,item['image_path']))

    train_ok_set = ImagesDataset(ok_path_list,transforms=transforms.Compose([
            transforms.Resize((512,512), interpolation=InterpolationMode.BILINEAR),
            transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),]))

    train_ok_loader = DataLoader(train_ok_set,batch_size=1)



    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    # with open(f'{data_dir}/input_size.txt', 'r') as f:
    #     h, w = [int(c) for c in f.readline().split(',')]
    # start_time = time.time()
    model = PatchCore_residual((3,512,512),backbone_name,args.local_layers,device,train_ok_loader=train_ok_loader,
                               mode=args.mode,k_ratio=args.k_ratio,global_pca=args.global_pca,global_win=args.global_win,
                               visible=args.vi,bank_path=bank_path,target_embed_dimension=args.target_embed_dimension,
                               kernel_size=args.kernel_size,gauss_sigma=args.gauss_sigma)
    model.to(device)


    model.eval()
    global_nn_index = {}
    with torch.no_grad():

        with torch.no_grad():
            for batch in tqdm(train_ok_loader):
                images = batch['image']
                filenames = batch['filename']

                fg,idxs = model(images)  # b,2048,32,32
                fg = fg.cpu().numpy()
                # print([ok_filenames[i] for i in idxs])
                for i, path in enumerate(filenames):
                    # print(residual[i].shape,path.split('.')[0])
                    bsn = os.path.basename(path)

                    # global_nn_index[bsn] = [ok_filenames[indice] for indice in idxs]

                    os.makedirs(save_dir, exist_ok=True)
                    save_path = os.path.join(save_dir, bsn.split('.')[0])
                    np.save(save_path, fg[i])

                    plt.subplot(1, 2, 1)
                    plt.imshow(images[i].numpy().transpose((1, 2, 0)) * IMAGENET_STD + IMAGENET_MEAN)
                    plt.subplot(1, 2, 2)

                    plt.imshow(fg[i])
                    plt.title('fg')
                    plt.savefig(save_path + '.jpg')
                    plt.close()
        # with open(os.path.join(save_dir, 'global.json'), 'w') as f:
        #     json.dump(global_nn_index, f,indent=4)