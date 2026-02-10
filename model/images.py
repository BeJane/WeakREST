import json
import os
import glob
import pickle
import random

import cv2
import matplotlib.pyplot as plt
import torch
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms
import numpy as np

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]



class LabeledImagesDataset(Dataset):
    def __init__(self, root, mode='RGB', train_transforms=None, mask_transforms=None, label=None,
                 feature_folder=None,  semi_label=False,  args=None,prompt_info=None,task='train'):
        if train_transforms is None:
            self.transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ])
        else:
            self.transform = train_transforms
        self.mask_transform = mask_transforms
        self.mode = mode
        self.label = label
        self.semi_label = semi_label
        self.root = root
        self.prompt_info = prompt_info
        self.task = task
        self.filenames = sorted([*glob.glob(os.path.join(root, '*.jpg')),
                                 *glob.glob(os.path.join(root, '*.png'))])
        if args is not None and args.semi_label_folder is not None:  # 模拟人工bbox标注的gt
            print(f"Use label:{args.semi_label_folder}")
            self.mask_filenames = sorted([*glob.glob(os.path.join(root, args.semi_label_folder, '*.npy'))])
            self.semi_label=True
        elif mask_transforms is not None and os.path.exists(os.path.join(root,'origin_gt')):
            self.mask_filenames = sorted([*glob.glob(os.path.join(root, 'origin_gt', '*.jpg')),
                                          *glob.glob(os.path.join(root, 'origin_gt', '*.png'))])
        else:
            self.mask_filenames = sorted([*glob.glob(os.path.join(root, 'binary', '*.jpg')),
                                          *glob.glob(os.path.join(root, 'binary', '*.png'))])
        if isinstance(feature_folder, str):
            self.feature_filenames = sorted([*glob.glob(os.path.join(root, feature_folder, '*.npy'))])
            assert len(self.filenames) == len(self.feature_filenames)
            self.feature_filenames = [self.feature_filenames]
        # print(feature_folder)

        elif isinstance(feature_folder, list):
            self.feature_filenames = [sorted([*glob.glob(os.path.join(root, folder, '*.npy'))]) for folder in
                                      feature_folder]

            assert len(self.filenames) == len(
                self.feature_filenames[0]), f"{len(self.filenames)},{len(self.feature_filenames[0])},{root}"
        else:
            self.feature_filenames = None

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):

        with Image.open(self.filenames[idx]) as img:
            img = img.convert(self.mode)

        if self.transform:
            img = self.transform(img)
        if self.semi_label:
            mask = np.load(self.mask_filenames[idx])
        else:
            with Image.open(self.mask_filenames[idx]) as mask:
                mask = mask.convert('L')
        if self.mask_transform:
            mask = self.mask_transform(mask)
        else:
            mask = transforms.ToTensor()(mask)
        # if self.label_num is not None:
        #     if idx < self.label_num:
        #         mask[mask == 0] = -1  # 负样本
        #     else:
        #         mask = torch.zeros_like(mask)  # 无标签样本
            # print(self.root, idx,self.label_num,torch.unique(mask))

        item = {"image": img,
                "mask": mask,

                "label": self.label,
                "filename": self.filenames[idx]}
        if self.feature_filenames is not None:
            features = []
            h, w = 0, 0
            for p in self.feature_filenames:
                feature_path = p[idx]

                feature = torch.tensor(np.load(feature_path))

                h = max(feature.shape[1], h)
                w = max(feature.shape[2], w)
                features.append(feature)

            item['feature'] = torch.cat(features).float()
            # print(len(features),item['feature'].shape)

            if self.prompt_info is not None:
                if self.task == 'test':
                    prompt = []
                    # anomaly type is unknow
                    for k, v in self.prompt_info.items():
                        if k == 'all_embedding': continue
                        random_index = random.randint(0, len(v) - 1)
                        prompt.append(v[random_index])
                    # prompt = torch.vstack(prompt)


                else:
                    # know anomaly type

                    anomaly = '_'.join(os.path.basename(self.filenames[idx]).split('_')[3:-1])
                    if 'false_ng' in self.filenames[idx]:
                         anomaly =  'false_ng'

                    if anomaly == 'good' : anomaly = 'all'

                    prompt_list = self.prompt_info[f'{anomaly}_embedding']
                    random_index = random.randint(0, len(prompt_list) - 1)

                    prompt = prompt_list[random_index]
                item['prompt'] = prompt
        return item


class SampleDataset(LabeledImagesDataset):
    def __init__(self, root, mode='RGB', train_transforms=None, mask_transforms=None, label=None,
                 feature_folder=None,semi_label=False, args=None,
                seed=None, split='train', num_anomaly=10,prompt_info=None,task='train'):
        super().__init__(root, mode, train_transforms, mask_transforms, label, feature_folder,
                        semi_label,args,prompt_info=prompt_info,task=task)

        if seed is not None:
            np.random.RandomState(seed).shuffle(self.filenames)
            np.random.RandomState(seed).shuffle(self.mask_filenames)
            shuffle_indices = np.arange(len(self.filenames))
            np.random.RandomState(seed).shuffle(shuffle_indices)
            if split == 'train':
                self.filenames = self.filenames[:num_anomaly]
                self.mask_filenames = self.mask_filenames[:num_anomaly]
                shuffle_indices = shuffle_indices[0:num_anomaly]
                # print(self.filenames)
            if split == 'test':
                self.filenames = self.filenames[num_anomaly:]
                self.mask_filenames = self.mask_filenames[num_anomaly:]
                shuffle_indices = shuffle_indices[num_anomaly:]
            if feature_folder is not None:
                self.feature_filenames = [[i[j] for j in shuffle_indices] for i in self.feature_filenames]




class SurfaceTextDataset(Dataset):
    def __init__(self, root, data_info, mode='RGB', train_transforms=None, mask_transforms=None, label=None,
                 ng_index=None,
                 feature_folder=None, semi_label=False, label_num=None, args=None):
        if train_transforms is None:
            self.transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ])
        else:
            self.transform = train_transforms
        self.mask_transform = mask_transforms
        self.mode = mode
        self.label = label
        self.semi_label = semi_label
        self.root = root
        self.info = data_info
        self.args = args

        self.filenames = sorted([*glob.glob(os.path.join(root, '*.jpg')),
                                 *glob.glob(os.path.join(root, '*.png'))])
        if semi_label:  # selected points
            self.plabel_filenames = sorted([*glob.glob(os.path.join(root, args.semi_label_folder, '*.npy'))])
        if mask_transforms is not None:
            self.mask_filenames = sorted([*glob.glob(os.path.join(root, 'origin_gt', '*.jpg')),
                                          *glob.glob(os.path.join(root, 'origin_gt', '*.png'))])
        else:
            self.mask_filenames = sorted([*glob.glob(os.path.join(root, 'binary', '*.jpg')),
                                          *glob.glob(os.path.join(root, 'binary', '*.png'))])
        if isinstance(feature_folder, str):
            self.feature_filenames = sorted([*glob.glob(os.path.join(root, feature_folder, '*.npy'))])
            assert len(self.filenames) == len(self.feature_filenames)
            self.feature_filenames = [self.feature_filenames]
        # print(feature_folder)

        elif isinstance(feature_folder, list):
            self.feature_filenames = [sorted([*glob.glob(os.path.join(root, folder, '*.npy'))]) for folder in
                                      feature_folder]
            assert len(self.filenames) == len(
                self.feature_filenames[0]), f"{len(self.filenames)},{len(self.feature_filenames[0])}"
        else:
            self.feature_filenames = None
        self.label_num = label_num

        if ng_index is not None:
            self.filenames = [self.filenames[i] for i in ng_index]
            self.mask_filenames = [self.mask_filenames[i] for i in ng_index]
            self.feature_filenames = [[i[j] for j in ng_index] for i in self.feature_filenames]

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        with Image.open(self.filenames[idx]) as img:
            img = img.convert(self.mode)

        if self.transform:
            img = self.transform(img)

        with Image.open(self.mask_filenames[idx]) as mask:
            mask = mask.convert('L')
        if self.mask_transform:
            mask = self.mask_transform(mask)
        else:
            mask = transforms.ToTensor()(mask)
        if self.label_num is not None:
            if idx < self.label_num:
                mask[mask == 0] = -1  # 负样本
            else:
                mask = torch.zeros_like(mask)  # 无标签样本
            # print(self.root, idx,self.label_num,torch.unique(mask))

        anomaly = '_'.join(os.path.basename(self.filenames[idx]).split('_')[3:-1])
        if 'false_ng' in self.filenames[idx]: anomaly = 'false_ng'
        if anomaly not in self.info['text'].keys():
            anomaly = 'ng'
        # print(anomaly)
        # if anomaly == 'good':
        #     tmp = []
        #     anomaly_keys = []
        #     for k in self.texts.keys():
        #         if k == 'good':continue
        #         anomaly_keys.append(k)
        #         # print(k)
        #         tmp.extend(self.texts[k][:40])
        #     np.random.shuffle(tmp)
        #     sens = tmp[:40]
        #
        #     kid = np.random.choice(len(anomaly_keys))
        #     avg_emb = self.avg_embs[f'{anomaly_keys[kid]}_embedding']
        #     avg_amask = self.avg_embs[f'{anomaly_keys[kid]}_attention_mask']
        # else:
        assert len(self.info['text'][anomaly]) >= 40, self.filenames[idx]
        sens = self.info['text'][anomaly][:40]
        avg_emb = self.info['avg_text'][f'{anomaly}_embedding']
        avg_amask = self.info['avg_text'][f'{anomaly}_attention_mask']

        item = {"image": img,
                "mask": mask,
                "label": self.label,
                "filename": self.filenames[idx],
                "sens": sens, "avg_emb": avg_emb.squeeze(0), "avg_amask": avg_amask.squeeze(0)}

        if self.feature_filenames is not None:
            features = []
            h, w = 0, 0
            for p in self.feature_filenames:
                feature_path = p[idx]
                # print(feature_path)

                feature = torch.tensor(np.load(feature_path))
                h = max(feature.shape[1], h)
                w = max(feature.shape[2], w)
                features.append(feature)

            item['feature'] = torch.cat(features).float()
            # print(len(features),item['feature'].shape)
        # get foreground

        origin_path = self.info['path'][os.path.basename(self.filenames[idx])]
        basename = os.path.basename(origin_path)
        dataset = origin_path.split('/')[0]
        fg_path = os.path.join(self.args.fg_dir, origin_path.replace(basename, f'f_{basename.replace("png", "npy")}'))
        if os.path.exists(fg_path):
            fg = np.load(fg_path)[
                 None, :, :]
            # print(query_fg.shape)
            knn_list = self.info['knn']['/'.join(origin_path.split('/')[1:])]
            if 'train' not in origin_path:
                for p in knn_list[:self.args.fg_knn]:
                    basename = os.path.basename(p)
                    ref_fg = np.load(
                        os.path.join(self.args.fg_dir, dataset,
                                     p.replace(basename, f'f_{basename.replace("png", "npy")}')))
                    fg = np.concatenate([fg, ref_fg[None, :, :]])
                # print(fg.shape)
            fg = np.max(fg, axis=0)
            fg = cv2.resize(fg, (h, w))
            fg[fg > 0.5] = 1
            fg[fg < 1] = 0
            fg = transforms.ToTensor()(fg)
        else:
            fg = torch.ones((1, h, w))
        # plt.imshow(fg[0,0])
        # plt.show()
        item['fg'] = fg
        if self.semi_label:
            mask = np.load(self.plabel_filenames[idx])
            mask = transforms.ToTensor()(mask)
            item["p_label"] = mask
        else:
            item["p_label"] = mask  # torch.zeros((1,h,w))
        return item
