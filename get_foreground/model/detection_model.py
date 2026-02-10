import sys
import time

import numpy as np
import torch
from matplotlib import pyplot as plt
from torch import nn

from model.images import IMAGENET_STD, IMAGENET_MEAN

from model.patchcore import backbones, common

from model.patchcore.patchcore import Coreset_foreground
from model.patchcore.sampler import ApproximateGreedyCoresetSampler
sys.path.append("..")
from PCA_win_global.model.patchcore.retrieval import RetrievalPredictor

class PatchCore_residual(nn.Module):
    def __init__(self,  IMAGE_SIZE,backbone_name,layers_to_extract_from,
                 device, train_ok_loader=None,k_ratio=0.1,stride=8,patchcore_add_pos=False,context=False,
                 target_embed_dimension=1024,pos_weight=1,mode='cpu',global_pca=32,global_win=8,visible=False,
                 bank_path=None,
                 global_backbone_name='wideresnet50',gobal_layers_to_extract_from=['layer1'],
                 kernel_size=5,gauss_sigma=1):
        super(PatchCore_residual, self).__init__()

        backbone = backbones.load(backbone_name)

        img_size = (IMAGE_SIZE[1] // stride,IMAGE_SIZE[2]//stride)

        nn_method = common.FaissNN(on_gpu=True, num_workers=4)
        sampler = ApproximateGreedyCoresetSampler(k_ratio, device)

        patchcore_instance = Coreset_foreground(device,ref_num_patches=img_size,mode=mode,
                                       gauss_sigma=gauss_sigma,kernel_size=kernel_size,
                                       add_pos_embed=patchcore_add_pos,context=context,pos_weight=pos_weight,visible=visible)

        patchcore_instance.load(
            backbone=backbone,
            layers_to_extract_from=layers_to_extract_from,
            device=device,
            input_shape=IMAGE_SIZE,
            pretrain_embed_dimension=target_embed_dimension,
            target_embed_dimension=target_embed_dimension,
            patchsize=1,
            featuresampler=sampler,
            anomaly_scorer_num_nn=1,
            nn_method=nn_method,

        )

        patchcore_instance.fit(train_ok_loader,bank_path)
        self.retrieval_predictor = RetrievalPredictor(global_backbone_name, gobal_layers_to_extract_from,
                                                      pca_com=global_pca, window_size=global_win)
        self.retrieval_predictor.fit(train_ok_loader)


        self.patchcore_instance = patchcore_instance
        self.visible = visible
        if self.visible:
            self.train_ok_loader = train_ok_loader
        self.latency_list = []


    def forward(self, x):

        assert x.shape[0] == 1


        x = x.cuda()
        idxs = self.retrieval_predictor.transform(x)
        if self.visible:
            global_nn = 10
            plt.subplot(1,global_nn+1,1)
            plt.imshow(x[0].cpu().numpy().transpose((1, 2, 0)) * IMAGENET_STD + IMAGENET_MEAN)
            for i,id in enumerate(idxs[:global_nn]):
                plt.subplot(1,global_nn+1,i+2)
                plt.title(f'pca global {i}')
                # print(self.train_ok_loader.dataset[id]['image'][0].shape)
                plt.imshow(self.train_ok_loader.dataset[id]['image'].numpy().transpose((1, 2, 0)) * IMAGENET_STD + IMAGENET_MEAN)
            # print(idx.shape)
            plt.show()
        torch.cuda.synchronize()
        st = time.time()
        output = self.patchcore_instance._predict(
            x
        )

        torch.cuda.synchronize()
        t = time.time() - st
        self.latency_list.append(t)
        if len(self.latency_list) == 30:
            print(f'Latency: {np.mean(self.latency_list)}')
        return output, idxs

