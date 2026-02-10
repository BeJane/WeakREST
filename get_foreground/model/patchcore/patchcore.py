"""PatchCore and PatchCore detection methods."""
import logging
import math
import os
import pickle
import time
from glob import glob

import kornia.filters
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import tqdm
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from . import backbones
from . import  common
from . import  sampler
from ..images import IMAGENET_STD, IMAGENET_MEAN
from ..pos_embed import get_2d_sincos_pos_embed


LOGGER = logging.getLogger(__name__)


class Coreset_foreground(torch.nn.Module):
    def __init__(self, device, save_patch_scores=False,save_residuals=False,ref_num_patches=None,add_pos_embed=True,
                 context=True,context_weight=1,visible=False,pos_weight=1,mode='cpu',pca_com=0.95,kernel_size=5,gauss_sigma=1):
        """PatchCore anomaly detection class."""
        super(Coreset_foreground, self).__init__()
        self.device = device
        self.save_patch_scores = save_patch_scores
        self.save_residuals = save_residuals
        self.ref_num_patches = ref_num_patches

        self.pos_embed = None
        self.add_pos_embed = add_pos_embed
        self.context = context # 几何特征，直方图
        self.context_weight = context_weight
        self.pos_weight = pos_weight
        self.pca_com = pca_com
        self.mode = mode
        self.visible = visible
        # 高斯模糊的参数
        self.kernel_size = kernel_size
        self.sigma = torch.tensor([[gauss_sigma,gauss_sigma]])  # 标准差
        print(f'Add position embedding: {add_pos_embed}! Weight={self.pos_weight} !')
        print(f'Add position context: {context}! Weight={self.context_weight}')
    def load(
        self,
        backbone,
        layers_to_extract_from,
        device,
        input_shape,
        pretrain_embed_dimension,
        target_embed_dimension,
        patchsize=3,
        patchstride=1,
        anomaly_score_num_nn=1,
        featuresampler=sampler.IdentitySampler(),
        **kwargs,
    ):
        self.backbone = backbone.to(device)
        self.layers_to_extract_from = layers_to_extract_from
        self.input_shape = input_shape

        self.device = device
        self.patch_maker = PatchMaker(patchsize, stride=patchstride)

        self.forward_modules = torch.nn.ModuleDict({})

        feature_aggregator = common.NetworkFeatureAggregator(
            self.backbone, self.layers_to_extract_from, self.device
        )
        feature_dimensions = feature_aggregator.feature_dimensions(input_shape)
        self.forward_modules["feature_aggregator"] = feature_aggregator

        preprocessing = common.Preprocessing(
            feature_dimensions, pretrain_embed_dimension
        )
        self.forward_modules["preprocessing"] = preprocessing

        self.target_embed_dimension = target_embed_dimension
        preadapt_aggregator = common.Aggregator(
            target_dim=target_embed_dimension
        )

        _ = preadapt_aggregator.to(self.device)

        self.forward_modules["preadapt_aggregator"] = preadapt_aggregator
        # if self.mode == 'gpu':

        self.anomaly_scorer = common.NearestNeighbourScorer_gpu(
            n_nearest_neighbours=anomaly_score_num_nn
        )

        # else:
        #     self.anomaly_scorer = common.NearestNeighbourScorer(
        #     n_nearest_neighbours=anomaly_score_num_nn, nn_method=nn_method
        # )

        self.anomaly_segmentor = common.RescaleSegmentor(
            device=self.device, target_size=input_shape[-2:]
        )

        self.featuresampler = featuresampler

    def embed(self, data):
        if isinstance(data, torch.utils.data.DataLoader):
            features = []
            for image in data:
                if isinstance(image, dict):
                    image = image["image"]
                with torch.no_grad():
                    input_image = image.to(torch.float).to(self.device)
                    features.append(self._embed(input_image))
            return features
        return self._embed(data)

    def _embed(self, images,context=None,provide_patch_shapes=False,mode='gpu'):
        """Returns feature embeddings for images."""

        def _detach(features):
            # if detach:
            if mode == 'gpu':
                return features.detach()
            return features.cpu().detach()
            # return features

        _ = self.forward_modules["feature_aggregator"].eval()
        with torch.no_grad():
            features = self.forward_modules["feature_aggregator"](images)
        # print(features[self.layers_to_extract_from[0]].shape) # b,c,h,w
        features = [features[layer] for layer in self.layers_to_extract_from]
        if features[0].dim() == 3:#vit
            features = [f.transpose(1,2)[:,:,1:] for f in features]
            features = [f.reshape(*f.shape[:2],int(math.sqrt(f.shape[2])),int(math.sqrt(f.shape[2]))) for f in features]
        features = [
            self.patch_maker.patchify(x, return_spatial_info=True) for x in features
        ]
        patch_shapes = [x[1] for x in features]
        # print(patch_shapes)# [[32, 32], [16, 16]]
        features = [x[0] for x in features]
        if self.ref_num_patches is None:
            self.ref_num_patches = patch_shapes[0]

        for i in range(0, len(features)):

            _features = features[i]
            patch_dims = patch_shapes[i]
            if (patch_dims[0],patch_dims[1]) == self.ref_num_patches :continue
            # TODO(pgehler): Add comments
            _features = _features.reshape(
                _features.shape[0], patch_dims[0], patch_dims[1], *_features.shape[2:]
            )
            _features = _features.permute(0, -3, -2, -1, 1, 2)
            perm_base_shape = _features.shape

            _features = _features.reshape(-1, *_features.shape[-2:])
            _features = F.interpolate(
                _features.unsqueeze(1),
                size=(self.ref_num_patches[0], self.ref_num_patches[1]),
                mode="bilinear",
                align_corners=False,
            )
            _features = _features.squeeze(1)
            _features = _features.reshape(
                *perm_base_shape[:-2], self.ref_num_patches[0], self.ref_num_patches[1]
            )
            _features = _features.permute(0, -2, -1, 1, 2, 3)
            _features = _features.reshape(len(_features), -1, *_features.shape[-3:])
            features[i] = _features # b,1024,1024,3,3
            # print(features[i].shape)
        features = [x.reshape(-1, *x.shape[-3:]) for x in features]

        # print(features[0].shape) # 8192,512,3,3
        # As different feature backbones & patching provide differently
        # sized features, these are brought into the correct form here.
        features = self.forward_modules["preprocessing"](features)
        features = self.forward_modules["preadapt_aggregator"](features)# 8192,1024
        if self.add_pos_embed:
            if self.pos_embed is None:
                self.pos_embed = get_2d_sincos_pos_embed(features.shape[-1],self.ref_num_patches,cls_token=False)
                self.pos_embed = torch.tensor(self.pos_embed)
            features = features.reshape(-1,self.pos_embed.shape[0],features.shape[-1]) + self.pos_embed.type_as(features)*self.pos_weight
            features =features.reshape(-1,features.shape[-1])
        if self.context and (not self.add_pos_embed):
            context = context.permute(0,3,1,2)
            context = F.interpolate(
                context,
                size=(self.ref_num_patches[0], self.ref_num_patches[1]),
                mode="bilinear",
                align_corners=False,
            )
            context = context.permute(0,2,3,1).reshape(features.shape[0],-1)
            # print(context.shape,features.shape)
            features = torch.cat([features, context.type_as(features)*self.context_weight],dim=1)

        if provide_patch_shapes:
            return _detach(features), patch_shapes
        return _detach(features)

    def fit(self, training_data,bankpath):
        """PatchCore training.

        This function computes the embeddings of the training data and fills the
        memory bank of SPADE.
        """
        self._fill_memory_bank(training_data,bankpath)

    def _fill_memory_bank(self, input_data,bankpath):
        """Computes and sets the support features for SPADE."""
        _ = self.forward_modules.eval()
        print("build bank")

        def _image_to_features(input_image,context=None):
            with torch.no_grad():
                input_image = input_image.to(torch.float).to(self.device)
                return self._embed(input_image,context,mode=self.mode)
        if bankpath is not  None and os.path.exists(bankpath):
            print(f"Loading foreground bank from {bankpath}")
            with open(bankpath,'rb') as f:
                info = pickle.load(f)
                self.coef = info['coef']
                self.intercept = info['intercept']
                self.lda_max = info['lda_max']
                self.lda_min = info['lda_min']
        else:
            features = []
            images = []
            if self.context: contexts = []
            with tqdm.tqdm(
                input_data, desc="Computing support features...", position=1, leave=False
            ) as data_iterator:
                for batch in data_iterator:
                    if isinstance(batch, dict):
                        image = batch["image"]
                        if self.context:
                            context = batch["feature"]
                            contexts.append(context)
                        else:
                            context = None
                    images.append(image)
                    features.append(_image_to_features(image,context))
            if self.mode == 'gpu':
                features = torch.concat(features, dim=0)
            else:
                features = torch.from_numpy(np.concatenate(features, axis=0))
            print(features.shape)
            if features.shape[0] >1000000:
                subset_indices = np.random.choice(
                    features.shape[0], 1000000, replace=False
                )
                sub_features=features[subset_indices]
                _, sample_indices = self.featuresampler.run(sub_features.cuda())
                sample_indices = subset_indices[sample_indices]
            else:
                _, sample_indices = self.featuresampler.run(features.cuda())
            # if bankpath is not None:
            #     with open(bankpath,'wb') as f:
            #         pickle.dump({'sample_indices':sample_indices,
            #                      'sample_features':features,
            #                      # 'sample_pca_features':self.sample_pca_features,
            #                      # 'sample_image_indices': self.sample_image_indices,
            #                      # 'pca':self.pca,
            #                      # 'images':self.images}
            #                      },f)
            sample_masks = torch.zeros((features.shape[0], 1))
            sample_masks[sample_indices] = 1
            sample_masks = sample_masks.view(-1,self.ref_num_patches[0],self.ref_num_patches[1]).unsqueeze(1)


            # 应用高斯模糊
            blurred_masks = kornia.filters.gaussian_blur2d(sample_masks, self.kernel_size, self.sigma)
            fg_masks = (blurred_masks - torch.min(blurred_masks))/(torch.max(blurred_masks) - torch.min(blurred_masks)) - torch.rand_like(blurred_masks)*0.1
            bg_masks = 1 - blurred_masks
            bg_masks = (bg_masks - torch.min(bg_masks))/(torch.max(bg_masks) - torch.min(bg_masks)) - torch.rand_like(blurred_masks)*0.1
            H,W = bg_masks.shape[-2:]
            h_b = round(H * 0.15)
            w_b = round(W * 0.15)
            boundary_mask = torch.zeros((H, W))
            boundary_mask[h_b:H - h_b, w_b:W - w_b] = 1
            fg_masks = fg_masks * boundary_mask
            h_b = round(H * 0.05)
            w_b = round(W * 0.05)
            boundary_mask[h_b:H - h_b, w_b:W - w_b] = 1
            bg_masks = bg_masks * (1 - boundary_mask)
            # for i in range(blurred_masks.shape[0]):
            #     plt.subplot(1,3,1)
            #     plt.imshow(input_data.dataset[i]['image'].numpy().transpose((1, 2, 0)) * IMAGENET_STD + IMAGENET_MEAN)
            #     plt.subplot(1,3,2)
            #     plt.imshow(fg_masks[i,0])
            #     plt.title('normalized blur - random')
            #     plt.subplot(1,3,3)
            #     plt.imshow(bg_masks[i,0])
            #     plt.show()
            _, fg_indices = torch.topk(fg_masks.flatten(), 2000, 0, largest=True)
            print(fg_masks.flatten()[fg_indices])
            _, bg_indices = torch.topk(bg_masks.flatten(), 2000, 0, largest=True)
            sample_features = torch.concat([features[fg_indices],features[bg_indices]])
            print(features.shape)

            # self.pca = pca_torch.PCA_torch(n_components=self.pca_com)
            # if self.mode == 'cpu':
            #     features= self.pca.fit_transform(features)
            #
            # else:
            #     features = self.pca.fit_transform(features.cpu().numpy())
            # print(f'PCA: {features.shape}')
            self.lda = LinearDiscriminantAnalysis()
            self.lda.fit(sample_features.cpu().numpy(),np.concatenate([np.ones(2000),np.zeros(2000)]))
            self.coef = torch.from_numpy(self.lda.coef_.T).to(self.device)
            self.intercept = torch.from_numpy(self.lda.intercept_).to(self.device)
            pred = features.to(self.device) @ self.coef + self.intercept
            self.lda_min = torch.min(pred)
            self.lda_max = torch.max(pred)

            pred = pred.reshape(-1, *self.ref_num_patches)
            # plt.subplot(1,2,1)
            # plt.title('sigmoid')
            # plt.imshow(torch.sigmoid((pred - self.lda_min)/(self.lda_max - self.lda_min))[0].cpu())
            pred = torch.clamp(pred, self.lda_min, self.lda_max)

            pred = (pred - self.lda_min) / (self.lda_max - self.lda_min)
            if bankpath is not None:
                with open(bankpath,'wb') as f:
                    pickle.dump({'coef':self.coef,'intercept':self.intercept,
                                 'lda_min':self.lda_min,'lda_max':self.lda_max,'train_pred':pred},f)
    #

    def _predict(self, images ):

        images = images.to(torch.float).to(self.device)

        _ = self.forward_modules.eval()

        batchsize,c,h,w = images.shape
        with torch.no_grad():
            features, patch_shapes = self._embed(images, provide_patch_shapes=True)
            # torch.cuda.synchronize()
            # start = time.time()
            # features = self.pca.transform(features)
            pred = features @ self.coef + self.intercept
            pred = pred.reshape(batchsize,*self.ref_num_patches)
            # plt.subplot(1,2,1)
            # plt.title('sigmoid')
            # plt.imshow(torch.sigmoid((pred - self.lda_min)/(self.lda_max - self.lda_min))[0].cpu())
            pred = torch.clamp(pred,self.lda_min,self.lda_max)

            pred = (pred - self.lda_min)/(self.lda_max - self.lda_min)

            # plt.subplot(1,2,2)
            # plt.title('clip')
            # plt.imshow(pred[0].cpu())
            # plt.show()

        return pred

# Image handling classes.
class PatchMaker:
    def __init__(self, patchsize, stride=None):
        self.patchsize = patchsize
        self.stride = stride

    def patchify(self, features, return_spatial_info=False):
        """Convert a tensor into a tensor of respective patches.
        Args:
            x: [torch.Tensor, bs x c x w x h]
        Returns:
            x: [torch.Tensor, bs * w//stride * h//stride, c, patchsize,
            patchsize]
        """
        padding = int((self.patchsize - 1) / 2)
        unfolder = torch.nn.Unfold(
            kernel_size=self.patchsize, stride=self.stride, padding=padding, dilation=1
        )
        unfolded_features = unfolder(features)
        number_of_total_patches = []
        for s in features.shape[-2:]:
            n_patches = (
                s + 2 * padding - 1 * (self.patchsize - 1) - 1
            ) / self.stride + 1
            number_of_total_patches.append(int(n_patches))
        unfolded_features = unfolded_features.reshape(
            *features.shape[:2], self.patchsize, self.patchsize, -1
        )
        unfolded_features = unfolded_features.permute(0, 4, 1, 2, 3)

        if return_spatial_info:
            return unfolded_features, number_of_total_patches
        return unfolded_features

    def unpatch_scores(self, x, batchsize):
        return x.reshape(batchsize, -1, *x.shape[1:])

    def score(self, x):
        was_numpy = False
        if isinstance(x, np.ndarray):
            was_numpy = True
            x = torch.from_numpy(x)
        while x.ndim > 1:
            x = torch.max(x, dim=-1).values
        if was_numpy:
            return x.numpy()
        return x