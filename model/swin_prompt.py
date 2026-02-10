import random

import numpy as np
import torch
import torch.nn as nn

import timm.models.vision_transformer

from model.feature_detector import Base_detector
from model.loss import focal_loss, semi_loss
from model.util import prepocess_residual, random_masking


class SpatialImageLanguageAttention(nn.Module):
    def __init__(self, v_in_channels, l_in_channels, key_channels, value_channels, out_channels=None, num_heads=1):
        super(SpatialImageLanguageAttention, self).__init__()
        # x shape: (B, H*W, v_in_channels)
        # l input shape: (B, l_in_channels)
        self.v_in_channels = v_in_channels
        self.l_in_channels = l_in_channels
        self.out_channels = out_channels
        self.key_channels = key_channels
        self.value_channels = value_channels
        self.num_heads = num_heads
        if out_channels is None:
            self.out_channels = self.value_channels

        # Keys: language features: (B, l_in_channels, #words)
        # avoid any form of spatial normalization because a sentence contains many padding 0s
        self.f_key = nn.Sequential(
            nn.Linear(self.l_in_channels, self.key_channels),
        )

        # Queries: visual features: (B, H*W, v_in_channels)
        self.f_query = nn.Sequential(
            nn.Conv1d(self.v_in_channels, self.key_channels, kernel_size=1, stride=1),
            nn.InstanceNorm1d(self.key_channels),
        )

        # Values: language features: (B, l_in_channels, #words)
        self.f_value = nn.Sequential(
            nn.Linear(self.l_in_channels, self.value_channels),
        )

        # Out projection
        self.W = nn.Sequential(
            nn.Conv1d(self.value_channels, self.out_channels, kernel_size=1, stride=1),
            nn.InstanceNorm1d(self.out_channels),
        )

    def forward(self, x, l):
        # x shape: (B, H*W, v_in_channels)
        # l input shape: (B, l_in_channels, N_l)
        # l_mask shape: (B, N_l, 1)
        B, HW = x.size(0), x.size(1)
        x = x.permute(0, 2, 1)  # (B, key_channels, H*W)

        query = self.f_query(x)  # (B, key_channels, H*W) if Conv1D
        query = query.permute(0, 2, 1)  # (B, H*W, key_channels)
        key = self.f_key(l)  # (B, key_channels, N_l)
        value = self.f_value(l)  # (B, self.value_channels, N_l)
        # if l_mask is not None:
        #     l_mask = l_mask.permute(0, 2, 1)  # (B, N_l, 1) -> (B, 1, N_l)
        #     key = key * l_mask  # (B, key_channels, N_l)
        #     value = value * l_mask  # (B, self.value_channels, N_l)
        n_l =1 # value.size(-1)
        query = query.reshape(B, HW, self.num_heads, self.key_channels//self.num_heads).permute(0, 2, 1, 3)
        # (b, num_heads, H*W, self.key_channels//self.num_heads)

        key = key.reshape(B, self.num_heads, self.key_channels//self.num_heads, n_l)
        # (b, num_heads, self.key_channels//self.num_heads, n_l)
        value = value.reshape(B, self.num_heads, self.value_channels//self.num_heads, n_l)
        # # (b, num_heads, self.value_channels//self.num_heads, n_l)
        # l_mask = l_mask.unsqueeze(1)  # (b, 1, 1, n_l)

        sim_map = torch.matmul(query, key)  # (B, self.num_heads, H*W, N_l)
        sim_map = (self.key_channels ** -.5) * sim_map  # scaled dot product

        # sim_map = sim_map + (1e4*l_mask - 1e4)  # assign a very small number to padding positions
        sim_map = torch.nn.functional.softmax(sim_map, dim=-1)  # (B, num_heads, h*w, N_l)
        out = torch.matmul(sim_map, value.permute(0, 1, 3, 2))  # (B, num_heads, H*W, self.value_channels//num_heads)
        out = out.permute(0, 2, 1, 3).contiguous().reshape(B, HW, self.value_channels)  # (B, H*W, value_channels)
        out = out.permute(0, 2, 1)  # (B, value_channels, HW)
        out = self.W(out)  # (B, value_channels, HW)
        out = out.permute(0, 2, 1)  # (B, HW, value_channels)

        return out

class PromptSwin(timm.models.swin_transformer.SwinTransformer):

    def __init__(self, stride=8, residual_method='square',image_cls=False,**kwargs):
        super(PromptSwin, self).__init__(global_pool='',**kwargs)
        self.stride = stride
        self.patch_size = kwargs['patch_size']
        self.img_size = kwargs['img_size']
        self.residual_method = residual_method
        self.image_cls = image_cls
        if self.image_cls:
            self.image_head = nn.Linear(self.num_features, kwargs['num_classes'])
        print(f'model residual:{self.residual_method}')
        assert len(self.layers) == 1
        self.residual_language = nn.ModuleList()
        for i in range(kwargs['depths'][0] + 1):
            self.residual_language.append(
                SpatialImageLanguageAttention(v_in_channels=kwargs['embed_dim'], l_in_channels=512,
                                              key_channels=kwargs['embed_dim'], value_channels=kwargs['embed_dim']))


    def forward_features(self, x,prompt,mask_ratio=None):
        mask_pos = None
        if mask_ratio is not None:
            mask_pos= random_masking(x, mask_ratio)
            mask_pos = mask_pos.view(-1,1,*x.shape[2:])
            # print(x[mask_pos.squeeze()==1])
            x = x * mask_pos
            # mask_pos = mask_pos.flatten(1,3)
            # print(mask_pos.shape)
            # print(x.shape,mask_pos.shape)
            # print(x[mask_pos.squeeze()==1])
        x = self.patch_embed(x)
        x= x + self.residual_language[0](x,prompt)

        if self.absolute_pos_embed is not None:
            x = x + self.absolute_pos_embed
        x = self.pos_drop(x)

        for i, l in enumerate(self.layers[0].blocks):
            x = l(x)
            # print(prompt.shape)
            x = x + self.residual_language[i + 1](x, prompt)
        x = self.norm(x)  # B L C
        
        return x,mask_pos

    def forward(self, x,prompt, mask_ratio=None):

        x = prepocess_residual(x, self.residual_method)
        x,mask_pos = self.forward_features(x,prompt,mask_ratio)
        logits = self.forward_head(x)
        if self.image_cls:
            logits = (logits,self.image_head(x.mean(dim=1)))
        # if self.num_classes == 1:
        #     logits = torch.sigmoid(logits)
        if mask_ratio is not None:
            return logits,mask_pos
        return logits

class PromptSwinDetector(Base_detector):
    def __init__(self,image_size, stride = 8,patch_size=(1,1),residual_method='square',
                 slide_window=None,slide_stride=None,in_chans=1024,num_classes=2,embed_dim=1024,window_size=4,depths=(4,),num_heads=(32,),image_cls=False):
        super(PromptSwinDetector, self).__init__(image_size, stride,patch_size,
                                            slide_window,slide_stride)
        self.out_stride = stride//len(depths)
        self.image_cls = image_cls
        self.vit = PromptSwin(img_size=self.vit_img_size, stride=self.out_stride,in_chans=in_chans,num_classes=num_classes,window_size=window_size,
                             patch_size=patch_size, embed_dim=embed_dim, depths=depths,residual_method=residual_method,image_cls=image_cls,
                       num_heads=num_heads)
    def forward(self, feature_residual,prompt,img_gts=None, if_train=False,args=None,iteration=None,semi=False,semi_label=False):
        feature_residual = feature_residual.to('cuda',non_blocking=True)
        prompt = prompt.to('cuda',non_blocking=True)
        if img_gts is not None:

            masks = self.get_gt(img_gts, semi_label, args)

        if if_train and args.aug:
            feature_residual = self.aug(feature_residual,args)

        if if_train and args.new_aug is not  None:
            feature_residual = self.new_aug(feature_residual,args)

        if self.slide_window is not None:
            # print(feature_residual.shape)
            c = feature_residual.shape[1]


            feature_residual = torch.nn.functional.unfold(feature_residual, self.slide_window,
                                                          stride=self.slide_stride).transpose(1, 2).flatten(0, 1)
            feature_residual = feature_residual.view(-1, c, *self.slide_window)

            if if_train :
                masks = torch.nn.functional.unfold(masks, self.slide_window,
                                                   stride=self.slide_stride).transpose(1, 2).flatten(0, 1)
                masks = masks.view(-1, 1, *self.slide_window)
                # sample some slide window
                if args.sample_patch is not None:
                    if args.slide_stride == 1:
                        sample = np.random.choice(feature_residual.shape[0], args.sample_patch, False)
                    else:
                        sample = np.random.choice(feature_residual.shape[0],feature_residual.shape[0]//args.sample_patch,False)
                    feature_residual = feature_residual[sample]
                    masks = masks[sample]
                #
        # feature_residual = feature_residual.to('cuda',non_blocking=True)

        if if_train:
            if (args.aug or args.new_aug is not None) and not semi:
                feature_residual = feature_residual.reshape(-1, args.feature_channel, *feature_residual.shape[2:])
                masks = torch.cat([masks]*args.k,dim=1)
                masks = masks.view(feature_residual.shape[0],-1,*masks.shape[2:])# torch.Size([75, 2, 32, 32])
            if semi:

                feature_residual,masks,label_kinds  = self.guess_mixup(feature_residual,masks,args)


            masks = masks.to('cuda',non_blocking=True)
        # print(feature_residual.shape)
        if not if_train or args.mask_ratio is None:
            logits = self.vit(feature_residual,prompt)
            if self.image_cls:
                logits,cls_logits = logits[0],logits[1]
        else:
            mask_ratio = random.uniform(0, args.mask_ratio)
            logits,mask_pos = self.vit(feature_residual,prompt,mask_ratio)
            if self.image_cls:
                logits,cls_logits = logits[0],logits[1]
            mask_pos = mask_pos.view(*logits.shape[:2])
            logits = logits[mask_pos==1]
            if masks.ndim == 4:
                mask_pos = mask_pos.view(*masks.shape)
            if masks.ndim == 2:
                mask_pos = mask_pos.view(masks.shape[0])

            masks = masks[mask_pos==1]
            if semi:
                label_kinds = label_kinds[mask_pos.cpu()==1]
        if if_train:

            logits = logits.reshape(-1, 2)

            if self.image_cls:
                img_gts = (torch.max(masks.flatten(1),dim=1)[0]>0).long()

                cls_loss = focal_loss(cls_logits, img_gts, alpha=args.focal_loss_alpha,
                                  gamma=args.focal_loss_gamma,beta=args.focal_loss_beta)


            if semi:


                loss =  semi_loss(logits,masks,label_kinds,iteration,args)

            else:

                masks = masks.view(-1)
                logits = torch.cat([logits[masks == 1], logits[masks == 0]])
                masks = torch.cat([masks[masks == 1], masks[masks == 0]])
                loss = focal_loss(logits, masks, alpha=args.focal_loss_alpha,
                                  gamma=args.focal_loss_gamma,beta=args.focal_loss_beta)
            if self.image_cls:
                return loss+cls_loss
            return loss

        if self.image_cls:
            return logits,cls_logits

        return logits


