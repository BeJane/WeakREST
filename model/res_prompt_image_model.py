import timm
import torch
import torch.nn as nn

from model.feature_detector import Base_detector
from model.loss import semi_loss, focal_loss
from model.swin_prompt import SpatialImageLanguageAttention
from model.util import prepocess_residual
from model.vison_transformer import VisionTransformer
from model.zero_conv import make_zero_conv

class ResPromptImageModel(timm.models.swin_transformer.SwinTransformer):

    def __init__( self,img_size, stride,in_chans,num_classes,window_size,
                             patch_size, embed_dim, depths,residual_method,num_heads):
        super().__init__(global_pool='', img_size=img_size,in_chans=in_chans,num_classes=num_classes,
                                            window_size=window_size,patch_size=patch_size,embed_dim=embed_dim,depths=depths,num_heads=num_heads)
        backbone_params = dict(
            img_size=(img_size[0]*stride, img_size[1]*stride),
            patch_size=(16, 16),
            in_chans=3,
            embed_dim=768,
            depth=12,
            num_heads=12,
            mlp_ratio=4,
            qkv_bias=True,
        )

        self.image_backbone = VisionTransformer(**backbone_params)
        self.neck = nn.Conv2d(768,embed_dim,kernel_size=1)
        self.zero_conv = make_zero_conv(embed_dim)
        self.gate = nn.Sequential(nn.Conv2d(embed_dim,embed_dim,kernel_size=1),
                                  nn.Tanh())

        self.stride = stride
        self.patch_size = patch_size
        self.img_size = img_size
        self.residual_method = residual_method

        assert len(self.layers) == 1
        self.residual_language = nn.ModuleList()
        for i in range(depths[0] + 1):
            self.residual_language.append(
                SpatialImageLanguageAttention(v_in_channels=embed_dim, l_in_channels=512,
                                              key_channels=embed_dim, value_channels=embed_dim))

        print(f'model residual:{self.residual_method}')

    def forward_features(self, x,prompt):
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
        B,N,C = x.shape
        grid_size =  self.patch_embed.grid_size
        x = x.transpose(-1,-2).reshape(B,C,grid_size[0],grid_size[1])
        return x


    def forward(self, x, image,prompt):

        x = prepocess_residual(x, self.residual_method)
        x = self.forward_features(x,prompt)

        image_features = self.image_backbone.forward_backbone(image)
        B, N, C = image_features.shape
        grid_size = self.image_backbone.patch_embed.grid_size

        image_features = image_features.transpose(-1,-2).view(B, C, grid_size[0], grid_size[1])
        image_features = nn.functional.interpolate(image_features,(x.shape[2],x.shape[3]), mode='bilinear', align_corners=True)
        image_features = self.neck(image_features)
        image_features = self.zero_conv(image_features) * self.gate(image_features)
        x = x + image_features

        x = x.flatten(2).transpose(1,2)
        logits = self.forward_head(x)

        return logits

class ResPromptImageDetector(Base_detector):
    def __init__(self,image_size, stride = 8,patch_size=(1,1),residual_method='square',in_chans=1024,
                 num_classes=2,embed_dim=1024,window_size=4,depths=(4,),num_heads=(32,)):
        super(ResPromptImageDetector, self).__init__(image_size, stride,patch_size)
        self.out_stride = stride//len(depths)
        self.vit = ResPromptImageModel(img_size=self.vit_img_size, stride=self.out_stride,in_chans=in_chans,num_classes=num_classes,window_size=window_size,
                             patch_size=patch_size, embed_dim=embed_dim, depths=depths,residual_method=residual_method,
                       num_heads=num_heads)

    def forward(self, feature_residual,image,prompt,img_gts=None, if_train=False,args=None,iteration=None,semi=False,semi_label=False):
        feature_residual = feature_residual.to('cuda',non_blocking=True)
        image = image.to('cuda',non_blocking=True)
        prompt = prompt.to('cuda',non_blocking=True)
        if img_gts is not None:

            masks = self.get_gt(img_gts, semi_label, args)

        # if if_train and args.aug:
        #     feature_residual = self.aug(feature_residual,args)
        #
        # if if_train and args.new_aug is not  None:
        #     feature_residual = self.new_aug(feature_residual,args)

        if if_train:
            # if (args.aug or args.new_aug is not None) and not semi:
            #     feature_residual = feature_residual.reshape(-1, args.feature_channel, *feature_residual.shape[2:])
            #     masks = torch.cat([masks]*args.k,dim=1)
            #     masks = masks.view(feature_residual.shape[0],-1,*masks.shape[2:])# torch.Size([75, 2, 32, 32])
            if semi:

                feature_residual,masks,label_kinds  = self.guess_mixup(feature_residual,masks,args)


            masks = masks.to('cuda',non_blocking=True)

        logits = self.vit(feature_residual,image,prompt)
        if if_train:

            logits = logits.reshape(-1, 2)

            if semi:


                loss =  semi_loss(logits,masks,label_kinds,iteration,args)

            else:

                masks = masks.view(-1)
                logits = torch.cat([logits[masks == 1], logits[masks == 0]])
                masks = torch.cat([masks[masks == 1], masks[masks == 0]])
                loss = focal_loss(logits, masks, alpha=args.focal_loss_alpha,
                                  gamma=args.focal_loss_gamma,beta=args.focal_loss_beta)

            return loss

        return logits
