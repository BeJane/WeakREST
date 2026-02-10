
import torch
import torch.nn as nn

from model.feature_detector import Base_detector
from model.loss import semi_loss, focal_loss
from model.util import prepocess_residual
from model.vison_transformer import VisionTransformer
from model.zero_conv import make_zero_conv



class ImageModel(nn.Module):

    def __init__( self,img_size, stride,num_classes):
        super(ImageModel, self).__init__()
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
        self.head = nn.Linear(768,num_classes)
        self.out_size = img_size

    def forward(self,residual,  image):

        image_features = self.image_backbone.forward_backbone(image)
        image_features = self.head(image_features)
        B, N, C = image_features.shape
        grid_size = self.image_backbone.patch_embed.grid_size

        image_features = image_features.transpose(-1,-2).view(B, C, grid_size[0], grid_size[1])
        image_features = nn.functional.interpolate(image_features,(self.out_size[0],self.out_size[1]), mode='bilinear', align_corners=True)
        image_features = image_features.flatten(2).transpose(1,2)

        return image_features

