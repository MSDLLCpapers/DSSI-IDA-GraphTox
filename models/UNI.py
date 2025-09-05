import timm
import torch
from typing import Union, List
import os

# Define the encode_image_featuremap function for UNI
def encode_image_featuremap(self, x):
    # Example implementation: Pass the input through the model's forward method
    return self.forward_features(x)

def load_UNI(model_ckp_path, device: Union[str, torch.device] = "cuda" if torch.cuda.is_available() else "cpu", **kwargs):
    
    model = timm.create_model(
        "vit_large_patch16_224", img_size=224, patch_size=16, init_values=1e-5, num_classes=0, dynamic_img_size=True
    )
    model.load_state_dict(torch.load(model_ckp_path, map_location="cpu"), strict=True)

    # Add the encode_image_featuremap attribute to the model
    model.encode_image_featuremap = encode_image_featuremap.__get__(model)
    print(model)
    return model

def load_UNIv2(model_ckp_path, device: Union[str, torch.device] = "cuda" if torch.cuda.is_available() else "cpu", **kwargs):
    
    timm_kwargs = {
           'model_name': 'vit_giant_patch14_224',
           'img_size': 224,
           'patch_size': 14,
           'depth': 24,
           'num_heads': 24,
           'init_values': 1e-5,
           'embed_dim': 1536,
           'mlp_ratio': 2.66667*2,
           'num_classes': 0,
           'no_embed_class': True,
           'mlp_layer': timm.layers.SwiGLUPacked,
           'act_layer': torch.nn.SiLU,
           'reg_tokens': 8,
           'dynamic_img_size': True
       }
    model = timm.create_model(pretrained=False, **timm_kwargs)
    model.load_state_dict(torch.load(model_ckp_path,map_location="cpu"), strict=True)

    # Add the encode_image_featuremap attribute to the model
    model.encode_image_featuremap = encode_image_featuremap.__get__(model)
    print(model)
    return model