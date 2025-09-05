# this file defines the way to use our own multi-res foundation model

from omegaconf import OmegaConf

from . import vision_transformer_multiRes as vits_multiRes

from urllib.parse import urlparse

import numpy as np
import torch
from torch import nn


def load_pretrained_weights(model, pretrained_weights, checkpoint_key):
    if urlparse(pretrained_weights).scheme:  # If it looks like an URL
        state_dict = torch.hub.load_state_dict_from_url(pretrained_weights, map_location="cpu")
    else:
        state_dict = torch.load(pretrained_weights, map_location="cpu")
    if checkpoint_key is not None and checkpoint_key in state_dict:
        state_dict = state_dict[checkpoint_key]
    # remove `module.` prefix
    state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
    # remove `backbone.` prefix induced by multicrop wrapper
    state_dict = {k.replace("backbone.", ""): v for k, v in state_dict.items()}
    msg = model.load_state_dict(state_dict, strict=False)
 


def build_multires_model(args, only_teacher=False, img_size=224):
    args.arch = args.arch.removesuffix("_memeff")
    if "vit" in args.arch:
        vit_kwargs = dict(
            img_size=img_size,
            patch_size=args.patch_size,
            init_values=args.layerscale,
            ffn_layer=args.ffn_layer,
            block_chunks=args.block_chunks,
            qkv_bias=args.qkv_bias,
            proj_bias=args.proj_bias,
            ffn_bias=args.ffn_bias,
            num_register_tokens=args.num_register_tokens,
            interpolate_offset=args.interpolate_offset,
            interpolate_antialias=args.interpolate_antialias,
        )
        teacher = vits_multiRes.__dict__[args.arch](**vit_kwargs) #lin: student is the same vit as teacher but with less depth (less vit blocks)
        if only_teacher:
            return teacher, teacher.embed_dim
        student = vits_multiRes.__dict__[args.arch](**vit_kwargs) # student is the same as teacher here
        embed_dim = student.embed_dim
    return student, teacher, embed_dim

# Define the encode_image_featuremap function
def encode_image_featuremap(self, x):
    # Example implementation: Pass the input through the model's forward method
    return self.forward_features(x)

def load_own_multi(config_file, pretrained_weights):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # this function construct the encoder structure and load the weights
    config =  OmegaConf.load(config_file)
    student,teacher,_= build_multires_model(config.student, only_teacher=False, img_size=config.crops.global_crops_size)
    load_pretrained_weights(teacher, pretrained_weights, "teacher")
    # Add the encode_image_featuremap attribute to the model
    teacher.encode_image_featuremap = encode_image_featuremap.__get__(teacher)
    student.encode_image_featuremap = encode_image_featuremap.__get__(student)
    return teacher.to(device),student.to(device)
    




