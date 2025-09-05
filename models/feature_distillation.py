#  "Copyright © 2025 Merck & Co., Inc., Rahway, NJ, USA and its affiliates. All rights reserved."
# the following code is adapted from "Contrastive Learning Rivals Masked Image Modeling in Fine-tuning via Feature Distillation". https://github.com/SwinTransformer/Feature-Distillation
# --------------------------------------------------------
from functools import partial

import torch
import torch.nn as nn
import torch.utils.checkpoint as checkpoint
from torchvision.transforms import Resize
from timm.models.layers import trunc_normal_

from .vision_transformer import VisionTransformer
from .UNI import load_UNI, load_UNIv2
from .multi_foundation import load_own_multi
from pdb import set_trace

from torch_geometric.data import Data 
from torch_geometric.utils import to_undirected
from torch_geometric.nn import GCNConv, TransformerConv
import torch.nn.functional as F
import torchvision.transforms as T
from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD

mean = torch.tensor(IMAGENET_DEFAULT_MEAN)
std = torch.tensor(IMAGENET_DEFAULT_STD)
normalize = T.Normalize(mean=mean, std=std)
unnormalize = T.Normalize(mean=-mean / std, std=1.0 / std)
normalize_clip = T.Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))

class GNN(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(GNN, self).__init__()
        self.conv1 = GCNConv(input_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, output_dim)
        self.attention = nn.Linear(output_dim, 1)
        self.residual = nn.Linear(input_dim, output_dim)

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        x_res = self.residual(x)  # Residual connection
        x = F.relu(self.conv1(x, edge_index))
        x = self.conv2(x, edge_index)
        x = x + x_res  # Add residual connection
        attention_weights = torch.softmax(self.attention(x), dim=0)
        x = x * attention_weights
        return x
    
# class GNN_new(nn.Module):
#     def __init__(self, input_dim,output_dim):
#         # print('############## input and output dim', input_dim, output_dim)
#         super(GNN_new, self).__init__()
#         self.conv1 = GCNConv(input_dim, output_dim)
#         self.residual = nn.Linear(input_dim, output_dim)

#     def forward(self, data):
#         x, edge_index = data.x, data.edge_index
#         x_res = self.residual(x)  # Residual connection
#         x = F.relu(self.conv1(x, edge_index))
#         x = x + x_res  # Add residual connection
#         return x
    
# class GNN_new(nn.Module):
#     def __init__(self, input_dim,output_dim):
#         # print('############## input and output dim', input_dim, output_dim)
#         super(GNN_new, self).__init__()
#         self.conv1 = GCNConv(input_dim, output_dim)
#         self.residual = nn.Linear(input_dim, output_dim)

#     def forward(self, data):
#         x, edge_index = data.x, data.edge_index
#         x = x.mean(dim=1)  # Mean pooling # Shape: [num_nodes, input_dim]
#         x_res = self.residual(x)  # Residual connection
#         x = F.relu(self.conv1(x, edge_index))
#         x = x + x_res  # Add residual connection
#         return x

# class GraphTransformerLayer(nn.Module):
#     def __init__(self, input_dim, output_dim, heads=8):
#         super(GraphTransformerLayer, self).__init__()
#         self.transformer = TransformerConv(input_dim, output_dim // heads, heads=heads)
#         self.residual = nn.Linear(input_dim, output_dim)
#         self.norm = nn.LayerNorm(output_dim)
#         self.relu = nn.ReLU()

#     def forward(self, data):
#         x, edge_index = data.x, data.edge_index
#         x = x.mean(dim=1)  # Mean pooling # Shape: [num_nodes, input_dim
#         out = self.transformer(x, edge_index)
#         res = self.residual(x)
#         out = self.norm(out)
#         out = self.relu(out)
#         out = out + res
#         return out

class VisionTransformerForFD(VisionTransformer):
    def __init__(self, use_checkpoint=False, **kwargs):
        super().__init__(**kwargs)

        assert self.num_classes == 0
        self.use_checkpoint = use_checkpoint

    def _trunc_normal_(self, tensor, mean=0., std=1.):
        trunc_normal_(tensor, mean=mean, std=std, a=-std, b=std)

    def forward(self, x):
        x = self.patch_embed(x)

        B, L, _ = x.shape
        if self.cls_token is not None:
            cls_tokens = self.cls_token.expand(B, -1, -1)  # stole cls_tokens impl from Phil Wang, thanks
            x = torch.cat((cls_tokens, x), dim=1)

        if self.pos_embed is not None:
            x = x + self.pos_embed
        x = self.pos_drop(x)

        rel_pos_bias = self.rel_pos_bias() if self.rel_pos_bias is not None else None
        for blk_idx, blk in enumerate(self.blocks):
            if self.use_checkpoint:
                x = checkpoint.checkpoint(blk, x, rel_pos_bias)
            else:
                x = blk(x, rel_pos_bias=rel_pos_bias)
        x = self.norm(x)

        return x




class FD(nn.Module):
    def __init__(self, config, encoder):
        super().__init__()
        self.encoder = encoder

        self.pred_feat = config.DEV.PRED_FEAT
        self.feat_after_norm = config.DEV.PRED_FEAT_AFTERNORM
        self.config = config

        if 'uni_' in config.DEV.PRED_FEAT.lower(): ## edit by Lin
            self.feature_model =  load_UNI(config.DEV.encoder_checkpoint)   
            embed_dim = 1024
        elif 'univ2_' in config.DEV.PRED_FEAT.lower(): ## edit by Lin
            embed_dim = 1536 
            self.feature_model =  load_UNIv2(config.DEV.encoder_checkpoint)          
        elif 'RA_multiRes' in config.DEV.PRED_FEAT: ## edit by Lin 
            config_path = config.DEV.encoder_config
            pretrain_path = config.DEV.encoder_checkpoint
            self.feature_model, self.encoder =  load_own_multi(config_path,pretrain_path)
            self.encoder.in_chans=[]
            embed_dim = 1024
        elif 'GraphTox' in config.DEV.PRED_FEAT: ## edit by Lin 
            config_path = config.DEV.encoder_config
            pretrain_path = config.DEV.encoder_checkpoint
            self.feature_model, self.encoder =  load_own_multi(config_path,pretrain_path)
            self.encoder.in_chans=[]
            embed_dim = 1024
        else:
            raise NotImplementedError
        for name, params in self.feature_model.named_parameters():
            params.requires_grad = False
 
        
        self.loss_feat = nn.SmoothL1Loss(beta=2.0)
        self.ln_tgt = nn.LayerNorm(embed_dim, elementwise_affine=False)
        self.decoder = nn.Sequential(
            nn.Conv1d(
                in_channels=self.encoder.num_features,
                out_channels=embed_dim, kernel_size=1),
        )

        self.in_chans = self.encoder.in_chans
        self.patch_size = self.encoder.patch_size
        

    def forward(self, x):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        #compute the teacher output
        self.feature_model.eval()
        if self.config.DEV.PRED_FEAT == 'RA_multiRes':
            z = self.encoder.encode_image_featuremap(x)
            x_rec = z['x_norm_patchtokens']
        elif self.config.DEV.PRED_FEAT == 'GraphTox':
            #extract the student feature
            img_temp ,_ = x[0]
            batch_size = img_temp.size(0)
            img_list_batch = []
            x_rec = []
            x_tgt = []
            for b in range(batch_size):
                img_list = [ (img[b],res[b]) for img,res in x if not torch.all(img[b,:] == 0)]
                img_list_batch.append(img_list)
                z = self.encoder.encode_image_featuremap(img_list)
                x_rec.append(z['x_norm_patchtokens'])
                z_tgt = self.feature_model.encode_image_featuremap(img_list)
                if isinstance(z_tgt, dict):
                    z_tgt = z_tgt['x_norm_patchtokens']
                # z_tgt = self.ln_tgt(z_tgt)
                x_tgt.append(z_tgt)
        elif 'uni_graph' in self.config.DEV.PRED_FEAT or 'univ2_graph' in self.config.DEV.PRED_FEAT :
            # set_trace()
            temp_img,_ = x[0]
            batch_size = temp_img.size(0)
            # rearrange the input data to remove the empty placeholder
            img_list_batch = []
            x_rec = []
            x_tgt = []
            self.feature_model.eval()
            for b in range(batch_size):
                img_list = [ img[b] for img,res in x if not torch.all(img[b,:] == 0)]
                img_res_list = [ (img[b],res[b]) for img,res in x if not torch.all(img[b,:] == 0)]
                img_list_batch.append(img_res_list)
                img = torch.stack(img_list,dim=0).squeeze(dim=0)
                # img = img.to(device)
                # set_trace()
                z = self.encoder(img)
                z_rec = self.decoder(z.permute(0,2,1)).permute(0,2,1)
                z_tgt = self.feature_model.encode_image_featuremap(img)
                
                if 'univ2_' in self.config.DEV.PRED_FEAT.lower():
                    x_tgt.append(z_tgt[:,9:,:]) # only take patch tokens : exclude cls and 8 reg tokens
                    x_rec.append(z_rec[:,1:,:]) 
                    
                else:
                    x_rec.append(z_rec)
                    x_tgt.append(z_tgt)
        else:
            z = self.encoder(x)
            x_rec = self.decoder(z.permute(0,2,1)).permute(0,2,1)

        
        if 'graph' in self.config.DEV.PRED_FEAT.lower(): ## edit by Lin
            # print('###################### directely compare the difference between two set of image embeddings')
            # set_trace()
            loss = self.loss_feat(torch.stack(x_rec), torch.stack(x_tgt))
            # loss = loss.mean()
        else:
            with torch.no_grad():
                x_tgt = self.feature_model.encode_image_featuremap(x)
                if isinstance(x_tgt, dict):
                    x_tgt = x_tgt['x_norm_patchtokens']

                x_tgt = x_tgt.detach()
                x_tgt = self.ln_tgt(x_tgt)
            # set_trace()
            if 'univ2_' in self.config.DEV.PRED_FEAT.lower():
                x_tgt = x_tgt[:,9:,:] # only take patch tokens : exclude cls and 8 reg tokens
                x_rec = x_rec[:,1:,:]

            loss = self.loss_feat(x_rec, x_tgt)
            loss = loss.mean()
        return {'loss': loss}


    @torch.jit.ignore
    def no_weight_decay(self):
        if hasattr(self.encoder, 'no_weight_decay'):
            return {'encoder.' + i for i in self.encoder.no_weight_decay()}
        return {}

    @torch.jit.ignore
    def no_weight_decay_keywords(self):
        if hasattr(self.encoder, 'no_weight_decay_keywords'):
            return self.encoder.no_weight_decay_keywords()
        return {}


def build_fd(config):
    model_type = config.MODEL.TYPE
    
    if model_type == 'vit':
        encoder = VisionTransformerForFD(
            img_size=config.DATA.IMG_SIZE,
            patch_size=config.MODEL.VIT.PATCH_SIZE,
            in_chans=config.MODEL.VIT.IN_CHANS,
            num_classes=0,
            embed_dim=config.MODEL.VIT.EMBED_DIM,
            depth=config.MODEL.VIT.DEPTH,
            num_heads=config.MODEL.VIT.NUM_HEADS,
            mlp_ratio=config.MODEL.VIT.MLP_RATIO,
            qkv_bias=config.MODEL.VIT.QKV_BIAS,
            with_k_bias=config.DEV.VIT_WITHKBIAS,
            drop_rate=config.MODEL.DROP_RATE,
            drop_path_rate=config.MODEL.DROP_PATH_RATE,
            norm_layer=partial(nn.LayerNorm, eps=1e-6),
            init_values=config.MODEL.VIT.INIT_VALUES,
            use_abs_pos_emb=config.MODEL.VIT.USE_APE,
            use_rel_pos_bias=config.MODEL.VIT.USE_RPB,
            use_shared_rel_pos_bias=config.MODEL.VIT.USE_SHARED_RPB,
            use_mean_pooling=config.MODEL.VIT.USE_MEAN_POOLING,
            with_cls_token=config.MODEL.VIT.WITH_CLS_TOKEN,
            use_checkpoint=config.TRAIN.USE_CHECKPOINT)
    elif model_type == 'multi_vit':
        encoder = []
    else:
        raise NotImplementedError(f"Unknown pre-train model: {model_type}")

    model = FD(config=config, encoder=encoder)

    return model


class FD_Anomaly(nn.Module):
    def __init__(self, config, encoder):
        super().__init__()
        self.encoder = encoder

        self.pred_feat = config.DEV.PRED_FEAT
        self.feat_after_norm = config.DEV.PRED_FEAT_AFTERNORM
        self.config = config
        
        # pred target is feature
        if 'uni_' in config.DEV.PRED_FEAT.lower(): ## edit by Lin
            self.feature_model =  load_UNI(config.DEV.encoder_checkpoint)   
            embed_dim = 1024
        elif 'univ2_' in config.DEV.PRED_FEAT.lower(): ## edit by Lin
            embed_dim = 1536 
            self.feature_model =  load_UNIv2(config.DEV.encoder_checkpoint)          
        elif 'RA_multiRes' in config.DEV.PRED_FEAT: ## edit by Lin 
            config_path = config.DEV.encoder_config
            pretrain_path = config.DEV.encoder_checkpoint
            self.feature_model, self.encoder =  load_own_multi(config_path,pretrain_path)
            self.encoder.in_chans=[]
            embed_dim = 1024
        elif 'GraphTox' in config.DEV.PRED_FEAT: ## edit by Lin 
            config_path = config.DEV.encoder_config
            pretrain_path = config.DEV.encoder_checkpoint
            self.feature_model, self.encoder =  load_own_multi(config_path,pretrain_path)
            self.encoder.in_chans=[]
            embed_dim = 1024
        else:
            raise NotImplementedError
        for name, params in self.feature_model.named_parameters():
            params.requires_grad = False

       
        # set_trace()
        self.loss_feat = nn.SmoothL1Loss(beta=2.0,reduction='none')
        self.ln_tgt = nn.LayerNorm(embed_dim, elementwise_affine=False)
        self.decoder = nn.Sequential(
            nn.Conv1d(
                in_channels=self.encoder.num_features,
                out_channels=embed_dim, kernel_size=1),
        )

        self.in_chans = self.encoder.in_chans
        self.patch_size = self.encoder.patch_size


    def forward(self, x):
        
        device = "cuda" if torch.cuda.is_available() else "cpu"
        #compute the teacher output
        self.feature_model.eval()
        if self.config.DEV.PRED_FEAT == 'RA_multiRes':
            z = self.encoder.encode_image_featuremap(x)
            x_rec = z['x_norm_patchtokens']

        elif self.config.DEV.PRED_FEAT == 'GraphTox':
            #extract the student feature
            img_temp ,_ = x[0]
            batch_size = img_temp.size(0)
            img_list_batch = []
            x_rec = []
            x_tgt = []
            for b in range(batch_size):
                img_list = [ (img[b].to(device),res[b].to(device)) for img,res in x if not torch.all(img[b,:] == 0)]
                img_list_batch.append(img_list)
                z = self.encoder.encode_image_featuremap(img_list)
                x_rec.append(z['x_norm_patchtokens'])
                z_tgt = self.feature_model.encode_image_featuremap(img_list)
                
                if isinstance(z_tgt, dict):
                    z_tgt = z_tgt['x_norm_patchtokens']

                # z_tgt = z_tgt.detach()
                # z_tgt = self.ln_tgt(z_tgt)
                x_tgt.append(z_tgt)
        
        elif 'univ2_graph' in self.config.DEV.PRED_FEAT or 'uni_graph' in self.config.DEV.PRED_FEAT:
            temp_img,_ = x[0]
            batch_size = temp_img.size(0)
            # rearrange the input data to remove the empty placeholder
            img_list_batch = []
            x_rec = []
            x_tgt = []
            self.feature_model.eval()
            for b in range(batch_size):
                img_list = [ img[b] for img,res in x if not torch.all(img[b,:] == 0)]
                img_res_list = [ (img[b],res[b]) for img,res in x if not torch.all(img[b,:] == 0)]
                img_list_batch.append(img_res_list)
                img = torch.stack(img_list,dim=0).squeeze(dim=0)
                img = img.to(device)
                # set_trace().permute(0,3,1,2))
                z = self.encoder(img)
                z_rec = self.decoder(z.permute(0,2,1)).permute(0,2,1)
                z_tgt = self.feature_model.encode_image_featuremap(img)
                
                if 'univ2_' in self.config.DEV.PRED_FEAT.lower():
                    x_tgt.append(z_tgt[:,9:,:]) # only take patch tokens : exclude cls and 8 reg tokens
                    x_rec.append(z_rec[:,1:,:])
                    
                else:
                    x_rec.append(z_rec)
                    x_tgt.append(z_tgt)
        else:
            # print('######### input shape', x.shape)
            z = self.encoder(x)
            x_rec = self.decoder(z.permute(0,2,1)).permute(0,2,1)

        # set_trace()
        if 'graph' in self.config.DEV.PRED_FEAT.lower(): ## edit by Lin
        
            loss = self.loss_feat(torch.stack(x_rec), torch.stack(x_tgt))
            loss_val = loss.mean(dim=[2, 3])
            # set_trace()
            AD_feature = torch.stack(x_rec) - torch.stack(x_tgt)
            teacher_feature = torch.stack(x_tgt)
            return {'loss': loss_val.mean(dim=1),'loss_all_patch':loss_val, 'AD_feature':AD_feature, 'teacher': teacher_feature}

        else:
            with torch.no_grad():
                x_tgt = self.feature_model.encode_image_featuremap(x)
                if isinstance(x_tgt, dict):
                    x_tgt = x_tgt['x_norm_patchtokens']
                
        
            if 'univ2_' in self.config.DEV.PRED_FEAT.lower():
                x_tgt = x_tgt[:,9:,:] # only take patch tokens : exclude cls and 8 reg tokens
                x_rec = x_rec[:,1:,:]

            loss_val = self.loss_feat(x_rec, x_tgt)
            
            loss = loss_val.mean(dim=[1, 2])
            # set_trace()
            AD_feature = x_rec - x_tgt
            return {'loss': loss, 'AD_feature':AD_feature, 'teacher': x_tgt}


def build_anomaly(config):
    model_type = config.MODEL.TYPE
    if model_type == 'vit':
        encoder = VisionTransformerForFD(
            img_size=config.DATA.IMG_SIZE,
            patch_size=config.MODEL.VIT.PATCH_SIZE,
            in_chans=config.MODEL.VIT.IN_CHANS,
            num_classes=0,
            embed_dim=config.MODEL.VIT.EMBED_DIM,
            depth=config.MODEL.VIT.DEPTH,
            num_heads=config.MODEL.VIT.NUM_HEADS,
            mlp_ratio=config.MODEL.VIT.MLP_RATIO,
            qkv_bias=config.MODEL.VIT.QKV_BIAS,
            with_k_bias=config.DEV.VIT_WITHKBIAS,
            drop_rate=config.MODEL.DROP_RATE,
            drop_path_rate=config.MODEL.DROP_PATH_RATE,
            norm_layer=partial(nn.LayerNorm, eps=1e-6),
            init_values=config.MODEL.VIT.INIT_VALUES,
            use_abs_pos_emb=config.MODEL.VIT.USE_APE,
            use_rel_pos_bias=config.MODEL.VIT.USE_RPB,
            use_shared_rel_pos_bias=config.MODEL.VIT.USE_SHARED_RPB,
            use_mean_pooling=config.MODEL.VIT.USE_MEAN_POOLING,
            with_cls_token=config.MODEL.VIT.WITH_CLS_TOKEN,
            use_checkpoint=config.TRAIN.USE_CHECKPOINT)
    elif model_type == 'multi_vit':
        encoder = []
    else:
        raise NotImplementedError(f"Unknown pre-train model: {model_type}")

    model = FD_Anomaly(config=config, encoder=encoder)

    return model