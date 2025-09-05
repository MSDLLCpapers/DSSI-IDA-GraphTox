# --------------------------------------------------------
# Feature Distillation
# Copyright (c) 2021 Microsoft
# Licensed under The MIT License [see LICENSE for details]
# Written by Zhenda Xie
# Modified by Yixuan Wei
# --------------------------------------------------------

import numpy as np
import os
import torch
import torch.distributed as dist
import torchvision.transforms as T
from torch.utils.data import DataLoader, DistributedSampler
from torchvision.datasets import ImageFolder
from torchvision.datasets.folder import IMG_EXTENSIONS, has_file_allowed_extension
from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from .utils import SubsetRandomSampler
from .cached_image_folder import CachedImageFolder
from torch.utils.data import Dataset, DataLoader
from PIL import ImageFile
from PIL import Image
ImageFile.LOAD_TRUNCATED_IMAGES = True

class CombinedImageDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.image_paths = self._collect_image_paths()

    def _collect_image_paths(self):
        image_paths = []
        for root, _, files in os.walk(self.root_dir):
            for file in files:
                if file.lower().endswith(('png', 'jpg', 'jpeg', 'bmp', 'gif')):
                    image_paths.append(os.path.join(root, file))
        return image_paths

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('RGB')
        res = 0 
        if '5x' in img_path:
            res = 0
        elif '10x' in img_path:
            res = 1
        elif '20x' in img_path:
            res = 2
            
        if self.transform:
            image = self.transform(image)
        return image,res
    
class AnomalyImageDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.image_paths = self._collect_image_paths()

    def _collect_image_paths(self):
        image_paths = []
        for root, _, files in os.walk(self.root_dir):
            for file in files:
                if file.lower().endswith(('png', 'jpg', 'jpeg', 'bmp', 'gif')):
                    image_paths.append(os.path.join(root, file))
        return image_paths

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('RGB')
        image_name = os.path.basename(img_path).split('.')[0]
        row, col = image_name.split('_')[-2:]
        coord = (int(row), int(col))  
        if self.transform:
            image = self.transform(image)
        return image,img_path,coord


class PreBuiltGraphDataset(Dataset):
    '''
    root_dir: the folder saved all the prebuilt graph .h5 files.
    '''
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.h5_path = os.listdir(root_dir)
        self.transform = transform

    def __len__(self):
        print('num samples:',len(self.h5_path))
        return len(self.h5_path)

    def __getitem__(self, idx):
        h5_path = self.h5_path[idx]

        with h5py.File(os.path.join(self.root_dir,h5_path), 'r') as f:
            image_data = f['img_list'][:]
            res_list = f['res_list'][:]
        # print('############## image_data shape:',image_data.shape)  
        image_list = []
        for i,res in enumerate(res_list):
            image = Image.fromarray(image_data[i])
            if self.transform:
                image = self.transform(image)
                image = image.permute(1,2,0)
            else:
                image = torch.tensor(image_data)
        # print('############## image_data shape:',image.shape)
            image_list.append((image,res))
        return image_list


class FDTransform:
    def __init__(self, config):
        self.config = config
        
        crop_size = config.DATA.IMG_SIZE
       
        self.transform_img = T.Compose([
            T.Lambda(lambda img: img.convert('RGB') if img.mode != 'RGB' else img),
            T.RandomResizedCrop(crop_size, scale=(config.AUG.MIN_SCALE, config.AUG.MAX_SCALE), ratio=(3. / 4., 4. / 3.)),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
            T.Normalize(mean=torch.tensor(IMAGENET_DEFAULT_MEAN),std=torch.tensor(IMAGENET_DEFAULT_STD)),
        ])
        
    def __call__(self, img):
        img = self.transform_img(img)
        return img

class AnomalyTransform:
    def __init__(self, config):
        self.config = config
        
        crop_size = config.DATA.IMG_SIZE
        self.transform_img = T.Compose([
            T.Lambda(lambda img: img.convert('RGB') if img.mode != 'RGB' else img),
            T.Resize(crop_size, interpolation=T.InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(mean=torch.tensor(IMAGENET_DEFAULT_MEAN),std=torch.tensor(IMAGENET_DEFAULT_STD)),
        ])

    def __call__(self, img):
        img = self.transform_img(img)
        return img


def build_loader_fd(config, logger):
    transform = FDTransform(config)
    logger.info(f'Pre-train data transform:\n{transform}')
    dataset = CombinedImageDataset(config.DATA.DATA_PATH, transform)
    sampler = DistributedSampler(dataset, num_replicas=dist.get_world_size(), rank=dist.get_rank(), shuffle=True)
    dataloader = DataLoader(dataset, config.DATA.BATCH_SIZE, sampler=sampler, num_workers=config.DATA.NUM_WORKERS, pin_memory=True, drop_last=True)
    
    return dataloader

def build_loader_Anomaly(config):
    transform = AnomalyTransform(config)
    # logger.info(f'inference data transform:\n{transform}')
    dataset = AnomalyImageDataset(config.DATA.DATA_PATH, transform)

    dataloader = DataLoader(dataset, config.DATA.BATCH_SIZE, num_workers=config.DATA.NUM_WORKERS,  shuffle=False,)
    
    return dataloader


def build_loader_Anomaly_multiRes(config):
    transform = AnomalyTransform(config)
    # logger.info(f'inference data transform:\n{transform}')
    dataset = AnomalyMultiResImageDataset(config.DATA.DATA_PATH, config.DATA.S3_PATH, transform)
    dataloader = DataLoader(dataset, config.DATA.BATCH_SIZE, num_workers=config.DATA.NUM_WORKERS,  shuffle=False,)
    
    return dataloader


def build_loader_fd_multiRes_graph(config, logger):
    transform = FDTransform(config)
    logger.info(f'Pre-train data transform:\n{transform}')
    # dataset = GraphMultiResImageDataset(config.DATA.DATA_PATH, config.DATA.S3_PATH, transform)
    dataset = PreBuiltGraphDataset(config.DATA.DATA_PATH, transform)
    sampler = DistributedSampler(dataset, num_replicas=dist.get_world_size(), rank=dist.get_rank(), shuffle=True)
    dataloader = DataLoader(dataset, config.DATA.BATCH_SIZE, sampler=sampler, num_workers=config.DATA.NUM_WORKERS, pin_memory=True, drop_last=True)
    
    return dataloader