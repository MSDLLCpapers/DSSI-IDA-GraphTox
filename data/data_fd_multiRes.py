

import numpy as np
import os
import pandas as pd
import torch
import h5py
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
from pdb import set_trace

ImageFile.LOAD_TRUNCATED_IMAGES = True

class CombinedMultiResImageDataset(Dataset):
    '''
    root_dir: the path of dataset 
    ----patches_5x - patch images at 5x resolution with name patch_x_y.png
       -10x
       -20x
    the resolution 0:5x, 1:10x, 2:20x, (3:40x)
    '''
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
        # image =  np.transpose(image, (2,1, 0))
        # print('################## image shape', image.shape)
        # image = Image.fromarray(image)
        if '5x' in img_path:
            res = 0
        elif '10x' in img_path:
            res = 1
        elif '20x' in img_path:
            res = 2
        if self.transform:
            image = self.transform(image)

        return image,res
    
class AnomalyMultiResImageDataset(Dataset):
    '''
    root_dir: the path of dataset 
    ----patches_5x - patch images at 5x resolution with name patch_x_y.png
       -10x
       -20x
    the resolution 0:5x, 1:10x, 2:20x, (3:40x)
    '''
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
        image_name = os.path.basename(img_path).split('.')[0]
        image = Image.open(img_path).convert('RGB')
        res = 0 
        row = int(image_name.split('_')[1])
        col = int(image_name.split('_')[2])
        coord = (row, col)
        # image =  np.transpose(image, (2,1, 0))
        # print('################## image shape', image.shape)
        # image = Image.fromarray(image)
        if '5x' in img_path:
            res = 0
        elif '10x' in img_path:
            res = 1
        elif '20x' in img_path:
            res = 2
        if self.transform:
            image = self.transform(image)


        return image,res,coord



# class GraphMultiResImageDataset(Dataset):
#     '''
#     root_dir: the path of dataset. containing folders: patch_5x, patch_10x, patch_20x
#     ----5x -  contains the image named as 'patch_x_y.png'
#        -10x
#        -20x
#     the resolution 0:5x, 1:10x, 2:20x, (3:40x)
    
#     '''
#     def __init__(self, local_dir, transform=None, file_type = 'png'):
#         self.root_dir = local_dir
#         self.transform = transform
#         self.file_type = file_type
#         # set_trace()
#         subfolders = os.listdir(self.root_dir)
#         folder_5x = [f for f in subfolders if '5x' in f]
#         self.folder_list_5x = os.listdir(os.path.join(self.root_dir,folder_5x[0]))
#         self.file_list_5x = self._collect_image_paths(os.path.join(self.root_dir,folder_5x[0]))
#         self.coords_10 = {}
#         self.coords_20 = {}
#         self.file_10 = {}
#         self.file_20 = {}
#         for f in self.folder_list_5x:
#             folder_10x = os.path.join(self.root_dir,folder_5x[0],f).replace('5x','10x')
#             folder_20x = os.path.join(self.root_dir,folder_5x[0],f).replace('5x','20x')
#             coord_10,file_list_10 = self.get_coords(folder_10x)
#             coord_20,file_list_20 = self.get_coords(folder_20x)
#             self.coords_10[f] = coord_10 
#             self.coords_20[f] = coord_20 
#             self.file_10[f] = file_list_10
#             self.file_20[f] = file_list_20

            
#     def _collect_image_paths(self,folder):
#         image_paths = []
#         for root, _, files in os.walk(folder):
#             for file in files:
#                 if file.lower().endswith((self.file_type)):
#                     image_paths.append(os.path.join(root, file))
#         return image_paths

#     def get_coords(self,folder):
#         file_list = os.listdir(folder)
#         file_list_name = [f.split('.')[0] for f in file_list if self.file_type in f] 
#         coords = [(int(image_name.split('_')[1]),int(image_name.split('_')[2])) for image_name in file_list_name]
#         return coords, file_list

#     def __len__(self):
#         print('num samples:',len(self.file_list_5x))
#         return len(self.file_list_5x)

#     def __getitem__(self, idx):
#         image_path_5x = self.file_list_5x[idx]
#         folder_path_5x = os.path.dirname(image_path_5x) 
#         image_name = os.path.basename(image_path_5x).split('.')[0]
#         image = Image.open(image_path_5x).convert('RGB')
#         row = int(image_name.split('_')[1])
#         col = int(image_name.split('_')[2])


#         if self.transform:
#             image = self.transform(image)
#             # image = image.permute(1,2,0)
#         # get the location
#         row_upper = row+2048
#         col_upper = col+2048

#         # get the patches at different resolution
#         folder_path_10 = folder_path_5x.replace('5x','10x')
#         folder_path_20 = folder_path_5x.replace('5x','20x')

#         # read the coordinates
#         coord_10 = self.coords_10[os.path.basename(folder_path_10)]
#         coord_20 = self.coords_20[os.path.basename(folder_path_20)]
#         coord_10 = np.array(coord_10)
#         coord_20 = np.array(coord_20)
#         # identify the patches at the same location
#         idx_10 = np.where((coord_10[:,0]>=row) & (coord_10[:,1]>=col)& (coord_10[:,0]<row_upper) & (coord_10[:,1]<col_upper))[0]
#         idx_20 = np.where((coord_20[:,0]>=row) & (coord_20[:,1]>=col)& (coord_20[:,0]<row_upper) & (coord_20[:,1]<col_upper))[0]
#         # image_list = [(image,0)]
#         placeholder = torch.zeros_like(image)
#         image_list = [(placeholder,0)]*30 # set all the image list to len 30
#         image_id = 0
#         image_list[image_id] = (image,0)
#         image_id += 1
#         for i in idx_10:
#             image_path_10 = self.file_10[os.path.basename(folder_path_10)][i]
#             image_10 = Image.open(os.path.join(folder_path_10,image_path_10)).convert('RGB')
#             if self.transform:
#                 image_10 = self.transform(image_10)
#                 # image_10 = image_10.permute(1,2,0)
#             # image_list.append((image_10,1))
#             image_list[image_id] = (image_10,1)
#             image_id += 1
#         for i in idx_20:
#             image_path_20 = self.file_20[os.path.basename(folder_path_20)][i]
#             image_20 = Image.open(os.path.join(folder_path_20,image_path_20)).convert('RGB')

#             if self.transform:
#                 image_20 = self.transform(image_20)
#                 # image_20 = image_20.permute(1,2,0)
#             # image_list.append((image_20,2))
#             image_list[image_id] = (image_20,2)
#             image_id += 1


#             # print(len(image_list)) 

#         # except:
#         #     print('error',h5_path )
#         #     print('error',h5_path,p_id )
#         #     print('root path:',self.root_dir)
#         # set_trace()
#         return image_list


# class GraphImageDataset(Dataset):
#     '''
#     root_dir: the path of dataset that downloaded from s3.
#     s3_dir: the path the dataset saved at s3: 'raw/Lin/liver_toxicity_study_normal_patch'
#     The dataset folder should be organized as this using dssi-ida-clam repo and downloaded to the root_dir':
#     ----5x - .h5 files contains the patches and coordinates of each WSI; .csv files of each WSI contain 'h5_path','resolution','patch_idx'
#        -10x
#        -20x
#     the resolution 0:5x, 1:10x, 2:20x, (3:40x)
#     This dataset output the patches at the same location but different resolution
#     5x patch size is 256x256 (original 2048x2048), 10x patch size is 256x256 (original 1024x1024), 20x patch size is 256x256 (original 512x512)
#     the output image list contains elements of (image)
#     '''
#     def __init__(self, local_dir, s3_dir=None, transform=None):
#         self.root_dir = local_dir
#         self.s3_dir = s3_dir
#         self.transform = transform
#         self.csv_paths = self._collect_5x_csv_paths() # only get 5x patch
#         self.dataset_df = self._merge_csvs()
#         self.h5_path = self.dataset_df['h5_path'].tolist()
#         self.resolution = self.dataset_df['resolution'].tolist()
#         self.patch_idx = self.dataset_df['patch_idx'].tolist()

#     def _collect_5x_csv_paths(self):
#         csv_paths = []
#         for root, _, files in os.walk(self.root_dir):
#             for file in files:
#                 if file.lower().endswith(('.csv')):
#                     if '5x' in root:
#                         # set_trace()
#                         csv_paths.append(os.path.join(root, file))
#         return csv_paths
    
#     def _merge_csvs(self):
#         # Step 1: Read each CSV file into a DataFrame and store them in a list
#         dataframes = [pd.read_csv(file) for file in self.csv_paths]
#         # Step 2: Concatenate all DataFrames into one
#         merged_dataframe = pd.concat(dataframes, ignore_index=True)
#         return merged_dataframe


#     def __len__(self):
#         return len(self.h5_path)

#     def __getitem__(self, idx):
#         if self.s3_dir:
#             h5_path = self.h5_path[idx].replace(self.s3_dir,self.root_dir)
#         else:
#             h5_path = self.h5_path[idx]

#         resolution = int(self.resolution[idx])
#         p_id = int(self.patch_idx[idx])
        
        
#         try:
#             with h5py.File(h5_path, 'r') as f:
#                 image_data = f['img'][p_id]
#                 coord = f['coord'][p_id]
#             image =  np.transpose(image_data, (1, 2, 0))
#             image = Image.fromarray(image)
#             # set_trace()
#             if self.transform:
#                 image = self.transform(image)
#                 # print('transformed image')
#             # get the location
#             row,col = coord
#             row_upper = row+2048
#             col_upper = col+2048 #(256*2*2*2) 5x -> 40x
#             # get the patches at different resolution
#             file_path_10 = h5_path.replace('5x','10x')
#             file_path_20 = h5_path.replace('5x','20x')
#             f_10 = h5py.File(file_path_10, 'r')
#             f_20 = h5py.File(file_path_20, 'r')
#             # get the patch locations
#             coord_10 = f_10['coord'][:]
#             coord_20 = f_20['coord'][:]
#             # identify the patches at the same location
#             idx_10 = np.where((coord_10[:,0]>=row) & (coord_10[:,1]>=col)& (coord_10[:,0]<row_upper) & (coord_10[:,1]<col_upper))[0]
#             idx_20 = np.where((coord_20[:,0]>=row) & (coord_20[:,1]>=col)& (coord_20[:,0]<row_upper) & (coord_20[:,1]<col_upper))[0]
#             placeholder = torch.zeros_like(image)
#             image_list = [placeholder]*30 # set all the image list to len 30
#             image_id = 0
#             image_list[image_id] = image
#             image_id += 1
#             for i in idx_10:
#                 image_data_10 = f_10['img'][i]
#                 image_10 =  np.transpose(image_data_10, (1, 2, 0))
#                 image_10 = Image.fromarray(image_10)
#                 if self.transform:
#                     image_10 = self.transform(image_10)
#                 image_list[image_id] = image_10
#                 image_id += 1
#             for i in idx_20:
#                 image_data_20 = f_20['img'][i]
#                 image_20 =  np.transpose(image_data_20, (1, 2, 0))
#                 image_20 = Image.fromarray(image_20)
#                 if self.transform:
#                     image_20 = self.transform(image_20)
#                 # image_list.append(image_20)
#                 image_list[image_id] = image_20
#                 image_id += 1

#             # assert len(image_list)==(1 + 4 + 16) 

#         except:
#             print('error',h5_path )
#             print('error',h5_path,p_id )
#             # print('root path:',self._root)
#         # set_trace()
#         return image_list



class PreBuiltGraphDataset(Dataset):
    '''
    root_dir: the folder saved all the prebuilt graph .h5 files.
    '''
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.h5_path = os.listdir(root_dir)
        self.h5_path = [h for h in self.h5_path if '.h5' in h]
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
            # print('############################ image_data shape:',image_data[i].shape)
            image = np.transpose(image_data[i], (1, 2, 0))  # From (3, 256, 246) to (256, 246, 3)
            # print('############################ image_data re shape:',image.shape)
        # Convert to uint8 if necessary
            if image.dtype != np.uint8:
                image = image / np.max(image)
                image = (image * 255).astype(np.uint8)
            image = Image.fromarray(image)

            if self.transform:
                image = self.transform(image)
                # image = image.permute(1,2,0)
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



def build_loader_fd_multiRes(config, logger):
    transform = FDTransform(config)
    logger.info(f'Pre-train data transform:\n{transform}')
    dataset = CombinedMultiResImageDataset(config.DATA.DATA_PATH, transform)
    sampler = DistributedSampler(dataset, num_replicas=dist.get_world_size(), rank=dist.get_rank(), shuffle=True)
    dataloader = DataLoader(dataset, config.DATA.BATCH_SIZE, sampler=sampler, num_workers=config.DATA.NUM_WORKERS, pin_memory=True, drop_last=True)
    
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
    # dataset = GraphMultiResImageDataset(config.DATA.DATA_PATH, transform)
    dataset = PreBuiltGraphDataset(config.DATA.DATA_PATH, transform)
    sampler = DistributedSampler(dataset, num_replicas=dist.get_world_size(), rank=dist.get_rank(), shuffle=True)
    dataloader = DataLoader(dataset, config.DATA.BATCH_SIZE, sampler=sampler, num_workers=config.DATA.NUM_WORKERS, pin_memory=True, drop_last=True)
    
    return dataloader


# def build_loader_fd_graph(config, logger):
#     transform = FDTransform(config)
#     # set_trace()
#     logger.info(f'Pre-train data transform:\n{transform}')
#     dataset = GraphImageDataset(config.DATA.DATA_PATH, config.DATA.S3_PATH, transform)

#     if config.DATA.DATASET == 'imagenet' and config.DATA.ZIP_MODE:
#         indices = np.arange(dist.get_rank(), len(dataset), dist.get_world_size())
#         sampler = SubsetRandomSampler(indices)
#     else:
#         sampler = DistributedSampler(dataset, num_replicas=dist.get_world_size(), rank=dist.get_rank(), shuffle=True)
#     dataloader = DataLoader(dataset, config.DATA.BATCH_SIZE, sampler=sampler, num_workers=config.DATA.NUM_WORKERS, pin_memory=True, drop_last=True)
    
#     return dataloader