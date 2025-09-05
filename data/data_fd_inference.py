

import numpy as np
import os,glob
import pandas as pd
import h5py
from torch.utils.data import Dataset
from torchvision import transforms
import torch
from PIL import ImageFile
from PIL import Image
from pdb import set_trace

ImageFile.LOAD_TRUNCATED_IMAGES = True

class Whole_Slide_Bag(Dataset):
    def __init__(self, root_dir, csv_path = None):
        '''
        This class is used to return the whole slide bag (folder path) of patches.
        csv_path should provide the file path all the images
        file_type: define the image type
        if the file type is '.png' then the folder should be organized as:
        if multiRes = True:
        root_dir- patches_5x - wsi_folders - .png or other file types
                - patches_10x - wsi_folders  - .png or other file types
                - patches_20x - wsi_folders  - .png or other file types
        if multiRes = Fale:
        root_dir- patches - wsi_folders  .png
        '''
        self.root_dir = root_dir
        self.csv_path = csv_path
        self.patch_folders = os.listdir(root_dir)
        self.wsi_list = [] # list all the wsi under each resolution.
        if self.csv_path:
            df = pd.read_csv(self.csv_path)
            self.file_list = df['file_path'].tolist()
            self.wsi_list = [os.path.dirname(f) for f in self.file_list]
        else:
            for f in self.patch_folders:
                self.wsi_list.extend(glob.glob(os.path.join(root_dir,f,'*')))
    
    def __len__(self):
        return len(self.wsi_list)

    def __getitem__(self, idx):
        wsi_folder = self.wsi_list[idx]
        return wsi_folder


class Whole_Slide_graph(Dataset):
    def __init__(self, root_dir, csv_path = None):
        '''
        This class is used to return the whole slide bag (folder path) of patches.
        root_dir- wis dolders with prebuilt graphs
   
        '''
        self.root_dir = root_dir
        self.wsi_list = os.listdir(root_dir) # list all the wsi under each resolution.
        self.wsi_list = [f for f in self.wsi_list if '.' not in f ]
        # self.wsi_list_10x = [f if '_10x' in f for f in self.wsi_list]
        # self.wsi_list_20x = [f if '_20x' in f for f in self.wsi_list]
    
    def __len__(self):
        return len(self.wsi_list)

    def __getitem__(self, idx):
        wsi_folder = os.path.join(self.root_dir,self.wsi_list[idx]) 
        return wsi_folder

# class Whole_Slide_5x_Bag(Dataset):
#     def __init__(self, root_dir, csv_path = None):
#         '''
#         This class is used to return the whole slide bag (folder path) of patches.
#         csv_path should provide the file path all the images
#         file_type: define the image type
#         if the file type is '.png' then the folder should be organized as:
#         if multiRes = True:
#         root_dir- patches_5x - wsi_folders - .png or other file types
#                 - patches_10x - wsi_folders  - .png or other file types
#                 - patches_20x - wsi_folders  - .png or other file types
#         if multiRes = Fale:
#         root_dir- patches - wsi_folders  .png
#         '''
#         self.root_dir = root_dir
#         self.csv_path = csv_path
#         self.patch_folders = os.listdir(root_dir)
#         self.wsi_list = [] # list all the wsi under each resolution.
#         if self.csv_path:
#             df = pd.read_csv(self.csv_path)
#             self.file_list = df['file_path'].tolist()
#             self.wsi_list = [os.path.dirname(f) for f in self.file_list]
#         else:
#             for f in self.patch_folders:
#                 self.wsi_list.extend(glob.glob(os.path.join(root_dir,f,'*')))
#         self.wsi_list_5x = [f for f in self.wsi_list if '_5x' in f]
#         # self.wsi_list_10x = [f if '_10x' in f for f in self.wsi_list]
#         # self.wsi_list_20x = [f if '_20x' in f for f in self.wsi_list]
    
#     def __len__(self):
#         return len(self.wsi_list_5x)

#     def __getitem__(self, idx):
#         wsi_folder = self.wsi_list_5x[idx]
#         return wsi_folder

class Whole_Slide_Patches(Dataset):
    '''
    wsi_folder: should be the wsi patches of each resolution  (generated using class Whole_Slide_Bag)
    '''
    def __init__(self, wsi_folder, multiRes = True, file_type = '.png', transform = None):  
        self.multiRes = multiRes
        self.transform = transform  
        self.file_type = file_type    
        if file_type == '.png':            
            self.file_list = glob.glob(os.path.join(wsi_folder,'*'+file_type),recursive=True)
        elif file_type == 'MSD': # the streaming dataset does not require boto3 functions to communicate between local to remote.
            raise NotImplementedError
        else:
            print('file type not supported')
            raise NotImplementedError

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        if self.file_type == '.png':
            image_file = self.file_list[idx]            
            img = Image.open(image_file)
            res_folder = image_file.split('/')[-3]
            coordinates = os.path.basename(image_file).split(self.file_type)[0]
            coords = coordinates.split('_')[1:]
            coords = np.array([int(c) for c in coords])
            if self.multiRes:
                if '5x' in res_folder:
                    resolution = 0
                elif '10x' in res_folder:
                    resolution  = 1
                elif '20x' in res_folder:
                    resolution = 2
            else:
                resolution = int(res_folder.split('_')[-1]) # the signle resolution folder should be named as patches_patch_level_{#level}
        elif self.file_type == 'MSD': # the streaming dataset does not require boto3 functions to communicate between local to remote.
            raise NotImplementedError
        else:
            print('file type not supported')
            raise NotImplementedError
        
        if self.transform:
            img = self.transform(img)
        else:
            to_tensor = transforms.ToTensor()
            img = to_tensor(img)
        # img_transpose = img.permute(1,2,0)
        return {'img': img, 'resolution': resolution, 'coords': coords}
        


class Whole_Slide_MultiRes_Graph(Dataset):
    '''
    wsi_folder: should be the wsi patches of 5x (generated using class Whole_Slide_5x_Bag)
    '''
   
    def __init__(self, wsi_folder, file_type = '.png', transform = None):
        self.transform = transform  
        self.file_type = file_type    
        if file_type == '.png':            
            self.file_list_5x = glob.glob(os.path.join(wsi_folder,'*'+file_type),recursive=True)
            self.file_list_10x = glob.glob(os.path.join(wsi_folder.replace('_5x','_10x'),'*'+file_type),recursive=True)
            self.file_list_20x = glob.glob(os.path.join(wsi_folder.replace('_5x','_20x'),'*'+file_type),recursive=True)
        elif file_type == 'MSD': # the streaming dataset does not require boto3 functions to communicate between local to remote.
            raise NotImplementedError
        else:
            print('file type not supported')
            raise NotImplementedError
    
    def list_coords(self,file_list):
        coords = []
        for f in file_list:
            coordinates = os.path.basename(f).split(self.file_type)[0]
            coords.append(coordinates.split('_')[1:])
        return np.array(coords,dtype = int)


    def __len__(self):
        print('num samples:',len(self.file_list_5x))
        return len(self.file_list_5x)
        

    def __getitem__(self, idx):
        if self.file_type == '.png':
            image_file_5x = self.file_list_5x[idx]            
            img_5x = Image.open(image_file_5x)
            coordinates = os.path.basename(image_file_5x).split(self.file_type)[0]
            coords = coordinates.split('_')[1:]
            coords = np.array([int(c) for c in coords])
            coords_list_10x = self.list_coords(self.file_list_10x)
            coords_list_20x = self.list_coords(self.file_list_20x)
        elif self.file_type == 'MSD': # the streaming dataset does not require boto3 functions to communicate between local to remote.
            raise NotImplementedError
        
        
        # get the location
        row,col = coords
        row_upper = row+2048
        col_upper = col+2048
        # get the patches at different resolution
        # identify the patches at the same location
        # set_trace()
        idx_10 = np.where((coords_list_10x[:,0]>=row) & (coords_list_10x[:,1]>=col)& (coords_list_10x[:,0]<row_upper) & (coords_list_10x[:,1]<col_upper))[0]
        idx_20 = np.where((coords_list_20x[:,0]>=row) & (coords_list_20x[:,1]>=col)& (coords_list_20x[:,0]<row_upper) & (coords_list_20x[:,1]<col_upper))[0]
        

        if self.transform:
            img_5x = self.transform(img_5x)
        else:
            to_tensor = transforms.ToTensor()
            img_5x = to_tensor(img_5x)
        img_5x_transpose = img_5x.permute(1,2,0)
         
        placeholder = torch.zeros_like(img_5x_transpose)
        image_list = [(placeholder,0)]*30 # set all the image list to len 30
        image_id = 0
        image_list[image_id] = (img_5x_transpose,0)
        image_id += 1

        # image_list = [(img_5x_transpose,0)]
        for i in idx_10:
            img_10x = Image.open(self.file_list_10x[i])

            if self.transform:
                img_10x = self.transform(img_10x)
            else:
                to_tensor = transforms.ToTensor()
                img_10x = to_tensor(img_10x)
            img_10x_transpose = img_10x.permute(1,2,0)
            image_list[image_id] = (img_10x_transpose,1)
            image_id += 1
            # image_list.append((img_10x_transpose,1))

        for i in idx_20:
            img_20x = Image.open(self.file_list_20x[i])

            if self.transform:
                img_20x = self.transform(img_20x)
            else:
                to_tensor = transforms.ToTensor()
                img_20x = to_tensor(img_20x)
            img_20x_transpose = img_20x.permute(1,2,0)
            image_list[image_id] = (img_20x_transpose,2)
            image_id += 1
            # image_list.append((img_20x_transpose,2))



        # print(len(image_list)) 


        return {'img_list':image_list,'coords':coords}



class Whole_Slide_MultiRes_Nearest_Neighbor_Graph(Dataset):
    '''
    root_dir: the path of dataset that downloaded from s3.
    s3_dir: the path the dataset saved at s3: 'raw/Lin/liver_toxicity_study_normal_patch'
    The dataset folder should be organized as this using dssi-ida-clam repo and downloaded to the root_dir':
    ----5x - .h5 files contains the patches and coordinates of each WSI; .csv files of each WSI contain 'h5_path','resolution','patch_idx'
       -10x
       -20x
    the resolution 0:5x, 1:10x, 2:20x, (3:40x)
    This dataset output the patches at the same location but different resolution
    5x patch size is 256x256 (original 2048x2048), 10x patch size is 256x256 (original 1024x1024), 20x patch size is 256x256 (original 512x512)
    the output image list contains elements of (image,resolution)
    '''
    def __init__(self, local_dir, s3_dir=None, transform=None):
        self.root_dir = local_dir
        self.s3_dir = s3_dir
        self.transform = transform
        self.csv_paths = self._collect_5x_csv_paths() # only get 5x patch
        self.dataset_df = self._merge_csvs()
        self.h5_path = self.dataset_df['h5_path'].tolist()
        self.resolution = self.dataset_df['resolution'].tolist()
        self.patch_idx = self.dataset_df['patch_idx'].tolist()

    def _collect_5x_csv_paths(self):
        csv_paths = []
        for root, _, files in os.walk(self.root_dir):
            for file in files:
                if file.lower().endswith(('.csv')):
                    if '5x' in root:
                        # set_trace()
                        csv_paths.append(os.path.join(root, file))
        return csv_paths
    
    def _merge_csvs(self):
        # Step 1: Read each CSV file into a DataFrame and store them in a list
        dataframes = [pd.read_csv(file) for file in self.csv_paths]
        # Step 2: Concatenate all DataFrames into one
        merged_dataframe = pd.concat(dataframes, ignore_index=True)
        return merged_dataframe

    def get_neighbor(self,coord,coords_list, num_neighbor = 4):
        '''
        coord: the coordinate of the patch
        coords_list: the list of coordinates of the next resolution patches
        '''
        row,col = coord
        dist = np.sqrt((coords_list[:,0]-row)**2 + (coords_list[:,1]-col)**2)
        idx = np.argsort(dist)[:num_neighbor]
        selected_coords = coords_list[idx]
        return idx, selected_coords

    def __len__(self):
        print('num samples:',len(self.h5_path))
        return len(self.h5_path)

    def __getitem__(self, idx):
        if self.s3_dir:
            h5_path = self.h5_path[idx].replace(self.s3_dir,self.root_dir)
        else:
            h5_path = self.h5_path[idx]

        resolution = int(self.resolution[idx])
        p_id = int(self.patch_idx[idx])
        
        
        # try:
        with h5py.File(h5_path, 'r') as f:
            image_data = f['img'][p_id]
            coord = f['coord'][p_id]
        image =  np.transpose(image_data, (1, 2, 0))
        # image = Image.fromarray(image)
        if self.transform:
            image = self.transform(image)
            image = image.permute(1,2,0)
        # get neighbor patches
        # get the patches at different resolution
        file_path_10 = h5_path.replace('5x','10x')
        file_path_20 = h5_path.replace('5x','20x')
        f_10 = h5py.File(file_path_10, 'r')
        f_20 = h5py.File(file_path_20, 'r')
        # get the patch locations
        coord_10 = f_10['coord'][:]
        coord_20 = f_20['coord'][:]
        # identify the patches at the same location
        idx_10, coords_10_selected = self.get_neighbor(coord,coord_10, num_neighbor = 4)
        idx_20, coords_20_selected = self.get_neighbor(coord,coord_20, num_neighbor = 16)
        # create list of multi_res patches
        image_list = []
        image_list.append((image,0))

        for i in idx_10:
            image_data_10 = f_10['img'][i]
            image_10 =  np.transpose(image_data_10, (1, 2, 0))
            # image_10 = Image.fromarray(image_10)
            if self.transform:
                image_10 = self.transform(image_10)
                image_10 = image_10.permute(1,2,0)
            # image_list.append((image_10,1))
            image_list.append((image_10,1))
            
        for i in idx_20:
            image_data_20 = f_20['img'][i]
            image_20 =  np.transpose(image_data_20, (1, 2, 0))
            # image_20 = Image.fromarray(image_20)
            if self.transform:
                image_20 = self.transform(image_20)
                image_20 = image_20.permute(1,2,0)
            # image_list.append((image_20,2))
            image_list.append((image_20,2))
      

        return {'img_list':image_list,'coords':coord,'coords_10':coords_10_selected,'coords_20':coords_20_selected,'h5_path':h5_path}

        # return image_list, coord, coords_10_selected, coords_20_selected

class Whole_Slide_MultiRes_Nearest_Neighbor_Graph_PNG(Dataset):
    '''
    wsi_folder: should be the wsi patches of 5x (generated using class Whole_Slide_5x_Bag)
    '''
   
    def __init__(self, wsi_folder, file_type = '.png', transform = None):
        self.transform = transform  
        self.file_type = file_type    
        if file_type == '.png':            
            self.file_list_5x = glob.glob(os.path.join(wsi_folder,'*'+file_type),recursive=True)
            self.file_list_10x = glob.glob(os.path.join(wsi_folder.replace('_5x','_10x'),'*'+file_type),recursive=True)
            self.file_list_20x = glob.glob(os.path.join(wsi_folder.replace('_5x','_20x'),'*'+file_type),recursive=True)
        elif file_type == 'MSD': # the streaming dataset does not require boto3 functions to communicate between local to remote.
            raise NotImplementedError
        else:
            print('file type not supported')
            raise NotImplementedError
    
    def list_coords(self,file_list):
        coords = []
        for f in file_list:
            coordinates = os.path.basename(f).split(self.file_type)[0]
            coords.append(coordinates.split('_')[1:])
        return np.array(coords,dtype = int)

        
    def get_neighbor(self,coord,coords_list, num_neighbor = 4):
        '''
        coord: the coordinate of the patch
        coords_list: the list of coordinates of the next resolution patches
        '''
        row,col = coord
        dist = np.sqrt((coords_list[:,0]-row)**2 + (coords_list[:,1]-col)**2)
        idx = np.argsort(dist)[:num_neighbor]
        selected_coords = coords_list[idx]
        return idx, selected_coords

    def __len__(self):
        print('num samples:',len(self.file_list_5x))
        return len(self.file_list_5x)
        

    def __getitem__(self, idx):
        if self.file_type == '.png':
            image_file_5x = self.file_list_5x[idx]            
            img_5x = Image.open(image_file_5x)
            coordinates = os.path.basename(image_file_5x).split(self.file_type)[0]
            coords = coordinates.split('_')[1:]
            coords = np.array([int(c) for c in coords])
            coords_list_10x = self.list_coords(self.file_list_10x)
            coords_list_20x = self.list_coords(self.file_list_20x)
        elif self.file_type == 'MSD': # the streaming dataset does not require boto3 functions to communicate between local to remote.
            raise NotImplementedError
        if self.transform:
            img_5x = self.transform(img_5x)
        else:
            to_tensor = transforms.ToTensor()
            img_5x = to_tensor(img_5x)
        
        # identify the patches at the same location
        idx_10, coords_10_selected = self.get_neighbor(coords,coords_list_10x, num_neighbor = 4)
        idx_20, coords_20_selected = self.get_neighbor(coords,coords_list_20x, num_neighbor = 16)
        # create list of multi_res patches
        image_list = []
        # image_list.append((img_5x.permute(1,2,0),0))
        image_list.append((img_5x,0))

        for i in idx_10:
            img_10x = Image.open(self.file_list_10x[i])
            
            if self.transform:
                img_10x = self.transform(img_10x)
            else:
                to_tensor = transforms.ToTensor()
                img_10x = to_tensor(img_10x)
            image_list.append((img_10x,1))
            # image_list.append((img_10x.permute(1,2,0),1))
            
        for i in idx_20:
            img_20x = Image.open(self.file_list_20x[i])
            
            if self.transform:
                img_20x = self.transform(img_20x)
            else:
                to_tensor = transforms.ToTensor()
                img_20x = to_tensor(img_20x)
            # image_list.append((img_20x.permute(1,2,0),2))
            image_list.append((img_20x,2))
            # print('#############Sshape of image:',image_list[-1][0].shape)
            # 
      

        return {'img_list':image_list,'coords':coords,'coords_10':coords_10_selected,'coords_20':coords_20_selected}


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
            coords = f['coords'][:]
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
        return {'img_list':image_list,'coords':coords}



# class Whole_Slide_noRes_Graph(Dataset):
#     '''
#     wsi_folder: should be the wsi patches of 5x (generated using class Whole_Slide_5x_Bag)
#     '''
   
#     def __init__(self, wsi_folder, file_type = '.png', transform = None):
#         self.transform = transform  
#         self.file_type = file_type    
#         if file_type == '.png':            
#             self.file_list_5x = glob.glob(os.path.join(wsi_folder,'*'+file_type),recursive=True)
#             self.file_list_10x = glob.glob(os.path.join(wsi_folder.replace('_5x','_10x'),'*'+file_type),recursive=True)
#             self.file_list_20x = glob.glob(os.path.join(wsi_folder.replace('_5x','_20x'),'*'+file_type),recursive=True)
#         elif file_type == 'MSD': # the streaming dataset does not require boto3 functions to communicate between local to remote.
#             raise NotImplementedError
#         else:
#             print('file type not supported')
#             raise NotImplementedError
    
#     def list_coords(self,file_list):
#         coords = []
#         for f in file_list:
#             coordinates = os.path.basename(f).split(self.file_type)[0]
#             coords.append(coordinates.split('_')[1:])
#         return np.array(coords,dtype = int)


#     def __len__(self):
#         print('num samples:',len(self.file_list_5x))
#         return len(self.file_list_5x)

#     def __getitem__(self, idx):
#         if self.file_type == '.png':
#             image_file_5x = self.file_list_5x[idx]            
#             img_5x = Image.open(image_file_5x)
#             coordinates = os.path.basename(image_file_5x).split(self.file_type)[0]
#             coords = coordinates.split('_')[1:]
#             coords = np.array([int(c) for c in coords])
#             coords_list_10x = self.list_coords(self.file_list_10x)
#             coords_list_20x = self.list_coords(self.file_list_20x)
#         elif self.file_type == 'MSD': # the streaming dataset does not require boto3 functions to communicate between local to remote.
#             raise NotImplementedError
        
        
#         # get the location
#         row,col = coords
#         row_upper = row+2048
#         col_upper = col+2048
#         # get the patches at different resolution
#         # identify the patches at the same location
#         # set_trace()
#         idx_10 = np.where((coords_list_10x[:,0]>=row) & (coords_list_10x[:,1]>=col)& (coords_list_10x[:,0]<row_upper) & (coords_list_10x[:,1]<col_upper))[0]
#         idx_20 = np.where((coords_list_20x[:,0]>=row) & (coords_list_20x[:,1]>=col)& (coords_list_20x[:,0]<row_upper) & (coords_list_20x[:,1]<col_upper))[0]
        

#         if self.transform:
#             img_5x = self.transform(img_5x)
#         else:
#             to_tensor = transforms.ToTensor()
#             img_5x = to_tensor(img_5x)
#         # img_5x_transpose = img_5x.permute(1,2,0)
#         # graph_coords = []
#         placeholder = torch.zeros_like(img_5x)
#         image_list = [placeholder]*30 # set all the image list to len 30
#         image_id = 0
#         image_list[image_id] = img_5x
#         image_id += 1
#         # graph_coords.extend(coords)
#         for i in idx_10:
#             img_10x = Image.open(self.file_list_10x[i])

#             if self.transform:
#                 img_10x = self.transform(img_10x)
#             else:
#                 to_tensor = transforms.ToTensor()
#                 img_10x = to_tensor(img_10x)
#             # img_10x_transpose = img_10x.permute(1,2,0)
#             image_list[image_id] = img_10x
#             image_id += 1
#             # graph_coords.extend(coords_list_10x[i])
#         for i in idx_20:
#             img_20x = Image.open(self.file_list_20x[i])

#             if self.transform:
#                 img_20x = self.transform(img_20x)
#             else:
#                 to_tensor = transforms.ToTensor()
#                 img_20x = to_tensor(img_20x)
#             # img_20x_transpose = img_20x.permute(1,2,0)
#             # image_list.append(img_20x)
#             image_list[image_id] = img_20x
#             image_id += 1
#             # graph_coords.extend(coords_list_20x[i])


#         # print(len(image_list)) 


#         return {'img_list':image_list,'coords':coords}