from data.data_fd_inference import Whole_Slide_MultiRes_Nearest_Neighbor_Graph_PNG
from torch.utils.data import DataLoader
import h5py
import os
from pdb import set_trace

patch_folder_5x = 'input_folder_where_5x_paches_saved'
output_folder = 'output_folder'
wsi_list = os.listdir(patch_folder_5x )
if not os.path.exists(output_folder):
    os.makedirs(output_folder)

for w in wsi_list:
    folder_path = os.path.join(patch_folder_5x ,w)
    graph_dataset = Whole_Slide_MultiRes_Nearest_Neighbor_Graph_PNG(folder_path)
    batch_size = 16
    graph_data_loader = DataLoader(graph_dataset, batch_size=batch_size, shuffle=False, num_workers=8)
    #save the graph data as h5 file
    current_output_foler = os.path.join(output_folder,w)
    if not os.path.exists(current_output_foler):
        os.makedirs(current_output_foler)
    for i, data in enumerate(graph_data_loader):
        # the data {'img_list':image_list,'coords':coord,'coords_10':coords_10_selected,'coords_20':coords_20_selected,'h5_path':h5_path}
        img_list = data['img_list']
        coords = data['coords']
        coords_10 = data['coords_10']
        coords_20 = data['coords_20']
        # save the graph data
        # print('######### len of image_list',len(img_list))
        if len(img_list)>0:
            for b in range(len(coords)):
                r,c = coords[b]
                output_h5_path = os.path.join(current_output_foler, f'graph_data_{r}_{c}'+'.h5')
                if os.path.exists(output_h5_path):
                    continue
                else:
                    # set_trace()
                    with h5py.File(output_h5_path, 'w') as f:
                        temp_img = [img[b] for img,res in img_list]
                        res_list = [res[b] for img,res in img_list]
                        f.create_dataset('img_list', data=temp_img)
                        f.create_dataset('res_list', data=res_list)
                        f.create_dataset('coords', data=coords[b])
                        f.create_dataset('coords_10', data=coords_10[b])
                        f.create_dataset('coords_20', data=coords_20[b])
        # set_trace()
    # print('Save graph data to {}'.format(output_h5_path))
