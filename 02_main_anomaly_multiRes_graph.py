from data.data_fd_inference import Whole_Slide_graph, PreBuiltGraphDataset
# from models import build_model
from models.feature_distillation import build_anomaly
import os,glob
import pandas as pd
import numpy as np
import torch
from torchvision import transforms
from tqdm import tqdm
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import argparse
from config import get_config
import h5py

from pdb import set_trace



def parse_option():
    parser = argparse.ArgumentParser('Feature Distillation pre-training script', add_help=False)
    parser.add_argument('--cfg', type=str, required=True, metavar="FILE", help='path to config file', )
    parser.add_argument(
        "--opts",
        help="Modify config options by adding 'KEY VALUE' pairs. ",
        default=None,
        nargs='+',
    )

    args = parser.parse_args()

    config = get_config(args)

    return args, config


def main(config):

    # create the model
    model = build_anomaly(config)
    model.cuda()
    model.eval()

    if config.PRETRAINED:
        checkpoint = torch.load(config.PRETRAINED, map_location='cpu')['model']
        model.load_state_dict(checkpoint, strict=True)
        print(f'load model from {config.PRETRAINED}')
    # set_trace()
    # create the dataloader
    wsi_dataset = Whole_Slide_graph(config.DATA.DATA_PATH)
    total = len(wsi_dataset)
    
    img_transforms = transforms.Compose(
                [
                    transforms.Resize(config.DATA.IMG_SIZE, interpolation=transforms.InterpolationMode.BICUBIC),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                ])
    # set_trace()
    for idx in tqdm(range(total)):
        loss_list = []
        loc_list = []
        graph_loc_list = []
        graph_loss_list = []
        slide_id_list = []
        wsi_folder = wsi_dataset[idx]
        print('current processing:', wsi_folder)
        current_slide_id = os.path.basename(wsi_folder)
        h5_file_path = os.path.join(config.OUTPUT, f'{current_slide_id}_graph.h5')
        loss_summary_path = os.path.join(config.OUTPUT, 'loss_summary.csv')
        min_loss_list=[]
        max_loss_list =[]
        AD_list = []
        teacher_list = []
        # set_trace()
        if not os.path.exists(h5_file_path):

            graph_dataset = PreBuiltGraphDataset(wsi_folder, transform = img_transforms)
            # else:
            #     raise ValueError('not implemented')
            graph_dataloader = torch.utils.data.DataLoader(graph_dataset, batch_size=config.DATA.BATCH_SIZE, shuffle=False, num_workers=8, pin_memory=True)
            
            for batch in tqdm(graph_dataloader) :
                # set_trace()
                with torch.no_grad():
                    img_list = batch['img_list']
                    coords = batch['coords']
                    outputs = model(img_list)
                    # set_trace()
                    if isinstance(outputs, dict):
                        loss = outputs['loss']
                        graph_loss =  outputs['loss_all_patch']
                        AD = outputs['AD_feature']
                        teacher = outputs['teacher']

                    else:
                        loss = outputs
                
                loss_list.extend(loss)
                loc_list.extend(coords)
                # graph_loc_list.append(graph_coords)
                graph_loss_list.extend([l.detach().cpu().numpy() for l in graph_loss])
                AD_list.extend([np.mean(l.detach().cpu().numpy(),axis=(1, 2))for l in AD])
                teacher_list.extend([np.mean(l.detach().cpu().numpy(),axis=(1, 2)) for l in teacher])
                # set_trace()

            
            loss_list = [l.detach().cpu().numpy() for l in loss_list]
            loc_list = [l.detach().cpu().numpy() for l in loc_list]

            
            flat_graph_loss_list = np.concatenate(graph_loss_list)
            min_loss_list.append(np.min(flat_graph_loss_list))
            max_loss_list.append(np.max(flat_graph_loss_list))


            os.makedirs(config.OUTPUT, exist_ok=True)
            # result_df.to_csv(output_csv_path, index=False)
            # Create a .h5 file to save the data
            
            with h5py.File(h5_file_path, 'w') as h5_file:
                h5_file.create_dataset('loss', data=np.array(loss_list))
                h5_file.create_dataset('graph_loss', data=np.array(graph_loss_list))
                h5_file.create_dataset('loc', data=np.array(loc_list))
                
                h5_file.create_dataset('AD', data=np.vstack(AD_list))
                h5_file.create_dataset('teacher', data=np.vstack(teacher_list))
            print(f'finishe processing {h5_file_path}')
        # Write min and max loss to a CSV file
        
            summary_data = {
                'slide_id': [current_slide_id],
                'min_loss': [min(min_loss_list)],
                'max_loss': [max(max_loss_list)]
            }
            summary_df = pd.DataFrame(summary_data)
            
            if not os.path.exists(loss_summary_path):
                summary_df.to_csv(loss_summary_path, index=False)
            else:
                existing_df = pd.read_csv(loss_summary_path)
                updated_df = pd.concat([existing_df, summary_df], ignore_index=True)
                updated_df.to_csv(loss_summary_path, index=False)


    # set_trace()
    df = pd.read_csv(loss_summary_path)
    slide_list = df['slide_id']
    min_loss = df['min_loss']
    max_loss = df['max_loss']
    mean_min_loss = np.mean(min_loss)
    std_min_loss = np.std(min_loss)
    mean_max_loss = np.mean(max_loss)
    std_max_loss = np.std(max_loss)

    print(f'Mean of min_loss: {mean_min_loss}, Std of min_loss: {std_min_loss}')
    print(f'Mean of max_loss: {mean_max_loss}, Std of max_loss: {std_max_loss}')
    cmap = plt.cm.jet   # Choose your colormap
    cmap.set_bad(color='white')  # Set the color for masked values (transparent background)
    # use the max of min_loss as vmin and max of max_loss as vmax
    vmin = max(min_loss)
    vmax = max(max_loss)
    norm = mcolors.Normalize(vmin=vmin, vmax=vmax)  # Normalize the color scale

    for slide_id in slide_list:
       
        # List all h5 files with the slide_id in the name
        h5_file = os.path.join(config.OUTPUT, f'{slide_id}_graph.h5')
      
   
        with h5py.File(h5_file, 'r') as f:
            loss = f['loss'][:]
            graph_loss = f['graph_loss'][:]
            loc = f['loc'][:]
            group = {
                'loss': loss,
                'graph_loss':graph_loss,
                'loc': loc
            }

   
        # group.to_csv(os.path.join(config.OUTPUT,f'{slide_id}.csv'), index=False)
        locations = group['loc'].tolist()
        losses = group['loss'].tolist()
        graph_losses = group['graph_loss'].tolist()
        # # set_trace()
        # rows = [int(l.split(' ')[0][1:]) for l in locations]
        # cols = [int(l.split(' ')[-1][:-1]) for l in locations]    
        rows = [int(l[0]) for l in locations]
        cols = [int(l[1]) for l in locations]

        row_min = min(rows)
        row_max = max(rows)
        col_min = min(cols)
        col_max = max(cols)
        n_row = (row_max-row_min)//2048+1 # 5x use 2048 for 40x and 1024 for 20x
        n_col = (col_max-col_min)//2048+1
        heatmap = np.zeros((n_col,n_row))
        new_cols = [(c-col_min)//2048 for c in cols]
        new_rows = [(r-row_min)//2048 for r in rows]
        # set_trace()
        graph_max_loss = []
        for i,r in enumerate(new_rows):
            # heatmap[new_cols[i],r]= losses[i]
            heatmap[new_cols[i],r]= np.max(graph_losses[i])#losses[i]
            graph_max_loss.append(np.max(graph_losses[i]))
        # Step 3: Create a masked array where the 0 values are masked
        masked_data = np.ma.masked_where(heatmap == 0, heatmap)
        # print('min loss:', min(losses))
        # print('max los:', max(losses))
        fig, axs = plt.subplots(1, 1, figsize=(10, 5))
        cmap = plt.cm.jet   # Choose your colormap
        cmap.set_bad(color='white')  # Set the color for masked values (transparent background)
        norm = mcolors.Normalize(vmin=0, vmax=0.6) # Normalize the color scale
        # set_trace()
        axs.imshow(masked_data, cmap=cmap, norm=norm,interpolation='none')
        
        plt.savefig(os.path.join(config.OUTPUT,'visualization',f'{str(slide_id)}.png'), bbox_inches='tight', transparent=True)
        
#### to do:
# when identify anomaly at 5x and reflect where is the main loss comes from the node (which image patch at which resolution)

if __name__ == '__main__':
    _, config = parse_option()
    # set_trace()

    main(config)


# python 02_main_anomaly_multiRes_graph.py --cfg configs/inference/fd_test_GraphTox.yaml
# python 02_main_anomaly_multiRes_graph.py --cfg configs/inference/fd_test_univ2_graph.yaml