from data.data_fd_inference import Whole_Slide_Bag, Whole_Slide_Patches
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
from pdb import set_trace
import h5py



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
        model.load_state_dict(checkpoint, strict=False)
        print(f'load model from {config.PRETRAINED}')
    # create the dataloader
    wsi_dataset = Whole_Slide_Bag(config.DATA.DATA_PATH)
    total = len(wsi_dataset)
   
    img_transforms = transforms.Compose(
                [
                    transforms.Resize(config.DATA.IMG_SIZE, interpolation=transforms.InterpolationMode.BICUBIC),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                ])
    for idx in tqdm(range(total)):
        loss_list = []
        loc_list = []
        res_list = []
        slide_id_list = []
        wsi_folder = wsi_dataset[idx]
        print('current processing:', wsi_folder)
        current_slide_id = os.path.basename(wsi_folder)
        if '_5x' in wsi_folder:
            current_res = 0
        elif '_10x' in wsi_folder:
            current_res = 1
        elif '_20x' in wsi_folder:
            current_res = 2
       
        h5_file_path = os.path.join(config.OUTPUT, f'{current_slide_id}_res_{current_res}.h5')
        loss_summary_path = os.path.join(config.OUTPUT, 'loss_summary.csv')
        min_loss_list = []
        max_loss_list = []
        AD_list = []
        teacher_list = []

        if not os.path.exists(h5_file_path):
            patch_dataset = Whole_Slide_Patches(wsi_folder,transform = img_transforms)
            patch_dataloader = torch.utils.data.DataLoader(patch_dataset, batch_size=config.DATA.BATCH_SIZE, shuffle=False, num_workers=8, pin_memory=True)
            
            for batch in patch_dataloader:
                img = batch['img'].cuda()
                res = batch['resolution'].cuda()
                coords = batch['coords']
                
                with torch.no_grad():
                    if config.DEV.PRED_FEAT == 'RA_multiRes':
                        outputs = model((img,res))
                    elif 'uni' in config.DEV.PRED_FEAT.lower():
                        # set_trace()
                        outputs = model(img)

                    if isinstance(outputs, dict):
                        loss = outputs['loss']
                        AD = outputs['AD_feature']
                        teacher = outputs['teacher']
                        AD_list.extend(AD.detach().cpu().numpy())
                        teacher_list.extend(teacher.detach().cpu().numpy())
                    else:
                        loss = outputs
                
                loss_list.extend(loss.detach().cpu().numpy())
                loc_list.extend(coords.detach().cpu().numpy())
                res_list.extend(res.detach().cpu().numpy())
                

                        
            min_loss_list.append(min(loss_list))
            max_loss_list.append(max(loss_list))


            os.makedirs(config.OUTPUT, exist_ok=True)
            # result_df.to_csv(output_csv_path, index=False)
            # Create a .h5 file to save the data
            
            with h5py.File(h5_file_path, 'w') as h5_file:
                h5_file.create_dataset('loss', data=np.array(loss_list))
                h5_file.create_dataset('resolution', data=np.array(res_list))
                h5_file.create_dataset('loc', data=np.array(loc_list))
                
                h5_file.create_dataset('AD', data=np.array(AD_list))
                h5_file.create_dataset('teacher', data=np.array(teacher_list))
            print(f'finishe processing {h5_file_path}')
        # Write min and max loss to a CSV file
        
            summary_data = {
                'slide_id': [current_slide_id],
                'resolution': [current_res],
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
        current_output_folder = os.path.join(config.OUTPUT,'visualization',str(slide_id))
        os.makedirs(current_output_folder, exist_ok=True)
        # List all h5 files with the slide_id in the name
        h5_files = glob.glob(os.path.join(config.OUTPUT, f'{slide_id}_res_*.h5'))
        sub_grouped = []
        for h5_file in h5_files:
            print(f'processing {h5_file}')
            with h5py.File(h5_file, 'r') as f:
                loss = f['loss'][:]
                loc = f['loc'][:]
                resolution = f['resolution'][:]
                data = {
                    'loss': loss,
                    'loc': loc,
                    'resolution': resolution
                }
                sub_grouped.append(data)

        mask_list = []
        resolution_list=[]
        for sub_group in sub_grouped:

            # sub_group = pd.read_csv(c)
            locations = sub_group['loc'].tolist()
            losses = sub_group['loss'].tolist()
            resolution = sub_group['resolution'].tolist()[0]  
            # set_trace()
            rows = [int(l[0]) for l in locations]
            cols = [int(l[-1]) for l in locations]

            row_min = min(rows)
            row_max = max(rows)
            col_min = min(cols)
            col_max = max(cols)
            if resolution == 0:
                div = 2048
            elif resolution == 1:
                div = 1024
            elif resolution == 2:
                div = 512
            n_row = (row_max-row_min)//div+1
            n_col = (col_max-col_min)//div+1
            heatmap = np.zeros((n_col,n_row))
            new_cols = [(c-col_min)//div for c in cols]
            new_rows = [(r-row_min)//div for r in rows]
            for i,r in enumerate(new_rows):
                heatmap[new_cols[i],r]=losses[i]
            # Step 3: Create a masked array where the 0 values are masked
            masked_data = np.ma.masked_where(heatmap == 0, heatmap)

            mask_list.append(masked_data)
            resolution_list.append(resolution)
            # Step 4: Plot the heatmap using matplotlib.pyplot.imshow with the masked array
        fig, axs = plt.subplots(1, len(mask_list), figsize=(18, 6))
        for i,m in enumerate(mask_list):
            prediction = 'remarkable' if max_loss[i]>0.02 else 'non_remarkable'
            if len(mask_list)==1:
                heatmap = axs.imshow(m, cmap=cmap, norm=norm,interpolation='none')
            else:
                axs[i].imshow(m, cmap=cmap, norm=norm,interpolation='none')
                axs[i].set_title(f'Resolution {resolution_list[i]} ')  # Set title for each subplot
            # set the title of the figure
        fig.suptitle(f'{slide_id} Anomaly Detection Heatmap')
        
        plt.savefig(os.path.join(current_output_folder,f'{slide_id}.png'), bbox_inches='tight', transparent=True)
            


if __name__ == '__main__':
    _, config = parse_option()
    # set_trace()

    main(config)


# python 02_main_anomaly_multiRes.py --cfg configs/inference/fd_test_RA_multiRes.yaml
# python 02_main_anomaly_multiRes.py --cfg configs/inference/fd_test_uni.yaml

