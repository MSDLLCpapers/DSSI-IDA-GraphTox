# dssi-ida-GraphTox

## installation
- Setup conda environment:
```bash
# Create environment
conda create -n FD python=3.10 -y
conda activate FD

# Install requirements
pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Install other requirements
pip install -r requirements.txt
```
## Data
Data organization:
```bash
image_folder/
	├── patches_5x
    		├── patch_x_y.png
    		└── ...
	├── patches_10x
    		├── patch_x_y.png
    		└── ...
	├── patches_20x
    		├── patch_x_y.png
    		└── ...
```

x,y should be the coordiante of the patch at highest resolution level in the openslide image.

## Feature-Distillation
prepare graph data
```bash
python 00_generate_graph_data_train.py
```

To distill models, run:
```bash
torchrun --nnodes=[#nodes] --nproc-per-node=[#gpu]  01_main_fd_multiRes_DDP.py --cfg configs/train/fd_train_RA_multiRes.yaml --local_rank 0

torchrun --nnodes=[#nodes] --nproc-per-node=[#gpu] 01_main_fd_multiRes_preBuiltGraph_DDP.py --cfg configs/train/fd_train_GraphTox.yaml --local_rank 0
```
refer to the example config file to set up the parameter input

## Inference

To use distilled model for anomaly detection, run:
```bash
python 02_main_anomaly_multiRes.py --cfg configs/inference/fd_test_RA_multiRes.yaml
python 02_main_anomaly_multiRes.py --cfg configs/inference/fd_test_uni.yaml
python 02_main_anomaly_multiRes_graph.py --cfg configs/inference/fd_test_GraphTox.yaml

```
The output will be in .h5 format. It contains 'loss' contains the L1 loss between teacher and student network, which we used for anomaly detection and AUC calculation. If it is graph model then there will be 'graph_loss' recording loss of each graph node. 'loc' records the pathes locations at the highest resolution level. 'AD' contains the patch token difference between teacher and student. 'teacher' contains the patch token of teacher encoder.

## foundation model 
Download UNI v1 and v2 weights from link provided here https://github.com/mahmoodlab/UNI/tree/main

Our rat liver foundation model can be download from: xxx

Our anomaly detection model checkpoints can be download from: xxx

## demo data
You can find the demo data from TG-GATES.


