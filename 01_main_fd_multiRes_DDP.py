
import os
import time
import argparse
import datetime
import numpy as np

import torch
import torch.backends.cudnn as cudnn
import torch.distributed as dist
import torch.cuda.amp as amp
from timm.utils import AverageMeter

from config import get_config
from models import build_model
from data import build_loader
from lr_scheduler import build_scheduler
from optimizer import build_optimizer
from logger import create_logger
from utils import load_checkpoint, save_checkpoint, get_grad_norm, auto_resume_helper, reduce_tensor
from torch.utils.tensorboard import SummaryWriter
from pdb import set_trace

# For distributed training, only rank 0 gets to write logs
global tb_writer
tb_writer = None

def tb_log(data=None, step=None):
    if dist.get_rank() == 0 and tb_writer is not None:
        for key, value in data.items():
            tb_writer.add_scalar(key, value, step)


def parse_option():
    
    parser = argparse.ArgumentParser('Feature distillation for anomaly detection', add_help=False)
    parser.add_argument('--cfg', type=str, required=True, metavar="FILE", help='path to config file', )
    parser.add_argument(
        "--opts",
        help="Modify config options by adding 'KEY VALUE' pairs. ",
        default=None,
        nargs='+',
    )

    # distributed training
    parser.add_argument("--local_rank", type=int, required=True, help='local rank for DistributedDataParallel')

    parser.add_argument('--with_tb', action='store_true')

    args = parser.parse_args()

    config = get_config(args)

    if args.with_tb:
        no_tb= False
        print(" warning you're using tensorboard ! ")
    return args, config


def main(config):
    # set_trace()

    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ['WORLD_SIZE'])
        print(f"RANK and WORLD_SIZE in environ: {rank}/{world_size}")
    else:
        rank = -1
        world_size = -1

    setup(rank, world_size)

    seed = config.SEED + dist.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    cudnn.benchmark = True

    logger = create_logger(output_dir=config.OUTPUT, dist_rank=dist.get_rank(), name=f"{config.MODEL.NAME}")
    #  print config
    logger.info(config.dump())
    if dist.get_rank() == 0:
        path = os.path.join(config.OUTPUT, "config.json")
        tb_writer = SummaryWriter(log_dir=os.path.join(config.OUTPUT,"runs/my_experiment"))
        with open(path, "w") as f:
            f.write(config.dump())
        logger.info(f"Full config saved to {path}")


    data_loader_train = build_loader(config, logger, is_pretrain=True, is_multiRes=True)
    logger.info(f"Creating model:{config.MODEL.TYPE}/{config.MODEL.NAME}")
    
    model = build_model(config, is_pretrain=True)
    model.to(rank)
    logger.info(str(model))
    
    optimizer = build_optimizer(config, model, logger, is_pretrain=True)
    model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[rank], broadcast_buffers=False,find_unused_parameters=True)
    model_without_ddp = model.module

    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"number of params: {n_parameters}")
    if hasattr(model_without_ddp, 'flops'):
        flops = model_without_ddp.flops()
        logger.info(f"number of GFLOPs: {flops / 1e9}")
    
    lr_scheduler = build_scheduler(config, optimizer, len(data_loader_train))
    scaler = amp.GradScaler()

    if config.TRAIN.AUTO_RESUME:
        resume_file = auto_resume_helper(config.OUTPUT, logger)
        if resume_file:
            if config.MODEL.RESUME:
                logger.warning(f"auto-resume changing resume file from {config.MODEL.RESUME} to {resume_file}")
            config.defrost()
            config.MODEL.RESUME = resume_file
            config.freeze()
            logger.info(f'auto resuming from {resume_file}')
        else:
            logger.info(f'no checkpoint found in {config.OUTPUT}, ignoring auto resume')

    if config.MODEL.RESUME:
        load_checkpoint(config, model_without_ddp, optimizer, lr_scheduler, scaler, logger)
    elif config.PRETRAINED:
        logger.info(f">>>>>>>>>> Continue Pre-train from {config.PRETRAINED} ..........")
        checkpoint = torch.load(config.PRETRAINED, map_location='cpu')['model']
        msg = model_without_ddp.load_state_dict(checkpoint, strict=False)
        logger.info(msg)
        del checkpoint
        torch.cuda.empty_cache()
        logger.info(f">>>>>>>>>> loaded successfully '{config.PRETRAINED}'")

    logger.info("Start training")
    start_time = time.time()
    for epoch in range(config.TRAIN.START_EPOCH, config.TRAIN.EPOCHS):
        try:
            data_loader_train.sampler.set_epoch(epoch)
        except:
            pass

        train_one_epoch(config, model, data_loader_train, optimizer, epoch, lr_scheduler, scaler,logger)
        if dist.get_rank() == 1 and (epoch % config.SAVE_FREQ == 0 or epoch == (config.TRAIN.EPOCHS - 1)):
            save_checkpoint(config, epoch, model_without_ddp, 0., optimizer, lr_scheduler, scaler, logger)

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    logger.info('Training time {}'.format(total_time_str))


def train_one_epoch(config, model, data_loader, optimizer, epoch, lr_scheduler, scaler,logger):
    model.train()
    optimizer.zero_grad()
    # set_trace()
    num_steps = len(data_loader)
    batch_time = AverageMeter()
    loss_meter = AverageMeter()
    norm_meter = AverageMeter()
    loss_scale_meter = AverageMeter()

    start = time.time()
    end = time.time()
    # set_trace()
    for idx, (img, targets) in enumerate(data_loader):
        img = img.cuda(non_blocking=True)
        res = targets.cuda(non_blocking=True)

        if 'uni' in config.DEV.PRED_FEAT:
            outputs = model(img)
        else:
            outputs = model((img,res))
        if isinstance(outputs, dict):
            loss = outputs['loss']
        else:
            loss = outputs

        if config.TRAIN.ACCUMULATION_STEPS > 1:
            loss = loss / config.TRAIN.ACCUMULATION_STEPS
            scaler.scale(loss).backward()
            if (idx + 1) % config.TRAIN.ACCUMULATION_STEPS == 0:
                if config.TRAIN.CLIP_GRAD:
                    scaler.unscale_(optimizer)
                    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.TRAIN.CLIP_GRAD)
                else:
                    scaler.unscale_(optimizer)
                    grad_norm = get_grad_norm(model.parameters())
                scaler.step(optimizer)
                optimizer.zero_grad()
                scaler.update()
                lr_scheduler.step_update(epoch * num_steps + idx)
            else:
                grad_norm = get_grad_norm(model.parameters())
        else:
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            if config.TRAIN.CLIP_GRAD:
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.TRAIN.CLIP_GRAD)
            else:
                scaler.unscale_(optimizer)
                grad_norm = get_grad_norm(model.parameters())
            scaler.step(optimizer)
            scaler.update()
            lr_scheduler.step_update(epoch * num_steps + idx)

        torch.cuda.synchronize()

        if isinstance(img, list):
           img = img[-1]
        loss_meter.update(loss.item(), img.size(0))
        norm_meter.update(grad_norm)
        loss_scale_meter.update(scaler.get_scale())
        batch_time.update(time.time() - end)
        end = time.time()

        if idx % config.PRINT_FREQ == 0:
            lr = optimizer.param_groups[0]['lr']
            memory_used = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
            etas = batch_time.avg * (num_steps - idx)
            metric_info = ''

            logger.info(
                f'Train: [{epoch}/{config.TRAIN.EPOCHS}][{idx}/{num_steps}]\t'
                f'eta {datetime.timedelta(seconds=int(etas))} lr {lr:.6f}\t'
                f'time {batch_time.val:.4f} ({batch_time.avg:.4f})\t'
                f'loss {loss_meter.val:.4f} ({loss_meter.avg:.4f})\t'
                f'{metric_info}'
                f'grad_norm {norm_meter.val:.4f} ({norm_meter.avg:.4f})\t'
                f'loss_scale {loss_scale_meter.val:.4f} ({loss_scale_meter.avg:.4f})\t'
                f'mem {memory_used:.0f}MB')
        if (epoch * num_steps + idx) % config.PRINT_FREQ == 0:
            log_message = {
                "lr": lr,
                "time": batch_time.val,
                "epoch": epoch,
                "iter": idx,
                "loss": loss_meter.val,
                "loss_ma": loss_meter.avg,
                "grad_norm": norm_meter.val,
                "loss_scale": loss_scale_meter.val,
            }
            tb_log(data=log_message, step=epoch * num_steps + idx)
    epoch_time = time.time() - start
    logger.info(f"EPOCH {epoch} training takes {datetime.timedelta(seconds=int(epoch_time))}")


def setup(rank, world_size):
    os.environ['MASTER_ADDR'] = 'localhost'  # Change this to the master node's IP address if using multiple machines
    os.environ['MASTER_PORT'] = '29500'  # Pick a free port on the master node
    print('####current port', os.environ['MASTER_PORT'])
    dist.init_process_group("nccl", rank=rank, world_size=world_size)

def cleanup():
    dist.destroy_process_group()



if __name__ == '__main__':
    # cleanup()
    _, config = parse_option()
    # # linear scale the learning rate according to total batch size, may not be optimal
    linear_scaled_lr = config.TRAIN.BASE_LR * config.DATA.BATCH_SIZE * 8/ 512.0
    linear_scaled_warmup_lr = config.TRAIN.WARMUP_LR * config.DATA.BATCH_SIZE * 8 / 512.0
    linear_scaled_min_lr = config.TRAIN.MIN_LR * config.DATA.BATCH_SIZE * 8 / 512.0
    


    if config.TRAIN.ACCUMULATION_STEPS > 1:
        linear_scaled_lr = linear_scaled_lr * config.TRAIN.ACCUMULATION_STEPS
        linear_scaled_warmup_lr = linear_scaled_warmup_lr * config.TRAIN.ACCUMULATION_STEPS
        linear_scaled_min_lr = linear_scaled_min_lr * config.TRAIN.ACCUMULATION_STEPS
    config.defrost()
    config.TRAIN.BASE_LR = linear_scaled_lr
    config.TRAIN.WARMUP_LR = linear_scaled_warmup_lr
    config.TRAIN.MIN_LR = linear_scaled_min_lr
    config.freeze()

    os.makedirs(config.OUTPUT, exist_ok=True)
    # logger = create_logger(output_dir=config.OUTPUT, dist_rank=dist.get_rank(), name=f"{config.MODEL.NAME}")


    main(config)
    cleanup()


### pure multi-resolution FD
# 
# torchrun --nnodes=1 --nproc-per-node=2 01_main_fd_multiRes_DDP.py --cfg configs/train/fd_train_RA_multiRes.yaml --local_rank 0
# torchrun --nnodes=1 --nproc-per-node=4 01_main_fd_multiRes_DDP.py --cfg configs_custom/train/fd_train_univ2.yaml --local_rank 0





