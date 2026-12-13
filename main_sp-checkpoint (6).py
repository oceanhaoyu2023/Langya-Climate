import torch
import torch.nn as nn
import torch.nn.functional as F

import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler

import os, time
import numpy as np
import pandas as pd
import netCDF4 as nc
import argparse

from train.utils import RAdam
from train.p3.main import MoEDataset # ***

from models.moe_hybrid_model import MoEHybridModel
import train.train_config as train_config
from train.godas_split import godas_start_index


if __name__ == '__main__':
    dist.init_process_group(backend='nccl')
    
    job_id = os.environ.get("SLURM_JOB_ID")
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    global_rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    print(f"job_id:{job_id}, world_size:{world_size}, global_rank:{global_rank}, local_rank:{local_rank}")

    
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)


    batch_size = train_config.train_config_p3sp['dataloader_kwargs']['batch_size']
    learning_rate = train_config.train_config_p3sp['learning_rate']
    epochs = train_config.train_config_p3sp['epochs']
    ori_state_dict_file = train_config.train_config_p3['state_dict_file']
    save_state_dict_file = train_config.train_config_p3sp['state_dict_file']
    

    model = MoEHybridModel(
        in_channels=68 * 24, embed_dim=512,
        num_experts=16, top_k=8, num_groups=2
    ).to(device)
    print('MoEHybridModel, learnable parameters:', sum(param.numel() for param in model.parameters()))
    
    model = DDP(model, device_ids=[local_rank],
        find_unused_parameters=True,   # ← 关键
        static_graph=False)

    
    pretrained_dict = torch.load(ori_state_dict_file, map_location=device, weights_only=True)
    
    # 过滤掉 shape 不匹配的参数
    filtered_dict = {}
    model_dict = model.module.state_dict()
    for k, v in pretrained_dict.items():
        if k in model_dict:
            if v.shape == model_dict[k].shape:
                filtered_dict[k] = v
            else:
                if dist.get_rank() == 0:
                    print(f"Skipping {k}, shape mismatch: pretrained {v.shape}, model {model_dict[k].shape}")
        else:
            if dist.get_rank() == 0:
                print(f"Skipping {k}, not in model")
    model.module.load_state_dict(filtered_dict, strict=False)
    print(f'state_dict_file: {ori_state_dict_file}')

    optimizer = RAdam(model.parameters(), lr=learning_rate)

    
    train_dataset = MoEDataset(
        p1_dataset_path = train_config.p1_generated_finetune_dataset_path, 
        p2_dataset_path = train_config.p2_generated_finetune_dataset_path,
    )
    # Apply the same full-window cutoff to Stage III (Table S2).
    files_dataset = []
    for file in train_dataset.files:
        if 0 <= godas_start_index(file) <= 204:
            files_dataset.append(file)
    train_dataset.files = files_dataset
    if not train_dataset.files:
        raise ValueError("No eligible GODAS train samples under Table S2")
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        sampler=DistributedSampler(train_dataset, shuffle=True),
        **train_config.train_config_p3sp['dataloader_kwargs'],
    )
    train_length = len(train_loader)


    test_dataset = MoEDataset(
        p1_dataset_path = train_config.p1_generated_finetune_dataset_path, 
        p2_dataset_path = train_config.p2_generated_finetune_dataset_path,
    )
    files_dataset =  []
    for file in test_dataset.files:
        # Complete 24-month verification targets: 2001-01 to 2024-12.
        if 240 <= godas_start_index(file) <= 504:
            files_dataset.append(file)
    test_dataset.files = files_dataset
    if not test_dataset.files:
        raise ValueError("No eligible GODAS test samples under Table S2")
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        sampler=DistributedSampler(test_dataset, shuffle=False),
        **train_config.train_config_p3sp['dataloader_kwargs'],
    )
    test_length = len(test_loader)
    print(f'len(train_loader):{len(train_loader)}, len(test_loader):{len(test_loader)}')


    
    vmax = torch.cat(
        [torch.tensor([10, 10, 1., 1.]), 
         torch.ones(32) * 10., 
         torch.ones(32) * 1.], 
        axis=0,
    ).to(dtype=torch.float32, device=device).view(1,1,-1,1,1)



    

    for epoch in range(epochs):
        train_loader.sampler.set_epoch(epoch)
        optimizer.zero_grad(set_to_none=True)

        total_loss = []
        this_time = time.time()
        for i, (inputs1, inputs2, targets) in enumerate(train_loader):
            p1_rmse = torch.nanmean((inputs1 - targets)**2, dim=(0,3,4)) ** 0.5
            p2_rmse = torch.nanmean((inputs2 - targets)**2, dim=(0,3,4)) ** 0.5
            model.train()
            B, T, C, H, W = targets.size()
            inputs1, inputs2, targets = inputs1.to(device) / vmax, inputs2.to(device) / vmax, targets.to(device) / vmax
            inputs1, inputs2, targets = inputs1.view(B, -1, H, W), inputs2.view(B, -1, H, W), targets.view(B, -1, H, W)
            masked_target = torch.nan_to_num(targets, nan=0.)


            output = model([inputs1, inputs2])
            masked_output = output + inputs2
            loss_map = torch.abs(masked_output - masked_target)
            mask = ~torch.isnan(targets)
            loss = (loss_map * mask).sum() / mask.sum()
            loss.backward()
            optimizer.step()

            optimizer.zero_grad()
            total_loss.append(loss.item())
            
            with torch.no_grad():              
                se_local = ((masked_output - targets).view(B, T, C, H, W) * vmax) ** 2
                se_all = se_local.clone()
                dist.all_reduce(se_all, op=dist.ReduceOp.SUM)
                se_all /= world_size 
                rmse = torch.nanmean(se_all, dim=(0,3,4)) ** 0.5

            if dist.get_rank() == 0:
                with torch.no_grad():
                    print(f'Epoch, Batch: [{epoch}/{epochs}], [{i}/{train_length}]'
                            f'  Loss: {total_loss[-1]:.6f}',
                            f'  MeanLoss: {np.mean(total_loss[-10:]):.6f}',
                            f'  EpochTime: {(time.time()-this_time)/(i+1):.1f}s/batch, '
                            f'({(time.time()-this_time)/(i+1)*(train_length-i)/60:.1f}min)')
                    if (i + 1) % 10 == 0:
                        print(f'RMSE: {rmse[:,0]}', end='\n\n')
        if dist.get_rank() == 0:
            torch.save(model.module.state_dict(), save_state_dict_file.replace('.pth', f'_tmp[{job_id}].pth') )

        with torch.no_grad():
            model.eval()
            for i, (inputs1, inputs2, targets) in enumerate(test_loader):
                B, T, C, H, W = targets.size()
                inputs1, inputs2, targets = inputs1.to(device) / vmax, inputs2.to(device) / vmax, targets.to(device) / vmax
                inputs1, inputs2, targets = inputs1.view(B, -1, H, W), inputs2.view(B, -1, H, W), targets.view(B, -1, H, W)
                masked_target = torch.nan_to_num(targets, nan=0.)

                output = model([inputs1, inputs2])
                masked_output = output + inputs2

                se_local = ((inputs2 - targets).view(B, T, C, H, W) * vmax) ** 2
                se_all = se_local.clone()
                dist.all_reduce(se_all, op=dist.ReduceOp.SUM)
                se_all /= world_size 
                rmse = torch.nanmean(se_all, dim=(0,3,4)) ** 0.5
                if dist.get_rank() == 0:
                    print(f'Phase2 RMSE: {np.round(rmse[:,0].detach().cpu().numpy(), 2)}')
                    
                se_local = ((masked_output - targets).view(B, T, C, H, W) * vmax) ** 2
                se_all = se_local.clone()
                dist.all_reduce(se_all, op=dist.ReduceOp.SUM)
                se_all /= world_size 
                rmse = torch.nanmean(se_all, dim=(0,3,4)) ** 0.5
                if dist.get_rank() == 0:
                    print(f'Phase3 (this) RMSE: {np.round(rmse[:,0].detach().cpu().numpy(), 2)}', end='\n\n')
                        
                
            
# OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node 2 -m train.p3.main_sp     
# OMP_NUM_THREADS=8 torchrun --nproc_per_node 4 -m train.p3.main_sp  