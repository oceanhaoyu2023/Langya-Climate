import torch
import torch.nn as nn
import torch.nn.functional as F

import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler

import os, time, glob
import numpy as np
import pandas as pd
import netCDF4 as nc
import argparse

from train.utils import RAdam

from models.moe_hybrid_model import MoEHybridModel
import train.train_config as train_config


class MoEDataset(torch.utils.data.Dataset):
    def __init__(self, p1_dataset_path, p2_dataset_path):
        self.p1_dataset_path = p1_dataset_path
        self.p2_dataset_path = p2_dataset_path
        files1 = set(os.listdir(self.p1_dataset_path))
        files2 = set(os.listdir(self.p2_dataset_path))
        self.files = list(files1 & files2)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        with nc.Dataset(self.p1_dataset_path + self.files[index], 'r') as f:
            input1 = f['predict'][:].filled()
        with nc.Dataset(self.p2_dataset_path + self.files[index], 'r') as f:
            input2 = f['predict'][:].filled()
            target = f['target'][:].filled()
        nan_mask = np.isnan(target) | np.isnan(input2) | np.isnan(input1)
        target[nan_mask] = np.nan
        input1_tensor = torch.from_numpy(input1).permute(0,3,1,2).contiguous()
        input1_tensor = torch.nan_to_num(input1_tensor, nan=0.)
        input2_tensor = torch.from_numpy(input2).permute(0,3,1,2).contiguous()
        input2_tensor = torch.nan_to_num(input2_tensor, nan=0.)
        target_tensor = torch.from_numpy(target).permute(0,3,1,2).contiguous()
        return input1_tensor, input2_tensor, target_tensor




if __name__ == '__main__':
    dist.init_process_group(backend='nccl')
    
    job_id = os.environ.get("SLURM_JOB_ID")
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    global_rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    print(f"job_id:{job_id}, world_size:{world_size}, global_rank:{global_rank}, local_rank:{local_rank}")

    
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)

    
    batch_size = train_config.train_config_p3['dataloader_kwargs']['batch_size']
    learning_rate = train_config.train_config_p3['learning_rate']
    epochs = train_config.train_config_p3['epochs']
    state_dict_file = train_config.train_config_p3['state_dict_file']
    

    model = MoEHybridModel(
        in_channels=68 * 4,
        embed_dim=512,
        num_experts=16,
        top_k=8,
        num_groups=2
    ).to(device)
    print('MoEHybridModel, learnable parameters:', sum(param.numel() for param in model.parameters()))

    model = DDP(model, device_ids=[local_rank],
        find_unused_parameters=True, static_graph=False)
    if os.path.exists(state_dict_file):
        model.module.load_state_dict(torch.load(state_dict_file, map_location=device, weights_only=True), strict=True)
        print('state_dict_file !')
    else:
        print('state_dict_file not exists.')

    
    optimizer = RAdam(model.parameters(), lr=learning_rate)

    
    train_dataset = MoEDataset(
        p1_dataset_path = train_config.p1_generated_train_dataset_path, 
        p2_dataset_path = train_config.p2_generated_train_dataset_path,
    )
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        sampler=DistributedSampler(train_dataset, shuffle=True),
        **train_config.train_config_p3['dataloader_kwargs'],
    )
    train_length = len(train_loader)

    
    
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
            model.train()
            B, T, C, H, W = targets.size()
            inputs1, inputs2, targets = inputs1.to(device) / vmax, inputs2.to(device) / vmax, targets.to(device) / vmax
            inputs1, inputs2, targets = inputs1.view(B, -1, H, W), inputs2.view(B, -1, H, W), targets.view(B, -1, H, W)
            masked_target = torch.nan_to_num(targets, nan=0.)


            outputs = model([inputs1, inputs2])
            masked_outputs = outputs + inputs2
            loss_map = torch.abs(masked_outputs - masked_target)
            mask = ~torch.isnan(targets)
            loss = (loss_map * mask).sum() / mask.sum()
            loss.backward()
            optimizer.step()

            optimizer.zero_grad()
            total_loss.append(loss.item())
            
            with torch.no_grad():              
                se_local = ((masked_outputs - targets).view(B, T, C, H, W) * vmax) ** 2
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
            torch.save(model.module.state_dict(), state_dict_file.replace('.pth', f'_tmp[{job_id}].pth') )
                        
                
            
# OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node 2 -m train.p3.main 
            