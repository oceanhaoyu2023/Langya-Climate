import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.amp import GradScaler, autocast

import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler

import numpy as np
import matplotlib.pyplot as plt
import os, time, math, gc
import argparse


from models.U_TNT import U_Transformer_in_Transformer

from train.dataset import ForecastDataset
from train.utils import lr_lambda, schedule_sampling, laplacian_filter_loss_function, RAdam

import models.model_config as model_config
import train.train_config as train_config




if __name__ == '__main__':
    dist.init_process_group(backend='nccl')
    
    job_id = os.environ.get("SLURM_JOB_ID")
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    global_rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    print(f"job_id:{job_id}, world_size:{world_size}, global_rank:{global_rank}, local_rank:{local_rank}")

    
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)


    batch_size = train_config.train_config_p1['dataloader_kwargs']['batch_size']
    learning_rate = train_config.train_config_p1['learning_rate']
    epochs = train_config.train_config_p1['epochs']
    use_amp = train_config.train_config_p1['use_amp']
    state_dict_file = train_config.train_config_p1['state_dict_file']
    
    
    scaler = GradScaler(enabled=use_amp)
    model = U_Transformer_in_Transformer(model_config.ModelConfig()).to(device)

    
    model = DDP(model, device_ids=[local_rank],
        gradient_as_bucket_view=True,
        static_graph=True)
    if os.path.exists(state_dict_file):
        model.module.load_state_dict(torch.load(state_dict_file, map_location=device, weights_only=True), strict=True)
        print('state_dict_file !')
    else:
        print('state_dict_file not exists.')
    
    
    optimizer = RAdam(model.parameters(), lr=learning_rate)
    criterion = laplacian_filter_loss_function

    
    train_dataset = ForecastDataset(
        dataset_path=train_config.train_dataset_path,
        return_outputfilename=False, 
        output_return_variations=True, 
        return_single_output=True,
    )
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        sampler=DistributedSampler(train_dataset, shuffle=True),
        **train_config.train_config_p1['dataloader_kwargs'],
    )
    train_length = len(train_loader)


    
    vmax = torch.cat([torch.tensor([1, 1, 0.1, 0.1]), torch.ones(32) * 1., torch.ones(32) * 0.1], axis=0).to(dtype=torch.float32, device=device).view(1,1,1,-1)
    
    depth = torch.tensor(
        [0,0,0,0, 
        10, 15, 30, 50, 75, 100, 125, 150, 200, 250, 300, 400, 500, 600, 800, 1000,
        10, 15, 30, 50, 75, 100, 125, 150, 200, 250, 300, 400, 500, 600, 800, 1000,
        10, 15, 30, 50, 75, 100, 125, 150, 200, 250, 300, 400, 500, 600, 800, 1000,
        10, 15, 30, 50, 75, 100, 125, 150, 200, 250, 300, 400, 500, 600, 800, 1000],
        dtype=torch.float32, device=device,
    ).view(1,1,1,-1)
    channel_weight = (2000. - depth) / 1000.


    
    eta, sampling = 1.2, False
    for epoch in range(epochs):
        train_loader.sampler.set_epoch(epoch)
        optimizer.zero_grad(set_to_none=True)

        total_loss = []
        this_time = time.time()
        for i, (inpts, targets) in enumerate(train_loader):
            model.train()
            # this_lr = lr_lambda(epoch, i, steps_per_epoch=train_length)
            # for param_group in optimizer.param_groups:
            #     param_group['lr'] = this_lr * learning_rate
            inpts, targets = inpts.to(device), targets.to(device)

            # eta, extra = schedule_sampling(mask_inpt.size(), eta, sampling, device)
            # inputs = torch.cat([inpts, (mask_inpt * extra)], dim=3)
            B, H, W, T, C = inpts.size()
            inputs = torch.cat([inpts, torch.zeros(B, H, W, 4, C, device=inpts.device)], dim=-2)
            nan_data = torch.isnan(targets)

            if use_amp:
                with autocast(device_type='cuda'):
                    out = model(inputs)
                    loss = criterion(out * channel_weight, targets * channel_weight)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                out = model(inputs)
                loss = criterion(out * channel_weight, targets * channel_weight)
                loss.backward()
                optimizer.step()

            optimizer.zero_grad(set_to_none=True)
            total_loss.append(loss.item())

            if dist.get_rank() == 0:
                print(f'Epoch, Batch: [{epoch}/{epochs}], [{i}/{train_length}]'
                      f'  Rank: {dist.get_rank()}'
                      f'  Loss: {total_loss[-1]:.6f}',
                      f'  MeanLoss: {np.mean(total_loss[-100:]):.6f}',
                      f'  EpochTime: {(time.time()-this_time)/(i+1):.1f}s/batch, ({(time.time()-this_time)/(i+1)*(train_length-i)/3600:.1f}h)')

                if (i+1) % 100 == 0:
                    if np.mean(total_loss[-100:]) < 1.:
                        torch.save(model.module.state_dict(), state_dict_file.replace('.pth', f'_tmp[{job_id}].pth') )
                    
                    with torch.no_grad():
                        truth_err = torch.abs(out - targets) * vmax
                        truth_err[nan_data] = torch.nan                    
                        truth_err = truth_err.view(-1, C)

                        mae  = torch.nanmean(truth_err, dim=0)
                        rmse = torch.sqrt(torch.nanmean(truth_err ** 2, dim=0))
                        print(f'RMSE: {rmse}', end='\n\n')
                    
                torch.save(model.module.state_dict(), state_dict_file.replace('.pth', f'_tmp[{job_id}].pth') )
                


# OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node 2 -m train.p1.main



