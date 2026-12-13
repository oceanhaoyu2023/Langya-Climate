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
from train.dataset_rag import ForecastDataset_RAG, collate_fn
from train.utils import lr_lambda, schedule_sampling, laplacian_filter_loss_function, RAdam

import models.model_config as model_config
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
    

    batch_size = train_config.train_config_p2sp['dataloader_kwargs']['batch_size']
    learning_rate = train_config.train_config_p2sp['learning_rate']
    epochs = train_config.train_config_p2sp['epochs']
    use_amp = train_config.train_config_p2sp['use_amp']
    ori_state_dict_file = train_config.train_config_p2['state_dict_file']
    save_state_dict_file = train_config.train_config_p2sp['state_dict_file']


    
    scaler = GradScaler(enabled=use_amp)
    model = U_Transformer_in_Transformer(model_config.ModelConfig()).to(device)

    model = DDP(model, device_ids=[local_rank],
        gradient_as_bucket_view=True,
        static_graph=True)
    if os.path.exists(ori_state_dict_file):
        model.module.load_state_dict(torch.load(ori_state_dict_file, map_location=device, weights_only=True), strict=True)
        print('state_dict_file !')
    else:
        print('state_dict_file not exists.')
    
    
    optimizer = RAdam(model.parameters(), lr=learning_rate)
    criterion = laplacian_filter_loss_function


    train_dataset = ForecastDataset_RAG(
        dataset_path=train_config.finetune_dataset_path,
        output_return_variations=False, 
        return_single_output=False,
    )
    files_input, files_output = [], []
    for file_input, file_output in zip(train_dataset.files_input, train_dataset.files_output):
        # 12 input + 24 target months must end by 1999-12 (Table S2).
        if 0 <= godas_start_index(file_input) <= 204:
            files_input.append(file_input)
            files_output.append(file_output)
    train_dataset.files_input = files_input
    train_dataset.files_output = files_output
    if not files_input:
        raise ValueError("No eligible GODAS train samples under Table S2")
    
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        sampler=DistributedSampler(train_dataset, shuffle=True),
        collate_fn=collate_fn,
        **train_config.train_config_p1sp['dataloader_kwargs'],
    )
    train_length = len(train_loader)

    
    test_dataset = ForecastDataset_RAG(
        dataset_path=train_config.finetune_dataset_path,
        output_return_variations=False, 
        return_single_output=False,
    )
    files_input, files_output = [], []
    for file_input, file_output in zip(test_dataset.files_input, test_dataset.files_output):
        # Complete 24-month verification targets: 2001-01 to 2024-12.
        if 240 <= godas_start_index(file_input) <= 504:
            files_input.append(file_input)
            files_output.append(file_output)
    test_dataset.files_input = files_input
    test_dataset.files_output = files_output
    if not files_input:
        raise ValueError("No eligible GODAS test samples under Table S2")
    
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        sampler=DistributedSampler(test_dataset, shuffle=True),
        collate_fn=collate_fn,
        batch_size=train_config.train_config_p1sp['dataloader_kwargs']['batch_size'] * 2,
        num_workers=train_config.train_config_p1sp['dataloader_kwargs']['num_workers'],
        pin_memory=train_config.train_config_p1sp['dataloader_kwargs']['pin_memory'],
        drop_last=train_config.train_config_p1sp['dataloader_kwargs']['drop_last'],
    )
    test_length = len(test_loader)

    

    vmax = torch.cat([torch.tensor([1, 1, 0.1, 0.1]), torch.ones(32) * 1., torch.ones(32) * 0.1], axis=0).to(dtype=torch.float32, device=device).view(1,1,1,-1)
    
    depth = torch.tensor(
        [0,0,0,0, 
        10, 15, 30, 50, 75, 100, 125, 150, 200, 250, 300, 400, 500, 600, 800, 1000,
        10, 15, 30, 50, 75, 100, 125, 150, 200, 250, 300, 400, 500, 600, 800, 1000,
        10, 15, 30, 50, 75, 100, 125, 150, 200, 250, 300, 400, 500, 600, 800, 1000,
        10, 15, 30, 50, 75, 100, 125, 150, 200, 250, 300, 400, 500, 600, 800, 1000],
        dtype=torch.float32, device=device,
    )
    channel_weight = (2000. - depth) / 1000.
    # channel_weight = (2000. - depth) / 1000. / 10.
    # channel_weight[[2,3]] *= 2.
    # channel_weight[-32:] *= 2.
    channel_weight = channel_weight.view(1,1,1,-1)
    

    for epoch in range(epochs):
        train_loader.sampler.set_epoch(epoch)
        optimizer.zero_grad(set_to_none=True)

        total_loss = []
        this_time = time.time()
        for i, (inpts, targs) in enumerate(train_loader):
            B, H, W, T, C = inpts.size()
            model.train()

            inputs, targets = inpts.to(device), targs[:, :, :, 0, :].to(device)
            
            for roll_k in range(2):
                nan_data = torch.isnan(targets)
                if use_amp:
                    with autocast(device_type='cuda'):
                        outputs = model(inputs) + inputs[:,:,:,11,:]
                        outputs[nan_data] = 0.
                        loss = criterion(outputs * channel_weight, targets * channel_weight)
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    outputs = model(inputs) + inputs[:,:,:,11,:]
                    outputs[nan_data] = 0.
                    loss = criterion(outputs * channel_weight, targets * channel_weight)
                    loss.backward()
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                total_loss.append(loss.item())

                with torch.no_grad():
                    if dist.get_rank() == 0:
                        print(f'Epoch, Batch: [{epoch}/{epochs}], [{i}/{train_length}], [{roll_k}/24]'
                              f'  Rank: {dist.get_rank()}'
                              f'  Loss: {total_loss[-1]:.6f}',
                              f'  MeanLoss: {np.mean(total_loss[-10:]):.6f}',
                              f'  EpochTime: {(time.time()-this_time)/(i+1):.1f}s/batch, '
                              f'({(time.time()-this_time)/(i+1)*(train_length-i)/60:.1f}min)')

                    if (i + 1) % 10 == 0:
                        truth_err = (outputs - targets) * vmax
                        truth_err[nan_data] = torch.nan                    
                        rmse_local = torch.sqrt(torch.nanmean(truth_err.view(-1, C) ** 2, dim=0))
                        rmse_all = rmse_local.clone()
                        dist.all_reduce(rmse_all, op=dist.ReduceOp.SUM)
                        rmse_all /= world_size 
                        if dist.get_rank() == 0:
                            print(f'  RMSE: {rmse_all}', end='\n\n')

                    if roll_k != (2 - 1):
                        inputs_next = outputs[::2].detach().unsqueeze(dim=3)
                        inputs = inputs[::2, :, :, 1:12, ...]
                        
                        inputs = torch.cat([inputs, inputs_next], dim=3)
                        inputs_next = []
                        for k in range(inputs.size(0)):
                            inputs_next.append(test_dataset._add_RAG_inputs(inputs[k].detach().cpu()).to(device))
                            
                        inputs = torch.cat(inputs_next, dim=0)
                        targets = targs[:, :, :, roll_k + 1, :].to(device)
                

        
        # ------------------- test --------------------------------------------
        if (epoch + 1) % 5 == 0:
            with torch.no_grad():

                this_time = time.time()
                for i, (inpts, targs) in enumerate(test_loader):
                    model.eval()
                    B, H, W, T, C = inpts.size()
                    inputs, targets = inpts.to(device), targs[:, :, :, 0, :].to(device)

                    for roll_k in range(4):
                        nan_data = torch.isnan(targets)
                    
                        with autocast(device_type='cuda'):
                            outputs = model(inputs) + inputs[:,:,:,11,:]
                            outputs[nan_data] = 0.
                        
                        truth_err = (outputs - targets) * vmax
                        truth_err[nan_data] = torch.nan                    
                        rmse_local = torch.sqrt(torch.nanmean(truth_err.view(-1, C) ** 2, dim=0))
                        rmse_all = rmse_local.clone()
                        dist.all_reduce(rmse_all, op=dist.ReduceOp.SUM)
                        rmse_all /= world_size 

                        if dist.get_rank() == 0:
                            print(f'***TEST: [{i}/{test_length}], [{roll_k}/24]',
                                  f'  EpochTime: {(time.time()-this_time)/(i+1):.1f}s/batch, '
                                  f'({(time.time()-this_time)/(i+1)*(test_length-i)/60:.1f}min)')
                            print(f'  RMSE: {rmse_all}', end='\n\n')

                        if roll_k != 3:
                            inputs_next = outputs[::2].detach().unsqueeze(dim=3)
                            inputs = inputs[::2, :, :, 1:12, ...]
                            inputs = torch.cat([inputs, inputs_next], dim=3)
                            inputs_next = []
                            for k in range(inputs.size(0)):
                                inputs_next.append(test_dataset._add_RAG_inputs(inputs[k].detach().cpu()).to(device))
                            
                            inputs = torch.cat(inputs_next, dim=0)
                            targets = targs[:, :, :, roll_k + 1, :].to(device)

                    
        if dist.get_rank() == 0:
            torch.save(model.module.state_dict(), save_state_dict_file.replace('.pth', f'_tmp[{job_id}].pth') )


# OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node 2 -m train.p2.main_sp
# OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=0,1,2 torchrun --nproc_per_node 3 -m train.p2.main_sp
