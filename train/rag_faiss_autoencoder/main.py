import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.amp import GradScaler, autocast

import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler

import numpy as np
import os, time, argparse, sys


from models.U_TNT import U_Transformer_in_Transformer
from models.autoencoder import MultiInputAutoencoderWrapper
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
    

    batch_size = train_config.train_rag_config['dataloader_kwargs']['batch_size']
    learning_rate = train_config.train_rag_config['learning_rate']
    epochs = train_config.train_rag_config['epochs']
    use_amp = train_config.train_rag_config['use_amp']
    model_body_state_dict_file = train_config.train_config_p1['state_dict_file']
    model_autoencoder_state_dict_file = train_config.train_rag_config['state_dict_file']
    

    scaler = GradScaler(enabled=use_amp)
    model_body = U_Transformer_in_Transformer(model_config.ModelConfig()).to(device)
    model_body.load_state_dict(torch.load(model_body_state_dict_file, map_location=device, weights_only=True), strict=True)
    print('model_body state_dict_file !')
    model_body.requires_grad_(False)


    autoencoder = MultiInputAutoencoderWrapper(68*8, 68*4, 68*2).to(device)
    autoencoder = DDP(autoencoder, device_ids=[local_rank],
        gradient_as_bucket_view=True,
        static_graph=True)
    if os.path.exists(model_autoencoder_state_dict_file):
        autoencoder.module.load_state_dict(torch.load(model_autoencoder_state_dict_file, map_location=device, weights_only=True), strict=True)
        print('model_autoencoder_state_dict_file state_dict_file !')
    else:
        print('model_autoencoder_state_dict_file state_dict_file not exists.')

    
    optimizer = RAdam(autoencoder.parameters(), lr=learning_rate)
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



    
    model_body.eval()
    for epoch in range(epochs):
        train_loader.sampler.set_epoch(epoch)
        optimizer.zero_grad(set_to_none=True)

        total_loss, total_unbiased_loss = [], []
        this_time = time.time()
        for i, (inpts, targets) in enumerate(train_loader):
            autoencoder.train()
            inpts, targets = inpts.to(device), targets.to(device)
            B, H, W, T, C = inpts.size()
            inputs = torch.cat([inpts, torch.zeros(B, H, W, 4, C, device=inpts.device)], dim=-2)
            nan_data = torch.isnan(targets)


            with autocast(device_type='cuda'):
                with torch.no_grad():
                    unbiased_outputs = model_body(inputs)
                    unbiased_loss = criterion(unbiased_outputs * channel_weight, targets * channel_weight)

                    inner_outputs = model_body.encoder(inputs)
                    
                encoded_inner_outputs = autoencoder(inner_outputs)
                outputs = model_body.forward_decoder_only(encoded_inner_outputs)

                loss = criterion(outputs * channel_weight, targets * channel_weight)
                
                
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()


            optimizer.zero_grad(set_to_none=True)
            total_loss.append(loss.item())
            total_unbiased_loss.append(unbiased_loss.item())

            if dist.get_rank() == 0:
                print(f'Epoch, Batch: [{epoch}/{epochs}], [{i}/{train_length}]'
                    f'  Loss: {total_loss[-1]:.6f}',
                    f'  Loss_unbiased: {total_unbiased_loss[-1]:.6f}',
                    f'  MeanLoss: {np.mean(total_loss[-10:]):.6f}',
                    f'  MeanLoss_unbiased: {np.mean(total_unbiased_loss[-10:]):.6f}',
                    f'  EpochTime: {(time.time()-this_time)/(i+1):.1f}s/batch, ({(time.time()-this_time)/(i+1)*(train_length-i)/3600:.1f}h)')

            if (i + 1) % 100 == 0:
                with torch.no_grad():
                    err = (outputs - targets) * vmax
                    err[nan_data] = torch.nan                    
                    rmse_local = torch.sqrt(torch.nanmean(err.view(-1, C) ** 2, dim=0))
                    rmse_all = rmse_local.clone()
                    dist.all_reduce(rmse_all, op=dist.ReduceOp.SUM)
                    rmse_all /= world_size 

                    unbiased_err = (unbiased_outputs - targets) * vmax
                    unbiased_err[nan_data] = torch.nan                    
                    rmse_local = torch.sqrt(torch.nanmean(unbiased_err.view(-1, C) ** 2, dim=0))
                    unbiased_rmse_all = rmse_local.clone()
                    dist.all_reduce(unbiased_rmse_all, op=dist.ReduceOp.SUM)
                    unbiased_rmse_all /= world_size

                    if dist.get_rank() == 0:
                        print(f'  RMSE: {rmse_all}', end='\n')
                        print(f'  unbiased RMSE: {unbiased_rmse_all}', end='\n\n')



        if dist.get_rank() == 0:
            torch.save(autoencoder.module.state_dict(), model_autoencoder_state_dict_file.replace('.pth', f'_tmp[{job_id}].pth') )




# CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node 2 -m train.rag_faiss_autoencoder.main
