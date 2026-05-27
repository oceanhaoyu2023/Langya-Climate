import faiss, sqlite3

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.amp import GradScaler, autocast
from torch.utils.data.distributed import DistributedSampler

import numpy as np
import os, time, argparse


from models.U_TNT import U_Transformer_in_Transformer
from models.autoencoder import MultiInputAutoencoderWrapper
from train.dataset import ForecastDataset
from train.utils import lr_lambda, schedule_sampling, laplacian_filter_loss_function, RAdam

import models.model_config as model_config
import train.train_config as train_config



class FileNameTrans:
    PLACEHOLDER = "PLACEHOLDER"
    
    @classmethod
    def trans(cls, file: str) -> str:
        chunks = file.split('/')
        return chunks[1] + cls.PLACEHOLDER + chunks[-1]
    
    @classmethod
    def retrans(cls, name: str) -> str:
        chunks = name.split(cls.PLACEHOLDER)
        return "PLACEHOLDER/" + chunks[0] + "/output/" + chunks[1]


        

if __name__ == "__main__":
    dist.init_process_group(backend='nccl')
    
    job_id = os.environ.get("SLURM_JOB_ID")
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    global_rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    print(f"job_id:{job_id}, world_size:{world_size}, global_rank:{global_rank}, local_rank:{local_rank}")
    
    
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)

    
    batch_size = train_config.train_rag_config['dataloader_kwargs']['batch_size']
    use_amp = train_config.train_rag_config['use_amp']
    model_body_state_dict_file = train_config.train_config_p1['state_dict_file']
    model_autoencoder_state_dict_file = train_config.train_rag_config['state_dict_file']

    
    scaler = GradScaler(enabled=use_amp)
    model_body = U_Transformer_in_Transformer(model_config.ModelConfig()).to(device)
    model_body.load_state_dict(torch.load(model_body_state_dict_file, map_location=device, weights_only=True), strict=True)
    print('model_body state_dict_file !')
    model_body.requires_grad_(False)

    autoencoder = MultiInputAutoencoderWrapper(68*8, 68*4, 68*2).to(device)
    autoencoder.load_state_dict(torch.load(model_autoencoder_state_dict_file, map_location=device, weights_only=True), strict=True)
    print('model_autoencoder_state_dict_file state_dict_file !')
    autoencoder.requires_grad_(False)

    train_dataset = ForecastDataset(
        dataset_path=train_config.rag_search_path,
        return_outputfilename=True, 
        output_return_variations=True, 
        return_single_output=True,
    )
    hist_input = [file for file in train_dataset.files_input if '_hist' in file]
    hist_output = [file for file in train_dataset.files_output if '_hist' in file]
    
    hist_idx = np.random.choice(len(hist_input), size=15000, replace=False)
    hist_input  = [hist_input[i] for i in hist_idx]
    hist_output = [hist_output[i] for i in hist_idx]
    
    sim_input = [file for file in train_dataset.files_input if '_hist' not in file]
    sim_output = [file for file in train_dataset.files_output if '_hist' not in file]
    
    sim_idx = np.random.choice(len(sim_input), size=5000, replace=False)
    sim_input  = [sim_input[i] for i in sim_idx]
    sim_output = [sim_output[i] for i in sim_idx]
    
    print('hist_input, hist_output, sim_input, sim_output:', [len(data) for data in (hist_input, hist_output, sim_input, sim_output)])
    
    train_dataset.files_input = hist_input + sim_input
    train_dataset.files_output = hist_output + sim_output

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        sampler=DistributedSampler(train_dataset, shuffle=False),
        **train_config.train_config_p1['dataloader_kwargs'],
    )
    train_length = len(train_loader)
    

    model_body.eval()
    autoencoder.eval()
    this_time = time.time()
    with torch.no_grad():
        for i, (inpts, targets, files) in enumerate(train_loader):
            inpts, targets = inpts.to(device), targets.to(device)
            B, H, W, T, C = inpts.size()
            inputs = torch.cat([inpts, torch.zeros(B, H, W, 4, C, device=inpts.device)], dim=-2)
    
            with autocast(device_type='cuda'):
                inner_outputs = model_body.encoder(inputs)
                latent = autoencoder.encoder_only(inner_outputs).view(B, -1).detach().cpu().numpy() # (B, 8, 15, 45)

            if dist.get_rank() == 0:
                print(f'***[{i+1:05d}]/[{train_length}]', end=' ')

            
            for path_k, latent_k in zip(files, latent):
                np.save(train_config.faiss_index_storge_path + FileNameTrans.trans(path_k), latent_k)
                
            if dist.get_rank() == 0:
                print(f'Record done! {(time.time()-this_time)/(i+1)*(train_length-i)/3600:.1f}h ')


# CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node 2 -m train.rag_faiss_autoencoder.faiss_storage_index
                



    
