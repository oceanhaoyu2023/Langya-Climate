import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import GradScaler, autocast

import numpy as np

import matplotlib.pyplot as plt

import re, os 

from models.U_TNT import U_Transformer_in_Transformer
from train.dataset import ForecastDataset

from train.utils import save_as_netcdf

import models.model_config as model_config
import train.train_config as train_config



if __name__ == '__main__':
    code_root_path = train_config.code_root_path
    save_path = train_config.p1_generated_train_dataset_path
    state_dict_file = train_config.train_config_p1['state_dict_file']
    
    device = torch.device("cuda")

    model = U_Transformer_in_Transformer(model_config.ModelConfig()).to(device)
    model.load_state_dict(torch.load(state_dict_file, map_location=device, weights_only=True), strict=True)
    print('state_dict_file !')

    
    train_dataset = ForecastDataset(dataset_path=train_config.train_dataset_path,)
    with open(code_root_path + 'train/p3/input_files.txt', 'r') as f:
        train_dataset.files_input = f.read().split('\n')[:-1]
    with open(code_root_path + 'train/p3/output_files.txt', 'r') as f:
        train_dataset.files_output = f.read().split('\n')[:-1]

    print(f'len(train_dataset):{len(train_dataset)}')




    vmax = torch.cat([torch.tensor([1, 1, 0.1, 0.1]), torch.ones(32) * 1., torch.ones(32) * 0.1], axis=0).to(dtype=torch.float32, device=device).view(1,1,-1)


    model.eval()
    for index in range(len(train_dataset)):
        input_path = os.path.join(train_dataset.dataset_path, train_dataset.files_input[index])
        output_path = os.path.join(train_dataset.dataset_path, train_dataset.files_output[index])
        input_data, output_data = [], []
        for var, channel_max in zip(train_dataset.variables, train_dataset.channel_max):
            load_input = np.load(input_path.replace('PLACEHOLDER',var))[30:-30]
            load_output = np.load(output_path.replace('PLACEHOLDER',var))[30:-30]
        
            input_data.append(load_input / channel_max)
            output_data.append(load_output)
        
        input_data = np.concatenate(input_data, axis=-1)
        output_data = np.concatenate(output_data, axis=-1)
        inputs = torch.tensor(input_data, dtype=torch.float32, device=device)
        targets = torch.tensor(output_data, dtype=torch.float32, device=device).permute(2,0,1,3).contiguous()
    
        predicts = []
        with torch.no_grad():
            H, W, _, C = inputs.size()
            pred_month = int(train_dataset.files_input[index].split("/")[-1].split(".")[0][-2:])
            for roll_k in range(4):
                inputs = torch.cat([inputs, torch.zeros(H, W, 4, C, device=inputs.device)], dim=-2)   
                with autocast(device_type='cuda'):
                    outputs =  model(inputs.unsqueeze(dim=0))[0] + inputs[:,:,11,:]
                predicts.append(outputs * vmax) # re-transform
                
                if roll_k != 3:
                    inputs = inputs[:, :, 1:12, ...]
                    inputs_next = outputs.detach().unsqueeze(dim=2)
                    inputs = torch.cat([inputs, inputs_next], dim=2)
                    
            predicts = torch.stack(predicts, dim=0)
            predicts[torch.isnan(targets)] = torch.nan
            
    
        
        print(f'Index-{index:0>3d}, [{train_dataset.files_input[index]}]')
    
        # 保存参数
        filename = train_dataset.files_output[index].split("/")[-1].replace('.npy', '.nc')
        save_as_netcdf(
            save_path + filename,
            predict = predicts.detach().cpu().numpy(), 
            target = targets.detach().cpu().numpy(), 
        )


# CUDA_VISIBLE_DEVICES=2 python -m train.p3.generate_p1_dataset_for_p3   

