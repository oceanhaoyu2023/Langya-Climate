import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import GradScaler, autocast

import numpy as np

import matplotlib.pyplot as plt

import re, os 
import numpy as np
import xarray as xr

from models.U_TNT import U_Transformer_in_Transformer
from train.dataset_rag import ForecastDataset_RAG

from train.utils import save_as_netcdf, shift_date_range

import models.model_config as model_config
import train.train_config as train_config



if __name__ == '__main__':
    code_root_path = train_config.code_root_path
    save_path = train_config.p2_generated_train_dataset_path
    state_dict_file = train_config.train_config_p2sp['state_dict_file']
    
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
    
        predicts, predicts_a, RAG_files, RAG_metrics = [], [], [], []
        with torch.no_grad():
            H, W, _, C = inputs.size()
            input_end_month = int(train_dataset.files_input[index].split("/")[-1].split(".")[0][-2:])
            for roll_k in range(24):
                files, metrics = train_dataset._RAG_conn_return_filename(inputs.detach().cpu(), top_k=4, return_metric=True)
                input_tensor_extra = train_dataset._collected_RAG_data([files[0]])[0].to(device)
                total_inputs = torch.cat([inputs, input_tensor_extra], dim=2)
                
                with autocast(device_type='cuda'):
                    outputs =  model(total_inputs.unsqueeze(dim=0))[0] + inputs[:,:,11,:]
                predicts.append(outputs * vmax) # re-transform
                RAG_files.append(files)
                RAG_metrics.append(metrics)
                if roll_k != (24 - 1):
                    inputs = inputs[:, :, 1:12, ...]
                    inputs_next = outputs.detach().unsqueeze(dim=2)
                    inputs = torch.cat([inputs, inputs_next], dim=2)
                    
            predicts = torch.stack(predicts, dim=0)
            predicts[torch.isnan(targets)] = torch.nan
            
            
        file_id, _, _, input_date_ranges = train_dataset.files_input[index].replace('.npy','').split('/')[-1].split('_')
        print(f'Index-[{index:0>3d}/{len(train_dataset)}], File:{train_dataset.files_input[index]}')
        # 保存参数
        filename = f'{file_id}_In_{input_date_ranges}_Out_{shift_date_range(input_date_ranges)}.nc'
        save_as_netcdf(
            save_path + filename,
            predict = predicts.detach().cpu().numpy(), 
            target = targets.detach().cpu().numpy(), 
            RAG_files=np.array(RAG_files),
            RAG_metrics=np.array(RAG_metrics),
        )


# CUDA_VISIBLE_DEVICES=1 python -m train.p3.generate_p2_dataset_for_p3  

