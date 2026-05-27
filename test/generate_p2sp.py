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
import test.test_config as test_config



if __name__ == '__main__':
    code_root_path = test_config.code_root_path
    dataset_path = test_config.predict_dataset_path
    state_dict_file = test_config.p2_state_dict_file
    save_path = test_config.p2_save_path
    
    device = torch.device("cuda")

    model = U_Transformer_in_Transformer(model_config.ModelConfig()).to(device)
    model.load_state_dict(torch.load(state_dict_file, map_location=device, weights_only=True), strict=True)
    print(f'state_dict_file: {state_dict_file}')

    
    test_dataset = ForecastDataset_RAG(dataset_path=dataset_path,)
    # files_input = []
    # for file_input in test_dataset.files_input:
    #     if int(file_input.split('/')[-1].split('_')[0]) >= 480:
    #         files_input.append(file_input)
    # test_dataset.files_input = sorted(files_input)[::-1]
    print(f'len(test_dataset):{len(test_dataset)}')


    
    land_mask = torch.tensor(np.load(code_root_path + 'data/land_mask.npy'), dtype=torch.bool, device=device)[30:-30] # H W C
    print(f'land_mask.shape:{land_mask.shape}')
    vmax = torch.cat([torch.tensor([1, 1, 0.1, 0.1]), torch.ones(32) * 1., torch.ones(32) * 0.1], axis=0).to(dtype=torch.float32, device=device).view(1,1,-1)
    
    predict_meanstate = xr.open_dataset(code_root_path + 'data/predict_p2_meanstate.nc').predict_meanstate.values
    print(f'predict_meanstate.shape: {predict_meanstate.shape}')
    predict_meanstate = torch.from_numpy(predict_meanstate).to(dtype=torch.float32, device=device)


    
    land_mask = land_mask[None, :,:,:].expand(24, 120, 360, 68)
    model.eval()
    for index in range(len(test_dataset)):
        input_path = os.path.join(test_dataset.dataset_path, test_dataset.files_input[index])
        input_data, output_data = [], []
        for var, channel_max in zip(test_dataset.variables, test_dataset.channel_max):
            load_input = np.load(input_path.replace('PLACEHOLDER',var))[30:-30]
            input_data.append(load_input / channel_max)
        input_data = np.concatenate(input_data, axis=-1)
        inputs = torch.tensor(input_data, dtype=torch.float32, device=device)
    
        predicts, predicts_a, RAG_files, RAG_metrics = [], [], [], []
        with torch.no_grad():
            H, W, _, C = inputs.size()
            input_end_month = int(test_dataset.files_input[index].split("/")[-1].split(".")[0][-2:])
            for roll_k in range(24):
                files, metrics = test_dataset._RAG_conn_return_filename(inputs.detach().cpu(), top_k=4, return_metric=True)
                input_tensor_extra = test_dataset._collected_RAG_data([files[0]])[0].to(device)
                total_inputs = torch.cat([inputs, input_tensor_extra], dim=2)
                
                with autocast(device_type='cuda'):
                    outputs =  model(total_inputs.unsqueeze(dim=0))[0] + inputs[:,:,11,:]
                predicts.append(outputs * vmax) # re-transform
                predicts_a.append(predicts[-1] - predict_meanstate[roll_k, (roll_k + input_end_month) % 12])
                RAG_files.append(files)
                RAG_metrics.append(metrics)
                if roll_k != (24 - 1):
                    inputs = inputs[:, :, 1:12, ...]
                    inputs_next = outputs.detach().unsqueeze(dim=2)
                    inputs = torch.cat([inputs, inputs_next], dim=2)
                    
            predicts = torch.stack(predicts, dim=0)
            predicts[land_mask] = torch.nan
            predicts_a = torch.stack(predicts_a, dim=0)
            predicts_a[land_mask] = torch.nan
            
            
        file_id, _, _, input_date_ranges = test_dataset.files_input[index].replace('.npy','').split('/')[-1].split('_')
        print(f'Index-[{index:0>3d}/{len(test_dataset)}], File:{test_dataset.files_input[index]}')
        # 保存参数
        filename = f'{file_id}_In_{input_date_ranges}_Out_{shift_date_range(input_date_ranges)}.nc'
        save_as_netcdf(
            save_path + filename,
            predict = predicts.detach().cpu().numpy(), 
            predict_a = predicts_a.detach().cpu().numpy(), 
            RAG_files=np.array(RAG_files),
            RAG_metrics=np.array(RAG_metrics),
        )


# CUDA_VISIBLE_DEVICES=1 python -m test.generate_p2sp  

