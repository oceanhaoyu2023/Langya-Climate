import torch
import torch.nn as nn
import torch.nn.functional as F

import re, os 
import numpy as np
import matplotlib.pyplot as plt

import netCDF4 as nc
import xarray as xr

from models.moe_hybrid_model import MoEHybridModel
from train.utils import save_as_netcdf, shift_date_range
from train.p3.main import MoEDataset # ***?
import test.test_config as test_config



if __name__ == '__main__':
    code_root_path = test_config.code_root_path
    p1_save_path = test_config.p1_save_path
    p2_save_path = test_config.p2_save_path
    state_dict_file = test_config.p3_state_dict_file
    save_path = test_config.p3_save_path
    
    
    device = torch.device("cuda")

    model = MoEHybridModel(
        in_channels=68 * 24,
        embed_dim=512,
        num_experts=16,
        top_k=8,
        num_groups=2
    ).to(device)
    print('MoEHybridModel, learnable parameters:', sum(param.numel() for param in model.parameters()))
    model.load_state_dict(torch.load(state_dict_file, map_location=device, weights_only=True), strict=True)
    print(f'state_dict_file: {state_dict_file}')

    
    test_dataset = MoEDataset(p1_dataset_path=p1_save_path, p2_dataset_path=p2_save_path)
    # files_input = []
    # for file in test_dataset.files:
    #     if int(file.split('/')[-1].split('_')[0]) >= 480:
    #         files_input.append(file)
    # test_dataset.files = sorted(files_input)[::-1]
    print(f'len(test_dataset):{len(test_dataset)}')


    
    land_mask = torch.tensor(np.load(code_root_path + 'data/land_mask.npy'), dtype=torch.bool, device=device)[30:-30] # H W C
    print(f'land_mask.shape:{land_mask.shape}')
    vmax = torch.cat(
        [torch.tensor([10, 10, 1., 1.]), 
         torch.ones(32) * 10., 
         torch.ones(32) * 1.], 
        axis=0,
    ).to(
        dtype=torch.float32, 
        device=device
    ).view(1,-1,1,1)


    
    # predict_meanstate = xr.open_dataset(code_root_path + 'data/predict_p3_meanstate.nc').predict_meanstate.values
    # print(f'predict_meanstate.shape: {predict_meanstate.shape}')
    # predict_meanstate = torch.from_numpy(predict_meanstate).to(dtype=torch.float32, device=device)
    


    land_mask = land_mask[None, :,:,:].expand(24, 120, 360, 68)
    model.eval()
    for index in range(len(test_dataset)):
        input_end_month = int(test_dataset.files[index].split("/")[-1].split('_')[2][-2:])
        with nc.Dataset(test_dataset.p1_dataset_path + test_dataset.files[index], 'r') as f:
            input1 = f['predict'][:].filled()
        with nc.Dataset(test_dataset.p2_dataset_path + test_dataset.files[index], 'r') as f:
            input2 = f['predict'][:].filled()

        T, H, W, C = input1.shape
        input1 = torch.tensor(input1, dtype=torch.float32, device=device).permute(0,3,1,2).contiguous() / vmax
        input1 = torch.nan_to_num(input1.view(1, -1, H, W), nan=0.)
        input2 = torch.tensor(input2, dtype=torch.float32, device=device).permute(0,3,1,2).contiguous() / vmax
        input2 = torch.nan_to_num(input2.view(1, -1, H, W), nan=0.)
    
        predicts, predicts_a = [], []
        with torch.no_grad():
            output = model([input1, input2]) + input2
            predicts = (output.view(T, C, H, W) * vmax).permute(0,2,3,1).contiguous()
            # for roll_k in range(T):
            #     predicts_a.append(predicts[roll_k] - predict_meanstate[roll_k, (roll_k + input_end_month) % 12])

            predicts[land_mask] = torch.nan
            # predicts_a = torch.stack(predicts_a, dim=0)
            # predicts_a[land_mask] = torch.nan
            
        print(f'Index-[{index:0>3d}/{len(test_dataset)}], File:{test_dataset.files[index]}')
    
        # 保存参数
        filename = test_dataset.files[index]
        save_as_netcdf(
            save_path + filename,
            predict = predicts.detach().cpu().numpy(), 
            # predict_a = predicts_a.detach().cpu().numpy(), 
        )




    
# CUDA_VISIBLE_DEVICES=0 python -m test.generate_p3sp 