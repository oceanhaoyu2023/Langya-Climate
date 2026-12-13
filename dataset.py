import torch
import torch.nn as nn
import torch.nn.functional as F

import os, re, copy, glob, random, h5py
import numpy as np
import pandas as pd

# class RobustMeanInterpolate2D(nn.Module):
#     def __init__(self, channels, max_kernel_size=5):
#         super(RobustMeanInterpolate2D, self).__init__()
#         self.channels = channels
#         self.max_kernel_size = max_kernel_size
    
#     def forward(self, x):
#         original_x = x.clone()  
#         batch_size, channels, height, width = x.size()
#         global_means = torch.nanmean(x, dim=[2, 3], keepdim=True)

#         for kernel_size in range(1, self.max_kernel_size + 1, 2):
#             padding = (kernel_size-1)//2
#             kernel = torch.ones((self.channels, 1, kernel_size, kernel_size), device=x.device, dtype=x.dtype)
#             kernel /= kernel_size ** 2

#             x_padded = F.pad(original_x, (padding, padding, padding, padding), mode='replicate')
#             is_not_nan = ~torch.isnan(x_padded).bool()  # 标记非NaN位置
#             counts = F.conv2d(is_not_nan.float(), kernel, padding=0, groups=self.channels)  # 计算非NaN邻居数量
#             sums = F.conv2d(torch.nan_to_num(x_padded), kernel, padding=0, groups=self.channels)
#             means = sums / counts
#             means_padded = means
#             valid_means = (counts > 0)
#             x = torch.where(torch.isnan(x) & valid_means, means_padded, x)

#         x = torch.where(torch.isnan(x), global_means.expand_as(x), x)
#         return x
        


class ForecastDataset(torch.utils.data.Dataset):
    def __init__(self, dataset_path, output_return_variations=True, return_single_output=False, return_outputfilename=False):
        self.output_return_variations = output_return_variations
        self.return_outputfilename = return_outputfilename
        self.return_single_output = return_single_output
        self.dataset_path = dataset_path
        self.variables = ['tos','sss','ssu','ssv','thetao','so','uo','vo']

        self.files_input, self.files_output = [], []
        for sim_model in os.listdir(os.path.join(dataset_path, self.variables[0])):
            input_dir = os.path.join(dataset_path, self.variables[0], sim_model, 'input')
            for fname in os.listdir(input_dir):
                input_file = os.path.join('PLACEHOLDER', sim_model, 'input', fname)
                output_file = os.path.join('PLACEHOLDER', sim_model, 'output', re.sub(r'_\d{6}-\d{6}(?=\.npy)', '', fname))
                self.files_input.append(input_file)
                self.files_output.append(output_file)
 
        self.channel_max = [1, 1, 0.1, 0.1, 1., 1., 0.1, 0.1]

    def __len__(self):
        return len(self.files_input)

    def __getitem__(self, index):
        input_path = os.path.join(self.dataset_path, self.files_input[index])
        output_path = os.path.join(self.dataset_path, self.files_output[index])
        
        input_data, output_data = [], []
        if self.return_single_output:
            for var, vmax in zip(self.variables, self.channel_max):
                load_input = np.load(input_path.replace('PLACEHOLDER',var))[30:-30]
                load_output = np.load(output_path.replace('PLACEHOLDER',var))[30:-30,:,0,:] # H, W, T, Cvari
                input_data.append(load_input / vmax)
                if self.output_return_variations:
                    load_output = load_output - load_input[:,:,-1,:]
                output_data.append(load_output  / vmax)
        else:
            for var, vmax in zip(self.variables, self.channel_max):
                load_input = np.load(input_path.replace('PLACEHOLDER',var))[30:-30]
                load_output = np.load(output_path.replace('PLACEHOLDER',var))[30:-30] # H, W, T, Cvari
                input_data.append(load_input / vmax)
                if self.output_return_variations:
                    load_output = np.concatenate([load_input[:,:,-1,:][:,:,None,:], load_output], axis=2)
                    load_output = load_output[:,:,1:] - load_output[:,:,:-1]
                output_data.append(load_output  / vmax)
                
        input_data = np.concatenate(input_data, axis=-1)
        output_data = np.concatenate(output_data, axis=-1)
        input_tensor = torch.tensor(input_data, dtype=torch.float32, device='cpu')
        output_tensor = torch.tensor(output_data, dtype=torch.float32, device='cpu')

        if self.return_outputfilename:
            return input_tensor, output_tensor, self.files_output[index]
        else:
            return input_tensor, output_tensor




if __name__ == '__main__':
    import train.train_config as train_config

    train_dataset = ForecastDataset(dataset_path=train_config.train_dataset_path, return_outputfilename=False, return_single_output=True)
    print('return_outputfilename=False return_single_output=True')
    input, output = train_dataset.__getitem__(0)
    print(f'input.size():{input.size()}, output.size():{output.size()}')
    print(f'torch.isnan(input).sum():{torch.isnan(input).sum()}')

    train_dataset = ForecastDataset(dataset_path=train_config.train_dataset_path, return_outputfilename=True, return_single_output=True)
    print('return_outputfilename=True return_single_output=True')
    input, output, outputfilename = train_dataset.__getitem__(0)
    print(f'outputfilename: {outputfilename}')
    print(f'input.size():{input.size()}, output.size():{output.size()}')
    print(f'torch.isnan(input).sum():{torch.isnan(input).sum()}')

    
    train_dataset = ForecastDataset(dataset_path=train_config.train_dataset_path, return_outputfilename=False, return_single_output=False)
    print('return_outputfilename=False, return_single_output=False')
    input, output = train_dataset.__getitem__(0)
    print(f'input.size():{input.size()}, output.size():{output.size()}')
    print(f'torch.isnan(input).sum():{torch.isnan(input).sum()}')

    train_dataset = ForecastDataset(dataset_path=train_config.train_dataset_path, return_outputfilename=True, return_single_output=False)
    print('return_outputfilename=True, return_single_output=False')
    input, output, outputfilename = train_dataset.__getitem__(0)
    print(f'outputfilename: {outputfilename}')
    print(f'input.size():{input.size()}, output.size():{output.size()}')
    print(f'torch.isnan(input).sum():{torch.isnan(input).sum()}')


# python -m train.dataset

# (py39) wanghaoyu@gpu4:~/Climate-Langya_v26.04$ python -m train.dataset
# return_outputfilename=False return_single_output=True
# input.size():torch.Size([120, 360, 12, 68]), output.size():torch.Size([120, 360, 68])
# torch.isnan(input).sum():0
# return_outputfilename=True return_single_output=True
# outputfilename: PLACEHOLDER/ACCESS-ESM1-5/output/1312_historical_r33i1p1f1.npy
# input.size():torch.Size([120, 360, 12, 68]), output.size():torch.Size([120, 360, 68])
# torch.isnan(input).sum():0
# return_outputfilename=False, return_single_output=False
# input.size():torch.Size([120, 360, 12, 68]), output.size():torch.Size([120, 360, 4, 68])
# torch.isnan(input).sum():0
# return_outputfilename=True, return_single_output=False
# outputfilename: PLACEHOLDER/ACCESS-ESM1-5/output/1312_historical_r33i1p1f1.npy
# input.size():torch.Size([120, 360, 12, 68]), output.size():torch.Size([120, 360, 4, 68])
# torch.isnan(input).sum():0


