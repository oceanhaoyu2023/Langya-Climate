import faiss, sqlite3

import torch
import torch.nn as nn
import torch.nn.functional as F

from multiprocessing import shared_memory
from multiprocessing.connection import Client

import os, re, copy, glob, random, time
import numpy as np
import pandas as pd

from train.dataset import ForecastDataset



class ForecastDataset_RAG(ForecastDataset):
    def __init__(self, dataset_path, output_return_variations=True, return_single_output=False):
        super().__init__(dataset_path=dataset_path, 
                         output_return_variations=output_return_variations, 
                         return_single_output=return_single_output)
        
        self.output_return_variations = output_return_variations
        self.return_single_output = return_single_output
        
        self.address = ('localhost', 6000)

    
    def _RAG_conn_return_filename(self, input, top_k=2, return_metric=False):
        np_array = input.cpu().numpy()
        shm = shared_memory.SharedMemory(create=True, size=np_array.nbytes)
        shared_tensor = np.ndarray(np_array.shape, dtype=np_array.dtype, buffer=shm.buf)
        shared_tensor[:] = np_array[:]
    
        conn = Client(self.address)
        msg = {
            'op': 'send_tensor_info',
            'shm_name': shm.name,
            'shape': input.shape,
            'dtype': str(input.numpy().dtype),
            'top_k': top_k,
            'return_metric': return_metric
        }
        conn.send(msg)

        response = conn.recv()
        if response.get('op') == 'search_result':
            result = response['result']  # [str, str]
        conn.send({'op': 'exit'})
        conn.close()
        shm.close()
        shm.unlink()
        
        return result

    
    def _collected_RAG_data(self, files):
        total_RAG_outputs = []
        for file in files:
            single_data = []
            for var, vmax in zip(self.variables, self.channel_max):
                load_output = np.load(file.replace('PLACEHOLDER',var))[30:-30]
                load_output = np.nan_to_num(load_output, nan=0.)
                single_data.append(load_output  / vmax)
            single_data = np.concatenate(single_data, axis=-1)
            total_RAG_outputs.append(torch.tensor(single_data, dtype=torch.float32, device='cpu'))
        return total_RAG_outputs


    def _add_RAG_inputs(self, input_tensor): 
        # input_tensor size: (lat, lon, Time, Variables)
        files = self._RAG_conn_return_filename(input_tensor)
        input_tensor_extra = self._collected_RAG_data(files)
        input_tensor_extra = torch.stack(input_tensor_extra, dim=0)
        input_tensor = input_tensor.unsqueeze(0).expand(2, -1, -1, -1, -1) 
        input_tensor = torch.cat([input_tensor, input_tensor_extra], dim=3) 
        return input_tensor # return shape: (B=2, lat, lon, Time, Variables)

        
        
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

        # =====================================================
        input_tensor = self._add_RAG_inputs(input_tensor)
        # =====================================================

        if self.return_single_output:
            return input_tensor, output_tensor.unsqueeze(0).expand(2, -1, -1, -1) 
        else:
            return input_tensor, output_tensor.unsqueeze(0).expand(2, -1, -1, -1, -1) 



def collate_fn(batch):
    inputs, outputs = [], []
    for input, output in batch:
        inputs.append(input)
        outputs.append(output)

    inputs = torch.cat(inputs, dim=0)
    outputs = torch.cat(outputs, dim=0)
    return inputs, outputs






if __name__ == '__main__':
    import train.train_config as train_config
    
    train_dataset = ForecastDataset_RAG(dataset_path=train_config.train_dataset_path,
                                        output_return_variations=False, 
                                        return_single_output=True)
    input, output = train_dataset.__getitem__(0)
    print('return_single_output=True')
    print(f'input.size():{input.size()}, output.size():{output.size()}')
    print(f'torch.isnan(input).sum():{torch.isnan(input).sum()}')

    train_dataset = ForecastDataset_RAG(dataset_path=train_config.train_dataset_path,
                                        output_return_variations=False, 
                                        return_single_output=False)
    input, output = train_dataset.__getitem__(0)
    print('return_single_output=False')
    print(f'input.size():{input.size()}, output.size():{output.size()}')
    print(f'torch.isnan(input).sum():{torch.isnan(input).sum()}')



# python -m train.dataset_rag

# (py39) wanghaoyu@gpu4:~/Climate-Langya_v26.04$ python -m train.dataset_rag
# return_single_output=True
# input.size():torch.Size([2, 120, 360, 16, 68]), output.size():torch.Size([2, 120, 360, 68])
# torch.isnan(input).sum():0
# return_single_output=False
# input.size():torch.Size([2, 120, 360, 16, 68]), output.size():torch.Size([2, 120, 360, 4, 68])
# torch.isnan(input).sum():0

    