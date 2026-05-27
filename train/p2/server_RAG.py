import faiss, sqlite3

from multiprocessing import shared_memory
from multiprocessing.connection import Listener

import torch
from torch.amp import GradScaler, autocast

import numpy as np
import os

from models.U_TNT import U_Transformer_in_Transformer
from models.autoencoder import MultiInputAutoencoderWrapper
from train.rag_faiss_autoencoder.faiss_create_database import create_db, query_most_similar
from train.rag_faiss_autoencoder.faiss_storage_index import FileNameTrans

import models.model_config as model_config
import train.train_config as train_config

class RAG_search_model():
    def __init__(self, rag_search_path, device, 
                 model_body_state_dict_file, model_autoencoder_state_dict_file, 
                 db_name, faiss_file, faiss_device_index):
        
        self.variables = ['tos','sss','ssu','ssv','thetao','so','uo','vo']
        self.channel_max = [1, 1, 0.1, 0.1, 1., 1., 0.1, 0.1],
        
        self.rag_search_path = rag_search_path
        self.device = device
        self._init_model(model_body_state_dict_file, model_autoencoder_state_dict_file)
        self._init_faiss(db_name, faiss_file, faiss_device_index)
        
        
    def _init_model(self, model_body_state_dict_file, model_autoencoder_state_dict_file):
        scaler = GradScaler(enabled=True)
        
        self.model_body = U_Transformer_in_Transformer(model_config.ModelConfig()).to(self.device)
        self.model_body.load_state_dict(torch.load(model_body_state_dict_file, map_location=self.device, weights_only=True), strict=True)
        print('model_body_state_dict_file load')
        self.model_body.requires_grad_(False)
        self.model_body.eval()
    
        self.autoencoder = MultiInputAutoencoderWrapper(68*8, 68*4, 68*2).to(self.device)
        self.autoencoder.load_state_dict(torch.load(model_autoencoder_state_dict_file, map_location=self.device, weights_only=True), strict=True)
        print('model_autoencoder_state_dict_file load')
        self.autoencoder.requires_grad_(False)
        self.autoencoder.eval()

        
    def _init_faiss(self, db_name, faiss_file, faiss_device_index):
        conn, self.cursor = create_db(db_name)
        
        self.index = faiss.read_index(faiss_file)
        print(f"Faiss index loaded from {faiss_file}")
        res = faiss.StandardGpuResources()
        self.index = faiss.index_cpu_to_gpu(res, faiss_device_index, self.index)
        print("Using GPU acceleration for Faiss index.")

    
    @torch.no_grad
    def _model_forward(self, input):
        input = input.unsqueeze(dim=0).to(self.device)
        B, H, W, T, C = input.size()
        input_pad = torch.cat([input, torch.zeros(B, H, W, 4, C, device=input.device)], dim=-2)

        with autocast(device_type='cuda'):
            inner_output = self.model_body.encoder(input_pad)
            latent = self.autoencoder.encoder_only(inner_output).view(B, -1).detach().cpu().numpy()
        return latent

    
    def GET_RAG_FILE_NAME(self, input, top_k=2, return_metric=False):
        latent = self._model_forward(input)
        query = query_most_similar(self.index, self.cursor, latent[0], metric='cosine', top_k=top_k)
        files = [os.path.join(self.rag_search_path, FileNameTrans.retrans(q[0])) + '.npy' for q in query]
        metrics = [q[1] for q in query]
        if return_metric:
            return files, metrics
        else:
            return files
            




if __name__ == '__main__':
    rag_search_path = train_config.rag_search_path
    device = train_config.train_rag_config['rag_device']

    model_body_state_dict_file = train_config.train_config_p1['state_dict_file']
    model_autoencoder_state_dict_file = train_config.train_rag_config['state_dict_file']
    
    db_name = train_config.train_rag_config['db_name']
    faiss_file = train_config.train_rag_config['faiss_file']
    faiss_device_index = train_config.train_rag_config['faiss_device_index']

    RAG_search = RAG_search_model(
        rag_search_path=rag_search_path,
        device=device, 
        model_body_state_dict_file=model_body_state_dict_file,
        model_autoencoder_state_dict_file=model_autoencoder_state_dict_file, 
        db_name=db_name,
        faiss_file=faiss_file,
        faiss_device_index=faiss_device_index,
    )
    
    
    address = ('localhost', 6000)
    listener = Listener(address)
    print(f"Server listening on {address}...")
    
    while True:
        conn = listener.accept()
        # print("Client connected.")
        try:
            while True:
                msg = conn.recv()
                if not msg:
                    break
    
                op = msg.get('op', '')
                if op == 'send_tensor_info':
                    # client 发送共享内存信息
                    shm_name = msg['shm_name']
                    shape = msg['shape']
                    dtype = msg['dtype']
                    top_k = msg.get('top_k', 2)
                    return_metric = msg.get('return_metric', False)
    
                    # 绑定共享内存
                    existing_shm = shared_memory.SharedMemory(name=shm_name)
                    tensor = torch.from_numpy(
                        np.ndarray(shape, dtype=np.float32, buffer=existing_shm.buf)
                    )
    
                    # 调用 search
                    result = RAG_search.GET_RAG_FILE_NAME(tensor, top_k=top_k, return_metric=return_metric)  # 返回 [str, str]
    
                    # 发送结果回 client
                    conn.send({'op': 'search_result', 'result': result})
    
                    # 关闭共享内存引用
                    existing_shm.close()
    
                elif op == 'exit':
                    conn.send("bye")
                    break
    
                else:
                    conn.send(f"Unknown op: {op}")
    
        except EOFError:
            print("Client disconnected.")
        finally:
            conn.close()


# python -m train.p2.server_RAG