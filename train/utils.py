import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.optimizer import Optimizer


from datetime import datetime
from dateutil.relativedelta import relativedelta

import math
import numpy as np
import xarray as xr


def lr_lambda(epoch, batch_num, warmup_epochs=1, total_epochs=40, steps_per_epoch=1374):
    warmup_steps = warmup_epochs * steps_per_epoch
    total_steps = total_epochs * steps_per_epoch

    current_step = epoch * steps_per_epoch + batch_num
    if current_step < warmup_steps:
        # Warm-up阶段：学习率从0线性增加到learning_rate
        return current_step / warmup_steps
    else:
        # Cosine Annealing阶段：学习率逐渐减小
        progress = (current_step - warmup_steps) / (total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

        
        
def schedule_sampling(size, eta, sampling, device):
    if sampling:
        real_input_flag = torch.zeros(size, dtype=torch.float32, device=device, requires_grad=False)
        return real_input_flag
    else:
        eta +=0.00005
        random_flip = torch.rand(size, dtype=torch.float32, device=device, requires_grad=False)
    return eta, (random_flip > eta).to(dtype=torch.float32)




    

def mean_deviation_loss(output, target, deviation_threshold=0.2):
    """
    计算损失函数，着重优化超出标签真值均值偏离范围的部分。

    :param output: 模型输出 (Tensor) [B, C, W, H]
    :param target: 标签真值 (Tensor) [B, C, W, H]
    :param deviation_threshold: 偏离真值均值的阈值 (如20%)
    :return: 损失值
    """
    target_mean = torch.mean(target, dim=(2, 3), keepdim=True)

    lower_bound = target_mean * (1 - deviation_threshold)
    upper_bound = target_mean * (1 + deviation_threshold)
    cal_pos = (target < lower_bound) | (target > upper_bound)

    loss = torch.mean((output[cal_pos] - target[cal_pos]) ** 2)
    return loss

def laplacian_filter_loss_function(predict, target):
    """
    综合使用已知值误差 + 拉普拉斯平滑项的损失，仅对 target 非 NaN 区域参与计算。
    """
    predict = predict.permute(0, 3, 1, 2).contiguous()
    target = target.permute(0, 3, 1, 2).contiguous()
    valid_mask = ~torch.isnan(target)

    predict = torch.nan_to_num(predict, nan=0.0)
    target = torch.nan_to_num(target, nan=0.0)

    known_loss = torch.sum(torch.abs(predict - target) * valid_mask) / (valid_mask.sum() + 1e-6)
    deviation_loss = mean_deviation_loss(predict, target)

    # 拉普拉斯平滑项
    with torch.no_grad():
        laplacian_filter = torch.tensor([[0, 1, 0],
                                         [1, -4, 1],
                                         [0, 1, 0]], dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(predict.device)
        laplacian_filter = laplacian_filter.repeat(predict.shape[1], 1, 1, 1)

    laplacian = F.conv2d(predict, laplacian_filter, padding=1, groups=predict.shape[1])
    smoothness_loss = torch.mean(torch.abs(laplacian))

    total_loss = known_loss + deviation_loss + 0.01 * smoothness_loss
    return total_loss



class RAdam(Optimizer):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0, degenerated_to_sgd=False):
        if not 0.0 <= lr:
            raise ValueError("Invalid learning rate: {}".format(lr))
        if not 0.0 <= eps:
            raise ValueError("Invalid epsilon value: {}".format(eps))
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError("Invalid beta parameter at index 0: {}".format(betas[0]))
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError("Invalid beta parameter at index 1: {}".format(betas[1]))
        
        self.degenerated_to_sgd = degenerated_to_sgd
        if isinstance(params, (list, tuple)) and len(params) > 0 and isinstance(params[0], dict):
            for param in params:
                if 'betas' in param and (param['betas'][0] != betas[0] or param['betas'][1] != betas[1]):
                    param['buffer'] = [[None, None, None] for _ in range(10)]
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, buffer=[[None, None, None] for _ in range(10)])
        super(RAdam, self).__init__(params, defaults)

    def __setstate__(self, state):
        super(RAdam, self).__setstate__(state)

    def step(self, closure=None):
        loss = None
        if closure is not None:
            loss = closure()

        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue
                grad = p.grad.data.float()
                if grad.is_sparse:
                    raise RuntimeError('RAdam does not support sparse gradients')

                p_data_fp32 = p.data.float()
                state = self.state[p]

                if len(state) == 0:
                    state['step'] = 0
                    state['exp_avg'] = torch.zeros_like(p_data_fp32)
                    state['exp_avg_sq'] = torch.zeros_like(p_data_fp32)
                else:
                    state['exp_avg'] = state['exp_avg'].type_as(p_data_fp32)
                    state['exp_avg_sq'] = state['exp_avg_sq'].type_as(p_data_fp32)

                exp_avg, exp_avg_sq = state['exp_avg'], state['exp_avg_sq']
                beta1, beta2 = group['betas']

                # Modified: Updated addcmul_ API call
                # Old: exp_avg_sq.mul_(beta2).addcmul_(1 - beta2, grad, grad)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                
                # Modified: Updated add_ API call
                # Old: exp_avg.mul_(beta1).add_(1 - beta1, grad)
                exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)

                state['step'] += 1
                buffered = group['buffer'][int(state['step'] % 10)]
                if state['step'] == buffered[0]:
                    N_sma, step_size = buffered[1], buffered[2]
                else:
                    buffered[0] = state['step']
                    beta2_t = beta2 ** state['step']
                    N_sma_max = 2 / (1 - beta2) - 1
                    N_sma = N_sma_max - 2 * state['step'] * beta2_t / (1 - beta2_t)
                    buffered[1] = N_sma

                    if N_sma >= 5:
                        step_size = math.sqrt((1 - beta2_t) * (N_sma - 4) / (N_sma_max - 4) * (N_sma - 2) / N_sma * N_sma_max / (N_sma_max - 2)) / (1 - beta1 ** state['step'])
                    elif self.degenerated_to_sgd:
                        step_size = 1.0 / (1 - beta1 ** state['step'])
                    else:
                        step_size = -1
                    buffered[2] = step_size

                if N_sma >= 5:
                    # Modified: Updated add_ API call for weight decay
                    # Old: p_data_fp32.add_(-group['weight_decay'] * group['lr'], p_data_fp32)
                    p_data_fp32.add_(p_data_fp32, alpha=-group['weight_decay'] * group['lr'])
                    
                    denom = exp_avg_sq.sqrt().add_(group['eps'])
                    # Modified: Updated addcdiv_ API call
                    # Old: p_data_fp32.addcdiv_(-step_size * group['lr'], exp_avg, denom)
                    p_data_fp32.addcdiv_(exp_avg, denom, value=-step_size * group['lr'])
                    p.data.copy_(p_data_fp32)
                elif step_size > 0:
                    # Modified: Updated add_ API calls
                    # Old: p_data_fp32.add_(-group['weight_decay'] * group['lr'], p_data_fp32)
                    p_data_fp32.add_(p_data_fp32, alpha=-group['weight_decay'] * group['lr'])
                    # Old: p_data_fp32.add_(-step_size * group['lr'], exp_avg)
                    p_data_fp32.add_(exp_avg, alpha=-step_size * group['lr'])
                    p.data.copy_(p_data_fp32)

        return loss






def save_as_netcdf(pathfile,
                   predict, target=None,
                   predict_1=None, target_1=None, # 变化
                   predict_a=None, target_a=None, # anomaly
                   RAG_files=None, RAG_metrics=None):
    
    top_k = None
    if RAG_files is not None:
        top_k = np.arange(RAG_files.shape[1]).astype(np.float32)
        
    roll_month = np.arange(predict.shape[0]).astype(np.float32)
    lat = np.arange(-59.5, 60.5).astype(np.float32)
    lon = np.arange(0.5, 360.5).astype(np.float32)
    variables = np.arange(68).astype(np.float32)
    
    # 创建数据字典
    data_dict = {}
    
    # 添加主要数据
    save_names = ['predict', 'target', 'predict_1', 'target_1', 'predict_a', 'target_a']
    save_data = [predict, target, predict_1, target_1, predict_a, target_a]
    
    for name, x in zip(save_names, save_data):
        if x is not None:
            data_dict[name] = (['roll_month', 'lat', 'lon', 'variable'], x.astype(np.float32))
    
    # 添加 RAG 数据
    if RAG_files is not None:
        data_dict['RAG_files'] = (['roll_month', 'top_k'] , RAG_files)
        data_dict['RAG_metrics'] = (['roll_month', 'top_k'] , RAG_metrics)
    
    # 构建坐标（只包含存在的坐标）
    coords = {
        'roll_month': roll_month,
        'lat': lat,
        'lon': lon,
        'variable': variables
    }
    
    if top_k is not None:
        coords['top_k'] = top_k
    
    # 创建 Dataset
    ds = xr.Dataset(data_dict, coords=coords)
    
    # 添加属性
    ds.attrs['description'] = 'Variables: SST, SSS, SSU, SSV, temp(1-16), salt(1-16), U(1-16), V(1-16)'
    
    # 保存
    ds.to_netcdf(pathfile)
    print(f"NetCDF文件已保存到: {pathfile}", end='\n\n')
    




def shift_date_range(date_range_str, months=24):
    start, end = date_range_str.split('-')
    end_date = datetime.strptime(end, '%Y%m')
    new_start = (end_date + relativedelta(months=1)).strftime('%Y%m')
    new_end = (end_date + relativedelta(months=months)).strftime('%Y%m')
    return f'{new_start}-{new_end}'

if __name__ == '__main__':
    pass