import torch
import torch.nn as nn
import torch.nn.functional as F

import torch.utils.checkpoint as cp

import math, time, copy

from models.geo_position_embedding import gpe_parameters
from models.mlp_with_fan import MlpWithFAN as Mlp


class GeoConv(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.img_size = config.img_size_1
        self.kernel_size = config.GeoConv_kennel_size
        self.conv1 = nn.Conv2d(self.img_size[2] * config.vari_num * 2,
                               self.img_size[2] * config.vari_num * 2 * 2,
                               self.kernel_size,
                               padding=0)
        self.act = nn.GELU()
        self.conv2 = nn.Conv2d(self.img_size[2] * config.vari_num * 2 * 2,
                               config.vari_num,
                               self.kernel_size,
                               padding=0)

    def pad(self, input, kernel_size):
        pad_h = kernel_size[0] // 2
        pad_w = kernel_size[1] // 2
    
        input = F.pad(input, pad=(pad_w, pad_w, 0, 0), mode='circular')
        input = F.pad(input, pad=(0, 0, pad_h, pad_h), mode='constant', value=0)
        return input
    
    def forward(self, x):
        x = x.permute(0,3,1,2).contiguous()
        x = self.pad(x, self.kernel_size)
        x = self.conv1(x)
        x = self.act(x)
        x = self.pad(x, self.kernel_size)
        x = self.conv2(x)
        return x.permute(0,2,3,1).contiguous()


class Attention(nn.Module):
    def __init__(self, dim, window_num, config):
        super().__init__()
        self.dim = dim
        self.patch_num = window_num
        self.num_heads = config.num_heads
        
        # get geo position embedding and index
        self.gpe = gpe_parameters(window_num[0], window_num[1], window_num[2], self.num_heads, show_init_gpe=False)

        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        if config.qkv_bias:
            self.q_bias = nn.Parameter(torch.zeros(dim))
            self.v_bias = nn.Parameter(torch.zeros(dim))
        else:
            self.q_bias = None
            self.v_bias = None
        self.attn_drop = nn.Dropout(config.attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(config.drop_path)
        self.softmax = nn.Softmax(dim=-1)
    def forward(self, x, mask=None):
        B_, N, C = x.shape
        qkv_bias = None
        if self.q_bias is not None:
            qkv_bias = torch.cat((self.q_bias, torch.zeros_like(self.v_bias, requires_grad=False), self.v_bias))
        qkv = F.linear(input=x, weight=self.qkv.weight, bias=qkv_bias)
        qkv = qkv.reshape(B_, N, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4).contiguous()
        q, k, v = qkv[0], qkv[1], qkv[2]  # make torchscript happy (cannot use tensor as tuple)

        attn = (q @ k.transpose(-2, -1)) / math.sqrt(q.size(3))
        tmp = math.prod(self.patch_num)
        gpe = self.gpe.embed().view(tmp, tmp, -1)  # Wh*Ww*Wt,Wh*Ww*Wt,nH
        gpe = gpe.permute(2, 0, 1).contiguous()  # nH, Wh*Ww, Wh*Ww
        gpe = 16 * torch.sigmoid(gpe)
        attn = attn + gpe.unsqueeze(0)
        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)
            attn = self.softmax(attn)
        else:
            attn = self.softmax(attn)

        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x



class TnTBlock(nn.Module):
    def __init__(self, block_img_size, d_model, window_size, sub_window_size,
                 dim_expand_ratio, config):
        super().__init__()
        self.sub_window_size = sub_window_size
        self.window_num = [s1//s2 for s1,s2 in zip(block_img_size, window_size)]
        self.sub_window_num = [s1//s2 for s1,s2 in zip(window_size, sub_window_size)]
        self.inner_dim = int(math.prod(sub_window_size) * d_model * dim_expand_ratio)
        self.outer_dim = int(math.prod(window_size) * d_model * dim_expand_ratio)

        self.inner_norm1 = config.norm_layer(self.inner_dim)
        self.inner_attn = Attention(self.inner_dim, window_num=self.sub_window_num,
                                    config=config)
        self.inner_norm2 = config.norm_layer(self.inner_dim)
        self.inner_mlp = Mlp(in_features=self.inner_dim,
                             hidden_features=int(self.inner_dim * config.mlp_ratio),
                             out_features=self.inner_dim,
                             act_layer=config.act_layer,
                             drop=config.drop,
                             p_ratio=config.p_ratio)
        
        self.proj_norm1 = config.norm_layer(self.outer_dim)
        self.proj = nn.Linear(self.outer_dim, self.outer_dim, bias=False)
        self.proj_norm2 = config.norm_layer(self.outer_dim)

        self.outer_norm1 = config.norm_layer(self.outer_dim)
        self.outer_attn = Attention(self.outer_dim, window_num=self.window_num,
                                    config=config)
        self.drop_path = config.DropPath(config.drop_path) if config.drop_path > 0. else nn.Identity()
        self.outer_norm2 = config.norm_layer(self.outer_dim)
        self.outer_mlp = Mlp(in_features=self.outer_dim,
                             hidden_features=int(self.outer_dim * config.mlp_ratio),
                             out_features=self.outer_dim,
                             act_layer=config.act_layer,
                             drop=config.drop,
                             p_ratio=config.p_ratio)

    def inner2outer(self, inner_tokens):
        Bn = inner_tokens.size(0)
        inner_tokens = inner_tokens.view(Bn,
                                         self.sub_window_num[0],
                                         self.sub_window_num[1],
                                         self.sub_window_num[2],
                                         self.sub_window_size[0],
                                         self.sub_window_size[1],
                                         self.sub_window_size[2], -1)
        inner_tokens = inner_tokens.permute(0,1,4,2,5,3,6,7).contiguous()
        inner_tokens = inner_tokens.view(-1, math.prod(self.window_num), self.outer_dim)
        return inner_tokens
    def forward(self, inner_tokens, outer_tokens):
        def inner_forward(inner_tokens_):
            x = inner_tokens_ + self.drop_path(self.inner_attn(self.inner_norm1(inner_tokens_)))
            x = x + self.drop_path(self.inner_mlp(self.inner_norm2(x)))
            return x
    
        def outer_forward(inner_tokens_, outer_tokens_):
            out_proj = self.proj_norm2(self.proj(self.proj_norm1(self.inner2outer(inner_tokens_))))
            outer_tokens_ = outer_tokens_ + out_proj
            outer_tokens_ = outer_tokens_ + self.drop_path(self.outer_attn(self.outer_norm1(outer_tokens_)))
            outer_tokens_ = outer_tokens_ + self.drop_path(self.outer_mlp(self.outer_norm2(outer_tokens_)))
            return outer_tokens_

        # checkpointed部分
        inner_tokens = cp.checkpoint(inner_forward, inner_tokens, use_reentrant=False)
        outer_tokens = cp.checkpoint(outer_forward, inner_tokens, outer_tokens, use_reentrant=False)
        
        return inner_tokens, outer_tokens
    
    # def forward(self, inner_tokens, outer_tokens):
    #     # inner_tokens size: (Batch, Ww*Wh*Wt, outer_dim)
    #     # inner_tokens size: (Batch*N_window, w_sub*h_sub*t_sub, inner_dim)
        
    #     inner_tokens = inner_tokens + self.drop_path(self.inner_attn(self.inner_norm1(inner_tokens)))
    #     inner_tokens = inner_tokens + self.drop_path(self.inner_mlp(self.inner_norm2(inner_tokens)))

    #     outer_tokens = outer_tokens + self.proj_norm2(self.proj(self.proj_norm1(self.inner2outer(inner_tokens))))
    #     outer_tokens = outer_tokens + self.drop_path(self.outer_attn(self.outer_norm1(outer_tokens)))

    #     outer_tokens = outer_tokens + self.drop_path(self.outer_attn(self.outer_norm1(outer_tokens)))
    #     outer_tokens = outer_tokens + self.drop_path(self.outer_mlp(self.outer_norm2(outer_tokens)))
    #     return inner_tokens, outer_tokens



class WindowsPartition:
    def __init__(self, block_img_size, window_size, sub_window_size):
        self.block_img_size = block_img_size
        self.window_size = window_size
        self.sub_window_size = sub_window_size
        self.window_num = [s1//s2 for s1,s2 in zip(block_img_size, window_size)]
        self.sub_window_num = [s1//s2 for s1,s2 in zip(window_size, sub_window_size)]
    def ori2inner_outer(self, x):
        B, H, W, T, C = x.size()

        x = x.view(B, self.window_num[0], self.window_size[0], self.window_num[1], self.window_size[1], self.window_num[2], self.window_size[2], C)
        windows = x.permute(0, 1, 3, 5, 2, 4, 6, 7).contiguous()
        outer = windows.view(B, math.prod(self.window_num), math.prod(self.window_size) * C)

        inner = windows.view(B * math.prod(self.window_num), self.sub_window_num[0], self.sub_window_size[0], self.sub_window_num[1], self.sub_window_size[1], self.sub_window_num[2], self.sub_window_size[2], C)
        inner = inner.permute(0, 1, 3, 5, 2, 4, 6, 7).contiguous()
        inner = inner.view(B * math.prod(self.window_num),  math.prod(self.sub_window_num), math.prod(self.sub_window_size) * C)
        return inner, outer
    def outer2ori(self, windows):
        B, N, C = windows.size()
        x = windows.view(B,self.window_num[0], self.window_num[1], self.window_num[2], self.window_size[0], self.window_size[1], self.window_size[2], -1)
        x = x.permute(0, 1, 4, 2, 5, 3, 6, 7).contiguous().view(B, self.block_img_size[0], self.block_img_size[1], self.block_img_size[2], -1)
        return x




class TnTBlock_x2(nn.Module):
    def __init__(self, block_img_size, d_model, window_size, sub_window_size, dim_expand_ratio, config):
        super().__init__()
        inner_dim = int(math.prod(sub_window_size) * d_model * dim_expand_ratio)
        outer_dim = int(math.prod(window_size) * d_model * dim_expand_ratio)
        self.windows_partition = WindowsPartition(block_img_size, window_size, sub_window_size)
        self.inner_proj1 = nn.Linear(math.prod(sub_window_size) * d_model, inner_dim, bias=False)
        self.outer_proj1 = nn.Linear(math.prod(window_size) * d_model, outer_dim, bias=False)
        self.outer_proj2 = nn.Linear(outer_dim, math.prod(window_size) * d_model, bias=False)
        self.b1 = TnTBlock(block_img_size=block_img_size,
                           d_model=d_model,
                           window_size=window_size,
                           sub_window_size=sub_window_size,
                           dim_expand_ratio=dim_expand_ratio,
                           config=config)
        self.b2 = TnTBlock(block_img_size=block_img_size,
                           d_model=d_model,
                           window_size=window_size,
                           sub_window_size=sub_window_size,
                           dim_expand_ratio=dim_expand_ratio,
                           config=config)
    def forward(self, x):
        inner, outer = self.windows_partition.ori2inner_outer(x)
        inner, outer = self.inner_proj1(inner), self.outer_proj1(outer)
        inner, outer = self.b1(inner, outer)
        _, outer = self.b2(inner, outer)
        outer = self.outer_proj2(outer)
        return self.windows_partition.outer2ori(outer)


class PatchMerging3D(nn.Module):
    def __init__(self, in_dim, out_dim, token_size, down):
        super().__init__()
        if down:
            self.merge = nn.Conv3d(in_dim, out_dim, token_size, stride=token_size)
        else:
            self.merge = nn.ConvTranspose3d(in_dim, out_dim, token_size, stride=token_size)
    def forward(self, x):
        x = x.permute(0,4,1,2,3).contiguous()
        return self.merge(x).permute(0,2,3,4,1).contiguous()


class ENCODER(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embed = nn.Linear(config.vari_num * math.prod(config.down_size), config.vari_num)
        self.down_size = config.down_size
        self.layer_e1 = TnTBlock_x2(block_img_size=config.img_size_1,
                                    d_model=config.vari_num,
                                    window_size=config.window_size_1,
                                    sub_window_size=config.sub_window_size_1,
                                    dim_expand_ratio=config.dim_ratio_1,
                                    config=config)
        self.merge_e1 = PatchMerging3D(config.vari_num,
                                       config.vari_num,
                                       config.merge_e_1_to_2,
                                       down=True)
        self.layer_e2 = TnTBlock_x2(block_img_size=config.img_size_2,
                                    d_model=config.vari_num,
                                    window_size=config.window_size_2,
                                    sub_window_size=config.sub_window_size_2,
                                    dim_expand_ratio=config.dim_ratio_2,
                                    config=config)
        self.merge_e2 = PatchMerging3D(config.vari_num,
                                       config.vari_num,
                                       config.merge_e_2_to_3,
                                       down=True)
        self.layer_e3 = TnTBlock_x2(block_img_size=config.img_size_3,
                                    d_model=config.vari_num,
                                    window_size=config.window_size_3,
                                    sub_window_size=config.sub_window_size_3,
                                    dim_expand_ratio=config.dim_ratio_3,
                                    config=config)
    def forward(self, x):
        B, H, W, T, C = x.size()
        x = x.view(B, H//self.down_size[0], self.down_size[0], W//self.down_size[1], self.down_size[1], T//self.down_size[2], self.down_size[2], C)
        x = x.permute(0,1,3,5,2,4,6,7).reshape(B, H//self.down_size[0], W//self.down_size[1], T//self.down_size[2], -1)
        x = self.embed(x)

        x1 = self.layer_e1(x)
        x2 = self.merge_e1(x1)
        x2 = self.layer_e2(x2)
        x3 = self.merge_e2(x2)
        x3 = self.layer_e3(x3)
        return x1, x2, x3
        
class DECODER(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.layer_d3 = TnTBlock_x2(block_img_size=config.img_size_3,
                                    d_model=config.vari_num,
                                    window_size=config.window_size_3,
                                    sub_window_size=config.sub_window_size_3,
                                    dim_expand_ratio=config.dim_ratio_3,
                                    config=config)
        self.merge_d2 = PatchMerging3D(config.vari_num,
                                       config.vari_num,
                                       config.merge_d_3_to_2,
                                       down=False)
        self.layer_d2 = TnTBlock_x2(block_img_size=config.img_size_2,
                                    d_model=config.vari_num * 2,
                                    window_size=config.window_size_2,
                                    sub_window_size=config.sub_window_size_2,
                                    dim_expand_ratio=config.dim_ratio_2,
                                    config=config)
        self.merge_d1 = PatchMerging3D(config.vari_num * 2,
                                       config.vari_num,
                                       config.merge_d_2_to_1,
                                       down=False)
        self.layer_d1 = TnTBlock_x2(block_img_size=config.img_size_1,
                                    d_model=config.vari_num * 2,
                                    window_size=config.window_size_1,
                                    sub_window_size=config.sub_window_size_1,
                                    dim_expand_ratio=config.dim_ratio_1,
                                    config=config)
        self.proj = nn.Linear(config.vari_num * 2, config.vari_num * math.prod(config.down_size))
        self.down_size = config.down_size

    def forward(self, x1, x2, x3):
        x = self.layer_d3(x3)
        x = self.merge_d2(x)
        x = self.layer_d2(torch.cat([x, x2], dim=-1))
        x = self.merge_d1(x)
        x = self.layer_d1(torch.cat([x, x1], dim=-1))
        x = self.proj(x)

        B, H_, W_, T_, C_ = x.size()
        x = x.view(B, H_, W_, T_, self.down_size[0], self.down_size[1], self.down_size[2], -1)
        x = x.permute(0,1,4,2,5,3,6,7).reshape(B, H_*self.down_size[0], W_*self.down_size[1], T_*self.down_size[2], -1)        
        return x

class U_Transformer_in_Transformer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.encoder = ENCODER(config)
        self.decoder = DECODER(config)
        self.out = GeoConv(config)
        print('U_Transformer_in_Transformer, learnable parameters:',
              sum(param.numel() for param in self.parameters()))
        
        self._initialize_weights()
    
    def forward(self, x):
        x1, x2, x3 = self.encoder(x)

        x = self.decoder(x1,x2,x3)
        B, H, W, T, C = x.size()
        return self.out(x.view(B, H, W, -1))
    
    def forward_decoder_only(self, x):
        x1, x2, x3 = x
        x = self.decoder(x1,x2,x3)
        B, H, W, T, C = x.size()
        return self.out(x.view(B, H, W, -1))

    def _initialize_weights(self, method='xavier'):
        def init_linear(m):
            if isinstance(m, nn.Linear):
                if method == 'xavier':
                    nn.init.xavier_uniform_(m.weight)
                elif method == 'kaiming':
                    nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.01)

        def init_layer_norm(m):
            if isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)

        self.apply(init_linear)
        self.apply(init_layer_norm)
    



    
if __name__ == '__main__':
    pass
    # import torch.optim as optim
    # device = 'cuda:2'
    # config = ModelConfig()

    # model = U_Transformer_in_Transformer(config).to(device)
    # optimizer = optim.Adam(model.parameters(), lr=0.0001)
    # out = model(torch.rand(4,180,360,16,68).to(device))
    # print(out.shape)
    # loss = F.l1_loss(out, torch.rand(4,180,360,68).to(device))
    # loss.backward()
    # optimizer.step()
    # print()
