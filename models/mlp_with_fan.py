# *_*coding:UTF-8 *_*
# !/usr/bin/env python
import torch
import torch.nn as nn


class FANLayer(nn.Module):
    def __init__(self, input_dim, output_dim, p_ratio=0.25, activation=nn.GELU, use_p_bias=True):
        super(FANLayer, self).__init__()
        if not (0 < p_ratio < 0.5):
            raise ValueError("p_ratio 必须在 0 和 0.5 之间")

        self.p_ratio = p_ratio
        self.p_output_dim = int(output_dim * self.p_ratio)
        self.g_output_dim = output_dim - self.p_output_dim * 2

        self.input_linear_p = nn.Linear(input_dim, self.p_output_dim, bias=use_p_bias)
        self.input_linear_g = nn.Linear(input_dim, self.g_output_dim)

        self.activation = activation()

    def forward(self, src):
        g = self.activation(self.input_linear_g(src))
        p = self.input_linear_p(src)

        output = torch.cat((torch.cos(p), torch.sin(p), g), dim=-1)
        return output



class MlpWithFAN(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0., p_ratio=0.25):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fan1 = FANLayer(in_features, hidden_features, p_ratio=p_ratio, activation=act_layer, use_p_bias=True)
        self.act = act_layer()
        self.fan2 = FANLayer(hidden_features, out_features, p_ratio=p_ratio, activation=act_layer, use_p_bias=True)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fan1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fan2(x)
        x = self.drop(x)
        return x


if __name__ == "__main__":
    model = MlpWithFAN(in_features=16, hidden_features=32, out_features=10, act_layer=nn.GELU, drop=0.1, p_ratio=0.3)

    x = torch.randn(8, 16)

    output = model(x)
    print(output.shape)
