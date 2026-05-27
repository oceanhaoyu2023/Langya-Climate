# *_*coding:UTF-8 *_*
# !/usr/bin/env python
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.fft

import time
from collections import Counter
from timm.models.swin_transformer import SwinTransformer


class PatchEmbed(nn.Module):
    def __init__(self, in_channels, embed_dim, patch_size):
        super().__init__()
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.patch_size = patch_size

    def forward(self, x):
        x = self.proj(x)  # [B, embed_dim, H//P, W//P]
        B, C, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)  # [B, N, C]
        return x, (H, W)


class FANLayer(nn.Module):
    def __init__(self, input_dim, output_dim, p_ratio=0.25, activation=nn.GELU, use_p_bias=True):
        super().__init__()
        self.p_output_dim = int(output_dim * p_ratio)
        self.g_output_dim = output_dim - 2 * self.p_output_dim
        self.input_linear_p = nn.Linear(input_dim, self.p_output_dim, bias=use_p_bias)
        self.input_linear_g = nn.Linear(input_dim, self.g_output_dim)
        self.activation = activation()

    def forward(self, x):
        g = self.activation(self.input_linear_g(x))
        p = self.input_linear_p(x)
        return torch.cat((torch.cos(p), torch.sin(p), g), dim=-1)


class MlpWithFAN(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0., p_ratio=0.25):
        super().__init__()
        hidden_features = hidden_features or in_features
        out_features = out_features or in_features
        self.fan1 = FANLayer(in_features, hidden_features, p_ratio=p_ratio, activation=act_layer)
        self.fan2 = FANLayer(hidden_features, out_features, p_ratio=p_ratio, activation=act_layer)
        self.drop = nn.Dropout(drop)
        self.act = act_layer()

    def forward(self, x):
        x = self.drop(self.act(self.fan1(x)))
        x = self.drop(self.fan2(x))
        return x


class SpectralConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, modes=12, hidden_size_factor=1, sparsity_threshold=0.01):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes = modes
        self.hidden_size_factor = hidden_size_factor
        self.sparsity_threshold = sparsity_threshold
        self.scale = 0.02

        self.w1 = nn.Parameter(self.scale * torch.randn(2, in_channels, out_channels * hidden_size_factor))
        self.b1 = nn.Parameter(self.scale * torch.randn(2, out_channels * hidden_size_factor))
        self.w2 = nn.Parameter(self.scale * torch.randn(2, out_channels * hidden_size_factor, out_channels))
        self.b2 = nn.Parameter(self.scale * torch.randn(2, out_channels))

    def forward(self, x):
        B, C, H, W = x.shape
        x_ft = torch.fft.rfft2(x, norm="ortho")
        x_real, x_imag = x_ft.real, x_ft.imag

        x_real_crop = x_real[:, :, :self.modes, :self.modes]
        x_imag_crop = x_imag[:, :, :self.modes, :self.modes]

        x_real_flat = x_real_crop.reshape(B, -1, C)
        x_imag_flat = x_imag_crop.reshape(B, -1, C)

        o1_real = F.relu(
            torch.einsum('bic,co->bio', x_real_flat, self.w1[0]) - torch.einsum('bic,co->bio', x_imag_flat,
                                                                                self.w1[1]) + self.b1[0])
        o1_imag = F.relu(
            torch.einsum('bic,co->bio', x_imag_flat, self.w1[0]) + torch.einsum('bic,co->bio', x_real_flat,
                                                                                self.w1[1]) + self.b1[1])

        o2_real = torch.einsum('bic,co->bio', o1_real, self.w2[0]) - torch.einsum('bic,co->bio', o1_imag, self.w2[1]) + \
                  self.b2[0]
        o2_imag = torch.einsum('bic,co->bio', o1_imag, self.w2[0]) + torch.einsum('bic,co->bio', o1_real, self.w2[1]) + \
                  self.b2[1]

        o2 = torch.stack([o2_real, o2_imag], dim=-1)
        o2 = F.softshrink(o2, lambd=self.sparsity_threshold)
        o2_complex = torch.view_as_complex(o2)
        o2_complex = o2_complex.reshape(B, self.out_channels, self.modes, self.modes)

        x_ft_out = torch.zeros(B, self.out_channels, H, W // 2 + 1, dtype=torch.cfloat, device=x.device)
        x_ft_out[:, :, :self.modes, :self.modes] = o2_complex

        x = torch.fft.irfft2(x_ft_out, s=(H, W), norm="ortho")
        return x


class FNO2d(nn.Module):
    def __init__(self, modes=12, in_channels=3, out_channels=1):
        super().__init__()
        self.conv1 = SpectralConv2d(in_channels, out_channels, modes)
        self.conv2 = SpectralConv2d(out_channels, out_channels, modes)
        self.conv3 = SpectralConv2d(out_channels, out_channels, modes)
        self.conv4 = SpectralConv2d(out_channels, out_channels, modes)
        self.w1 = nn.Conv2d(in_channels, out_channels, 1)
        self.w2 = nn.Conv2d(out_channels, out_channels, 1)
        self.w3 = nn.Conv2d(out_channels, out_channels, 1)
        self.w4 = nn.Conv2d(out_channels, out_channels, 1)

        self.out_conv = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=1)
        )

    def forward(self, x):
        x1 = self.conv1(x) + self.w1(x)
        x2 = self.conv2(x1) + self.w2(x1)
        x3 = self.conv3(x2) + self.w3(x2)
        x4 = self.conv4(x3) + self.w4(x3)

        x = self.out_conv(x4)
        return x


class ResNetBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.conv4 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        residual = x
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = self.conv4(x)
        return F.relu(x + residual)


class AttentionPooling(nn.Module):
    def __init__(self, dim, num_heads=4):
        super().__init__()
        self.query = nn.Parameter(torch.randn(1, 1, dim))
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, batch_first=True)

    def forward(self, x):
        # x: [B, N, C] → self.query: [1, 1, C]
        B = x.size(0)
        q = self.query.expand(B, -1, -1)  # [B, 1, C]
        out, _ = self.attn(q, x, x)  # q @ K^T * V → [B, 1, C]
        return out.squeeze(1)  # → [B, C]


class SwinTransformerGate(nn.Module):
    def __init__(self, in_channels, num_groups, n_expert_types, n_experts, patch_size):
        super().__init__()
        self.num_groups = num_groups
        self.total_experts = num_groups * n_expert_types * n_experts

        self.swin = SwinTransformer(
            img_size=(120, 360),
            patch_size=patch_size,
            in_chans=in_channels,
            embed_dim=96,
            depths=(2, 2),
            num_heads=(3, 6),
            window_size=6,
            num_classes=0
        )
        self.pool = AttentionPooling(dim=96 * 2, num_heads=4)

        self.final_fc = nn.Sequential(
            nn.Linear(96 * 2 * num_groups, 256),
            nn.ReLU(),
            nn.Linear(256, self.total_experts)
        )

    def forward(self, inputs):
        all_inputs = torch.cat(inputs, dim=0)
        all_tokens = self.swin.forward_features(all_inputs).permute(0, 3, 1, 2).flatten(2).transpose(1, 2)
        pooled = self.pool(all_tokens)
        pooled = pooled.view(self.num_groups, -1, pooled.shape[-1]).permute(1, 0, 2)
        gate_input = pooled.reshape(pooled.shape[0], -1)

        return self.final_fc(gate_input)


class MoEHybridModel(nn.Module):
    def __init__(self, in_channels, embed_dim, num_experts=2, top_k=3, num_groups=5, patch_size=5):
        super().__init__()
        self.k = top_k
        self.num_groups = num_groups
        self.expert_types = ['fan', 'fno', 'cnn']
        self.n_experts = num_experts
        self.patch_size = patch_size
        self.embed_dim = embed_dim

        self.patch_embeds = nn.ModuleList([
            PatchEmbed(in_channels, embed_dim, patch_size) for _ in range(num_groups)
        ])

        self.experts = nn.ModuleDict()
        for g in range(self.num_groups):
            group_dict = {}
            for typ in self.expert_types:
                if typ == 'fno':
                    group_dict[typ] = nn.ModuleList([
                        FNO2d(modes=12, in_channels=in_channels, out_channels=embed_dim)
                        for _ in range(self.n_experts)
                    ])
                else:
                    group_dict[typ] = nn.ModuleList([
                        self._build_expert(typ, in_channels, embed_dim) for _ in range(self.n_experts)
                    ])
            self.experts[f"group{g}"] = nn.ModuleDict(group_dict)

        self.gate = SwinTransformerGate(
            in_channels=in_channels,
            num_groups=self.num_groups,
            n_expert_types=len(self.expert_types),
            n_experts=self.n_experts,
            patch_size=patch_size
        )

        self.conv_transpose = nn.ConvTranspose2d(
            embed_dim,
            embed_dim,
            kernel_size=patch_size,
            stride=patch_size
        )

        self.integrator = nn.Sequential(
            nn.Conv2d(embed_dim, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, in_channels, kernel_size=1)
        )

    def _build_expert(self, typ, in_c, out_c):
        if typ == 'cnn':
            return ResNetBlock(in_c, out_c)
        elif typ == 'fan':
            return MlpWithFAN(out_c)
        else:
            raise ValueError(f"Unknown expert type: {typ}")

    def forward(self, inputs):
        B = inputs[0].size(0)
        H, W = inputs[0].size(2), inputs[0].size(3)

        gate_logits = self.gate(inputs)

        total_experts = self.num_groups * len(self.expert_types) * self.n_experts
        topk_vals, topk_ids = torch.topk(gate_logits, self.k, dim=-1)
        weights = F.softmax(topk_vals, dim=-1)

        assignments = [[] for _ in range(total_experts)]
        for b in range(B):
            for i in range(self.k):
                idx = topk_ids[b, i].item()
                assignments[idx].append((b, weights[b, i].item()))

        output = torch.zeros(B, self.embed_dim, H, W, device=inputs[0].device)

        for idx, sample_info in enumerate(assignments):
            if not sample_info:
                continue

            g = idx // (len(self.expert_types) * self.n_experts)
            rem = idx % (len(self.expert_types) * self.n_experts)
            t = rem // self.n_experts
            e = rem % self.n_experts
            typ = self.expert_types[t]
            expert = self.experts[f"group{g}"][typ][e]

            indices = [b for b, _ in sample_info]
            weights_tensor = torch.tensor([w for _, w in sample_info], device=inputs[0].device)
            input_batch = torch.stack([inputs[g][b] for b in indices])

            if typ == 'fan':
                tokens, (h, w) = self.patch_embeds[g](input_batch)
                out_tokens = expert(tokens)
                expert_out = self.conv_transpose(out_tokens.transpose(1, 2).reshape(len(indices), self.embed_dim, h, w))
            else:
                expert_out = expert(input_batch)

            for i, b in enumerate(indices):
                output[b] += weights_tensor[i] * expert_out[i]

        return self.integrator(output)


def make_gate_hook(model, expert_counter):
    def hook_gate_ids(module, inputs, output):
        logits = output
        _, topk_ids = torch.topk(logits, model.k, dim=-1)
        ids = topk_ids.cpu().tolist()
        expert_types = ['fan', 'fno', 'cnn']
        for row in ids:
            for idx in row:
                g = idx // (len(expert_types) * model.n_experts)
                rem = idx % (len(expert_types) * model.n_experts)
                t = rem // model.n_experts
                expert_counter[expert_types[t]] += 1

    return hook_gate_ids


def test_moe_forward_full():
    B, C, H, W = 2, 3, 120, 360
    embed_dim = 64
    top_k = 5
    n_experts = 10

    inputs = [torch.randn(B, C, H, W) for _ in range(5)]

    model = MoEHybridModel(
        in_channels=C,
        embed_dim=embed_dim,
        num_experts=n_experts,
        top_k=top_k,
        num_groups=5
    )
    model.eval()

    expert_counter = Counter()

    hook_handle = model.gate.register_forward_hook(make_gate_hook(model, expert_counter))

    with torch.no_grad():
        start = time.time()
        output = model(inputs)
        end = time.time()

    hook_handle.remove()

    print(f"输出 shape: {output.shape}")
    print(f"推理耗时: {(end - start) * 1000:.2f} ms")

    print("专家调用统计（Top-K 总计）:")
    for typ in ['fan', 'fno', 'cnn']:
        print(f"  {typ.upper():<4}: {expert_counter[typ]} 次")


if __name__ == "__main__":
    model = MoEHybridModel(
        in_channels=68*2,
        embed_dim=64,
        num_experts=4,
        top_k=2,
        num_groups=2
    )
    print(model([torch.rand(2, 68 * 2, 120, 360), torch.rand(2, 68 * 2, 120, 360)]).shape)
    # test_moe_forward_full()
