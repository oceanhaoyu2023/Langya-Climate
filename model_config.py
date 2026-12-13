from dataclasses import dataclass, field
from typing import Tuple
import torch.nn as nn

@dataclass
class ModelConfig:
    vari_num: int = 68
    down_size: Tuple[int, int, int] = (2, 2, 2)

    img_size_1: Tuple[int, int, int] = field(default_factory=lambda: (60, 180, 8))
    img_size_2: Tuple[int, int, int] = field(default_factory=lambda: (30, 90, 4))
    img_size_3: Tuple[int, int, int] = field(default_factory=lambda: (15, 45, 2))

    merge_e_1_to_2: int = 2
    merge_e_2_to_3: int = 2 
    merge_d_3_to_2: int = 2
    merge_d_2_to_1: int = 2

    window_size_1: Tuple[int, int, int] = (6, 6, 2)
    sub_window_size_1: Tuple[int, int, int] = (2, 2, 2)

    window_size_2: Tuple[int, int, int] = (6, 6, 2)
    sub_window_size_2: Tuple[int, int, int] = (2, 2, 2)

    window_size_3: Tuple[int, int, int] = (3, 3, 2)
    sub_window_size_3: Tuple[int, int, int] = (1, 1, 1)

    dim_ratio_1: float = 1. # 2. / 17.
    dim_ratio_2: float = 1. # 2. / 17.
    dim_ratio_3: float = 1. # 2. / 17.

    GeoConv_kennel_size = (7, 7)

    dim_expand_ratio: float = 2.0
    
    mlp_ratio: float = 1.0
    p_ratio: float = 0.25
    num_heads: int = 2
    qkv_bias: bool = False
    outer_num_heads: int = 4
    inner_num_heads: int = 2
    drop: float = 0.0
    attn_drop: float = 0.0
    drop_path: float = 0.0
    act_layer: object = nn.GELU
    norm_layer: object = nn.LayerNorm
    DropPath: object = nn.Identity




