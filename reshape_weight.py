import torch
import re
import numpy as np
import torch.nn.functional as F
from safetensors.torch import save_file
from safetensors import safe_open
import os
import json
from tqdm import tqdm

dtype = torch.bfloat16
filedir = 'D:\data-tanyifan\modeldata\llama-3.1-8b'
to_dir = '../../../data-tanyifan/weight_reshape_data'
device = "cuda" if torch.cuda.is_available() else "cpu"

if not os.path.exists(to_dir):
    os.makedirs(to_dir)


index_file = 'model.safetensors.index.json'
with open(os.path.join(filedir, index_file), 'r') as file:
    weight_map = json.load(file)['weight_map']

# 生成对应的字符串
keys = {"lm_head.weight": ("weight_logit_output", "T"),
        "model.embed_tokens.weight": ("weight_token_embedding_tok_embeddings", "N"),
        "model.norm.weight": ("weight_logit_norm_weight", "N"),
        }

for layer_index in range(32):
    keys.update({
        f"model.layers.{layer_index}.input_layernorm.weight": (f"weight_attention_norm_weight_layer_{layer_index}", "N"),
        f"model.layers.{layer_index}.mlp.down_proj.weight": (f"weight_ffn_w2_layer_{layer_index}", "T"),
        f"model.layers.{layer_index}.mlp.gate_proj.weight": (f"weight_ffn_w1_layer_{layer_index}", "T"),
        f"model.layers.{layer_index}.mlp.up_proj.weight": (f"weight_ffn_w0_layer_{layer_index}", "T"),
        f"model.layers.{layer_index}.post_attention_layernorm.weight": (f"weight_ffn_norm_weight_layer_{layer_index}", "N"),
        f"model.layers.{layer_index}.self_attn.k_proj.weight": (f"weight_attention_wk_layer_{layer_index}", "T"),
        f"model.layers.{layer_index}.self_attn.o_proj.weight": (f"weight_attention_wo_layer_{layer_index}", "T"),
        f"model.layers.{layer_index}.self_attn.q_proj.weight": (f"weight_attention_wq_layer_{layer_index}", "T"),
        f"model.layers.{layer_index}.self_attn.v_proj.weight": (f"weight_attention_wv_layer_{layer_index}", "T"),
    })


def readfile(tensorname):
    filename = weight_map[tensorname]
    with safe_open(os.path.join(filedir, filename), framework='pt') as f:
        weight = f.get_tensor(tensorname)
    # print(f"Read {tensorname} from {filename}, dtype: {weight.dtype}, shape: {weight.shape}")
    name, op = keys[tensorname]
    weight = weight.to(device).to(dtype)
    name += "_fp16" if dtype == torch.float16 else "_bf16"
    if op == "T":
        weight = weight.T.contiguous()
    return name, weight


def reshape(tensorname):
    name, data = readfile(tensorname)
    shape = str(tuple(data.shape))
    stride = str(tuple(data.stride()))
    dtype = str(data.dtype)

    # special case
    if name.startswith("activation_token_embedding_tokens"):
        # int类型的数据
        data = data.astype(np.uint32)
        c_format = f"""
/*
* Shape:               {shape}
* Stride:              {stride}
* DataType:            uint32
*/
"""
        with open(os.path.join(to_dir, f"{name}.c"), "w") as f:
            f.write(c_format)
        if not os.path.exists(os.path.join(to_dir, f"{name}_uint32.dat")):
            data.view(torch.int16).cpu().numpy().tofile(os.path.join(to_dir, f"{name}.dat"))
        return None
    # save data to c file
    if not os.path.exists(os.path.join(to_dir, f"{name}.c")):
        c_format = f"""
/*
* Shape:               {shape}
* Stride:              {stride}
* DataType:            {dtype}
*/
"""
        with open(os.path.join(to_dir, f"{name}.c"), "w") as f:
            f.write(c_format)
    if not os.path.exists(os.path.join(to_dir, f"{name}.dat")):
        data.view(torch.int16).cpu().numpy().tofile(os.path.join(to_dir, f"{name}.dat"))
    # save data to c file blockwise
    blockwise_size = 32 * 32
    if len(data.shape) >= 2:
        x, y = data.shape[-2:]
        padding_right = y % 32
        padding_right = 0 if padding_right == 0 else 32 - padding_right
        padding_bottom = x % 32
        padding_bottom = 0 if padding_bottom == 0 else 32 - padding_bottom
        data_blockwise = F.pad(data, (0, padding_right, 0, padding_bottom), mode='constant', value=0)
        data_blockwise_shape = data.shape[:-2] + (
            data_blockwise.shape[-2] // 32, 32, data_blockwise.shape[-1] // 32, 32)
        data_blockwise = data_blockwise.view(*data_blockwise_shape)
        data_blockwise = data_blockwise.transpose(-3, -2).contiguous()
        data_blockwise = data_blockwise.view(*data_blockwise.shape[:-2], 32 * 32)
        shape_blockwise = str(tuple(data_blockwise.shape))
        stride_blockwise = str(data_blockwise.stride())
        if not os.path.exists(os.path.join(to_dir, f"{name}_blockwise.c")):
            c_format_blockwise = f"""
/*
* Shape:               {shape_blockwise}
* Stride:              {stride_blockwise}
* DataType:            {dtype}
*/
"""
            with open(os.path.join(to_dir, f"{name}_blockwise.c"), "w") as f:
                f.write(c_format_blockwise)
        if not os.path.exists(os.path.join(to_dir, f"{name}_blockwise.dat")):
            data_blockwise.view(torch.int16).cpu().numpy().tofile(os.path.join(to_dir, f"{name}_blockwise.dat"))
    # batching
    pattern = r'layer_(\d+)_pos_(\d+)_len_(\d+)'
    match = re.search(pattern, name)
    if match:
        layer = int(match.group(1))
        pos = int(match.group(2))
        length = int(match.group(3))
        decoding = (pos > 0) and (length == 1)
    else:
        decoding = False
    if (((name.startswith("activation_ffn") and not name.startswith("activation_ffn_norm"))
         or re.search("activation_attention_x._before_reshape", name)
         or name.startswith("activation_attention_input") or name.startswith("activation_attention_output_after")
         or (name.startswith("activation_ffn") and torch.numel(data) >= 32 * 128)
         or name.startswith("activation_transformerblock_output"))
         and decoding and data.shape[-2] == 1):
        data_blockwise_batching_shape = data.shape[:-3] + (
            data.shape[-3] // 32, 32, 1, data.shape[-1] // 32, 32)
        data_blockwise_batching = data.view(*data_blockwise_batching_shape)
        data_blockwise_batching = data_blockwise_batching.transpose(-4, -3).transpose(-3, -2).contiguous()
        data_blockwise_batching = data_blockwise_batching.view(*data_blockwise_batching.shape[:-2], 32 * 32)
        shape_blockwise_batching = str(tuple(data_blockwise_batching.shape))
        stride_blockwise_batching = str(data_blockwise_batching.stride())
        # save data to c file blockwise fp16
        if not os.path.exists(os.path.join(to_dir, f"{name}_blockwise_batching.c")):
            c_format_fp16_blockwise_batching = f"""
/*
* Shape:               {shape_blockwise_batching}
* Stride:              {stride_blockwise_batching}
* DataType:            {dtype}
*/
"""
            with open(os.path.join(to_dir, f"{name}_blockwise_batching.c"), "w") as f:
                f.write(c_format_fp16_blockwise_batching)
        # save data to dat file blockwise fp16 bin
        if not os.path.exists(os.path.join(to_dir, f"{name}_blockwise_batching.dat")):
            data_blockwise_batching.view(torch.int16).cpu().numpy().tofile(os.path.join(to_dir, f"{name}_blockwise_batching.dat"))




for key in tqdm(keys.keys()):
    reshape(key)