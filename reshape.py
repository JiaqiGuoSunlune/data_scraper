import re
import numpy as np
import torch
import torch.nn.functional as F
import os
import tqdm


from_dir = r'/home/user/data_transfer/bf16_cmodel/savedata'
to_dir = r'/home/user/data_transfer/bf16_cmodel/data_llama-3.1-8B-bf16-prefill-520-len-5-cmodel'
device = "cuda" if torch.cuda.is_available() else "cpu"
# device = "cpu"

if not os.path.exists(to_dir):
    os.makedirs(to_dir)

def need_batching(name, data, decoding):
    return (((name.startswith("activation_ffn") and not name.startswith("activation_ffn_norm"))
         or re.search("activation_attention_x._before_reshape", name)
         or name.startswith("activation_attention_input") or name.startswith("activation_attention_output_after")
         or (name.startswith("activation_ffn") and torch.numel(data) >= 32 * 128)
         or name.startswith("activation_transformerblock_output"))
         and decoding and data.shape[-2] == 1)


def reshape(name):
    name_pt = f"{name}.pt"
    data = torch.load(os.path.join(from_dir, name_pt), map_location=device)
    shape = str(tuple(data.shape))
    stride = str(tuple(data.stride()))
    dtype = str(data.dtype)
    name += ("_fp16" if data.dtype == torch.float16 else
             "_bf16" if data.dtype == torch.bfloat16 else
             "_uint32" if data.dtype == torch.int32 or data.dtype == torch.int64 else
             "_special_type")

    # special case
    if name.startswith("activation_token_embedding_tokens"):
        # int类型的数据
        print(f"Special case: {name}, dtype: {dtype}")
        data = data.to(torch.int32)
        c_format = f"""
/*
* Shape:               {shape}
* Stride:              {stride}
* DataType:            uint32
*/
"""
        with open(os.path.join(to_dir, f"{name}.c"), "w") as f:
            f.write(c_format)
        if not os.path.exists(os.path.join(to_dir, f"{name}.dat")):
            data.cpu().numpy().tofile(os.path.join(to_dir, f"{name}.dat"))
        return None
    # special case
    # if suit this pattern: "kv_cache_._quant_after_update*"
    if re.search(r"kv_cache_._quant_after_update", name):
        # quant case, save directly
        c_format = f"""
/*
* Shape:               {shape}
* Stride:              {stride}
* DataType:            {dtype}
*/
"""
        with open(os.path.join(to_dir, f"{name}_blockwise_quant.c"), "w") as f:
            f.write(c_format)
        if not os.path.exists(os.path.join(to_dir, f"{name}_blockwise_quant.dat")):
            data.cpu().numpy().tofile(os.path.join(to_dir, f"{name}_blockwise_quant.dat"))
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
        # padding
        x, y = data.shape[-2:]
        padding_right = y % 32
        padding_right = 0 if padding_right == 0 else 32 - padding_right
        padding_bottom = x % 32
        padding_bottom = 0 if padding_bottom == 0 else 32 - padding_bottom
        data_blockwise = F.pad(data, (0, padding_right, 0, padding_bottom), mode='constant', value=0)
        # reshape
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
    if need_batching(name, data, decoding):
        data_blockwise_batching_shape = data.shape[:-3] + (
            data.shape[-3] // 32, 32, 1, data.shape[-1] // 32, 32)
        data_blockwise_batching = data.view(*data_blockwise_batching_shape)
        data_blockwise_batching = data_blockwise_batching.transpose(-4, -3).transpose(-3, -2).contiguous()
        data_blockwise_batching = data_blockwise_batching.view(*data_blockwise_batching.shape[:-2], 32 * 32)
        shape_blockwise_batching = str(tuple(data_blockwise_batching.shape))
        stride_blockwise_batching = str(data_blockwise_batching.stride())
        # save data to c file blockwise
        if not os.path.exists(os.path.join(to_dir, f"{name}_blockwise_batching.c")):
            c_format_blockwise_batching = f"""
/*
* Shape:               {shape_blockwise_batching}
* Stride:              {stride_blockwise_batching}
* DataType:            {dtype}
*/
"""
            with open(os.path.join(to_dir, f"{name}_blockwise_batching.c"), "w") as f:
                f.write(c_format_blockwise_batching)
        # save data to dat file blockwise bin
        if not os.path.exists(os.path.join(to_dir, f"{name}_blockwise_batching.dat")):
            data_blockwise_batching.view(torch.int16).cpu().numpy().tofile(os.path.join(to_dir, f"{name}_blockwise_batching.dat"))
    if ((name.startswith("activation_attention_xq_after_ROPE")
         or name.startswith("activation_attention_xk_after_ROPE")
         or name.startswith("activation_attention_xv")
         or name.startswith("activation_attention_output_before_reshape"))
         and decoding and data.shape[-2] == 1):
        bsz, n_heads, seqlen, head_dim = data.shape
        data_blockwise_batching_shape = (bsz // 32, 32, n_heads, seqlen, head_dim // 32, 32)
        data_blockwise_batching = data.view(*data_blockwise_batching_shape)
        data_blockwise_batching = data_blockwise_batching.permute(0, 2, 3, 4, 1, 5).contiguous()
        data_blockwise_batching = data_blockwise_batching.view(*data_blockwise_batching.shape[:-2], 32 * 32)
        shape_blockwise_batching = str(tuple(data_blockwise_batching.shape))
        stride_blockwise_batching = str(data_blockwise_batching.stride())
        # save data to c file blockwise
        if not os.path.exists(os.path.join(to_dir, f"{name}_blockwise_batching.c")):
            c_format_blockwise_batching = f"""
/*
* Shape:               {shape_blockwise_batching}
* Stride:              {stride_blockwise_batching}
* DataType:            {dtype}
*/
"""
            with open(os.path.join(to_dir, f"{name}_blockwise_batching.c"), "w") as f:
                f.write(c_format_blockwise_batching)
        # save data to dat file blockwise bin
        if not os.path.exists(os.path.join(to_dir, f"{name}_blockwise_batching.dat")):
            data_blockwise_batching.view(torch.int16).cpu().numpy().tofile(os.path.join(to_dir, f"{name}_blockwise_batching.dat"))
    if ((name.startswith("activation_attention_xq_after_ROPE")
         or name.startswith("activation_attention_output_before_reshape")) and decoding):
        # data(bsz, num_heads, 1, head_dim)
        bsz, n_heads, _, head_dim = data.shape
        assert n_heads == 32 and _ == 1
        data_blockwise_batching_gqa = torch.zeros((bsz, 8, head_dim // 32, 32, 32), dtype=data.dtype, device=device)
        for i in range(32):
            data_blockwise_batching_gqa[:, i // 4, :, i % 4, :] = data.view(bsz, n_heads, head_dim // 32, 32)[:, i,
                                                                  :, :]
        shape_blockwise_batching_gqa = str(tuple(data_blockwise_batching_gqa.shape))
        stride_blockwise_batching_gqa = str(data_blockwise_batching_gqa.stride())
        # save data to c file blockwise
        if not os.path.exists(os.path.join(to_dir, f"{name}_blockwise_batching_gqa.c")):
            c_format_blockwise_batching_gqa = f"""
/*
* Shape:               {shape_blockwise_batching_gqa}
* Stride:              {stride_blockwise_batching_gqa}
* DataType:            {dtype}
*/
"""
            with open(os.path.join(to_dir, f"{name}_blockwise_batching_gqa.c"), "w") as f:
                f.write(c_format_blockwise_batching_gqa)
        # save data to dat file blockwise bin
        if not os.path.exists(os.path.join(to_dir, f"{name}_blockwise_batching_gqa.dat")):
            data_blockwise_batching_gqa.view(torch.int16).cpu().numpy().tofile(
                os.path.join(to_dir, f"{name}_blockwise_batching_gqa.dat"))

def main():
    for file in tqdm.tqdm(os.listdir(from_dir)):
        if file.endswith('.pt'):
            reshape(file.split('.')[0])

if __name__ == '__main__':
    main()
