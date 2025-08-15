import torch
import os
from torch import LongTensor
import tqdm

layer_num = 32
positive_inf = 1000000
pos = 0
length = 1

data_dict = {}

save_dir = "./savedata"

data_need = [
    "activation_attention_norm_input",
    "activation_attention_input",
    "activation_attention_output_after_outproj",
    "activation_ffn_norm_input",
    "activation_ffn_input",
    "activation_ffn_output",
    "constant_ROPE_cos_pos",
    "constant_ROPE_sin_pos",
    "activation_logit_output_after_outproj",
    "activation_logit_output_before_outproj",
    "activation_transformerblock_output",
    "activation_token_embedding_tokens",
    "kv_cache_k_after_update",
    "kv_cache_v_after_update",
    # "activation_attention_output_before_reshape",
    # "activation_attention_xq_after_ROPE",
    # "activation_attention_xk_after_ROPE",
    # "activation_attention_xq_before_ROPE",
    # "activation_attention_xk_before_ROPE",
    # "activation_attention_xv",
    # "activation_attention_scores_before_div_sqrt_dim",
    # "kv_cache_k_quant_after_update",
    # "kv_cache_v_quant_after_update",
    # "kv_cache_k_rest_after_update",
    # "kv_cache_v_rest_after_update",
]

layer_need = range(32)


def setpos(position: LongTensor):
    global pos, length
    pos = position[0, 0].item()
    length = position.shape[1]


def pickdata(name, layer, data):
    if name not in data_need:
        print(f"name {name} not in")
        return None

    if isinstance(layer, int) and layer not in layer_need:
        print(f"layer {layer} not in")
        return None

    # handle the data
    data = data.cpu()

    # key
    global pos, length
    key = (name, layer, pos, length)

    if name.startswith("kv") and pos != 0:
        print(f"kv pos {pos} not in")
        return None

    # store the data
    global data_dict
    if key not in data_dict:
        data_dict[key] = data


def savedata():
    global data_dict
    for (name, layer, data_pos, data_length), data in tqdm.tqdm(data_dict.items()):
        # name
        if not (layer is None):
            filename = f"{name}_layer_{layer}_pos_{data_pos}_len_{data_length}.pt"
        else:
            filename = f"{name}_pos_{data_pos}_len_{data_length}.pt"
        # save
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)

        torch.save(data, os.path.join(save_dir, filename))
