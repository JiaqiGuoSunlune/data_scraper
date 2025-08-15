import torch
from types import SimpleNamespace
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

# This script assumes you have 'transformers' installed (`pip install transformers`).
# The ROPE_INIT_FUNCTIONS dictionary dynamically loads the correct RoPE calculation
# function based on the 'rope_type' in the model's configuration.

# ----------------------------------------------------------------------------
# 主执行块
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    # 定义模型配置
    config_dict = {
        "hidden_size": 8192,
        "num_attention_heads": 64,
        "rope_scaling": {
            "factor": 8.0,
            "low_freq_factor": 1.0,
            "high_freq_factor": 4.0,
            "original_max_position_embeddings": 8192,
            "rope_type": "llama3",
        },
        "rope_theta": 500000.0,
    }
    
    # --- FIX ---
    # Convert the main dictionary to a SimpleNamespace,
    # but keep the nested 'rope_scaling' as a dictionary.
    # The library function expects to access it with `["key"]`.
    config = SimpleNamespace(**config_dict)

    # 设置设备
    device = torch.device("cpu")

    # 从库中动态调用 'llama3' 对应的 RoPE 函数
    # The function expects config.rope_scaling to be a dictionary.
    llama3_inv_freq, scale = ROPE_INIT_FUNCTIONS["llama3"](config, device=device)

    # 打印最终结果
    print("--- Llama 3.1 调整后的逆频率 (llama3_inv_freq) ---")
    print(f"Shape: {llama3_inv_freq.shape}")
    print(llama3_inv_freq)
    print(llama3_inv_freq.view(torch.uint32)) 
    print(f"Scale: {scale}")
