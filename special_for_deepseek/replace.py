from typing import Optional, Tuple
from transformers.integrations import finegrained_fp8
from transformers.integrations.finegrained_fp8 import act_quant, w8a8_block_fp8_matmul_triton
from accelerate import init_empty_weights
import os
import torch
from torch import nn
import torch.nn.functional as F

save_dir = './save_dir'
if not os.path.exists(save_dir):
    os.makedirs(save_dir)

class FP8Linear(nn.Module):
    dtype = torch.float8_e4m3fn

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        dtype=None,
        block_size: Optional[Tuple[int, int]] = None,
        device=None,
        activation_scheme="dynamic",
        name=None,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        self.register_buffer("weight", torch.empty(out_features, in_features, dtype=FP8Linear.dtype, device=device))

        scale_out_features = (out_features + block_size[0] - 1) // block_size[0]
        scale_in_features = (in_features + block_size[1] - 1) // block_size[1]
        self.register_buffer(
            "weight_scale_inv", torch.empty(scale_out_features, scale_in_features, dtype=torch.float32, device=device)
        )

        self.block_size = block_size

        self.activation_scheme = activation_scheme

        if bias:
            self.bias = nn.Parameter(torch.empty(self.out_features))
        else:
            self.register_parameter("bias", None)

        self.name = name

        self.current_len = 0

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if self.weight.element_size() > 1:
            return F.linear(input, self.weight, self.bias)
        else:
            # Context manager used to switch among the available cuda devices
            with torch.cuda.device(input.device):
                qinput, scale = act_quant(input, self.block_size[1])
            # Blocks the CPU until all CUDA operations on the specified device are complete. It is used to ensure that the results of the
            # preceding operations are ready before proceeding
            torch.cuda.synchronize(device=input.device)
            with torch.cuda.device(input.device):
                output = w8a8_block_fp8_matmul_triton(
                    qinput,
                    self.weight,
                    scale,
                    self.weight_scale_inv,
                    self.block_size,
                    output_dtype=input.dtype,
                )
            torch.cuda.synchronize(device=input.device)

            pos = self.current_len
            seqlen = qinput.shape[1]
            self.current_len += seqlen

            torch.save(self.weight, os.path.join(save_dir, f"{self.name}_weight.pt"))
            torch.save(self.weight_scale_inv, os.path.join(save_dir, f"{self.name}_weight_scale_inv.pt"))
            torch.save(scale, os.path.join(save_dir, f"{self.name}_scale_pos_{pos}_len_{seqlen}.pt"))
            torch.save(qinput, os.path.join(save_dir, f"{self.name}_qinput_pos_{pos}_len_{seqlen}.pt"))
            torch.save(output, os.path.join(save_dir, f"{self.name}_output_pos_{pos}_len_{seqlen}.pt"))
            print(f"block_size: {self.block_size}")
            print(f"weight: {self.weight}, {self.weight.dtype}")
            print(f"weight_scale_inv: {self.weight_scale_inv}, {self.weight_scale_inv.dtype}")
            print(f"scale: {scale}, {scale.dtype}")
            print(f"qinput: {qinput}, {qinput.dtype}")
            print(f"output: {output}, {output.dtype}")

            if self.bias is not None:
                output = output + self.bias
            return output.to(dtype=input.dtype)

def get_module_full_path(model, current_path=""):
    """
    递归获取模型中每个模块的完整路径。
    
    参数:
        model: PyTorch 模型
        current_path: 当前模块的路径（递归过程中使用）
    
    返回:
        full_paths: 一个字典，键是模块的完整路径，值是对应的模块对象
    """
    full_paths = {}
    
    for name, module in model.named_children():
        # 构造当前模块的完整路径
        if current_path:
            module_path = f"{current_path}.{name}"
        else:
            module_path = name
        
        # 保存当前模块的完整路径
        full_paths[module_path] = module
        
        # 如果当前模块还有子模块，递归调用
        if len(list(module.children())) > 0:
            full_paths.update(get_module_full_path(module, module_path))
    
    return full_paths

def _replace_with_fp8_linear(
    model,
    tp_plan=None,
    modules_to_not_convert=None,
    current_key_name=None,
    quantization_config=None,
    has_been_replaced=False,
):
    """Replace Linear layers with FP8Linear."""
    if current_key_name is None:
        current_key_name = []

    for name, module in model.named_children():
        current_key_name.append(name)

        if isinstance(module, nn.Linear) and name not in (modules_to_not_convert or []):
            current_key_name_str = ".".join(current_key_name)
            if not any(key in current_key_name_str for key in (modules_to_not_convert or [])):
                with init_empty_weights():
                    model._modules[name] = FP8Linear(
                        in_features=module.in_features,
                        out_features=module.out_features,
                        bias=module.bias is not None,
                        device=module.weight.device,
                        dtype=module.weight.dtype,
                        activation_scheme=quantization_config.activation_scheme,
                        block_size=quantization_config.weight_block_size,
                    )
                    has_been_replaced = True
            # when changing a layer the TP PLAN for that layer should be updated. TODO

        if len(list(module.children())) > 0:
            _, has_been_replaced = _replace_with_fp8_linear(
                module,
                tp_plan,
                modules_to_not_convert,
                current_key_name,
                quantization_config,
                has_been_replaced=has_been_replaced,
            )

        current_key_name.pop(-1)

    full_paths = get_module_full_path(model)
    for path, module in full_paths.items():
        module.name = path

    return model, has_been_replaced

finegrained_fp8._replace_with_fp8_linear = _replace_with_fp8_linear
finegrained_fp8.FP8Linear = FP8Linear