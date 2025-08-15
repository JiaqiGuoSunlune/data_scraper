import numpy as np
import torch
from torch import nn
import sys

sys.path.append('/home/user/yiyue/AlgorithmEvaluate')
from new_operator.csrc import custom_operator


X = np.fromfile("/home/user/yiyue/AlgorithmEvaluate/llama2_fp16/data_source/activation_attention_norm_input_layer_0_decoding_fp16.dat", dtype=np.float16)
X = X.reshape(32, 1, 4096).reshape(-1, 4096)
X = torch.from_numpy(X)
# X = torch.rand((4096, 4096), dtype=torch.float16)
# print(X)

# X = torch.rand((4096, 4096), dtype=torch.float16)
# X = torch.tensor([[0.5, 1.0],
#                   [1.5, 2.0]], dtype=torch.float16)

class CUS_RMSNorm(torch.nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def _norm(self, x):
        return custom_operator.custom_norm(x, self.eps)

    def forward(self, x):
        output = self._norm(x).type_as(x)
        weight = self.weight.to(x.dtype).view(1, -1)
        return custom_operator.pointwise_mul(output, weight)

    # def forward(self, x):
    #     output = self._norm(x).type_as(x)
    #     weight = self.weight.to(x.dtype).view(1, -1)
    #     return output * self.weight


cus_rms_norm = CUS_RMSNorm(dim=4096, eps=1e-6)
cus_output = cus_rms_norm(X)
print("cus_output:")
print(cus_output)

class RMSNorm(torch.nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        output = self._norm(x.float()).type_as(x)
        return output * self.weight

rms_norm = RMSNorm(dim=4096, eps=1e-6)

standard_output = rms_norm(X)
print("Standard output: ")
print(standard_output)

relative_error = torch.abs(cus_output - standard_output) / torch.abs(standard_output)
print("Difference between custom and manual Result:")
print(relative_error)

