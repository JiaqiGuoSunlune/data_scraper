import torch
import sys
sys.path.append('/home/user/yiyue/AlgorithmEvaluate')
import numpy as np

from new_operator.csrc import custom_operator
import torch.nn.functional as F
#
#
# X = torch.rand((96, 96), dtype=torch.float16)
#
#
#
# C_float16 = custom_operator.custom_silu(X)
# print("Custom SiLU Result:")
# print(C_float16)
#
#
# # sigmoid_X = torch.sigmoid(X)
# silu_X = F.silu(X)
#
# print("Manual SiLU Result:")
# print(silu_X)
#
#
#
# relative_error = torch.abs(C_float16 - silu_X) / torch.abs(silu_X)
# print("Difference between custom and manual SiLU:")
# print(relative_error)



X = np.fromfile("/home/user/yiyue/AlgorithmEvaluate/llama2_fp16/data_source/activation_ffn_x1_before_silu_layer_0_decoding_fp16.dat", dtype=np.float16)
X = X.reshape(32, 1, 11008).reshape(-1, 11008)
X = torch.from_numpy(X)

X=custom_operator.custom_silu(X)
print("Custom SiLU Result:")
print(X)

Y = np.fromfile("/home/user/yiyue/AlgorithmEvaluate/llama2_fp16/data_source/activation_ffn_x1_after_silu_layer_0_decoding_fp16.dat", dtype=np.float16)
Y = Y.reshape(32, 1, 11008).reshape(-1, 11008)
Y = torch.from_numpy(Y)
print("预期矩阵乘结果:")
print(Y)


relative_error = torch.abs(X - Y) / torch.abs(Y)
print("相对误差：")
print(relative_error)


