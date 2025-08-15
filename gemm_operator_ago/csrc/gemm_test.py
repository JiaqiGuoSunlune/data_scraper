import torch
import sys
import time
import numpy as np

import custom_operator
# A = np.fromfile("/home/user/yiyue/AlgorithmEvaluate/llama3_tensor/ffn_llama2/activation_attention_input_layer_0_prefill_fp16.dat", dtype=np.float16)
# B = np.fromfile("/home/user/yiyue/AlgorithmEvaluate/llama3_tensor/ffn_llama2/weight_attention_wk_layer_0_fp16.dat", dtype=np.float16)
# A_first_layer = torch.eye(64,dtype = torch.float16)
# B = torch.eye(4096,dtype = torch.float16)

A = torch.randn(32, 128, 4096, dtype=torch.float16).numpy()
B = torch.randn(4096, 4096, dtype=torch.float16).numpy()
C_expect = A @ B

# reshape A B
A = A.reshape(32, 128, 4096)
A_first_layer = A[0, :, :]
B = B.reshape(4096, 4096)

A_first_layer = torch.from_numpy(A_first_layer)
B = torch.from_numpy(B)

print(f"A_first_layer={A_first_layer}, A_first_layer.type={A_first_layer.dtype}, A_first_layer.shape={A_first_layer.shape}")
print(f"B={B}, B.type={B.dtype}, B.shape={B.shape}")

start_time = time.time()
C_float16 = custom_operator.gemm(A_first_layer, B)
elapsed_time = time.time() - start_time

print("矩阵乘法结果：")
print(C_float16, C_float16.shape)


print(f"耗时: {elapsed_time:.8f} 秒")

# C_expect = np.fromfile("/home/user/yiyue/AlgorithmEvaluate/llama3_tensor/ffn_llama2/activation_attention_xk_before_reshape_layer_0_prefill_fp16.dat", dtype=np.float16)
C_expect = C_expect.reshape(32, 128, 4096)
C_first_layer_expect = C_expect[0, :, :]
C_first_layer_expect = torch.from_numpy(C_first_layer_expect)

print("预期矩阵乘结果:")
print(C_first_layer_expect)

relative_error = torch.abs(C_float16 - C_first_layer_expect) / torch.abs(C_first_layer_expect)
print("相对误差：")
# torch.set_printoptions(profile="full")
print(relative_error)




