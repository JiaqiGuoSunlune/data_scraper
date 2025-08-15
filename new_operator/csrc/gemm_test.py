# import torch
# import sys
# sys.path.append('/home/user/yiyue/AlgorithmEvaluate')
#
# from new_operator.csrc import custom_operator
# import time
#
# A = torch.rand((32, 4096), dtype=torch.float16)
# B = torch.rand((4096, 11008), dtype=torch.float16)
#
# start_time = time.time()
# C_float16 = custom_operator.gemm(A, B)
# elapsed_time = time.time() - start_time
# print(f"耗时: {elapsed_time:.8f} 秒")
#
# print("矩阵乘法结果：")
# print(C_float16)
#
# print("预计矩阵乘结果:")
# print(torch.mm(A,B))

#

import torch
import sys
import time
import numpy as np

sys.path.append('/home/user/yiyue/AlgorithmEvaluate')
from new_operator.csrc import custom_operator
A = np.fromfile("/home/user/yiyue/AlgorithmEvaluate/llama2_fp16/data_source/activation_ffn_input_layer_0_decoding_fp16.dat", dtype=np.float16)
B = np.fromfile("/home/user/yiyue/AlgorithmEvaluate/llama2_fp16/data_source/weight_ffn_w1_layer_0_fp16.dat", dtype=np.float16)

# reshape A B
A = A.reshape(32, 1, 4096).reshape(-1,4096)
B = B.reshape(4096, 11008)

A = torch.from_numpy(A)
B = torch.from_numpy(B)

start_time = time.time()
C_float16 = custom_operator.linear(A, B.T.contiguous())
elapsed_time = time.time() - start_time

print("矩阵乘法结果：")
print(C_float16)


print(f"耗时: {elapsed_time:.8f} 秒")

C_expect = np.fromfile("/home/user/yiyue/AlgorithmEvaluate/llama2_fp16/data_source/activation_ffn_x1_before_silu_layer_0_decoding_fp16.dat", dtype=np.float16)
C_expect = C_expect.reshape(32, 1, 11008).reshape(-1, 11008)
C_expect = torch.from_numpy(C_expect)
print("预期矩阵乘结果:")
print(C_expect)

relative_error = torch.abs(C_float16 - C_expect) / torch.abs(C_expect)
print("相对误差：")
print(relative_error)




