import sys

import numpy as np
import torch
import torch.nn.functional as F
sys.path.append('/home/user/yiyue/AlgorithmEvaluate')
from new_operator.csrc import custom_operator

X_input = np.fromfile("/home/user/yiyue/AlgorithmEvaluate/llama2_fp16/data_source/activation_attention_scores_after_mask_layer_0_decoding_fp16.dat", dtype=np.float16)
X_input = X_input.reshape(32, 32, 1, 129)
X_input = torch.from_numpy(X_input)

X_expect_result = np.fromfile("/home/user/yiyue/AlgorithmEvaluate/llama2_fp16/data_source/activation_attention_scores_after_softmax_layer_0_decoding_fp16.dat", dtype=np.float16)
X_expect_result = X_expect_result.reshape(32, 32, 1, 129)
X_expect_result = torch.from_numpy(X_expect_result)


actual_CUS=custom_operator.custom_softmax(X_input, dim=-1)

print("result_actual BY CUS")
print(actual_CUS)

print("X_expect_result")
print(X_expect_result)


relative_error = torch.abs(actual_CUS - X_expect_result) / torch.abs(X_expect_result)
print("误差：")
print(relative_error)