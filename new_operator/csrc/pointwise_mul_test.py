import torch
import sys
sys.path.append('/home/user/yiyue/AlgorithmEvaluate')

from new_operator.csrc import custom_operator

A= torch.rand((20, 1), dtype=torch.float16)
B = torch.rand((20, 30), dtype=torch.float16)
print(A)
print(B)
C_float16 = custom_operator.pointwise_mul(A, B)
print("C_float16 =")
print(C_float16)

expect_output=A*B
print("Expect:")
print(expect_output)


relative_error = torch.abs(C_float16 - expect_output) / torch.abs(expect_output)
print("Difference between custom and manual Result:")
print(relative_error)
