
#ifndef OPERATOR_CPU_H
#define OPERATOR_CPU_H

#include <torch/extension.h>




void compute_block(int ir, int jc, int blockSize, int numberOfBlock,
                   const int16_t* A_data, const int16_t* B_data,
                   int16_t* C_uint16_data, int colsA, int colsB, int csa_vld_bits);
torch::Tensor linear_cpu(torch::Tensor A, torch::Tensor B);

torch::Tensor silu_cpu(torch::Tensor input);

torch::Tensor softmax_cpu(torch::Tensor input, int64_t dim);
torch::Tensor _norm_cpu(torch::Tensor input, float eps);
torch::Tensor pointwise_mul_cpu(torch::Tensor A_fp16, torch::Tensor B_fp16);

#endif
