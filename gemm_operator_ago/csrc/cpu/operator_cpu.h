
#ifndef OPERATOR_CPU_H
#define OPERATOR_CPU_H

#include <torch/extension.h>




void compute_block(
    const int16_t* A_data, const int16_t* B_data,
    int16_t* C_data, int kBlockCount,
    int colsA, int colsB, int row, int col);
torch::Tensor gemm_cpu(torch::Tensor A, torch::Tensor B);

#endif
