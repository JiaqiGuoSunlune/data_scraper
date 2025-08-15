#include <torch/torch.h>
#include <vector>
#include <cmath>
#include <thread>
#include <iostream>
#include "../gemm_C.h"

// 定义浮点数数据类型
#define FLOAT16 0
#define BFLOAT16 1
#define FLOAT8 2

// 核心计算逻辑：处理一个 1x1x32 的 block
void compute_block(
    const int16_t* A_data, const int16_t* B_data,
    int16_t* C_data, int kBlockCount,
    int colsA, int colsB, int row, int col) {
    int prep_act[32], prep_wt[32];
    int prep_err = 0, mul_err = 0;
    int mul_sign0[32], mul_sign1[32];
    int mul_exp0[32], mul_exp1[32];
    int mul_man0[32], mul_man1[32];
    int mid_err = 0, mid_exp = 0, mid_man = 0;
    uint16_t result = 0x0000;

    for (int k = 0; k < kBlockCount; k++) {
        for (int kk = 0; kk < 32; kk++) {
            uint16_t a_val = A_data[row * colsA + k * 32 + kk];
            uint16_t b_val = B_data[(k * 32 + kk) * colsB + col];

            tc_rtl_unpack(a_val, BFLOAT16, &prep_act[kk], &prep_err);
            tc_rtl_unpack(b_val, BFLOAT16, &prep_wt[kk], &prep_err);
        }

        tc_rtl_multiply(BFLOAT16, prep_act, prep_wt, &mul_err,
                        mul_sign0, mul_sign1, mul_exp0, mul_exp1, mul_man0, mul_man1);

        // tc_rtl_accumulate(BFLOAT16, k, /*acc_in_flag=*/1, result,
        //                   &mid_err, &mid_exp, &mid_man, /*comp_bit=*/0,
        //                   mul_err, mul_sign0, mul_sign1, mul_exp0, mul_exp1, mul_man0, mul_man1);
        
        tc_rtl_accumulate(BFLOAT16, k,  /*acc_in_flag=*/1, result,
                          &mid_err, &mid_exp, &mid_man, 0x10,
                          mul_err, mul_sign0, mul_sign1, mul_exp0, mul_exp1, mul_man0, mul_man1);
    }

    result = tc_rtl_output(BFLOAT16, mid_err, mid_exp, mid_man);
    C_data[row * colsB + col] += result;
}

// 线程函数，处理一部分的计算
void thread_function(const int16_t* A_data, const int16_t* B_data,
                     int16_t* C_data, int kBlockCount,
                     int colsA, int colsB,
                     int start_col, int end_col, int rowsA) {
    for (int col = start_col; col < end_col; col++) {
        for (int row = 0; row < rowsA; row++) {
            compute_block(A_data, B_data, C_data, kBlockCount, colsA, colsB, row, col);
        }
    }
}

// 主函数：封装为 PyTorch 可调用函数
torch::Tensor gemm_cpu(torch::Tensor A_fp16, torch::Tensor B_fp16) {
    auto A = A_fp16.view(torch::kInt16);
    auto B = B_fp16.view(torch::kInt16);

    int rowsA = A.size(0);
    int colsA = A.size(1);
    int colsB = B.size(1);

    TORCH_CHECK(A.device() == B.device(), "A and B are not on the same device");
    TORCH_CHECK(A.size(1) == B.size(0), "A and B shapes are not compatible for matrix multiplication");

    auto C_int16 = torch::zeros({rowsA, colsB}, torch::dtype(torch::kInt16).device(A.device()));
    auto C_data = C_int16.data_ptr<int16_t>();

    auto A_data = A.data_ptr<int16_t>();
    auto B_data = B.data_ptr<int16_t>();

    int kBlockCount = colsA / 32;

    // 获取可用的线程数
    int num_threads = std::thread::hardware_concurrency();
    std::vector<std::thread> threads;

    // 每个线程处理的列数
    int cols_per_thread = colsB / num_threads;
    int remaining_cols = colsB % num_threads;

    int start_col = 0;
    
    for (int i = 0; i < num_threads; ++i) {
        int end_col = start_col + cols_per_thread + (i < remaining_cols ? 1 : 0); // 分配剩余列
        threads.emplace_back(thread_function, A_data, B_data, C_data, kBlockCount, colsA, colsB, start_col, end_col, rowsA);
        start_col = end_col; // 更新起始列
    }

    // 等待所有线程完成
    for (auto& thread : threads) {
        thread.join();
    }

    auto C_float16 = C_int16.view(torch::kBFloat16);
    return C_float16;
}


