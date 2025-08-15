#include <torch/torch.h>
#include <thread>
#include <vector>
#include "pwnl.hh"


// block内的计算操作
void compute_block(int ir, int jc, int kBlockCount, int blockSize,
                   const int16_t* A_data, const int16_t* B_data,
                   int16_t* C_int16_data, int colsA, int colsB, int csa_vld_bits) {
    uint16_t err_info[32];
    int mantissa[33];
    int exp[33];

    for (int row = 0; row < blockSize; row++) {
        for (int col = 0; col < blockSize; col++) {
            int16_t result = 0x0000;
            for (int k = 0; k < kBlockCount; k++) {
                for (int kk = 0; kk < blockSize; kk++) {
                    int16_t a_val = A_data[(ir * blockSize + row) * colsA + (k * blockSize + kk)];
                    int16_t b_val = B_data[(jc * blockSize + col) * colsA + (k * blockSize + kk)];
                    err_info[kk] = 0;
                    mantissa[kk] = 0;
                    exp[kk] = 0;
                    fused_multiply(FLOAT16, a_val, b_val, (mantissa + kk), (exp + kk), (err_info + kk));
                }
                result = fused_accumulate(FLOAT16, blockSize, csa_vld_bits, mantissa, exp, err_info, result);
            }
            C_int16_data[(ir * blockSize + row) * colsB + (jc * blockSize + col)] += result;
        }
    }
}


// for gemm
torch::Tensor linear_cpu(torch::Tensor A_fp16, torch::Tensor B_fp16) {

    auto A = A_fp16.view(torch::kInt16);
    auto B = B_fp16.view(torch::kInt16);

    int blockSize = 32;
    TORCH_CHECK(A.device() == B.device(), "A and B are not on the same device");
    TORCH_CHECK(A.size(1) == B.size(0), "A and B shapes are not compatible for matrix multiplication");
    TORCH_CHECK(A.size(0) % blockSize == 0 && A.size(1) % blockSize == 0, "A's size is not a multiple of 32");
    TORCH_CHECK(B.size(0) % blockSize == 0 && B.size(1) % blockSize == 0, "B's size is not a multiple of 32");

    auto C_int16 = torch::zeros({A.size(0), B.size(1)}, torch::dtype(torch::kInt16).device(A.device()));
    auto C_int16_data = C_int16.data_ptr<int16_t>();

    int rowsA = A.size(0);
    int colsA = A.size(1);
    int colsB = B.size(1);

    auto A_data = A.data_ptr<int16_t>();
    auto B_data = B.data_ptr<int16_t>();

    int rowBlockCount = rowsA / blockSize;
    int colBlockCount = colsB / blockSize;
    int kBlockCount = colsA / blockSize;

    // 创建线程
    std::vector<std::thread> threads;

    // 修改位宽
    int csa_vld_bits = 29;

    for (int ir = 0; ir < rowBlockCount; ir++) {
        for (int jc = 0; jc < colBlockCount; jc++) {
            // 为每一个 32*32 block 的操作创建一个线程
            threads.emplace_back(compute_block, ir, jc, kBlockCount, blockSize,
                                 A_data, B_data, C_int16_data, colsA, colsB, csa_vld_bits);
        }
    }

    for (auto& th : threads) {
        if (th.joinable()) {
            th.join();
        }
    }

    auto C_float16 = C_int16.view(torch::kFloat16);
    return C_float16;
}



// for silu
torch::Tensor silu_cpu(torch::Tensor input_fp16) {
    auto input = input_fp16.view(torch::kInt16);
    auto output = torch::empty_like(input);
    auto input_data = input.data_ptr<int16_t>();
    auto output_data = output.data_ptr<int16_t>();
    int64_t numel = input.numel();

    gem5::RiscvISA::Vpwnl pwnl_operator;

    float32_t parament[32];
    float32_t parament_recip[32];
    // 设置截距与斜率
    for (uint32_t i = 0; i < 16; i++) {
        parament[i].v = *(reinterpret_cast<const uint32_t*>(&gem5::RiscvISA::f32_exp_slopes[i]));
        parament[i + 16].v = *(reinterpret_cast<const uint32_t*>(&gem5::RiscvISA::f32_exp_intercepts[i]));

        parament_recip[i].v = *(reinterpret_cast<const uint32_t*>(&gem5::RiscvISA::f32_recip_slopes[i]));
        parament_recip[i + 16].v = *(reinterpret_cast<const uint32_t*>(&gem5::RiscvISA::f32_recip_intercepts[i]));
    }


    for (uint32_t i = 0; i < numel; i++) {
        float16_t x;
        x.v = input_data[i];

        //  get -x
        float16_t neg_x;
        neg_x.v = x.v ^ 0x8000;

        //  exp(-x)
        float16_t exp_neg_x = pwnl_operator.pwnl(neg_x, parament, PWNL_EXP);

        // sigmoid(x) = recip(1 + exp(-x))
        float16_t one = i32_to_f16(1);
        float16_t after_add = f16_add(one, exp_neg_x);
        float16_t sigmoid_x = pwnl_operator.pwnl(after_add, parament_recip, PWNL_RECIP);

        // SiLU(x) = x * sigmoid(x)
        float16_t silu_x = f16_mul(x, sigmoid_x);
        output_data[i] = silu_x.v;
    }

    auto output_x = output.view(torch::kFloat16);
    return output_x;
}

torch::Tensor softmax_cpu(torch::Tensor input_fp16, int64_t dim) {

   // deal with dim=-1
    if (dim == -1) {
        dim = input_fp16.dim() - 1;
    }
    auto input = input_fp16.view(torch::kInt16);
    auto sizes = input.sizes();
    auto output = torch::empty_like(input);
    auto input_data = input.data_ptr<int16_t>();
    auto output_data = output.data_ptr<int16_t>();

    int64_t dim_size = sizes[dim];
    int64_t outer_size = input.numel() / dim_size;

    gem5::RiscvISA::Vpwnl pwnl_operator;

    float32_t parament[32];
    float32_t parament_recip[32];

    for (uint32_t i = 0; i < 16; i++) {
        parament[i].v = *(reinterpret_cast<const uint32_t*>(&gem5::RiscvISA::f32_exp_slopes[i]));
        parament[i + 16].v = *(reinterpret_cast<const uint32_t*>(&gem5::RiscvISA::f32_exp_intercepts[i]));

        parament_recip[i].v = *(reinterpret_cast<const uint32_t*>(&gem5::RiscvISA::f32_recip_slopes[i]));
        parament_recip[i + 16].v = *(reinterpret_cast<const uint32_t*>(&gem5::RiscvISA::f32_recip_intercepts[i]));
    }

    int64_t stride = 1;
    for (int64_t i = dim + 1; i < sizes.size(); i++) {
        stride *= sizes[i];
    }

    for (int64_t outer_idx = 0; outer_idx < outer_size / stride; outer_idx++) {
        for (int64_t inner_idx = 0; inner_idx < stride; inner_idx++) {
            float16_t max_val = i32_to_f16(0);
            float16_t exp_sum = i32_to_f16(0);


            for (int64_t i = 0; i < dim_size; i++) {
                int64_t idx = outer_idx * dim_size * stride + i * stride + inner_idx;
                float16_t x;
                x.v = input_data[idx];

                if (i == 0 || f16_lt(max_val, x)) {
                    max_val = x;
                }
            }

            // exp(x - max_val) and accu
            for (int64_t i = 0; i < dim_size; i++) {
                int64_t idx = outer_idx * dim_size * stride + i * stride + inner_idx;
                float16_t x;
                x.v = input_data[idx];

                // x - max_val
                float16_t x_sub_max = f16_sub(x, max_val);

                // exp(x - max_val)
                float16_t exp_x = pwnl_operator.pwnl(x_sub_max, parament, PWNL_EXP);
                exp_sum = f16_add(exp_sum, exp_x);
                output_data[idx] = exp_x.v;
            }

            // Softmax(x) = exp(x - max_val) * recip( sum(exp(x - max_val)) )
            for (int64_t i = 0; i < dim_size; i++) {
                int64_t idx = outer_idx * dim_size * stride + i * stride + inner_idx;
                float16_t exp_x;
                exp_x.v = output_data[idx];

                float16_t after_recip = pwnl_operator.pwnl(exp_sum, parament_recip, PWNL_RECIP);
                float16_t softmax_x = f16_mul(exp_x, after_recip);
                output_data[idx] = softmax_x.v;
            }
        }
    }

    auto output_x = output.view(torch::kFloat16);
    return output_x;
}






torch::Tensor _norm_cpu(torch::Tensor input_fp16, float eps) {

    auto input = input_fp16.view(torch::kInt16);
    auto sizes = input.sizes();
    auto output = torch::empty_like(input);
    auto input_data = input.data_ptr<int16_t>();
    auto output_data = output.data_ptr<int16_t>();
    int64_t last_dim_size = input.size(-1);
    int64_t outer_size = input.numel() / last_dim_size;

    gem5::RiscvISA::Vpwnl pwnl_operator;

    float32_t parament[32];
    float32_t parament_recip[32];
    for (uint32_t i = 0; i < 16; i++) {
        parament[i].v = *(reinterpret_cast<const uint32_t*>(&gem5::RiscvISA::f32_rsqrt_slopes[i]));
        parament[i + 16].v = *(reinterpret_cast<const uint32_t*>(&gem5::RiscvISA::f32_rsqrt_intercepts[i]));

        parament_recip[i].v = *(reinterpret_cast<const uint32_t*>(&gem5::RiscvISA::f32_recip_slopes[i]));
        parament_recip[i + 16].v = *(reinterpret_cast<const uint32_t*>(&gem5::RiscvISA::f32_recip_intercepts[i]));
    }

    // use fp32 to accu，减少误差
    for (int64_t outer_idx = 0; outer_idx < outer_size; outer_idx++) {
        float32_t mean_square_sum = i32_to_f32(0);
        for (int64_t i = 0; i < last_dim_size; i++) {
            int64_t idx = outer_idx * last_dim_size + i;
            float16_t x;
            x.v = input_data[idx];
            float32_t x_fp32 = f16_to_f32(x);
            float32_t x_squared = f32_mul(x_fp32, x_fp32);
            mean_square_sum = f32_add(mean_square_sum, x_squared);
        }

        float16_t mean_square_recip = pwnl_operator.pwnl(i32_to_f16(last_dim_size), parament_recip, PWNL_RECIP);
        float32_t mean_square_recip_32=f16_to_f32(mean_square_recip);


        // float16_t mean_square_sum_fp16 = f32_to_f16(mean_square_sum);

        float32_t mean_square = f32_mul(mean_square_sum, mean_square_recip_32);

        uint32_t eps_32 = (uint32_t)eps;
        float32_t eps_f32=i32_to_f32(eps_32);
        float32_t mean_square_with_eps = f32_add(mean_square, eps_f32);

        float16_t mean_square_with_eps_16 = f32_to_f16(mean_square_with_eps);

        float16_t rsqrt_result = pwnl_operator.pwnl(mean_square_with_eps_16, parament, PWNL_RSQRT);

        for (int64_t i = 0; i < last_dim_size; i++) {
            int64_t idx = outer_idx * last_dim_size + i;
            float16_t x;
            x.v = input_data[idx];
            float16_t normalized_x = f16_mul(x, rsqrt_result);
            output_data[idx] = normalized_x.v;
        }
    }

    auto output_x = output.view(torch::kFloat16);
    return output_x;
}



// 点乘
torch::Tensor pointwise_mul_cpu(torch::Tensor A_fp16, torch::Tensor B_fp16) {
    TORCH_CHECK(A_fp16.device() == B_fp16.device(), "A and B are not on the same device");
    TORCH_CHECK(A_fp16.size(1) == B_fp16.size(1) || A_fp16.size(0) == B_fp16.size(0), "size are not compatible");

    auto broadcast_size = torch::infer_size(A_fp16.sizes(), B_fp16.sizes());
    auto A_broadcasted = A_fp16.expand(broadcast_size).contiguous();
    auto B_broadcasted = B_fp16.expand(broadcast_size).contiguous();

    auto A_data = reinterpret_cast<int16_t*>(A_broadcasted.data_ptr<at::Half>());
    auto B_data = reinterpret_cast<int16_t*>(B_broadcasted.data_ptr<at::Half>());

    auto C_int16 = torch::empty(broadcast_size, torch::kInt16);
    auto C_int16_data = C_int16.data_ptr<int16_t>();

    int64_t numel = A_broadcasted.numel();

    for (int64_t i = 0; i < numel; i++) {
        float16_t a_val, b_val;
        a_val.v = A_data[i];
        b_val.v = B_data[i];
        float16_t prod = f16_mul(a_val, b_val);
        C_int16_data[i] = prod.v;
    }

    auto C_float16 = C_int16.view(torch::kFloat16);
    return C_float16;
}
