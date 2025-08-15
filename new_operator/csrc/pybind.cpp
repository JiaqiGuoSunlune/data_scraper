#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "gemm_C.h"

#include <torch/torch.h>
#include "cpu/operator_cpu.h"



torch::Tensor linear(torch::Tensor A, torch::Tensor B, int mode) {
    auto C = torch::zeros({A.size(0), B.size(1)}, torch::dtype(torch::kInt16).device(A.device()));
    if(mode==1){
        C=linear_cpu(A,B);
    }else{
    // to do: cuda
    }
    return C;
}


torch::Tensor pointwise_mul(torch::Tensor A, torch::Tensor B, int mode) {
    return pointwise_mul_cpu(A,B);
}

torch::Tensor custom_softmax(torch::Tensor x, int dim, int mode) {
    return softmax_cpu(x,dim);
}

torch::Tensor custom_silu(torch::Tensor x, int mode) {

    return silu_cpu(x);
}

torch::Tensor custom_norm(torch::Tensor x, float eps, int mode){
    return _norm_cpu(x,eps);
}



PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("linear", &linear, "linear");
    m.def("pointwise_mul", &pointwise_mul, "pointwise_mul");
    m.def("custom_softmax", &custom_softmax, "custom_softmax");
    m.def("custom_silu", &custom_silu, "custom_silu");
    m.def("custom_norm", &custom_norm, "custom_norm");

}
