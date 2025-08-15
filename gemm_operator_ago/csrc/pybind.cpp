#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "gemm_C.h"

#include <torch/torch.h>
#include "cpu/operator_cpu.h"



torch::Tensor gemm(torch::Tensor A, torch::Tensor B, int mode) {
    auto C = torch::zeros({A.size(0), B.size(1)}, torch::dtype(torch::kInt16).device(A.device()));
    if(mode==1){
        C=gemm_cpu(A,B);
    }else{
    // to do: cuda
    }
    return C;
}


PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("gemm", &gemm, "gemm");

}
