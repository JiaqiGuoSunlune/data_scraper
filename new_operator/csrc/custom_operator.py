import os
import torch
from torch.utils.cpp_extension import load_inline, load

default_dir="/home/user/yiyue/AlgorithmEvaluate"

def read_file(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        return f.read()


sources_list = []
sources_content = ""
include_dirs = []


softfloat_include=default_dir+"/softfloat/source/include"
include_dirs.append(softfloat_include)

csrc_dir = os.path.join(os.path.dirname(__file__), "")
csrc_dir_cpp = os.path.join(os.path.dirname(__file__), "new_operator/csrc/cpu/")

for dirpath, dirnames, filenames in (os.walk(csrc_dir) or os.walk(csrc_dir_cpp)):
    for filename in filenames:
        if filename.endswith((".c", ".cpp", ".cu", ".cc")) and not filename.endswith(".pyc"):
            full_path = os.path.join(dirpath, filename)
            
            sources_list.append(full_path)
            sources_content += read_file(full_path) + "\n"
        if filename.endswith((".h", ".hh")):
            include_dir = os.path.dirname(os.path.join(dirpath, filename))
            if include_dir not in include_dirs:
                include_dirs.append(include_dir)


print("Source files to be compiled:", sources_list)
print("Include directories:", include_dirs)


extra_link_softfloat=default_dir+"/softfloat/build/Linux-x86_64-GCC/softfloat.a"
extra_link_args=[extra_link_softfloat]



my_extension = load(
    name="pybind",
    sources=[f'{csrc_dir}/gemm_C.cpp',
            f'{csrc_dir}/cpu/operator_cpu_multithread.cpp',
            f'{csrc_dir}/pybind.cpp'],
    extra_include_paths=include_dirs,
    extra_cflags=['-O2', '-std=c++17'],
    verbose=False
)

modedir = {"cpp": 1, "cuda": 2}
mode = "cpp"

def linear(A, B):
    return my_extension.linear(A, B, modedir[mode])

def pointwise_mul(A, B):
    return my_extension.pointwise_mul(A, B, modedir[mode])

def custom_softmax(x, dim):
    return my_extension.custom_softmax(x, dim, modedir[mode])

def custom_silu(x):
    return my_extension.custom_silu(x, modedir[mode])

def custom_norm(x,eps):
    return my_extension.custom_norm(x, eps, modedir[mode])
