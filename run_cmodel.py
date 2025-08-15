import torch
import transformers

from transformers import AutoTokenizer
from transformers.generation.configuration_utils import GenerationConfig
from transformers.models.llama.configuration_llama import LlamaConfig
from llama.llama_cmodel import LlamaForCausalLM_CModel
from pickdata import savedata

import os
from multiprocessing import cpu_count

cpu_num = cpu_count() # 自动获取最大核心数目
print("cpu: ",cpu_num)
os.environ ['OMP_NUM_THREADS'] = str(cpu_num)
os.environ ['OPENBLAS_NUM_THREADS'] = str(cpu_num)
os.environ ['MKL_NUM_THREADS'] = str(cpu_num)
os.environ ['VECLIB_MAXIMUM_THREADS'] = str(cpu_num)
os.environ ['NUMEXPR_NUM_THREADS'] = str(cpu_num)
torch.set_num_threads(cpu_num)

import time

# config
config = GenerationConfig()
config.max_new_tokens = 5
config.do_sample = False
config.num_beams = 1

dtype = torch.float16

# Load model and tokenizer
model_path = "/data/coding/llama-3.1-8b"
model = LlamaForCausalLM_CModel.from_pretrained(model_path, torch_dtype=dtype, attn_implementation="eager")
tokenizer = AutoTokenizer.from_pretrained(model_path)

max_length = 520

# build inputs
with open("./data_for_gem5_prompt.txt", "r") as f:
    prompt_list = f.read()
    prompt_list = eval(prompt_list)
    prompt_list = prompt_list[:1]
    # print(prompt_list)
tokenizer.pad_token = tokenizer.eos_token
inputs = tokenizer(prompt_list, truncation=True, return_tensors="pt", max_length=max_length)

print(inputs.input_ids)

# cuda
device = "cpu"
inputs = inputs.to(device)
model.to(device)

# Generate
generate_ids = model.generate(inputs.input_ids, generation_config=config)
print("finish generate")

# save text
generated_text = tokenizer.batch_decode(generate_ids, skip_special_tokens=True)
with open("./generated_text.txt", "w", encoding="utf-8") as f:
    f.write(str(generated_text))

# save tensor
savedata()