import torch
import transformers

from transformers import AutoTokenizer
from transformers.generation.configuration_utils import GenerationConfig
from transformers.models.llama.configuration_llama import LlamaConfig
from pickdata import savedata
from llama.llama import LlamaForCausalLM_PickNumber
from llama.kivi import KIVICache

# config
config = GenerationConfig()
config.max_new_tokens = 5
config.do_sample = False
config.num_beams = 1

dtype = torch.bfloat16

# Load model and tokenizer
model_path = "/data/coding/llama-3.1-8b"
model = LlamaForCausalLM_PickNumber.from_pretrained(model_path, torch_dtype=dtype, attn_implementation="eager")
tokenizer = AutoTokenizer.from_pretrained(model_path)

max_length = 510

# build inputs
with open("./data_for_gem5_prompt.txt", "r") as f:
    prompt_list = f.read()
    prompt_list = eval(prompt_list)
    # print(prompt_list)
tokenizer.pad_token = tokenizer.eos_token
inputs = tokenizer(prompt_list, truncation=True, return_tensors="pt", max_length=max_length)

print(inputs.input_ids)

# cuda
device = "cuda"
inputs = inputs.to(device)
model.to(device)


# Generate
past_key_values = KIVICache()
generate_ids = model.generate(inputs.input_ids, generation_config=config)
print("finish generate")

# save text
generated_text = tokenizer.batch_decode(generate_ids, skip_special_tokens=True)
with open("./generated_text_kivi.txt", "w", encoding="utf-8") as f:
    f.write(str(generated_text))

# save tensor
savedata()
