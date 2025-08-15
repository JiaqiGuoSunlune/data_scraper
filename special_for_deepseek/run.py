# 注意一定要import replace，尽管没有用到，因为其替换了FP8Linear为抓数的工具
import replace
from transformers import AutoTokenizer, AutoModelForCausalLM, DynamicCache


model_id = '/data/coding/DeepSeek-R1'
# model = DeepseekV3ForCausalLM.from_pretrained(PATH_TO_CONVERTED_WEIGHTS)
model = AutoModelForCausalLM.from_pretrained(model_id, device_map='cuda')
tokenizer = AutoTokenizer.from_pretrained(model_id)

prompt = "Hey, are you conscious? Can you talk to me?"
inputs = tokenizer(prompt, return_tensors="pt")
inputs = inputs.to('cuda')

past_key_values = DynamicCache()
past_key_values.get_max_length = lambda: 128
past_key_values.seen_tokens = 0

# Generate
generate_ids = model.generate(**inputs, max_new_tokens=5, past_key_values=past_key_values, use_cache=True)
print(tokenizer.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0])
