from datasets import load_dataset
from transformers import AutoTokenizer

dataset = load_dataset("NeelNanda/pile-10k")

print(dataset)

datalist = []

i = 1116

tokenizer = AutoTokenizer.from_pretrained("D:\data-tanyifan\QwQ-0.5B-Distilled-for-SpecD")

def get_token_length(text):
    token = tokenizer(text)
    return len(token["input_ids"])

while True:
    element = dataset["train"][i]["text"]
    i += 1
    # print(element)
    # if get_token_length(element) < 20000 or get_token_length(element) > 50000:
    #     continue
    if get_token_length(element) < 512:
        continue
    print("super long: ", get_token_length(element))
    datalist.append(element)
    if len(datalist) == 128:
        break

# print(datalist)
print(len(datalist))
for string in datalist:
    print(len(string))

with open("./data_for_gem5_prompt_2.txt", "w", encoding="utf-8") as f:
    f.write(str(datalist))

# with open("./data_for_gem5_prompt.txt", "r", encoding="utf-8") as f:
#     prompt_list = f.read()
#     prompt_list = eval(prompt_list)
#     print("==============")
#     # print(prompt_list)
#     print(len(prompt_list))
#     for string in prompt_list:
#         print(len(string))
