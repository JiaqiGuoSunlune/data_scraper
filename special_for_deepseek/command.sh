# pip换源（能加快安装速度）
python -m pip install --upgrade pip
pip config set global.index-url https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple

# 准备环境
pip install -U huggingface_hub
pip install transformers==4.55.2
pip install accelerates
export HF_ENDPOINT=https://hf-mirror.com

# 下载模型
huggingface-cli download --resume-download deepseek-ai/DeepSeek-R1 --local-dir DeepSeek-R1 --exclude "*.safetensors"
# 仅下载需要的文件
huggingface-cli download --resume-download deepseek-ai/DeepSeek-R1 --local-dir DeepSeek-R1 --include "model-00001-of-000163.safetensors"
huggingface-cli download --resume-download deepseek-ai/DeepSeek-R1 --local-dir DeepSeek-R1 --include "model-00160-of-000163.safetensors"

# 修改模型DeepSeek-R1/model.safetensors.index.json和DeepSeek-R1/config.json

# 运行run.py
python run.py

# 使用torch读取抓出来的数并处理，可以发现下载好的数全部保存在save_dir里了
# 后续使用torch打开就可以看到数据类型和shape，再进行后续处理就行，例如排成blockwise什么的
