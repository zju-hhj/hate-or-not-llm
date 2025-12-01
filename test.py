from vllm import LLM, SamplingParams
from transformers import AutoTokenizer
import os

# 自动下载模型时，指定使用modelscope；否则，会从HuggingFace下载
os.environ['VLLM_USE_MODELSCOPE'] = "True"

if __name__ == "__main__":
    # 初始化 vLLM 推理引擎
    model = '/Volumes/Data1/LLMs/vllm/models/Qwen/Qwen3-8B'  # 指定下载的模型路径
    tokenizer = AutoTokenizer.from_pretrained(model, use_fast=False)  # 加载分词器

    user_message = "给我一个关于大模型的简短介绍。"
    messages = [
        {"role": "user", "content": user_message}
    ]
    prompts = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True  # 是否开启思考模式，默认为 True
    )

    # 创建采样参数。
    # temperature 控制生成文本的多样性，top_p 控制核心采样的概率，top_k 通过限制候选词的数量来控制生成文本的质量和多样性，min_p 通过设置概率阈值来筛选候选词，从而在保证文本质量的同时增加多样性。
    # max_tokens 用于限制模型在推理过程中生成的最大输出长度。
    # 对于思考模式，官方建议使用以下参数：temperature = 0.6, TopP = 0.95, TopK = 20, MinP = 0.
    # 对于非思考模式，官方建议使用以下参数：temperature = 0.7, TopP = 0.8, TopK = 20, MinP = 0.
    stop_token_ids = [151645, 151643]
    sampling_params = SamplingParams(temperature=0.6, top_p=0.95, top_k=20, min_p=0, max_tokens=4096,
                                     stop_token_ids=stop_token_ids)

    # 初始化 vLLM 推理引擎
    # max_model_len 用于限制模型在推理过程中可以处理的最大输入和输出长度之和。
    llm = LLM(model=model, tokenizer=None, max_model_len=4096, trust_remote_code=True)
    outputs = llm.generate(prompts, sampling_params)

    # 输出是一个包含 prompt、生成文本和其他信息的 RequestOutput 对象列表。
    # 打印输出。
    for output in outputs:
        prompt = output.prompt
        generated_text = output.outputs[0].text
        print(f"Prompt: {prompt}\n, \nResponse: {generated_text}\n")
