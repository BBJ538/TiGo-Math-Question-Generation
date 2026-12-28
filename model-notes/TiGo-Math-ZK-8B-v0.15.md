---
base_model: unsloth/Qwen3-8B-bnb-4bit
library_name: peft
pipeline_tag: text-generation
tags:
- lora
- transformers
language:
- zh
---

# TiGo 8B v0.15

本地中考数学命题训练实验。使用与 v0.14 完全相同的题目及要求，在允许重排的 160 个输出里将答案段移至推导及已有验算之后。其余 208 个输出不变。独立从相同 8B 基座训练 1 轮，46 次更新。

adapter_model.safetensors 供 PEFT 使用，TiGo-v0.15-f32.gguf 临时挂载于本机 Qwen3-8B-Q4_K_M。两者均需要基座。没有修改旧版标签或适配器。在 TiGo 根目录可以直接试用。

~~~powershell
.\.venv\Scripts\python.exe -B -u -X utf8 scripts\experiment_v015.py ask "请编一道整数单价的购物应用题，写出解法并代入原条件核对，最后给出答案。"
~~~

试题需独立复核数学、题型和数据约束，模型给出的来源或难度不具有认证效力。

[五版对照](../../../reports/v0.15试训与对照.md) · [控制实验](../../../reports/v0.15控制实验.md) · [训练日志](../../../experiments/hunan_v015/train.json)

