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

# TiGo 8B v0.14

本地中考数学命题与验算实验。以相同的 8B 基座独立训练，原适配器与 Ollama 标签保持不变。adapter_model.safetensors 供 PEFT 使用，TiGo-v0.14-f32.gguf 用于挂载本机 Qwen3-8B-Q4_K_M。两者都需要与基座配合使用。

96 道母题，368 条任务，其中本轮新编 256 条，沿用 112 条。普通模式训练一轮，46 次更新。基座 NF4 双重量化，LoRA 更新 q_proj、v_proj，秩 16，alpha 32。

在 TiGo 根目录运行以下命令可直接出题。输出需核对题意、数学计算和答案一致性，未经外部原创性或难度评定。

~~~powershell
.\.venv\Scripts\python.exe -B -u -X utf8 scripts\experiment_v014.py ask "请设计一道初中租车应用题，给出题目、答案和计算过程，并代回验算。"
~~~

[四版对照](../../../reports/v0.14试训与对照.md) · [数据说明](../../../reports/v0.14数据与训练.md) · [训练记录](../../../experiments/hunan_v014/train.json)

