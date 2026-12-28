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

# TiGo 8B v0.13

本地中考数学命题实验。独立训练的 LoRA 适配器需要与 8B 基座共同使用。目录内的 adapter_model.safetensors 供 PEFT 使用，TiGo-v0.13-f32.gguf 由本地推理脚本临时挂载至 Qwen3-8B-Q4_K_M。旧适配器和 Ollama 标签保持原状。

普通模式训练一轮。来自 16 套长沙及湖北试卷的 88 道整理或改编题产生 184 条任务，再沿用 184 条 v0.12 任务。合计 139 道母题，368 个任务，46 次更新。基座 NF4 双重量化，q_proj 与 v_proj 的 LoRA 秩为 16，alpha 为 32。

在 TiGo 根目录运行下列命令可让模型直接出题。

~~~powershell
.\.venv\Scripts\python.exe -B -u -X utf8 scripts\experiment_v013.py ask "自选整数，编一道二元一次方程组应用题，给出答案并代回两个条件验算。"
~~~

模型可能遗漏设问，给出矛盾条件，或生成错误计算。所有试题和解法均需独立核对。原创程度及面向学生的实际难度均未经外部评定。

[逐题评测](../../../reports/v0.13试训与对照.md) · [数据说明](../../../reports/v0.13数据与训练.md) · [训练日志](../../../experiments/hunan_v013/train.json)

