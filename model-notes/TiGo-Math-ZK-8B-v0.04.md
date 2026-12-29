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

# TiGo 数学命题 8B v0.04

中考数学多任务试训版。适配器需配合相应的 Qwen3-8B 基座使用。训练材料包括 167 道试卷母题和 36 道新编题，抽取 303 条不同任务，39 次更新。训练没有使用 2026 年卷。训练范例中的改编及补解未获得官方核验。

- PEFT 使用本目录的 adapter_config.json 和 adapter_model.safetensors。基座版本为 1deaf68f694c40dbce295da300851729d759b21a。
- 本地推理通过 TiGo-v0.04-f32.gguf 挂载在 Qwen3-8B-Q4_K_M 上，保留原始 Ollama 标签。
- 训练使用 NF4 双重量化，BF16 计算，q_proj、v_proj 的 LoRA 秩为 16，alpha 为 32。可训练参数 7,667,712。
- 模型会漏掉题设、复述题干、混淆底和高、误判最值。使用前应独立解答并核对条件与原创性。

在项目根目录试用。可加 --thinking 开启思考模式。

~~~powershell
.\.venv\Scripts\python.exe -B -u -X utf8 scripts\compare_v004.py --group v004 --prompt "请编一道初中数学单选题，考查一元二次方程的根，给出四个选项、答案和解析。"
~~~

[数据、训练与测试](../reports/v0.04数据与试训.md) · 训练记录（本地材料未公开，原路径 `../../../experiments/hunan_v004/train.json`）
