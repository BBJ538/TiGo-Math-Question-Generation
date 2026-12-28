---
base_model: unsloth/Qwen3-8B-bnb-4bit
library_name: peft
language: zh
pipeline_tag: text-generation
tags:
- lora
- qwen3
---

# TiGo 数学命题 v0.03

本目录保存 Qwen3-8B 的 LoRA 增量权重。用于中考数学文本命题实验，使用前需逐题核查条件、推导、答案和原创性。

| 文件 | 用途 |
|---|---|
| adapter_config.json 和 adapter_model.safetensors | PEFT 格式，搭配训练时的 NF4 基座 |
| TiGo-v0.03-f32.gguf | 同一适配器的 GGUF 格式，搭配本机 Qwen3-8B Q4_K_M 基座 |

训练基座为 unsloth/Qwen3-8B-bnb-4bit，版本 1deaf68f694c40dbce295da300851729d759b21a。使用与 v0.02 相同的 101 道训练题，4 道验证题未更新梯度，2026 年卷单独留出。训练目标为题干、答案、解析，按普通模式套用模板。未专门监督思考过程。

QLoRA 训练 3 轮，累计 39 次参数更新，学习率 0.0001，种子 2023。36 层的 q_proj 和 v_proj 接入秩 16、alpha 32、dropout 0.05 的 LoRA，共 7,667,712 个可训练参数。导出时逐个核对全部 144 个矩阵与 PEFT 权重相同。

[命题测试与限制](../../../reports/v0.03命题对比.md) · [本机推理命令](../../../README.md) · [训练记录](../../../experiments/hunan_v003/train.json)

