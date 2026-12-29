---
base_model: unsloth/Qwen3-8B-bnb-4bit
library_name: peft
pipeline_tag: text-generation
tags:
- lora
- qwen3
- math
---

# TiGo Math ZK 8B v0.22T

连续文字训练对照组。命题限制与可选关系写在同一段。两组从 v0.21S 独立加载相同初始参数，训练标签和顺序一致。每组 192 条，单批 1 累积 8，1 轮 24 步，学习率 0.00005，种子 2023。Qwen3-8B NF4 双重量化、BF16 计算，q_proj 和 v_proj，LoRA 秩 16，alpha 32，dropout 0.05。

[训练报告](../reports/v0.22训练与对照.md) · [对照计分](../reports/v0.22对照计分.md) · [直接作答](../reports/v0.22直接作答.md) · 训练清单（本地材料未公开，原路径 `../../../data/co22/T/manifest.json`） · 训练记录（本地材料未公开，原路径 `../../../experiments/co22/T/train.json`）

## 加载和使用范围

- adapter_config.json 和 adapter_model.safetensors 配合指定 NF4 基座供 PEFT 加载。
- TiGo-v0.22T-f32.gguf 是适配器文件，需同时提供本项目的 Qwen3-8B Q4_K_M 基座。普通模式下的本机推理流程见 run022.py（本地材料未公开，原路径 `../../../scripts/run022.py`）。
- 结构化命题评测给出题类，限制候选字段，程序负责生成数值与核验。测得的正确率仅适用于限定任务，不能外推到自主出整套试卷。
