---
base_model: unsloth/Qwen3-8B-bnb-4bit
library_name: peft
pipeline_tag: text-generation
tags:
- lora
- qwen3
- math
---

# TiGo Math ZK 8B v0.21P

双设计实验组。80 条设计任务另给一份可行前案并要求改变关键解题步骤。与另一组共享 v0.20 起点、全部 192 条目标答案和相同批次。训练使用 Qwen3-8B NF4 双重量化、BF16 计算，q_proj 和 v_proj，LoRA 秩 16，alpha 32，dropout 0.05，学习率 0.00005，批量 1 累积 8，种子 2023，1 轮 24 步。

[实验结果](../reports/v0.21训练与对照.md) · [事前标准](../reports/v0.21测评标准.md) · 数据清单（本地材料未公开，原路径 `../../../data/co21/P/manifest.json`） · 训练日志（本地材料未公开，原路径 `../../../experiments/co21/P/train.json`）

## 使用范围

- adapter_model.safetensors 和 adapter_config.json 配合指定的 NF4 基座供 PEFT 重载。原始权重另存。
- TiGo-v0.21P-f32.gguf 为适配器，需与项目的 Qwen3-8B Q4_K_M 基座一起使用。普通模式下的评测见 eval021.py（本地材料未公开，原路径 `../../../scripts/eval021.py`）。
- 该版本为研究用权重。协同命题的全部指标依赖限定题型、候选语法与程序验算，不能外推为不受限的命题准确率。直接作答详见 [历史回归](../reports/v0.21纯模型回归.md)。
