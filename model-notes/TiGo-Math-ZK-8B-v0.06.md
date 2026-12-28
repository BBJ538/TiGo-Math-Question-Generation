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

# TiGo 数学命题 8B v0.06

第三版试训。数据为 9 个构型、31 个训练母题派生的 186 条任务（T1 三个构型扩到 8/6/8 个实例，含 4 种新错法），训练 48 次更新（24 次 × 2 轮）。适配器需配合相应的 Qwen3-8B 基座使用。

- PEFT 使用本目录的 adapter_config.json 与 adapter_model.safetensors；基座版本 1deaf68f694c40dbce295da300851729d759b21a。
- 本地推理通过 TiGo-v0.06-f32.gguf 挂载在 Qwen3-8B-Q4_K_M 上，保留原始 Ollama 标签。
- NF4 双重量化、BF16 计算，q_proj/v_proj 的 LoRA 秩 16、alpha 32，可训练参数 7,667,712。单批 1、累积 8，学习率 0.0001，种子 2023。
- 训练与重载验证损失完全一致（最大差 0.0）。27 条验证任务平均损失：训练前 1.5305 → 第 1 轮 0.6673 → 第 2 轮 0.4333。验证实例与 v0.05 不同，两者曲线不可比。
- 24 条独立小测：自动口径 14/24，人工口径 12/24（v0.04 为 12/24，v0.05 为 11/24）。**T1 面积族仍只过 stem 一条；1/24 次撞满 7680 上限。未构成提升，不作为对外基线。**
- 已知错误：把斜弦 BC 写成 y=4x+16；用 P 的纵坐标当高；可行根取舍说反；算术滑手（15×2/5 算成 10）。使用前应独立解答并核对条件与原创性。

在项目根目录试用。

~~~powershell
.\.venv\Scripts\python.exe -B -u -X utf8 scripts\compare_v005.py --group v006 --prompt "中考数学｜解答题｜难度 4/5｜考点：二次函数与三角形面积最值。请设计一道综合题，附答案和解析。"
~~~

[试训与对照](../../../reports/v0.06试训与对照.md) · [训练记录](../../../experiments/hunan_v005/same_budget_186x2/train.json) · [数据构建](../../../reports/v0.05数据构建.md) · [24 条小测](../../../reports/v0.05小测集.md)

