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

# TiGo 数学命题 8B v0.05

中考数学多任务试训版，第一版按构型构造的数据集。适配器需配合相应的 Qwen3-8B 基座使用。训练材料为 9 个构型、20 个训练母题派生的 120 条任务，45 次更新（3 轮 × 15 次）；27 条验证任务按母题完全隔离。与 v0.04 的 303 条试卷任务不是同一数据来源，验证损失不可直接比较。

- PEFT 使用本目录的 adapter_config.json 和 adapter_model.safetensors。基座版本为 1deaf68f694c40dbce295da300851729d759b21a。
- 本地推理通过 TiGo-v0.05-f32.gguf 挂载在 Qwen3-8B-Q4_K_M 上，保留原始 Ollama 标签。
- 训练使用 NF4 双重量化，BF16 计算，q_proj、v_proj 的 LoRA 秩为 16，alpha 为 32，可训练参数 7,667,712。单批 1、累积 8，学习率 0.0001，种子 2023。
- 训练与重载验证损失完全一致（最大差 0.0）。验证集 27 条平均损失：训练前 1.5442，第 1 轮 0.8206，第 2 轮 0.6308，第 3 轮 0.4771。这只是它在自家构型上的拟合程度，不等于命题能力提升。
- 24 条独立小测实测通过 11/24；同条件 v0.04 为 12/24。T1 面积族两版都只过 stem 一条，本版另有 2/24 次输出复读至 7680 上限。**未超过 v0.04，不作为对外基线。**
- 已知弱点沿用 v0.04 的观察：斜弦三角形的面积仍可能用纵坐标当高，审核正确题的判断方向改善但依据不稳。使用前应独立解答并核对条件与原创性。

在项目根目录试用。可加 --thinking 开启思考模式。

~~~powershell
.\.venv\Scripts\python.exe -B -u -X utf8 scripts\compare_v005.py --group v005 --prompt "中考数学｜解答题｜难度 4/5｜考点：二次函数与三角形面积最值。请设计一道综合题，附答案和解析。"
~~~

[数据构建与试训记录](../../../reports/v0.05数据构建.md) · [训练记录](../../../experiments/hunan_v005/same_budget_120x3/train.json) · [24 条小测](../../../reports/v0.05小测集.md)

