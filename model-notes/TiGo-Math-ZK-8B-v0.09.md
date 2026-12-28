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

# TiGo 数学命题 8B v0.09

第六版，把面积题拆到最细：`raw`（只写「直线 − 抛物线」）、`height`（化简）、`area`、`peak`、`verify`、`fix`、`chain`（四段连做）。数据 9 构型、40 母题、404 条候选（14 种任务），训练 328 条、验证 40 条，41 次更新 × 1 轮。

- PEFT 使用本目录的 adapter_config.json 与 adapter_model.safetensors；基座版本 1deaf68f694c40dbce295da300851729d759b21a。
- 本地推理通过 TiGo-v0.09-f32.gguf 挂载在 Qwen3-8B-Q4_K_M 上。
- NF4 双重量化、BF16 计算，q_proj/v_proj 秩 16、alpha 32，可训练参数 7,667,712。单批 1、累积 8，学习率 0.0001，种子 2023。
- 训练与重载验证损失完全一致（0.0）。40 条验证平均损失 1.8969 → 0.5265；验证实例与 v0.05–v0.08 不同，不可横比。
- 24 条小测人工口径 **14/24**（与 v0.08 持平；v0.07 13、v0.06 12、v0.05 11、v0.04 12）。audit 4/4、stem 4/4；T1 面积计算题仍错。
- 分步任务在自己数据上极准：`raw` 损失 0.04、`height` 0.16、`chain` 0.32；但整题仍把 P 的纵坐标当高。
- 复读与截断首次归零（第 23 条 152 词元，仍未答对）。使用前应独立解答并核对。

~~~powershell
.\.venv\Scripts\python.exe -B -u -X utf8 scripts\compare_v005.py --group v009 --prompt "中考数学｜解答题｜难度 4/5｜考点：二次函数与三角形面积最值。请设计一道综合题，附答案和解析。"
~~~

[试训与对照](../../../reports/v0.09试训与对照.md) · [训练记录](../../../experiments/hunan_v005/chain_steps_328x1/train.json) · [数据构建](../../../reports/v0.05数据构建.md)

