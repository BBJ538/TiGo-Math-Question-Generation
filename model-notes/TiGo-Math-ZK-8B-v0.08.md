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

# TiGo 数学命题 8B v0.08

第五版，加入「先写直线、再写高」的链条与评测侧复读闸。数据：9 构型、40 母题、366 条候选任务（12 种任务类型），训练 295 条、验证 35 条，37 次更新 × 1 轮。

- PEFT 使用本目录的 adapter_config.json 与 adapter_model.safetensors；基座版本 1deaf68f694c40dbce295da300851729d759b21a。
- 本地推理通过 TiGo-v0.08-f32.gguf 挂载在 Qwen3-8B-Q4_K_M 上。
- NF4 双重量化、BF16 计算，q_proj/v_proj 秩 16、alpha 32，可训练参数 7,667,712。单批 1、累积 8，学习率 0.0001，种子 2023。
- 训练与重载验证损失完全一致（0.0）。35 条验证平均损失 1.7728 → 0.5578；验证实例与 v0.05–v0.07 不同，曲线不可比。
- 24 条小测人工口径 **14/24**（v0.07 13、v0.06 12、v0.05 11、v0.04 12）。审核题 4/4，stem 4/4；T1 面积计算题仍错。
- 诊断：`line`（写过 B、C 的直线）在 b=8 构型上答对 `y=-x+8`；`height`（已知直线写竖直距离）只给出「8-x-P 的纵坐标」，没有代入化简；到了整题仍退回「高 = 纵坐标」。
- 复读闸：同一片段重复 3 次即中止，第 23 条从 162 s 降到 3.4 s。仍有 1/24 次复读。

~~~powershell
.\.venv\Scripts\python.exe -B -u -X utf8 scripts\compare_v005.py --group v008 --prompt "中考数学｜解答题｜难度 4/5｜考点：二次函数与三角形面积最值。请设计一道综合题，附答案和解析。"
~~~

[试训与对照](../../../reports/v0.08试训与对照.md) · [训练记录](../../../experiments/hunan_v005/line_steps_295x1/train.json) · [数据构建](../../../reports/v0.05数据构建.md)

