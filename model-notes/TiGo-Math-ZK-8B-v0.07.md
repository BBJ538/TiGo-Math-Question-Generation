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

# TiGo 数学命题 8B v0.07

第四版，首次加入「拆步骤」与「验算」任务。数据：9 构型、40 母题、350 条候选任务，其中 T1 三个构型各多出 height / area / peak / verify / fix 五步任务；训练 281 条、验证 33 条，36 次更新 × 1 轮。

- PEFT 使用本目录的 adapter_config.json 与 adapter_model.safetensors；基座版本 1deaf68f694c40dbce295da300851729d759b21a。
- 本地推理通过 TiGo-v0.07-f32.gguf 挂载在 Qwen3-8B-Q4_K_M 上。
- NF4 双重量化、BF16 计算，q_proj/v_proj 秩 16、alpha 32，可训练参数 7,667,712。单批 1、累积 8，学习率 0.0001，种子 2023。
- 训练与重载验证损失完全一致（0.0）。33 条验证平均损失 1.7688 → 0.5765；验证实例与 v0.05/v0.06 不同，曲线不可比。
- 24 条小测：自动口径 16/24，人工口径 **13/24**（v0.04 12、v0.05 11、v0.06 12）——首次超过 v0.04，但幅度只有 1 条。审核题 4/4 全对；T1 面积题仍 1/6。
- 步骤诊断：直接问「只写 P 到直线 BC 的竖直距离」，它对 A(-1,0)、B(8,0)、C(0,8) 答 `8-(-x²+8x)`，正确应为 `x(8-x)`。拆步骤学到格式，没迁移到新数字。
- 仍有 2/24 次复读到 7680 上限。使用前应独立解答并核对。

~~~powershell
.\.venv\Scripts\python.exe -B -u -X utf8 scripts\compare_v005.py --group v007 --prompt "中考数学｜解答题｜难度 4/5｜考点：二次函数与三角形面积最值。请设计一道综合题，附答案和解析。"
~~~

[试训与对照](../../../reports/v0.07试训与对照.md) · [训练记录](../../../experiments/hunan_v005/steps_281x1/train.json) · [数据构建](../../../reports/v0.05数据构建.md)

