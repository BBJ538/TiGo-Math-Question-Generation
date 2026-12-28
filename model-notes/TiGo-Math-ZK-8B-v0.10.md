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

# TiGo 数学命题 8B v0.10（judge 侧支）

> 数据集已回退：本适配器由含 wellposed/contradict/trim 的 421 条数据训出（train sha 21a85c21…），恢复 v0.09 基线后该数据集不再在 data/v005 中；权重与记录保留，复现见 eports/v0.10试训与对照.md 顶部说明。

第七版，按「正确/错误配对、答案先行、程序验算、题干与多余输出配对、程序构造样本」五条加数据。新增 `wellposed`（判可解）、`contradict`（判条件矛盾）、`trim`（只留题干）三种任务；数据 524 条候选、训练 421、验证 67、17 种任务类型。

- PEFT 使用本目录的 adapter_config.json 与 adapter_model.safetensors；基座版本 1deaf68f694c40dbce295da300851729d759b21a。
- 本地推理通过 TiGo-v0.10-f32.gguf 挂载在 Qwen3-8B-Q4_K_M 上。
- NF4 双重量化、BF16 计算，q_proj/v_proj 秩 16、alpha 32，可训练参数 7,667,712。单批 1、累积 8，学习率 0.0001，种子 2023。
- 训练与重载验证损失完全一致（0.0）。67 条验证平均损失 2.0216 → 0.6092；验证实例与 v0.05–v0.09 不同，不可横比。
- 24 条小测人工口径 **13/24**（v0.09 14、v0.08 14、v0.07 13、v0.04 12）；T1-audit 依据首次完全正确，T2-solve 取舍首次说对，但 T2-compose 与 T3-solve 回退。
- 新能力直测：`trim` 完全正确；判矛盾「判断对、理由错」；判可解「判断对、关键一步错」。
- 复读与截断仍为零。使用前应独立解答并核对。

~~~powershell
.\.venv\Scripts\python.exe -B -u -X utf8 scripts\compare_v005.py --group v010 --prompt "中考数学｜解答题｜难度 4/5｜考点：二次函数与三角形面积最值。请设计一道综合题，附答案和解析。"
~~~

[试训与对照](../../../reports/v0.10试训与对照.md) · [训练记录](../../../experiments/hunan_v005/judge_421x1/train.json) · [数据构建](../../../reports/v0.05数据构建.md)

