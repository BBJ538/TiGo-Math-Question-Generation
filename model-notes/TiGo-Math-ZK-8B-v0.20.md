---
base_model: unsloth/Qwen3-8B-bnb-4bit
library_name: peft
pipeline_tag: text-generation
tags:
- lora
- qwen3
- math
---

# TiGo Math ZK 8B v0.20

针对中文初中数学命题的实验适配器，目标是在给定题型的有限字段中选择数学关系。训练起点是 v0.09 的可训练副本。v0.19 是架构实验，未生成独立权重。

[训练和对照结果](../reports/v0.20训练与对照.md) · [评分规则](../reports/v0.20测评标准.md) · 样本清单（本地材料未公开，原路径 `../../../data/co20/manifest.json`） · [下一步](../reports/v0.21训练方案.md)

## 权重

|文件|用途|
|---|---|
|adapter_config.json、adapter_model.safetensors|与匹配的 Qwen3-8B NF4 基座一起加载，供 PEFT 重载或后续实验使用|
|TiGo-v0.20-f32.gguf|与本项目固定的 Qwen3-8B Q4_K_M 量化基座配合进行离线推理|

训练使用 NF4 双重量化、BF16 计算，LoRA 秩 16、alpha 32、dropout 0.05，作用于 q_proj 和 v_proj。7,667,712 个可训练参数。训练 192 条，1 轮，24 步，学习率 0.00005，种子 2023。评测使用普通模式。144 个适配器矩阵已验证。验证集损失均值 0.217760 → 0.080678，重载最大差异为 0。

## 使用边界

适配器不含基座或求解器。D 方案在 schema020.py（本地材料未公开，原路径 `../../../scripts/schema020.py`） 定义分支，模型选字段，程序构造题面并验算。C 方案由模型选模板与参数。直接生成自由文本的表现另列。仅在限定题类内测评，不能据此认定输出已独立达到中考命题标准。

从项目根目录运行现有虚拟环境的 Python 并执行 `scripts/report020.py full` 可重建结果和核查本地记录。已保存的训练、评测与权重目录应保留，后续实验单独编号。
