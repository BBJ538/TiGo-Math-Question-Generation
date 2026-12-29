---
base_model: Qwen/Qwen3-1.7B
library_name: peft
pipeline_tag: text-generation
language:
- zh
tags:
- lora
- transformers
---

# TiGo-Math-ZK-v0.01

本地试验用的中文初中数学单题命题适配器。需搭配 Qwen/Qwen3-1.7B 的 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e 版本及其分词器。训练数据来自一套 2023 长沙中考数学解析卷的 18 道题。部分图形题已转换为文字条件，解析已整理。此版本不识别图片。

训练采用 NF4 双重量化，LoRA r=16、alpha=32，目标为 q_proj 和 v_proj，共更新 3,211,264 个参数。训练 3 轮，9 次优化器更新。推理用关闭思考模式的 Qwen3 对话模板。具体命令见项目根目录 README。

仅用于本地试训和模型比较。可能复述训练集、算错或给出矛盾答案。同卷 4 题留出不能测量跨年份泛化或原创率。未经独立核验的生成题不能直接用于考试。
