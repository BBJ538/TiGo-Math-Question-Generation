---
base_model: Qwen/Qwen3-1.7B
library_name: peft
language: zh
---

# TiGo-Math-ZK-v0.02

基于 Qwen3-1.7B 重新微调的本地文本命题适配器。使用 2020、2022、2023、2024 和 2025 年长沙数学试卷中整理的 101 题。2024、2025 年的 43 道训练题使用独立推导的参考解析，另外 58 道以原卷答案为基础整理。2026 年湖南卷未参与训练。

使用 NF4、LoRA r=16、alpha=32，微调 q_proj 与 v_proj。使用项目 scripts/round2.py ask 命令加载。用于研究和验证，生成内容可能存在复述、算错、多个选项成立和推理不完整等问题。

