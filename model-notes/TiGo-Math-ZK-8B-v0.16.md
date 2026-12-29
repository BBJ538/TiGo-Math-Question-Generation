---
base_model: E:\gpt space\TiGo\models\base\Qwen3-8B-bnb-4bit
library_name: peft
pipeline_tag: text-generation
tags:
- base_model:adapter:E:\gpt space\TiGo\models\base\Qwen3-8B-bnb-4bit
- lora
- transformers
---

# TiGo-Math-ZK-8B-v0.16

中考数学命题、解答与核查实验。使用 Qwen3-8B 的 4 位基座完成 QLoRA 微调。目录中两种格式均为增量权重，加载时需要匹配的基座。

- PEFT 适配器（本地材料未公开，原路径 `adapter_model.safetensors`） 配合 配置（本地材料未公开，原路径 `adapter_config.json`） 使用。
- GGUF 适配器（本地材料未公开，原路径 `TiGo-v0.16-f32.gguf`） 用于本项目 Qwen3-8B-Q4_K_M 的同题测试。
- 96 道母题共 368 条任务，验证集 40 条。与 v0.15 使用相同数据，仅为 48 条题干任务提高结束标记权重。
- 主测试 12/48，补测 2/8，新增题干专项 4/8。仍可能多写、漏问、重复、生成无解题或错误等式，使用前需复算和审题。

[六版对照](../reports/v0.16试训与对照.md) · 复核依据（本地材料未公开，原路径 `../reports/v0.16逐题复核.md`） · [项目与运行方法](../README.md)
