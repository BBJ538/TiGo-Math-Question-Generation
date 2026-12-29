---
base_model: E:\gpt space\TiGo\models\base\Qwen3-8B-bnb-4bit
library_name: peft
pipeline_tag: text-generation
tags:
- base_model:adapter:E:\gpt space\TiGo\models\base\Qwen3-8B-bnb-4bit
- lora
- transformers
---

# TiGo-Math-ZK-8B-v0.18

用于研究反推命题、独立解答和纠错验算的实验版 LoRA。目录内是两种增量权重，运行时需匹配的 Qwen3-8B 基座。

- PEFT 权重（本地材料未公开，原路径 `adapter_model.safetensors`） 与配置（本地材料未公开，原路径 `adapter_config.json`）配套，训练基座为 unsloth/Qwen3-8B-bnb-4bit。
- GGUF 权重（本地材料未公开，原路径 `TiGo-v0.18-f32.gguf`） 用于项目中的 Qwen3-8B-Q4_K_M 普通模式推理。

主测 14/48，题干完整通过 3/8，反推与修正专项 0/8。模型可能算错、遗漏条件或在写题时改变数值，出题后需独立复核。

在项目根目录中，第一行试用，第二行校验，第三行根据已复核记录生成报告。三项均使用本地数据。

~~~powershell
.\.venv\Scripts\python.exe -B -u -X utf8 scripts\experiment_v018.py ask "只给题干。编一道正整数单价的两次购物问题，给出两笔数量和总额，求两种单价。"
.\.venv\Scripts\python.exe -B -u -X utf8 scripts\check_v018.py
.\.venv\Scripts\python.exe -B -u -X utf8 scripts\preview_v018.py
~~~

[八版对照](../reports/v0.18试训与对照.md) · [训练设计](../reports/v0.18训练设计.md) · 逐题复核（本地材料未公开，原路径 `../reports/v0.18逐题复核.md`）
