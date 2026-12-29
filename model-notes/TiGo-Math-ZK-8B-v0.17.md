---
base_model: E:\gpt space\TiGo\models\base\Qwen3-8B-bnb-4bit
library_name: peft
pipeline_tag: text-generation
tags:
- base_model:adapter:E:\gpt space\TiGo\models\base\Qwen3-8B-bnb-4bit
- lora
- transformers
---

# TiGo-Math-ZK-8B-v0.17

用于中考数学命题、辨错与解答的实验版 LoRA。两种文件都需要相匹配的基座。

- PEFT 权重（本地材料未公开，原路径 `adapter_model.safetensors`） 对应 配置文件（本地材料未公开，原路径 `adapter_config.json`），训练基座为 unsloth/Qwen3-8B-bnb-4bit。
- GGUF 权重（本地材料未公开，原路径 `TiGo-v0.17-f32.gguf`） 配合项目中的 Qwen3-8B-Q4_K_M 进行普通模式推理。

原 368 条任务与 144 条教师辅助任务训练 1 轮，验证集 40 条。主测 13/48，题干专项完整通过 6/8，新增测试 0/12。仍可能生成不可解的题目、错误推导和矛盾答案，输出需人工复算。

在项目根目录运行以下命令。第一行试用模型，之后三行分别核验实验、重建表格与复查文字重合。均使用本地文件。

~~~powershell
.\.venv\Scripts\python.exe -B -u -X utf8 scripts\experiment_v017.py ask "只写题干。编一道两种票价的应用题，求售出的票数，要求两种票数是不同的正整数。"
.\.venv\Scripts\python.exe -B -u -X utf8 scripts\check_v017.py
.\.venv\Scripts\python.exe -B -u -X utf8 scripts\preview_v017.py
.\.venv\Scripts\python.exe -B -u -X utf8 scripts\overlap_v017.py
~~~

[七版对照](../reports/v0.17试训与对照.md) · 复核依据（本地材料未公开，原路径 `../reports/v0.17逐题复核.md`） · [教师数据](../reports/v0.17教师数据审查.md) · 训练文件清单（本地材料未公开，原路径 `../../../data/v017/manifest.json`）
