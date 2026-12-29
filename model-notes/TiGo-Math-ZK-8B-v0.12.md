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

# TiGo 8B v0.12

供本机中考数学专项实验使用的独立 LoRA 适配器。采用 NF4 量化基座，LoRA 秩 16，alpha 32，训练 q_proj 与 v_proj。使用 51 个训练母题派生的 368 个任务训练一轮，另留 9 个母题的 40 项任务验证。未使用 2026 年湖南卷。v0.10 与 v0.11 是协同实验编号。

本目录的 adapter_model.safetensors 供 PEFT 使用。TiGo-v0.12-f32.gguf 可按下列命令临时挂载到本机的 Qwen3-8B-Q4_K_M 上。不会改变 Ollama 原标签。在 TiGo 根目录运行，命令末尾可追加 --thinking。

~~~powershell
.\.venv\Scripts\python.exe -B -u -X utf8 scripts\generate_v010.py v012 --prompt "设计一道相似三角形计算题，给出完整题干、答案和证明。"
~~~

纯模型仍可能生成错误的二次函数、面积公式和推导。模型的原创程度与试题难度均未经外部评定，使用前必须核题。程序协同生成是另一项单独的实验。

[逐题评测](../reports/v0.12试训与对照.md) · 训练记录（本地材料未公开，原路径 `../../../experiments/hunan_v012/train.json`） · 训练数据清单（本地材料未公开，原路径 `../../../data/v012/manifest.json`）
