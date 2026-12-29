# 使用与复现指南

## 先选择用途

|用途|需要准备|
|---|---|
|阅读历史实验|浏览 README 和 reports 即可|
|运行数学构造演示|Python 3.13，无额外依赖|
|复核数学求解器|Python、SymPy，部分脚本需本地冻结题单|
|复现模型训练|CUDA 环境、基座、训练集、起点适配器与冻结清单|
|重跑版本评测|对应权重、llama-server、题单和原始记录|

## 无模型演示

在仓库根目录运行。

```powershell
py -3.13 scripts/demo_public.py
```

程序用固定关系生成矩形题，输出 stem、solution、answer，并独立检查尺寸、面积与方程代入。末尾 PASS 表示该次构造通过检查。关系由人工指定，没有测量模型命题能力。可以阅读 scripts/co19_math.py，了解其他题类的构造方法。

## 训练环境

历史训练使用 Windows 和 NVIDIA CUDA。先建立独立环境。

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

安装与显卡驱动兼容的 CUDA 版 PyTorch，再安装 requirements.txt 中的其余依赖。requirements-lock.txt 保存原机安装快照，其中 PyTorch 为 2.9.1+cu128、Transformers 为 4.57.6。该快照未必适合其他系统或软件源，包含 +cu128 的版本需要对应 PyTorch 包索引。不能据此保证所有电脑都能训练。

原实验在 8GB 显存完成过 8B QLoRA。实际占用依赖序列长度、批量、优化器和其他进程。训练期间关闭其他占用显存的推理任务。LoRA 与推理量化文件是不同文件，不能直接用 Ollama 的量化包代替训练所需基座。

## 本地目录与材料

历史脚本通常从脚本所在目录定位项目根目录，但部分路径仍绑定原机。运行前检查脚本里的 ROOT、BASE、SERVER、ADAPTER、训练清单及文件哈希。

```text
models/base/             本地基座与分词器
models/adapters/         adapter_config.json、safetensors 与导出 GGUF
data/train/              已审核训练 JSONL
data/validation/         验证样本
data/co22/               v0.22 冻结题单、清单和计分
data/co23/               v0.23 开发及验收清单
experiments/             训练、重载、导出及推理原答
.qa/                     原机工具依赖与检查材料
```

这些目录没有随公开仓库附送。原始试卷需要使用者自行获得使用权，经过提取、纠错、人工审核、训练与验证划分后再生成 JSONL。脚本中的旧哈希只适用于原文件。新实验应生成自己的清单，保留旧报告的历史性质，不能为了让断言通过而删除检查。

## 理解一条训练样本

数据常使用 messages 列表，包含 system、user、assistant 三个角色。user 描述考点、条件和任务，assistant 保存审核后的目标回答。实际字段与损失掩码以版本脚本为准。命题任务、求解任务、核查任务和结构化选择任务的输出格式不同。

用同一个条件生成多个变体时，按题目来源或数学结构隔离训练与验收。只有改变题目表述不等于形成独立样本。没有解析的试卷不能自动视为带有可靠监督答案。

## 训练、重载与导出

以下是已有完整本地材料时的历史脚本调用方式。公开仓库单独运行会因缺少模型、样本或冻结清单而停止。

```powershell
.\.venv\Scripts\python.exe -B -u -X utf8 scripts/train022.py prepare T
.\.venv\Scripts\python.exe -B -u -X utf8 scripts/train022.py train T
.\.venv\Scripts\python.exe -B -u -X utf8 scripts/train022.py reload T
.\.venv\Scripts\python.exe -B -u -X utf8 scripts/train022.py export T
```

T 为连续文字指令，G 为分段指令。完整的历史调度入口为 scripts/run022.py，它还负责接口审查、起点对照和其他证据依赖。直接执行某个训练子命令之前，要先完成其代码要求的冻结与起点评测。已有输出会被用于一致性检查，重新实验应使用独立目录，不覆盖原始记录。

## v0.23 四组实验与离线复核

```powershell
.\.venv\Scripts\python.exe -B -u -X utf8 scripts/dev023.py
.\.venv\Scripts\python.exe -B -u -X utf8 scripts/test023.py
```

第一步在开发集选择菜单并冻结结果，第二步生成另行冻结的验收集，依次执行 G、P、T 三个历史权重。每个权重共享第一题原答，A/B/C/D 只改变第二题处理。不训练新权重。代码中的 weight 函数还要求对应训练、导出哈希记录存在。

已有完整本地记录时，可以离线重新计分。

```powershell
.\.venv\Scripts\python.exe -B -X utf8 scripts/report023.py
.\.venv\Scripts\python.exe -B -X utf8 scripts/audit023.py
.\.venv\Scripts\python.exe -B -X utf8 scripts/direct023.py seal
```

依次输出主计分与逐题记录、多样性与程序贡献复查、自由命题评分及归档核验。自由文本的 P/F 逐题判语属于人工审核输入，报告脚本本身不会自动完成所有数学判断。公开报告中的本地路径标记说明了缺少的证据。

## 可选 DeepSeek 辅助

现有实现使用 Windows 凭据管理器和指定中转。运行配置命令后按终端提示输入模型和密钥。

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts/deepseek_gateway.py setup
.\.venv\Scripts\python.exe -X utf8 scripts/deepseek_gateway.py check
.\.venv\Scripts\python.exe -X utf8 scripts/deepseek_gateway.py test
```

中转为 https://maas.qianwenaiapi.com/compatible-mode/v1，教师脚本中固定的历史模型 ID 为 deepseek-v4.1-flash-1214。平台可用性和路由需要实际验证。研究脚本可能校验固定接口及模型，改用其他配置应同步修改约束并重新记录实验设置。API 密钥不要写进代码、训练样本或报告。

## 常见阻塞

|现象|检查方法|
|---|---|
|缺少 JSON 或数据集|确认本地实验材料已经生成，公开仓库没有附送|
|哈希断言失败|检查文件版本、发布副本与原件差异，不跳过断言|
|找不到基座或适配器|核对脚本配置与本地目录，版本说明不是权重下载|
|显存不足|检查其他 GPU 进程、上下文及批量，并为参数变更建立新实验|
|凭据读取失败|使用保存配置时的 Windows 用户重新配置|
|同样脚本不产生新输出|检查是否命中缓存或已有冻结结果|

## 进一步研究

v0.24 计划先测试独立的可换法判断，再做两组 192 条样本、1 轮、24 步的控制实验。该方案尚未训练，参见 reports/v0.24训练方案.md。扩展年级或学科时，需要重新定义数据结构、正确性标准与独立验收题单。
