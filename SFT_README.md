# 中文 Poker SFT + SwanLab

训练入口为 `sft.py`。它使用 `WikiLLM/Weight` 作为预训练权重，对
`SFT_data/preflop_60k_train_sft_zh.jsonl` 做全参数监督微调，并只在 assistant
答案 token 上计算 loss。

## 1. 重建 GPU 环境（PowerShell）

项目原来的 `venv` 已指向一个不存在的 Python，可新建独立的 `.venv`：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements-sft.txt
```

确认 CUDA 可用：

```powershell
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

输出中的第二项必须是 `True`。

## 2. 先校验数据

```powershell
.\.venv\Scripts\python.exe sft.py --validate-only --swanlab-mode disabled
```

该命令不会训练，会报告样本数、token 长度及第一条样本实际参与监督的文本。

## 3. 配置 SwanLab

云端看板先登录一次：

```powershell
.\.venv\Scripts\swanlab.exe login
```

也可以用环境变量，避免把 API Key 写进代码或提交到 Git：

```powershell
$env:SWANLAB_API_KEY="你的 API Key"
```

不希望上传云端时，把训练命令中的模式改为 `local` 或 `offline`。本地模式默认
使用 `http://127.0.0.1:5092`；离线实验之后可用 `swanlab sync` 同步。

## 4. 开始全量 SFT

```powershell
.\.venv\Scripts\python.exe sft.py --swanlab-mode online
```

RTX 4060 8GB 的默认配置是：序列长度 256、单卡 batch 2、梯度累计 16，等效
batch size 32，训练 3 个 epoch。SwanLab 中会记录 train/eval loss、学习率、
已处理 token 数、训练速度和硬件指标；训练前也会先记录一次基线 eval loss。
最优 checkpoint 会按 `eval_loss` 自动载入，最终模型保存到
`PokerSFT/final`。

常用调整：

```powershell
# 快速冒烟测试
.\.venv\Scripts\python.exe sft.py --max-train-samples 64 --max-eval-samples 32 --epochs 1 --eval-steps 10 --save-steps 10 --swanlab-mode offline

# 从 PokerSFT 中最新 checkpoint 自动续训
.\.venv\Scripts\python.exe sft.py --resume-from-checkpoint --swanlab-mode online

# 若显存溢出，进一步降低单卡 batch（等效 batch 仍为 32）
.\.venv\Scripts\python.exe sft.py --train-batch-size 1 --gradient-accumulation-steps 32 --swanlab-mode online
```

不要删除 `PokerSFT/checkpoint-*`，否则无法断点续训。SwanLab 凭据不应写入脚本
或数据文件。
