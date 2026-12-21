# 作业云端运行指南

## 第一章 · prompting_baselines

在单卡上运行自己的评测脚本，对 GSM8K 测试集比较三种提示词。实测平台是优云智算（CompShare），配置为 RTX 4090 24 GB × 1、Ubuntu 22.04 x86_64、50 GB 系统盘。下文沿用云端工作目录 `/root/autodl-tmp`。实例需有可用的 NVIDIA 驱动、Python 3.12（含 venv 和 pip）、Node.js 18+ 和 curl，并留出本机端口 18765、8000。[本章部署脚本](prompting_baselines/) · [作业评测入口](../cs336_alignment/prompting_baselines.py)

### 已部署的实例：直接重跑

在云端终端执行下行命令即可。它会复用已有环境和权重，覆盖上次生成的三个同名结果文件。要保留旧结果，先按本节末尾的步骤取回。

```bash
bash /root/autodl-tmp/run-first-baseline.sh
```

### 新实例：首次部署

**1. 在 Mac 的作业仓库根目录打包。** 打包脚本读取当前工作区的评测代码、提示词、依赖锁文件和 `data/gsm8k/test.jsonl`。在云端 JupyterLab 左栏打开 `/tmp`，上传命令输出的压缩包。[打包脚本](prompting_baselines/package.sh)

```bash
bash autodl/prompting_baselines/package.sh
```

**2. 在云端 JupyterLab 的 Terminal 解压、装依赖、缓存模型。** 下面以 `&&` 连接步骤，某一步失败就会停在该步。安装使用 `uv sync --locked --extra gpu --python 3.12`。[环境准备](prompting_baselines/prepare-autodl.sh) · [缓存模型](prompting_baselines/cache-model.sh)

```bash
mkdir -p /root/autodl-tmp &&
cd /root/autodl-tmp &&
tar -xzf /tmp/cs336-prompting-baselines.tar.gz &&
bash prepare-autodl.sh --install-only &&
bash cache-model.sh
```

上次长时间停在 `Starting to load model` 时，日志显示 Hugging Face 的权重下载反复超时、断线。成功的做法是先缓存模型：小文件从 Hugging Face 获取，两份权重从 ModelScope 分块并行下载，拼接后分别核对 SHA-256，再让 vLLM 离线加载。若下载中断，在同一实例重跑 `bash /root/autodl-tmp/cache-model.sh` 可复用已保存的分块。首次两份权重均就绪时会显示 `Both shards ready`。[分块下载脚本](prompting_baselines/fetch-olmo.mjs) · [模型文件清单](https://huggingface.co/allenai/OLMo-2-0425-1B/tree/main)

**3. 在云端开始评测。** 启动脚本先向端口 18765 发一次短生成请求。看到 `Smoke test complete` 表示这个检查通过。随后脚本在 GPU 0 上启动正式评测，直到打印 `Baseline process completed.`。[运行脚本](prompting_baselines/run-first-baseline.sh) · [GPU 0 启动脚本](prompting_baselines/.single-gpu-bin/vllm)

```bash
bash /root/autodl-tmp/run-first-baseline.sh
```

### 核对并取回结果

在云端运行以下命令。上次跑通时，三个文件各有 **1319 行**，每行对应一道测试题。在 JupyterLab 左栏打开 `/root/autodl-tmp/cs336-baseline/`，右键这三个 JSONL 文件，选择 **Download** 即可取回 Mac。

```bash
cd /root/autodl-tmp/cs336-baseline
wc -l question_only_results.jsonl r1_zero_results.jsonl r1_zero_three_shot_results.jsonl
```
