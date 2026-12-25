# CS336 §4.3 标准 on-policy GRPO

使用 OLMo-2-0425-1B、GSM8K 和零样本 `r1_zero`。以下命令在同一台 Linux x86_64 双 GPU 主机上执行，需要 uv、Python 3.12、支持 BF16 的 GPU、可用的 NCCL 和模型下载权限。GPU 0 训练，GPU 1 运行 vLLM。先确认两张卡都空闲且本地端口 8000 可用。默认参数来自 handout 第 24–25 页，未在实际云卡上验证显存。

## 1. 准备环境

上传 cs336-grpo.tar.gz 后，在持久化磁盘的空目录解压。若使用 Git 工作区，直接从仓库根目录执行环境安装。

```bash
tar -xzf cs336-grpo.tar.gz
nvidia-smi
uv sync --frozen --extra gpu --python 3.12 --no-install-package flash-attn
source .venv/bin/activate
python -m cs336_alignment.grpo_standard_training_loop --check_only
```

默认训练使用 PyTorch SDPA，安装时跳过单独的 flash-attn 轮子，避免依赖 GitHub 下载。使用上述安装命令后直接运行虚拟环境的 python。

预检只读数据、模板和配置，不加载模型或测试 GPU。期望看到 6400 条训练题、1024 条验证题，每步 32 题 × 8 个回答，分成 32 个 micro-batch。下文关闭 W&B 上传，保留本地日志。要在线记录时先登录 W&B，再把 disabled 改为 online。若已下载完整权重，可以给所有命令统一加上 `--model_id /绝对路径/模型目录`。

## 2. 先验证双卡，再做 50 步实验

```bash
python -m cs336_alignment.grpo_standard_training_loop --wandb_mode disabled \
  --num_rollout_steps 1 --n_val_examples 8 --val_subset_path outputs/grpo/smoke-val.jsonl \
  --rollout_batch_size 16 --group_size 8 --gradient_accumulation_steps 8 \
  --sampling_max_tokens 64 --output_dir outputs/grpo/smoke
```

这一步仅验证服务启动、同步、采样、反传、日志写入和结束清理。8 题和短回答不能用来判断准确率。再单独启动正式长度的试跑。

```bash
python -m cs336_alignment.grpo_standard_training_loop --wandb_mode disabled \
  --num_rollout_steps 50 --seed 336 --output_dir outputs/grpo/pilot
```

检查 metrics.jsonl 中第 0、10、20、30、40、50 步的 eval/mean_total_reward 和格式奖励。对照 eval_generations/step_0000.jsonl 与 step_0050.jsonl 同一行，查看步骤、答案和格式的变化。初期总奖励可能接近 0。若持续全零，检查截断率、空回答率、组内奖励方差、梯度范数及回答是否包含结束标签。训练卡显存不足时，可将梯度累积次数增至 64 或 128，仍保持每步 256 条回答；这属于偏离默认设置，应记录并在各个种子间保持一致。

## 3. 四个种子的正式实验

确认试跑结果合理后再启动。每次从基础模型开始，默认每个种子 200 次更新，训练日志的步号从 0 到 199，验证从第 0 步到第 200 步。固定验证缓存由同一份测试集和独立种子生成，切换数据时请换一个缓存路径。脚本只保存指标和回答，没有断点恢复功能。

```bash
for seed in 336 337 338 339; do
  python -m cs336_alignment.grpo_standard_training_loop --wandb_mode disabled \
    --seed "$seed" --output_dir outputs/grpo/formal || break
done
```

每次启动都会打印独立目录。训练样本每 40 步记录一次，验证回答每 10 步全部保存。把四个完整运行目录复制回本地即可离线绘图。若同一个种子重跑过，显式指定四个目录，每个种子选一个完整运行。

```bash
uv run --no-project --with matplotlib python scripts/plot_grpo_standard.py outputs/grpo/formal/*/ --out outputs/grpo/plots
```

输出 8 张图，显示各次运行、均值与最小到最大范围。题目目标是四次最终验证准确率的均值至少 25%。结合真实曲线说明趋势和波动，挑选同一问题训练前后的回答。请在释放实例前取回整个输出目录和验证子集。

## 4. 双 RTX 5090 单机启动脚本

在仓库根目录激活已安装 GPU 依赖的虚拟环境。脚本默认使用当前环境或仓库的 `.venv`，可通过 `PYTHON` 指定解释器。模型可以用 `--model_id` 指向本地目录。按需分开执行以下命令。

```bash
scripts/launch_grpo_5090.sh smoke --check_only
scripts/launch_grpo_5090.sh smoke
scripts/launch_grpo_5090.sh pilot --variant dr_grpo
SEEDS="336 337 338 339" scripts/launch_grpo_5090.sh formal --variant grpo
```

脚本沿用单机双卡实验的 NCCL 共享内存配置、可扩展显存段和 vLLM 显存比例 0.65。它禁用 P2P、IB 并限定回环接口，仅适用于单机。默认关闭 W&B，日志位于 `outputs/grpo/<阶段>/`。正式实验默认依次运行四个种子，单次可用 `SEEDS=336`。

训练入口默认开启非重入式梯度检查点，可加 `--no-gradient_checkpointing` 关闭。过滤零优势回答后，每个 microbatch 只裁掉所有样本共有的右侧 padding。无信号的步骤没有训练熵观测，图中留空。短试跑可能跳过全部回答，确认 `train/nonzero_advantage_fraction` 大于零才能验证反向传播。
