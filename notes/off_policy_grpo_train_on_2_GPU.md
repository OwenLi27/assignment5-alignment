# 双 GPU 上的 off-policy GRPO 训练

CS336 Assignment 5 §6.4 · [主训练循环](../cs336_alignment/grpo_standard_training_loop.py) · [对照 on-policy 流程](on_policy_grpo_train_on_2_GPU.md)

一次 rollout step生成 256 条回答，分成 32 个互不重叠的训练批次。**每条回答只训练一次，但后面的批次来自更新前的策略。** 下面用 θ₀ 表示本轮采样时的参数，θₖ 表示本轮第 k 次更新后的参数。

```mermaid
sequenceDiagram
    autonumber
    box rgba(128,128,128,0.06) 训练进程
        participant CPU as CPU<br/>主程序
        participant G0 as GPU 0<br/>策略模型
    end
    box rgba(128,128,128,0.06) vLLM 进程
        participant G1 as GPU 1<br/>vLLM
    end

    rect rgba(66, 133, 244, 0.12)
        Note over CPU,G1: 阶段一 · 同步采样权重
        CPU->>G1: /pause
        par HTTP
            CPU->>G1: /update_weights 参数名和形状
        and NCCL
            G0->>G1: 传输 θ₀
        end
        G1-->>CPU: 同步完成
        CPU->>G1: /reset_prefix_cache
        CPU->>G1: /resume
        Note over G0,G1: 两卡均持有 θ₀
    end

    rect rgba(52, 168, 83, 0.12)
        Note over CPU,G1: 阶段二 · 生成一批 rollout
        CPU->>G1: 32 个 prompt，每题采样 8 条
        activate G1
        Note over G0: 等待采样
        G1->>G1: Prefill 和自回归解码
        G1-->>CPU: 256 条回答，同题回答相邻
        deactivate G1
        CPU->>CPU: 对齐题目、回答和标准答案，按完整组分批
    end

    rect rgba(251, 188, 5, 0.15)
        Note over CPU,G0: 阶段三 · 更新前固定所有旧策略概率
        Note over G1: 保持 θ₀，等待下一轮同步
        opt noclip、grpo 或 gspo
            CPU->>G0: policy.eval()，关闭梯度记录
            loop 32 个批次，每批 8 条
                CPU->>G0: 按本批长度补齐的 input_ids 和 labels
                G0->>G0: 用 θ₀ 前向计算，缓存目标 token 的 old_log_probs
            end
            CPU->>G0: 恢复训练模式
        end
    end

    rect rgba(161, 66, 244, 0.12)
        Note over CPU,G0: 阶段四 · 依次调用 32 次 grpo_train_step
        loop k 从 1 到 32
            CPU->>CPU: 取第 k 组，计算奖励和组内优势
            CPU->>G0: 输入、掩码、优势及对应的旧概率（如有）
            G0->>G0: 用 θₖ₋₁ 计算当前 log p 和熵
            alt none
                G0->>G0: 使用优势加权的 log p
            else noclip 或 grpo
                G0->>G0: 逐 token 求概率比，仅 grpo 裁剪
            else gspo
                G0->>G0: 按回答计算概率比的几何平均并裁剪
            end
            G0->>G0: 聚合损失，反向传播，裁剪梯度
            G0->>G0: optimizer.step() 得到 θₖ，清空梯度
            G0-->>CPU: 返回损失和本次更新的指标
            CPU->>CPU: 记录 optimizer_step 和 update/* 指标
        end
        Note over G0,G1: GPU 0 已更新到 θ₃₂，GPU 1 仍为 θ₀
    end

    CPU->>CPU: 汇总本轮 train/* 指标，释放旧概率缓存
    Note over CPU,G1: 下一轮先同步 θ₃₂，再评估或采样
```

## 32 次梯度累积和 32 次更新有什么区别？

| 参数或操作 | On-policy | Off-policy（32×） |
| --- | ---: | ---: |
| 每轮采样回答数 | 256 | 256 |
| 每题回答数 | 8 | 8 |
| 每次参数更新使用的回答数 | 256 | 8 |
| 每次更新的梯度累积次数 | 32 | 1 |
| 每个 microbatch 的回答数上限 | 8 | 8 |
| 每轮 optimizer.step() 次数 | 1 | 32 |

第 1 批用 θ₀ 训练，概率比通常接近 1。第 2 批用 θ₁ 训练，但回答仍由 θ₀ 生成。到第 32 批，分子来自 θ₃₁，分母仍来自 θ₀。如果每次更新后才重新计算下一批的旧概率，分母也会跟着更新，无法反映策略偏移。

图中省略了验证和零优势过滤。没有有效优势时，训练代码跳过该批的模型前向和反向，仍以零梯度执行优化器步骤。旧概率由 GPU 0 按生成文本重新分词后计算，和训练标签保持一致。

## 运行示例

在作业根目录的双卡环境中运行以下命令。默认使用标准 GRPO 优势和 r1_zero 模板。

```bash
uv run --extra gpu python -m cs336_alignment.grpo_standard_training_loop \
  --rollout_batch_size 256 --group_size 8 --train_batch_size 8 \
  --gradient_accumulation_steps 1 --importance_reweighting_method grpo \
  --seed 336
```

| 实验 | --importance_reweighting_method | 默认裁剪范围 ε |
| --- | --- | --- |
| offpolicy_naive | none | 不裁剪，跳过旧概率缓存 |
| offpolicy_noclip | noclip | 不裁剪 |
| offpolicy_clip | grpo | 0.2 |
| offpolicy_gspo | gspo | 0.0003 |

保留 `--train_batch_size 8`，仅切换加权方法即可比较四种实验。省略训练批大小、梯度累积次数和加权方法时使用原来的 on-policy 默认值。

## 如何读日志

- `rollout_step` 从 0 开始。第 0 轮的 `optimizer_step` 从 1 到 32。验证按 rollout 间隔执行。
- `update/*` 记录单次参数更新，`train/*` 汇总一轮 rollout。比较不同运行时，注意每轮生成的回答数与更新次数。
- `clip_fraction` 统计裁剪分支严格改变目标的比例。GRPO 按有效回答 token 计数，GSPO 按回答计数。分母 `clip_count_total` 排除零优势过滤掉的样本。汇总使用总裁剪数除以总分母，无有效样本时省略该指标。
