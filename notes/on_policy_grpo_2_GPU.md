# 单个 on-policy GRPO rollout step 的双卡流程

一个 inference step 接着一个 train step。推理采样用的策略就是正在被更新的策略。下图描述训练最外层循环的一次迭代。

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
        Note over CPU,G1: 阶段一：同步权重 (sync_policy_weights)
        CPU->>G1: /pause
        par HTTP
            CPU->>G1: /update_weights (参数名、形状)
        and NCCL
            G0->>G1: 参数 θₜ
        end
        G1-->>CPU: 完成
        CPU->>G1: /reset_prefix_cache (清旧 KV 缓存)
        CPU->>G1: /resume
        Note over G0,G1: 均为 θₜ
    end

    rect rgba(52, 168, 83, 0.12)
        Note over CPU,G1: 阶段二：生成 (generate_completions)
        CPU->>CPU: 取 n_prompts_per_rollout_batch = 32 题，套模板
        CPU->>G1: 32 个 prompt + 采样参数
        activate G1
        Note over G0: 空闲
        G1->>G1: Prefill
        loop 至停止串或 512 token
            G1->>G1: Decode + 采样
        end
        G1-->>CPU: 每题 group_size = 8 条回答<br/>共 rollout_batch_size = 32 × 8 = 256 条
        deactivate G1
        CPU->>CPU: prompt、标准答案各重复 8 次
        Note over CPU: 同题 8 条须相邻
    end

    rect rgba(128, 128, 128, 0.10)
        Note over CPU,G0: grpo_train_step (阶段三至五)
        rect rgba(251, 188, 5, 0.15)
            Note over CPU,G0: 阶段三：准备数据
            CPU->>G0: tokenize_prompt_and_output → ids, labels, mask
            CPU->>CPU: compute_rollout_rewards → r
            CPU->>G0: compute_group_normalized_rewards → A
        end
        rect rgba(161, 66, 244, 0.12)
            Note over CPU,G0: 阶段四：梯度累积，按 micro-batch 释放激活值以节省显存
            activate G0
            Note over G1: 空闲
            G0->>G0: zero_grad()
            Note over G0: microbatch_size = 256 ÷ 32 = 8
            loop gradient_accumulation_steps = 32 个 microbatch
                G0->>G0: get_response_log_probs → log p, entropy
                G0->>G0: compute_policy_gradient_loss → −A·log p
                G0->>G0: aggregate_loss_across_microbatch → loss
                G0->>G0: ÷ 32 后 backward
            end
        end
        rect rgba(234, 67, 53, 0.12)
            Note over CPU,G0: 阶段五：更新参数
            G0->>G0: clip_grad_norm_
            G0->>G0: step(), zero_grad()
            Note over G0: 变为 θₜ₊₁
            Note over G1: 仍为 θₜ
            G0-->>CPU: loss, metadata
            deactivate G0
        end
    end

    CPU->>CPU: 记录指标
    Note over CPU,G1: 回到阶段一
```

**要点**

- `rollout_batch_size` = `n_prompts_per_rollout_batch` × `group_size`，即 $32\times8=256$。`microbatch_size` = `train_batch_size` ÷ `gradient_accumulation_steps`，即 $256\div32=8$。这里 on-policy 配置中 `train_batch_size` = `rollout_batch_size`。32 和 8 各出现两次，数值巧合，含义不同。
- 主程序和策略模型同属训练进程（GPU 0），vLLM 是独立进程（GPU 1）。控制走 HTTP，参数走 NCCL。
- 两卡交替工作，一张忙时另一张空闲。
- 阶段五后 GPU 0 为 $\theta_{t+1}$，GPU 1 仍为 $\theta_t$，下次同步才一致。
- 灰框是 `grpo_train_step`，其余是外层循环。图中省略评估。
