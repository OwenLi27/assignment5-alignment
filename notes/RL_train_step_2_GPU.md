```mermaid
sequenceDiagram
    autonumber
    participant CPU as CPU<br/>训练主程序
    participant G0 as GPU 0<br/>PyTorch 训练模型
    participant G1 as GPU 1<br/>vLLM 推理模型

    rect rgb(225, 238, 255)
        Note over CPU,G1: 阶段一：同步模型权重
        CPU->>G0: 请求同步权重
        G0->>G1: NCCL 传输模型参数 θₜ
        G1-->>CPU: 同步完成
        Note over G0,G1: 两个模型的权重均为 θₜ
    end

    rect rgb(225, 248, 232)
        Note over CPU,G1: 阶段二：生成 Rollouts
        CPU->>CPU: 采样 32 个 Prompts
        CPU->>G1: 发送 Prompts 和采样参数
        activate G1
        Note over G0: 等待生成结果
        G1->>G1: Prefill，构建 KV Cache
        loop 自回归生成，最多 512 tokens
            G1->>G1: Decode + Sampling
        end
        G1-->>CPU: 返回 256 个 Responses
        deactivate G1
    end

    rect rgb(255, 244, 214)
        Note over CPU,G1: 阶段三：计算奖励和优势
        CPU->>CPU: compute_rollout_rewards
        CPU->>CPU: compute_group_normalized_rewards
        CPU->>CPU: tokenize_prompt_and_output
        CPU->>G0: Input IDs、Labels、Mask、Advantage
    end

    rect rgb(243, 230, 255)
        Note over CPU,G1: 阶段四：梯度计算与累积
        activate G0
        Note over G1: 等待下一轮采样
        G0->>G0: optimizer.zero_grad()
        loop 32 个 Micro-batches，每批 8 条回答
            G0->>G0: Forward，计算 Logits
            G0->>G0: get_response_log_probs
            G0->>G0: 计算 Token Entropy
            G0->>G0: compute_policy_gradient_loss
            G0->>G0: aggregate_loss_across_microbatch
            G0->>G0: Backward，累积梯度
        end
    end

    rect rgb(255, 228, 228)
        Note over CPU,G1: 阶段五：更新模型参数
        G0->>G0: Gradient Clipping
        G0->>G0: optimizer.step()
        Note over G0: 权重更新为 θₜ₊₁
        Note over G1: 权重仍为 θₜ
        G0-->>CPU: Loss、Entropy、Grad Norm
        deactivate G0
        CPU->>CPU: 记录训练指标
    end

    rect rgb(225, 238, 255)
        Note over CPU,G1: 下一轮 Rollout Step
        G0->>G1: 同步最新权重 θₜ₊₁
    end

```


