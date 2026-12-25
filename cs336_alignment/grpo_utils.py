"""GRPO 训练工具。B 表示回答条数，T 表示右侧补齐并错位对齐后的序列长度。"""

from collections.abc import Callable
from typing import Literal

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase


def tokenize_prompt_and_output(
    prompt_strs: list[str],
    output_strs: list[str],
    tokenizer: PreTrainedTokenizerBase,
) -> dict[str, torch.Tensor]:
    """将每对 prompt 和回答拼接成一条序列，返回形状均为 (B, T) 的三个张量。

    每个 prompt 至少包含一个 token。response_mask 与 labels 对齐，
    只有当前位置的预测目标属于回答时，掩码才为 True。
    """
    prompt_encodings = tokenizer(
        prompt_strs, padding=False, truncation=False, add_special_tokens=False
    )
    output_encodings = tokenizer(
        output_strs, padding=False, truncation=False, add_special_tokens=False
    )
    tensors = []
    response_masks = []
    if len(prompt_encodings["input_ids"]) != len(output_encodings["input_ids"]):
        raise ValueError("prompt_strs and output_strs must have the same length.")
    if (
        len(prompt_encodings["input_ids"]) == 0
        or len(output_encodings["input_ids"]) == 0
    ):
        raise ValueError("prompt_strs and output_strs must not be empty.")
    for prompt_encoding, output_encoding in zip(
        prompt_encodings["input_ids"], output_encodings["input_ids"]
    ):
        tensors.append(
            torch.tensor(prompt_encoding + output_encoding, dtype=torch.long)
        )
        prompt_len = len(prompt_encoding)
        output_len = len(output_encoding)
        # 例如 [P1, P2, R1, R2] 的标签为 [P2, R1, R2]，掩码为 [0, 1, 1]。
        # 最后一个 prompt token 负责预测 R1，所以只跳过 prompt_len - 1 个位置。
        response_mask = torch.cat(
            [
                torch.zeros(prompt_len - 1, dtype=torch.bool),
                torch.ones(output_len, dtype=torch.bool),
            ]
        )
        response_masks.append(response_mask)
    # 拼接后再右侧补齐，避免在 prompt 和回答之间插入 padding。
    sequences = torch.nn.utils.rnn.pad_sequence(
        tensors,
        batch_first=True,
        padding_value=tokenizer.pad_token_id,
        padding_side="right",
    )
    input_ids = sequences[:, :-1]
    labels = sequences[:, 1:]
    return {
        "input_ids": input_ids,
        "labels": labels,
        "response_mask": torch.nn.utils.rnn.pad_sequence(
            response_masks, batch_first=True, padding_value=0, padding_side="right"
        ),
    }


def get_response_log_probs(
    model: PreTrainedModel,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    return_token_entropy: bool = False,
) -> dict[str, torch.Tensor]:
    """返回每个目标 token 的对数概率，可选返回各位置的预测分布熵，形状均为 (B, T)。

    labels 已经和输入错开一位。对数概率保留梯度，熵仅用于日志。
    """
    logits = model(input_ids=input_ids).logits
    log_probs = torch.nn.functional.log_softmax(logits, dim=-1)
    # 沿词表维选出实际目标的 log p，形状从 (B, T, V) 变为 (B, T)。
    labels_log_probs = log_probs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    if return_token_entropy:
        # 只统计日志。分块计算，避免同时为整个 (B, T, V) 张量创建多份 FP32 副本。
        with torch.no_grad():
            chunks = log_probs.flatten(0, 1).split(256)
            token_entropy = torch.cat(
                [-(chunk.float().exp() * chunk.float()).sum(-1) for chunk in chunks]
            ).view_as(labels)
        return {"log_probs": labels_log_probs, "token_entropy": token_entropy}
    else:
        return {"log_probs": labels_log_probs}


def compute_rollout_rewards(
    reward_fn: Callable[[str, str], dict[str, float]],
    rollout_responses: list[str],
    repeated_ground_truths: list[str],
) -> tuple[torch.Tensor, dict[str, float]]:
    """按输入顺序为每条回答评分，返回形状为 (B,) 的奖励及整批奖励均值。

    回答与参考答案须一一对应，保留顺序以便后续按 prompt 分组。
    """
    raw_rewards = []
    for rollout_response, ground_truth in zip(
        rollout_responses, repeated_ground_truths
    ):
        raw_rewards.append(reward_fn(rollout_response, ground_truth))
    mean_total_reward = sum([reward["reward"] for reward in raw_rewards]) / len(
        raw_rewards
    )
    mean_format_reward = sum([reward["format_reward"] for reward in raw_rewards]) / len(
        raw_rewards
    )
    return torch.tensor(
        [reward["reward"] for reward in raw_rewards], dtype=torch.float32
    ), {
        "mean_total_reward": mean_total_reward,
        "mean_format_reward": mean_format_reward,
    }


def compute_group_normalized_rewards(
    raw_rewards: torch.Tensor,
    group_size: int,
    baseline: Literal["mean", "none"] = "mean",
    advantage_eps: float = 1e-6,
    advantage_normalizer: Literal["std", "none", "mean"] = "std",
) -> tuple[torch.Tensor, dict[str, float]]:
    """在同一 prompt 的回答间比较奖励，返回原始样本顺序下的优势值和组级统计。

    同一 prompt 的 group_size 条回答必须连续排列。RFT 不减基线，
    Dr. GRPO 不除以组标准差，MaxRL 使用组均值作为分母。
    """
    if group_size <= 0 or not raw_rewards.numel() or raw_rewards.numel() % group_size:
        raise ValueError("group_size must be positive and divide the nonempty batch.")
    if group_size < 2 and (baseline == "mean" or advantage_normalizer == "std"):
        raise ValueError("A mean baseline or sample std requires group_size >= 2.")
    if advantage_normalizer != "none" and advantage_eps <= 0:
        raise ValueError("advantage_eps must be positive.")
    raw_rewards = raw_rewards.reshape(-1, group_size)
    # RFT 可单条成组，此时组内离散度记为 0，避免无定义的样本标准差。
    raw_rewards_std = raw_rewards.std(
        dim=1, keepdim=True, correction=int(group_size > 1)
    )
    group_mean = raw_rewards.mean(dim=1, keepdim=True)
    if baseline == "mean":
        baseline_rewards = group_mean
    elif baseline == "none":
        baseline_rewards = torch.zeros_like(group_mean)
    else:
        raise NotImplementedError(f"baseline {baseline} is not supported")

    if advantage_normalizer == "std":
        advantage_normalizer_value = raw_rewards_std + advantage_eps
    elif advantage_normalizer == "none":
        advantage_normalizer_value = torch.ones_like(group_mean)
    elif advantage_normalizer == "mean":
        advantage_normalizer_value = group_mean + advantage_eps
    else:
        raise NotImplementedError(
            f"advantage_normalizer {advantage_normalizer} is not supported"
        )

    mean_group_std = raw_rewards_std.mean().item()
    zero_std_fraction = (raw_rewards_std == 0).float().mean().item()
    all_correct_fraction = torch.all(raw_rewards == 1, dim=1).float().mean().item()
    all_wrong_fraction = torch.all(raw_rewards == 0, dim=1).float().mean().item()
    advantages = (
        (raw_rewards - baseline_rewards) / advantage_normalizer_value
    ).flatten()
    advantage_abs_mean = advantages.abs().mean().item()
    return advantages, {
        "mean_group_std": mean_group_std,
        "zero_std_fraction": zero_std_fraction,
        "all_correct_fraction": all_correct_fraction,
        "all_wrong_fraction": all_wrong_fraction,
        "advantage_abs_mean": advantage_abs_mean,
    }


def compute_policy_gradient_loss(
    raw_rewards_or_advantages: torch.Tensor,
    policy_log_probs: torch.Tensor,
    importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] = "none",
    old_log_probs: torch.Tensor | None = None,
    cliprange: float | None = None,
    response_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """计算形状为 (B, T) 的逐 token 损失和已脱离计算图的日志均值。

    当前仅支持 on-policy。此处的 response_mask 只限定日志统计范围，
    训练损失的掩码和归一化统一由 aggregate_loss_across_microbatch 处理。
    """
    if importance_reweighting_method != "none":
        raise NotImplementedError(
            f"importance_reweighting_method {importance_reweighting_method} not implemented."
        )
    # 每条回答共享一个优势值。负号使梯度下降提高正优势回答中目标 token 的概率。
    per_token_policy_gradient_loss = (
        -policy_log_probs * raw_rewards_or_advantages.reshape(-1, 1)
    )
    if response_mask is not None:
        mean_policy_log_prob = (
            (policy_log_probs * response_mask).sum() / response_mask.sum()
        ).detach()
        mean_abs_policy_loss = (
            (per_token_policy_gradient_loss.abs() * response_mask).sum()
            / response_mask.sum()
        ).detach()
    else:
        mean_policy_log_prob = policy_log_probs.mean().detach()
        mean_abs_policy_loss = per_token_policy_gradient_loss.abs().mean().detach()
    return per_token_policy_gradient_loss, {
        "mean_policy_log_prob": mean_policy_log_prob,
        "mean_abs_policy_loss": mean_abs_policy_loss,
    }


def aggregate_loss_across_microbatch(
    per_token_policy_gradient_loss: torch.Tensor,
    mask: torch.Tensor | None = None,
    loss_normalization: Literal["sequence", "constant"] = "sequence",
    normalization_constant: int | None = None,
) -> torch.Tensor:
    """将一个 microbatch 的逐 token 损失聚合为可反向传播的标量。

    sequence 先在每条回答内取平均，再对回答取平均，每条回答须有有效 token。
    constant 将有效位置的损失之和除以整批共用的非零常数。
    mask 为 None 时，所有位置均参与计算。
    """
    if mask is not None:
        masked_per_token_loss = per_token_policy_gradient_loss * mask
    else:
        masked_per_token_loss = per_token_policy_gradient_loss
    if loss_normalization == "sequence":
        response_lengths = (
            mask.sum(dim=1)
            if mask is not None
            else per_token_policy_gradient_loss.size(-1)
        )
        mean_policy_loss = (masked_per_token_loss.sum(dim=1) / response_lengths).mean()
    elif loss_normalization == "constant":
        if normalization_constant is None:
            raise ValueError(
                "normalization_constant must be provided when loss_normalization is 'constant'."
            )
        if normalization_constant <= 0:
            raise ValueError("normalization_constant must be positive.")
        mean_policy_loss = masked_per_token_loss.sum() / normalization_constant
    else:
        raise ValueError(f"loss_normalization {loss_normalization} not implemented.")
    return mean_policy_loss


def grpo_train_step(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    optimizer: torch.optim.Optimizer,
    gradient_accumulation_steps: int,
    max_grad_norm: float | None,
    reward_fn: Callable[[str, str], dict[str, float]],
    repeated_prompts: list[str],
    rollout_responses: list[str],
    repeated_ground_truths: list[str],
    group_size: int,
    # 组内奖励归一化
    baseline: Literal["mean", "none"] = "mean",
    advantage_eps: float = 1e-6,
    advantage_normalizer: Literal["std", "none", "mean"] = "std",
    # 重要性加权与概率比裁剪
    importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] = "none",
    old_log_probs: torch.Tensor | None = None,
    cliprange: float | None = None,
    # 损失归一化
    loss_normalization: Literal["sequence", "constant"] = "sequence",
    normalization_constant: int | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor | float]]:
    """使用一批已生成的回答执行一次参数更新，返回整批损失和日志指标。
    group_size 决定同一问题的哪些回答一起计算优势。gradient_accumulation_steps
    决定 microbatch 容量，两者都须整除回答总数。跳过零优势回答后，末批可能更小。
    token 指标仅统计实际送入模型的回答，整批无信号时省略这些指标。
    返回的损失仅用于日志，梯度已在函数内完成累积，参数更新后清空。
    """
    if importance_reweighting_method != "none":
        raise NotImplementedError("Only on-policy training is supported.")
    if loss_normalization not in ("sequence", "constant"):
        raise ValueError(f"Unsupported loss normalization: {loss_normalization}")
    if loss_normalization == "constant" and (normalization_constant or 0) <= 0:
        raise ValueError(
            "constant normalization requires a positive normalization_constant."
        )
    batch_size = len(repeated_prompts)
    if (
        not batch_size
        or batch_size != len(rollout_responses)
        or batch_size != len(repeated_ground_truths)
    ):
        raise ValueError(
            "Prompts, responses and ground truths must have the same nonzero length."
        )
    if gradient_accumulation_steps <= 0 or batch_size % gradient_accumulation_steps:
        raise ValueError(
            "gradient_accumulation_steps must be positive and divide the batch size."
        )
    if group_size <= 0 or batch_size % group_size:
        raise ValueError("group_size must be positive and divide the batch size.")
    microbatch_size = batch_size // gradient_accumulation_steps

    device = next(model.parameters()).device
    tokenized_data = tokenize_prompt_and_output(
        repeated_prompts, rollout_responses, tokenizer
    )
    input_ids = tokenized_data["input_ids"].to(device)
    labels = tokenized_data["labels"].to(device)
    if not tokenized_data["response_mask"].any(dim=1).all():
        raise ValueError("Each response must contain at least one target token.")
    response_mask = tokenized_data["response_mask"].to(device)
    if old_log_probs is not None:
        old_log_probs = old_log_probs.detach().to(device)

    # 同一组回答可能跨越多个 microbatch，先在完整组内计算advantage。
    raw_rewards, reward_stats = compute_rollout_rewards(
        reward_fn, rollout_responses, repeated_ground_truths
    )
    advantages, advantage_stats = compute_group_normalized_rewards(
        raw_rewards, group_size, baseline, advantage_eps, advantage_normalizer
    )
    # 先在 CPU 过滤零优势回答，保留原始批大小作为归一化分母。
    trained_indices = torch.nonzero(advantages).flatten()
    trained_mask = tokenized_data["response_mask"][trained_indices]
    trained_tokens = trained_mask.sum().item()
    # 在 CPU 上按过滤后的顺序定位最后一个回答 token，避免逐批同步 GPU。
    # mask 前面还有 prompt，不能用回答 token 数直接当序列宽度。
    lengths = trained_mask.size(1) - trained_mask.long().flip(1).argmax(dim=1)
    advantages = advantages.to(device)
    trained_indices = trained_indices.to(device)

    loss = torch.zeros((), device=device)
    stat_sums: dict[str, torch.Tensor] = {}
    optimizer.zero_grad(set_to_none=True)
    for start in range(0, len(trained_indices), microbatch_size):
        mb = trained_indices[start : start + microbatch_size]
        width = int(lengths[start : start + microbatch_size].max())
        mask = response_mask[mb, :width]
        outputs = get_response_log_probs(
            model, input_ids[mb, :width], labels[mb, :width], return_token_entropy=True
        )
        policy_log_probs = outputs["log_probs"]
        entropy_sum = (outputs.pop("token_entropy").detach().float() * mask).sum()
        per_token_loss, loss_stats = compute_policy_gradient_loss(
            advantages[mb],
            policy_log_probs,
            importance_reweighting_method,
            old_log_probs[mb, :width] if old_log_probs is not None else None,
            cliprange,
            mask,
        )
        microbatch_loss = aggregate_loss_across_microbatch(
            per_token_loss, mask, loss_normalization, normalization_constant
        )
        # sequence 的分母包括被跳过的回答。constant 已经使用整批的固定分母。
        if loss_normalization == "sequence":
            microbatch_loss = microbatch_loss * len(mb) / batch_size
        # 日志只累加数值。每批立即反向传播，让本批保存的激活可被释放。
        loss += microbatch_loss.detach()
        microbatch_loss.backward()

        # 各批有效 token 数可能不同。先从均值还原总和，循环结束后再算整批均值。
        token_count = mask.sum()
        if "token_entropy" not in stat_sums:
            stat_sums["token_entropy"] = torch.zeros((), device=device)
        stat_sums["token_entropy"] += entropy_sum
        for name, value in loss_stats.items():
            weighted = value.detach().float() * token_count
            if name not in stat_sums:
                stat_sums[name] = weighted
            else:
                stat_sums[name] += weighted

    if len(trained_indices) == 0:
        # 零梯度仍推进 AdamW 动量，grad=None 则直接跳过参数。
        for param in model.parameters():
            if param.requires_grad:
                param.grad = torch.zeros_like(param)

    # 对整批累积梯度只裁剪一次。clip_grad_norm_ 返回裁剪前的范数。
    if max_grad_norm is not None:
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_grad_norm, error_if_nonfinite=True
        )
    else:
        grad_norm = torch.nn.utils.get_total_norm(
            [p.grad for p in model.parameters() if p.grad is not None]
        )
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    metadata = {
        **reward_stats,
        **advantage_stats,
        "nonzero_advantage_fraction": len(trained_indices) / batch_size,
        **{name: total / trained_tokens for name, total in stat_sums.items()},
        "grad_norm": grad_norm.detach(),
    }
    return loss, metadata
