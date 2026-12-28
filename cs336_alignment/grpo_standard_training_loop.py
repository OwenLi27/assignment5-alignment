"""GRPO on/off-policy 实验：GPU 0 训练策略模型，GPU 1 上的 vLLM 负责生成。

每个 rollout step 先把当前权重同步给 vLLM，采样 rollout_batch_size 条回答，
再按完整回答组切成训练批次，每批更新一次参数。每 eval_every 步在固定的验证子集上评估一次。

在仓库根目录运行，用 --seed 切换种子，--variant 选择 handout 5.4 的变体。默认使用标准 GRPO。
    uv run --extra gpu python -m cs336_alignment.grpo_standard_training_loop --seed 336
"""

import argparse
import json
import math
import os
import random
import shutil
import socket
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from cs336_alignment.drgrpo_grader import question_only_reward_fn, r1_zero_reward_fn
from cs336_alignment.grpo_utils import (
    get_response_log_probs,
    grpo_train_step,
    tokenize_prompt_and_output,
)
from cs336_alignment.prompting_baselines import load_test_data
from cs336_alignment.vllm_utils import VLLMCompletion, VLLMServer

PROMPT_DIR = Path(__file__).parent / "prompts"
SAMPLE_COLUMNS = [
    "rollout_step",
    "question",
    "response",
    "ground_truth",
    "reward",
    "format_reward",
    "finish_reason",
]


@dataclass(frozen=True)
class PromptSpec:
    """模板、奖励函数和停止串必须配套，否则回答格式与评分标准对不上。"""

    template_file: str
    reward_fn: Callable[[str, str], dict[str, float]]
    stop: tuple[str, ...] | None


PROMPT_SPECS = {
    "r1_zero": PromptSpec("r1_zero.prompt", r1_zero_reward_fn, ("</answer>",)),
    "r1_zero_three_shot": PromptSpec(
        "r1_zero_three_shot_gsm8k.prompt", r1_zero_reward_fn, ("</answer>",)
    ),
    # 答案写在 \boxed{} 里，没有结尾标记，回答靠 EOS 或 max_tokens 结束。
    "question_only": PromptSpec("question_only.prompt", question_only_reward_fn, None),
}


# handout 5.4，依次为 baseline、advantage_normalizer、loss_normalization。
VARIANTS = {
    "grpo": ("mean", "std", "sequence"),
    "grpo_constant": ("mean", "std", "constant"),
    "dr_grpo": ("mean", "none", "constant"),
    "rft": ("none", "none", "constant"),
    "maxrl": ("mean", "mean", "constant"),
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="GRPO on/off-policy experiments")
    # 模型与数据
    p.add_argument(
        "--check_only",
        action="store_true",
        help="只核对数据、模板和配置，不启动模型或写文件",
    )
    p.add_argument("--model_id", default="allenai/OLMo-2-0425-1B")
    p.add_argument("--prompt", choices=sorted(PROMPT_SPECS), default="r1_zero")
    p.add_argument("--train_path", default="data/gsm8k/train.jsonl")
    p.add_argument("--val_path", default="data/gsm8k/test.jsonl")
    p.add_argument(
        "--val_subset_path", default="cs336_alignment/data/gsm8k_val_subset.jsonl"
    )
    p.add_argument("--n_train_examples", type=int, default=6400)
    p.add_argument("--n_val_examples", type=int, default=1024)
    p.add_argument("--val_subset_seed", type=int, default=336)
    # 训练
    p.add_argument("--num_rollout_steps", type=int, default=200)
    p.add_argument("--learning_rate", type=float, default=1e-5)
    p.add_argument("--rollout_batch_size", type=int, default=256, help="每步回答总数")
    p.add_argument("--group_size", type=int, default=8)
    p.add_argument(
        "--train_batch_size",
        type=int,
        help="每次更新使用的回答数，默认等于 rollout_batch_size",
    )
    p.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        help="默认整批训练时为 32，分批更新时为 1",
    )
    p.add_argument(
        "--importance_reweighting_method",
        choices=["none", "noclip", "grpo", "gspo"],
        default="none",
    )
    p.add_argument("--cliprange", type=float, help="GRPO 默认 0.2，GSPO 默认 3e-4")
    p.add_argument(
        "--gradient_checkpointing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="反向传播时重算部分激活以降低峰值显存，可用 --no-gradient_checkpointing 关闭",
    )
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--advantage_eps", type=float, default=1e-6)
    p.add_argument("--variant", choices=list(VARIANTS), default="grpo")
    p.add_argument(
        "--normalization_constant",
        type=int,
        default=None,
        help="只用于 constant 归一化，默认 train_batch_size × sampling_max_tokens",
    )
    # 采样
    p.add_argument("--sampling_temperature", type=float, default=1.0)
    p.add_argument("--sampling_max_tokens", type=int, default=512)
    # 评估与日志
    p.add_argument("--eval_batch_size", type=int, default=64, help="每个验证请求的题数")
    p.add_argument("--eval_every", type=int, default=10)
    p.add_argument("--log_train_rollouts_every", type=int, default=40)
    p.add_argument("--n_logged_samples", type=int, default=10)
    p.add_argument("--project", default="cs336_alignment5_GRPO_standard_experiment")
    p.add_argument(
        "--wandb_group", default=None, help="默认由提示词、学习率和变体名拼成"
    )
    p.add_argument(
        "--wandb_mode", choices=["online", "offline", "disabled"], default="online"
    )
    p.add_argument("--output_dir", default="outputs/grpo")
    # 设备与随机种子
    p.add_argument("--seed", type=int, default=336)
    p.add_argument("--policy_device", default="cuda:0")
    p.add_argument("--attn_implementation", default="sdpa")
    p.add_argument("--vllm_gpu", type=int, default=1)
    p.add_argument("--vllm_port", type=int, default=8000)
    p.add_argument("--vllm_gpu_memory_utilization", type=float, default=0.9)
    args = p.parse_args()

    # 启动 vLLM 要几分钟，参数问题在那之前报出来。
    args.baseline, args.advantage_normalizer, args.loss_normalization = VARIANTS[
        args.variant
    ]
    if (
        min(
            args.n_train_examples,
            args.n_val_examples,
            args.rollout_batch_size,
            args.sampling_max_tokens,
            args.eval_batch_size,
            args.eval_every,
            args.log_train_rollouts_every,
        )
        <= 0
    ):
        p.error(
            "dataset sizes, batch sizes, sampling_max_tokens and intervals must be positive"
        )
    if args.num_rollout_steps < 0 or args.n_logged_samples < 0:
        p.error("num_rollout_steps and n_logged_samples must be non-negative")
    if (
        min(
            args.sampling_temperature,
            args.learning_rate,
            args.advantage_eps,
            args.max_grad_norm,
        )
        <= 0
    ):
        p.error(
            "temperature, learning_rate, advantage_eps and max_grad_norm must be positive"
        )
    if not 0 < args.vllm_gpu_memory_utilization <= 1 or not 0 < args.vllm_port < 65536:
        p.error("invalid vLLM memory utilization or port")
    if args.train_batch_size is None:
        args.train_batch_size = args.rollout_batch_size
    if args.train_batch_size <= 0 or args.rollout_batch_size % args.train_batch_size:
        p.error("train_batch_size must be positive and divide rollout_batch_size")
    if args.group_size <= 0 or args.train_batch_size % args.group_size:
        p.error("group_size must be positive and divide train_batch_size")
    if args.gradient_accumulation_steps is None:
        args.gradient_accumulation_steps = (
            32 if args.train_batch_size == args.rollout_batch_size else 1
        )
    if (
        args.gradient_accumulation_steps <= 0
        or args.train_batch_size % args.gradient_accumulation_steps
    ):
        p.error(
            "gradient_accumulation_steps must be positive and divide train_batch_size"
        )
    clip_defaults = {"grpo": 0.2, "gspo": 3e-4}
    if args.cliprange is None:
        args.cliprange = clip_defaults.get(args.importance_reweighting_method)
    elif args.importance_reweighting_method not in clip_defaults:
        p.error("--cliprange requires grpo or gspo reweighting")
    elif not math.isfinite(args.cliprange) or args.cliprange < 0:
        p.error("cliprange must be finite and nonnegative")
    if args.baseline == "mean" and args.group_size < 2:
        p.error(f"variant {args.variant} needs group_size >= 2")
    if args.n_train_examples < args.rollout_batch_size // args.group_size:
        p.error("n_train_examples must cover the prompts of one rollout batch")
    if args.loss_normalization == "constant":
        if args.normalization_constant is None:
            # Z = BGL，所有 microbatch 共用整批的分母。
            args.normalization_constant = (
                args.train_batch_size * args.sampling_max_tokens
            )
        elif args.normalization_constant <= 0:
            p.error("normalization_constant must be positive")
    elif args.normalization_constant is not None:
        p.error(f"variant {args.variant} does not use normalization_constant")
    return args


def load_template(spec: PromptSpec) -> str:
    # question_only.prompt 里是两个反斜杠，还原成 \boxed，与 prompting_baselines 一致。
    return (PROMPT_DIR / spec.template_file).read_text().replace("\\\\", "\\")


def load_val_subset(args: argparse.Namespace) -> list[dict]:
    """固定的验证子集。首次运行时抽样并缓存，之后所有 run 都在同一批题目上评估。"""
    path = Path(args.val_subset_path)
    examples = load_test_data(args.val_path)
    if not 0 < args.n_val_examples <= len(examples):
        raise ValueError(
            f"Requested {args.n_val_examples} validation examples, found {len(examples)}"
        )
    subset = random.Random(args.val_subset_seed).sample(examples, args.n_val_examples)
    if path.exists():
        with path.open() as f:
            cached = [json.loads(line) for line in f]
        if cached != subset:
            raise ValueError(
                f"{path} differs from the requested validation set. Use a new --val_subset_path."
            )
    elif not args.check_only:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(".tmp")
        tmp_path.write_text("".join(json.dumps(entry) + "\n" for entry in subset))
        tmp_path.replace(path)
    return subset


def iterate_train_batches(
    examples: list[dict], n_prompts: int, seed: int
) -> Iterator[list[dict]]:
    """每轮打乱一次题目顺序，按 n_prompts 切批，凑不满一批的尾部丢弃。"""
    rng = random.Random(seed)
    while True:
        order = list(range(len(examples)))
        rng.shuffle(order)
        for start in range(0, len(order) - n_prompts + 1, n_prompts):
            yield [examples[i] for i in order[start : start + n_prompts]]


def make_sampling_params(
    args: argparse.Namespace, spec: PromptSpec, n: int, seed: int
) -> dict:
    params = {
        "temperature": args.sampling_temperature,
        "max_tokens": args.sampling_max_tokens,
        "n": n,
        "seed": seed,
    }
    if spec.stop is not None:
        # 保留停止串：r1_zero 的格式奖励要求回答里出现 </answer>。
        params["stop"] = list(spec.stop)
        params["include_stop_str_in_output"] = True
    return params


def score_responses(
    reward_fn: Callable[[str, str], dict[str, float]],
    responses: list[str],
    ground_truths: list[str],
) -> tuple[list[dict[str, float]], dict[str, float]]:
    """逐条评分并求均值。键名与 compute_rollout_rewards 相同，训练和验证曲线可以直接对照。"""
    rewards = [
        reward_fn(response, truth)
        for response, truth in zip(responses, ground_truths, strict=True)
    ]
    stats = {
        "mean_total_reward": sum(reward["reward"] for reward in rewards) / len(rewards),
        "mean_format_reward": sum(reward["format_reward"] for reward in rewards)
        / len(rewards),
    }
    return rewards, stats


def completion_stats(completions: list[VLLMCompletion]) -> dict[str, float]:
    """回答长度、被 max_tokens 截断的比例和空回答比例。"""
    n = len(completions)
    return {
        "mean_response_tokens": sum(len(c.token_ids) for c in completions) / n,
        "truncated_fraction": sum(c.finish_reason == "length" for c in completions) / n,
        "empty_fraction": sum(not c.text for c in completions) / n,
    }


def make_sample_rows(
    step: int,
    questions: list[str],
    completions: list[VLLMCompletion],
    ground_truths: list[str],
    rewards: list[dict[str, float]],
) -> list[dict]:
    return [
        {
            "rollout_step": step,
            "question": question,
            "response": completion.text,
            "ground_truth": truth,
            "reward": float(reward["reward"]),
            "format_reward": float(reward["format_reward"]),
            "finish_reason": completion.finish_reason,
        }
        for question, completion, truth, reward in zip(
            questions, completions, ground_truths, rewards, strict=True
        )
    ]


class MetricsLogger:
    """指标同时写入 wandb 和本地 JSONL。wandb 连不上时，本地文件也能用来画图。"""

    def __init__(self, args: argparse.Namespace):
        # group 不含 seed。wandb 按 group 聚合多个种子，画出均值和波动范围。
        group = args.wandb_group or (
            f"{args.prompt}_lr{args.learning_rate:g}_{args.variant}"
        )
        if not args.wandb_group and (
            args.train_batch_size != args.rollout_batch_size
            or args.importance_reweighting_method != "none"
        ):
            group += f"_{args.importance_reweighting_method}_bs{args.train_batch_size}"
            if args.cliprange is not None:
                group += f"_clip{args.cliprange:g}"
        name = f"{group}_seed{args.seed}"
        self.run_dir = (
            Path(args.output_dir) / f"{name}_{datetime.now():%Y%m%d_%H%M%S_%f}"
        )
        (self.run_dir / "eval_generations").mkdir(parents=True)
        (self.run_dir / "config.json").write_text(json.dumps(vars(args), indent=2))
        print(f"Run directory: {self.run_dir}", flush=True)
        self.run = None
        if args.wandb_mode != "disabled":
            import wandb

            self.run = wandb.init(
                project=args.project,
                group=group,
                name=name,
                config=vars(args),
                mode=args.wandb_mode,
                dir=str(self.run_dir),
            )
            # 横轴统一用 rollout_step，同一步分几次记录也能对齐。
            self.run.define_metric("rollout_step")
            self.run.define_metric("optimizer_step")
            self.run.define_metric("update/*", step_metric="optimizer_step")
            for prefix in ("train", "rollout", "eval", "time"):
                self.run.define_metric(f"{prefix}/*", step_metric="rollout_step")
        self.metrics_file = (self.run_dir / "metrics.jsonl").open("a")

    def log(self, step: int, metrics: dict[str, float]) -> None:
        record = {"rollout_step": step, **metrics}
        self.metrics_file.write(json.dumps(record, allow_nan=False) + "\n")
        self.metrics_file.flush()
        if self.run is not None:
            self.run.log(record)

    def log_samples(self, step: int, split: str, rows: list[dict]) -> None:
        if self.run is None or not rows:
            return
        import wandb

        data = [[row[column] for column in SAMPLE_COLUMNS] for row in rows]
        table = wandb.Table(columns=SAMPLE_COLUMNS, data=data)
        self.run.log({f"samples/{split}": table, "rollout_step": step})

    def save_jsonl(self, filename: str, rows: list[dict]) -> None:
        with (self.run_dir / filename).open("a") as f:
            f.writelines(json.dumps(row) + "\n" for row in rows)

    def finish(self, exit_code: int) -> None:
        self.metrics_file.close()
        # 异常退出时把 run 标成失败，免得和正常跑完的 run 混在一起。
        if self.run is not None:
            self.run.finish(exit_code=exit_code)


def evaluate(
    args: argparse.Namespace,
    spec: PromptSpec,
    server: VLLMServer,
    logger: MetricsLogger,
    step: int,
    val_examples: list[dict],
    val_prompts: list[str],
) -> None:
    """在固定的验证子集上评估当前策略。全部生成存到本地，wandb 只放前几条。"""
    start = time.perf_counter()
    # 每次评估复用相同的种子，使同一次训练的不同检查点更容易比较。
    completions = server.generate_completions(
        val_prompts,
        make_sampling_params(args, spec, 1, args.seed),
        batch_size=args.eval_batch_size,
    )
    ground_truths = [example["ground_truth"] for example in val_examples]
    responses = [completion.text for completion in completions]
    rewards, reward_stats = score_responses(spec.reward_fn, responses, ground_truths)
    stats = {**reward_stats, **completion_stats(completions)}
    metrics = {f"eval/{name}": value for name, value in stats.items()}
    metrics["time/eval"] = time.perf_counter() - start
    logger.log(step, metrics)

    questions = [example["question"] for example in val_examples]
    rows = make_sample_rows(step, questions, completions, ground_truths, rewards)
    logger.save_jsonl(f"eval_generations/step_{step:04d}.jsonl", rows)
    # 子集顺序固定，前几条每次都是同样的题，可以看同一题在训练中怎么变。
    logger.log_samples(step, "eval", rows[: args.n_logged_samples])
    print(
        f"step {step:>4} | eval reward {reward_stats['mean_total_reward']:.3f} "
        f"format {reward_stats['mean_format_reward']:.3f} | {metrics['time/eval']:.0f}s",
        flush=True,
    )


@torch.no_grad()
def cache_old_log_probs(policy, tokenizer, prompts, responses, microbatch_size):
    """按训练批次独立补齐，只缓存目标 token 的 log p，不保存 logits 或计算图。"""
    tokens = tokenize_prompt_and_output(prompts, responses, tokenizer)
    device = next(policy.parameters()).device
    inputs = tokens["input_ids"].to(device)
    labels = tokens["labels"].to(device)
    return torch.cat(
        [
            get_response_log_probs(policy, ids, targets)["log_probs"]
            for ids, targets in zip(
                inputs.split(microbatch_size), labels.split(microbatch_size)
            )
        ]
    )


def train_rollout(
    args, spec, policy, tokenizer, optimizer, prompts, responses, truths, logger, step
):
    """在下一次同步前依次消费每个完整组。所有分母都来自更新前的同一个策略。"""
    # 一个外层rollout step调用 grpo_train_step 的次数 = rollout_batch_size // train_batch_size
    # On-policy：256 条回答整批更新1次。Off-policy：每 8 条更新一次，共 32 次，
    # 对于off-policy 从第 2 批起，当前策略已更新，采样的回答仍由本轮开始时的旧策略生成。
    size = args.train_batch_size
    batches = [slice(i, i + size) for i in range(0, len(responses), size)]
    old = [None] * len(batches)
    if args.importance_reweighting_method != "none":
        was_training = policy.training
        policy.eval()
        try:
            old = [
                cache_old_log_probs(
                    policy,
                    tokenizer,
                    prompts[b],
                    responses[b],
                    size // args.gradient_accumulation_steps,
                )
                for b in batches
            ]
        finally:
            policy.train(was_training)

    totals = {}
    counts = {}
    for index, b in enumerate(batches, 1):
        loss, metadata = grpo_train_step(
            model=policy,
            tokenizer=tokenizer,
            optimizer=optimizer,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            max_grad_norm=args.max_grad_norm,
            reward_fn=spec.reward_fn,
            repeated_prompts=prompts[b],
            rollout_responses=responses[b],
            repeated_ground_truths=truths[b],
            group_size=args.group_size,
            baseline=args.baseline,
            advantage_eps=args.advantage_eps,
            advantage_normalizer=args.advantage_normalizer,
            loss_normalization=args.loss_normalization,
            normalization_constant=args.normalization_constant,
            importance_reweighting_method=args.importance_reweighting_method,
            old_log_probs=old[index - 1],
            cliprange=args.cliprange,
        )
        optimizer_step = step * len(batches) + index
        values = {"loss": loss.item(), **{k: float(v) for k, v in metadata.items()}}
        if len(batches) > 1:
            logger.log(
                step,
                {
                    "optimizer_step": optimizer_step,
                    **{f"update/{k}": v for k, v in values.items()},
                },
            )
        # 分批大小相同，但过滤零优势后有效 token 数和参与裁剪的样本数不同。
        for key, value in values.items():
            weight = 1
            if key in ("mean_policy_log_prob", "mean_abs_policy_loss", "token_entropy"):
                weight = values["trained_tokens"]
            elif key == "clip_fraction":
                weight = values["clip_count_total"]
            totals[key] = totals.get(key, 0.0) + value * weight
            if key in ("trained_tokens", "clip_count_total"):
                counts[key] = 1
            else:
                counts[key] = counts.get(key, 0) + weight
    metrics = {f"train/{k}": v / counts[k] for k, v in totals.items() if counts[k]}
    metrics["optimizer_step"] = (step + 1) * len(batches)
    return metrics


def train(
    args: argparse.Namespace,
    spec: PromptSpec,
    template: str,
    server: VLLMServer,
    logger: MetricsLogger,
    policy: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    optimizer: torch.optim.Optimizer,
    train_examples: list[dict],
    val_examples: list[dict],
) -> None:
    n_prompts = args.rollout_batch_size // args.group_size
    batches = iterate_train_batches(train_examples, n_prompts, args.seed)
    val_prompts = [
        template.format(question=example["question"]) for example in val_examples
    ]

    for step in range(args.num_rollout_steps + 1):
        # 上一步改过参数，先同步，本步的评估和采样才来自当前策略。
        # 第 0 步 vLLM 已加载相同权重，这次同步顺便尽早检查 NCCL 通路。
        start = time.perf_counter()
        server.sync_policy_weights(policy)
        timings = {"time/sync": time.perf_counter() - start}

        if step % args.eval_every == 0 or step == args.num_rollout_steps:
            evaluate(args, spec, server, logger, step, val_examples, val_prompts)
        if step == args.num_rollout_steps:
            break

        batch = next(batches)
        prompts = [template.format(question=example["question"]) for example in batch]
        ground_truths = [example["ground_truth"] for example in batch]
        # 每步换一个采样种子，给组内的多条回答预留独立的种子区间。
        rollout_seed = args.seed * 1_000_003 + step * args.group_size
        start = time.perf_counter()
        completions = server.generate_completions(
            prompts, make_sampling_params(args, spec, args.group_size, rollout_seed)
        )
        timings["time/rollout"] = time.perf_counter() - start
        if len(completions) != args.rollout_batch_size:
            raise RuntimeError(
                f"expected {args.rollout_batch_size} completions, got {len(completions)}"
            )
        # 返回结果已按 index 排好，同一题的 group_size 条回答相邻，
        # 与下面重复 prompt 的顺序和组内归一化的分组方式一致。
        repeated_prompts = [
            prompt for prompt in prompts for _ in range(args.group_size)
        ]
        repeated_ground_truths = [
            truth for truth in ground_truths for _ in range(args.group_size)
        ]
        # 文本为空时用 EOS 占位，防止序列长度为零。日志仍统计原始空回答。
        responses = [
            completion.text or tokenizer.eos_token for completion in completions
        ]

        start = time.perf_counter()
        metrics = train_rollout(
            args,
            spec,
            policy,
            tokenizer,
            optimizer,
            repeated_prompts,
            responses,
            repeated_ground_truths,
            logger,
            step,
        )
        timings["time/train"] = time.perf_counter() - start
        rollout_stats = completion_stats(completions)
        metrics.update(
            {f"rollout/{name}": value for name, value in rollout_stats.items()}
        )
        logger.log(step, {**metrics, **timings})
        entropy = metrics.get("train/token_entropy")
        entropy_text = "n/a" if entropy is None else f"{entropy:.3f}"
        print(
            f"step {step:>4} | train reward {metrics['train/mean_total_reward']:.3f} "
            f"format {metrics['train/mean_format_reward']:.3f} | loss {metrics['train/loss']:.4f} "
            f"grad_norm {metrics['train/grad_norm']:.3f} "
            f"trained {metrics['train/nonzero_advantage_fraction']:.2f} "
            f"entropy {entropy_text} | {sum(timings.values()):.0f}s",
            flush=True,
        )

        if args.n_logged_samples and step % args.log_train_rollouts_every == 0:
            # 每题取第一条回答，让记录的样本来自不同题目。
            prompt_indices = range(min(args.n_logged_samples, n_prompts))
            picked = [completions[i * args.group_size] for i in prompt_indices]
            truths = [ground_truths[i] for i in prompt_indices]
            rewards, _ = score_responses(
                spec.reward_fn, [c.text for c in picked], truths
            )
            questions = [batch[i]["question"] for i in prompt_indices]
            rows = make_sample_rows(step, questions, picked, truths, rewards)
            logger.save_jsonl("train_samples.jsonl", rows)
            logger.log_samples(step, "train", rows)


def main() -> None:
    args = parse_args()
    spec = PROMPT_SPECS[args.prompt]
    template = load_template(spec)
    val_examples = load_val_subset(args)
    train_examples = load_test_data(args.train_path)[: args.n_train_examples]
    if len(train_examples) < args.n_train_examples:
        raise ValueError(f"{args.train_path} has only {len(train_examples)} examples")
    # 在加载权重和启动服务之前发现模板、数据及设备配置错误。
    template.format(question=train_examples[0]["question"])
    n_prompts = args.rollout_batch_size // args.group_size
    print(
        f"{len(train_examples)} train, {len(val_examples)} validation, "
        f"{n_prompts} prompts × {args.group_size} responses, "
        f"{args.rollout_batch_size // args.train_batch_size} updates × "
        f"{args.gradient_accumulation_steps} microbatches × "
        f"{args.train_batch_size // args.gradient_accumulation_steps} responses"
    )
    if args.check_only:
        return
    device = torch.device(args.policy_device)
    if device.type != "cuda" or device.index is None:
        raise ValueError("--policy_device must specify a CUDA index, e.g. cuda:0")
    gpu_count = torch.cuda.device_count()
    if (
        device.index >= gpu_count
        or not 0 <= args.vllm_gpu < gpu_count
        or device.index == args.vllm_gpu
    ):
        raise ValueError(
            f"Need separate policy and vLLM GPUs, found {gpu_count} visible devices"
        )
    if not shutil.which("vllm"):
        raise RuntimeError("vLLM CLI missing. Run with uv run --extra gpu ...")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", args.vllm_port))
    torch.manual_seed(args.seed)

    # 子进程会重设 CUDA_VISIBLE_DEVICES，先从逻辑序号还原可见设备的实际标识。
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    vllm_device = (
        visible.split(",")[args.vllm_gpu].strip() if visible else args.vllm_gpu
    )
    logger = MetricsLogger(args)
    server = VLLMServer(
        model_id=args.model_id,
        port=args.vllm_port,
        gpu=vllm_device,
        replace_existing_server=False,
        seed=args.seed,
        gpu_memory_utilization=args.vllm_gpu_memory_utilization,
    )
    exit_code = 1
    try:
        server.start()
        tokenizer = AutoTokenizer.from_pretrained(args.model_id)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        if tokenizer.pad_token_id is None or not tokenizer.eos_token:
            raise ValueError("Training requires a padding token and an EOS token")
        # 与 vLLM 的 --dtype bfloat16 一致，同步权重时两边类型相同。
        policy = AutoModelForCausalLM.from_pretrained(
            args.model_id,
            dtype=torch.bfloat16,
            attn_implementation=args.attn_implementation,
        ).to(args.policy_device)
        policy.config.use_cache = False
        if args.gradient_checkpointing:
            policy.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        policy.train()
        optimizer = torch.optim.AdamW(
            policy.parameters(),
            lr=args.learning_rate,
            betas=(0.9, 0.95),
            weight_decay=0.0,
        )
        server.init_weight_sync(args.policy_device)
        train(
            args,
            spec,
            template,
            server,
            logger,
            policy,
            tokenizer,
            optimizer,
            train_examples,
            val_examples,
        )
        exit_code = 0
    finally:
        try:
            server.stop()
        finally:
            logger.finish(exit_code)


if __name__ == "__main__":
    main()
