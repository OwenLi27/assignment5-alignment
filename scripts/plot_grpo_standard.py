"""Plot matched GRPO runs from local metrics.jsonl files (no W&B required)."""

import argparse
import json
import math
from pathlib import Path
from statistics import fmean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

METRICS = {
    "train/loss": "Policy loss",
    "train/grad_norm": "Gradient norm before clipping",
    "train/token_entropy": "Response token entropy (nats)",
    "train/mean_total_reward": "Train reward",
    "train/mean_format_reward": "Train format reward",
    "eval/mean_total_reward": "Validation reward",
    "eval/mean_format_reward": "Validation format reward",
    "eval/mean_response_tokens": "Validation response length (tokens)",
}


def read_run(path):
    config = json.loads((path / "config.json").read_text())
    series = {name: {} for name in METRICS}
    with (path / "metrics.jsonl").open() as f:
        for line in f:
            row = json.loads(line)
            # 零优势批次没有熵观测。仅在绘图时留空，不能把它当成 0。
            if (
                row.get("train/nonzero_advantage_fraction") == 0
                and "train/token_entropy" not in row
            ):
                step = row["rollout_step"]
                if step in series["train/token_entropy"]:
                    raise ValueError(f"{path}: duplicate entropy at {step}")
                series["train/token_entropy"][step] = math.nan
            for name in series.keys() & row.keys():
                step = row["rollout_step"]
                if step in series[name] or not math.isfinite(row[name]):
                    raise ValueError(f"{path}: duplicate or nonfinite {name} at {step}")
                series[name][step] = row[name]
    end = config["num_rollout_steps"]
    for name, points in series.items():
        expected = (
            set(range(end))
            if name.startswith("train/")
            else set(range(0, end, config["eval_every"])) | {end}
        )
        if not points or set(points) != expected:
            raise ValueError(f"{path}: incomplete {name} series")
    return config, series


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, default=Path("outputs/grpo/plots"))
    args = parser.parse_args()
    runs = [read_run(path) for path in args.runs]
    configs = [config for config, _ in runs]
    if len({cfg["seed"] for cfg in configs}) != len(runs):
        parser.error("Select one run per seed")
    for key in (
        "model_id",
        "prompt",
        "num_rollout_steps",
        "n_train_examples",
        "n_val_examples",
        "train_path",
        "val_path",
        "val_subset_seed",
        "learning_rate",
        "rollout_batch_size",
        "group_size",
        "max_grad_norm",
        "advantage_eps",
        "baseline",
        "advantage_normalizer",
        "sampling_temperature",
        "sampling_max_tokens",
        "loss_normalization",
        "normalization_constant",
        "eval_every",
    ):
        if len({cfg[key] for cfg in configs}) != 1:
            parser.error(f"Runs differ in {key}")
    args.out.mkdir(parents=True, exist_ok=True)
    for metric, title in METRICS.items():
        steps = sorted(runs[0][1][metric])
        values = [[series[metric][step] for step in steps] for _, series in runs]
        columns = [
            [v for v in column if math.isfinite(v)] or [math.nan]
            for column in zip(*values, strict=True)
        ]
        fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
        ax.fill_between(
            steps,
            list(map(min, columns)),
            list(map(max, columns)),
            color="#59b9a7",
            alpha=0.22,
            label="Min–max",
        )
        for cfg, curve in zip(configs, values, strict=True):
            ax.plot(steps, curve, alpha=0.55, lw=1, label=f"Seed {cfg['seed']}")
        ax.plot(steps, list(map(fmean, columns)), color="#132e50", lw=2, label="Mean")
        ax.set(title=title, xlabel="Completed updates at rollout start")
        ax.grid(axis="y", alpha=0.2)
        ax.legend(ncol=3, fontsize=8)
        fig.savefig(args.out / (metric.replace("/", "_") + ".png"), dpi=160)
        plt.close(fig)
    final = [
        series["eval/mean_total_reward"][cfg["num_rollout_steps"]]
        for cfg, series in runs
    ]
    print(
        f"Final validation reward ({len(final)} runs): {fmean(final):.2%}, range {min(final):.2%}–{max(final):.2%}"
    )


if __name__ == "__main__":
    main()
