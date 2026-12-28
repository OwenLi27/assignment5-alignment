"""Offline coverage of the standard loop with a real CPU policy and simulated completions."""

import json
import sys

import pytest
import torch

from cs336_alignment import grpo_standard_training_loop as loop
from cs336_alignment.grpo_utils import grpo_train_step, tokenize_prompt_and_output


def test_response_entropy(tiny_train_model, tokenizer):
    model = tiny_train_model
    prompts = ["Hello"] * 2 + ["This is"] * 2
    responses = ["world", "test", "a test", "another test"]
    batch = tokenize_prompt_and_output(prompts, responses, tokenizer)
    with torch.no_grad():
        logits = model(input_ids=batch["input_ids"]).logits
        entropy = torch.distributions.Categorical(logits=logits).entropy()
        expected = entropy[batch["response_mask"]].mean()
    _, stats = grpo_train_step(
        model,
        tokenizer,
        torch.optim.SGD(model.parameters(), lr=1e-3),
        2,
        1.0,
        lambda text, truth: {"reward": float(text == truth), "format_reward": 1.0},
        prompts,
        responses,
        ["world"] * 2 + ["a test"] * 2,
        2,
    )
    assert not stats["token_entropy"].requires_grad
    torch.testing.assert_close(stats["token_entropy"], expected)


def test_training_loop(tmp_path, monkeypatch, tokenizer, tiny_train_model):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "grpo",
            "--wandb_mode",
            "disabled",
            "--output_dir",
            str(tmp_path),
            "--rollout_batch_size",
            "4",
            "--group_size",
            "2",
            "--gradient_accumulation_steps",
            "4",
            "--num_rollout_steps",
            "2",
            "--eval_every",
            "10",
            "--log_train_rollouts_every",
            "1",
        ],
    )
    args = loop.parse_args()
    data = [{"question": q, "ground_truth": "world"} for q in ["Hello", "Question"]]
    events = []

    class FakeServer:
        def sync_policy_weights(self, model):
            events.append("sync")

        def generate_completions(self, prompts, params, batch_size=None):
            assert params["include_stop_str_in_output"]
            events.append("eval" if params["n"] == 1 else "rollout")
            return [
                loop.VLLMCompletion(s, [1], "stop")
                for _ in prompts
                for s in ["world", ""][: params["n"]]
            ]

    def reward(text, truth):
        return {"reward": float(text == truth), "format_reward": float(bool(text))}

    spec = loop.PromptSpec("test", reward, ("</answer>",))
    model = tiny_train_model
    before = model.transformer.wte.weight.detach().clone()
    logger = loop.MetricsLogger(args)
    try:
        loop.train(
            args,
            spec,
            "{question}",
            FakeServer(),
            logger,
            model,
            tokenizer,
            torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0),
            data,
            data,
        )
    finally:
        logger.finish(0)
    assert not torch.equal(before, model.transformer.wte.weight)
    assert events == ["sync", "eval", "rollout", "sync", "rollout", "sync", "eval"]
    records = [
        json.loads(row)
        for row in (logger.run_dir / "metrics.jsonl").read_text().splitlines()
    ]
    assert [row["rollout_step"] for row in records] == [0, 0, 1, 2]
    assert records[1]["train/token_entropy"] > 0
    assert records[1]["train/mean_total_reward"] == 0.5
    assert records[1]["rollout/empty_fraction"] == 0.5
    assert records[-1]["eval/mean_response_tokens"] == 1
    assert len((logger.run_dir / "train_samples.jsonl").read_text().splitlines()) == 4
    for step in (0, 2):
        assert (logger.run_dir / f"eval_generations/step_{step:04d}.jsonl").is_file()


@pytest.mark.parametrize(
    "flag,value",
    [
        ("--baseline", "none"),
        ("--rollout_batch_size", "0"),
        ("--num_rollout_steps", "-1"),
        ("--advantage_normalizer", "mean"),
    ],
)
def test_invalid_config(monkeypatch, flag, value):
    monkeypatch.setattr(sys, "argv", ["grpo", flag, value])
    with pytest.raises(SystemExit, match="2"):
        loop.parse_args()


@pytest.mark.parametrize("no_signal", [False, True])
def test_trim_after_filtering(tiny_train_model, tokenizer, no_signal):
    """An excluded long response must not determine the width of either microbatch."""
    model = tiny_train_model
    widths = []

    def record_shape(module, args, kwargs):
        widths.append(tuple(kwargs["input_ids"].shape))

    responses = [
        "a test " * 4,
        "test",
        "world",
        "test",
        "world",
        "test",
        "world",
        "a test",
    ]
    handle = model.register_forward_pre_hook(record_shape, with_kwargs=True)
    try:
        loss, stats = grpo_train_step(
            model,
            tokenizer,
            torch.optim.SGD(model.parameters(), lr=1e-3),
            2,
            1.0,
            lambda text, truth: {"reward": float(text == truth), "format_reward": 1.0},
            ["Hello"] * 4 + ["This is"] * 2 + ["This is a"] * 2,
            responses,
            ["never" if no_signal else "world"] * 8,
            2,
        )
    finally:
        handle.remove()
    assert widths == ([] if no_signal else [(4, 2), (2, 4)])
    assert stats["nonzero_advantage_fraction"] == (0 if no_signal else 0.75)
    assert ("token_entropy" in stats) == (not no_signal)
    assert torch.isfinite(loss)
    assert all(torch.isfinite(torch.as_tensor(v)) for v in stats.values())


@pytest.mark.parametrize(
    "method,clip", [("none", None), ("noclip", None), ("grpo", 0.2), ("gspo", 3e-4)]
)
def test_off_policy_rollout(monkeypatch, tokenizer, tiny_train_model, method, clip):
    """32 disjoint groups must use one frozen snapshot, including the last update."""
    monkeypatch.setattr(
        sys,
        "argv",
        ["grpo", "--train_batch_size", "8", "--importance_reweighting_method", method],
    )
    args = loop.parse_args()
    assert args.gradient_accumulation_steps == 1
    assert args.cliprange == clip
    model = tiny_train_model
    model.train()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    prompts = [
        "Hello" if i % 2 else "This is a test" for i in range(32) for _ in range(8)
    ]
    responses = ["world", "a test"] * 128
    truths = ["world"] * 256

    def reward(text, truth):
        return {"reward": float(text == truth), "format_reward": 1.0}

    records = []

    class Logger:
        def log(self, step, row):
            assert step == 0
            records.append(row)

    events = []

    def record_forward(module, inputs):
        events.append(torch.is_grad_enabled())

    handle = model.register_forward_pre_hook(record_forward)
    try:
        metrics = loop.train_rollout(
            args,
            loop.PromptSpec("test", reward, None),
            model,
            tokenizer,
            optimizer,
            prompts,
            responses,
            truths,
            Logger(),
            0,
        )
    finally:
        handle.remove()
    assert events == ([False] * 32 if method != "none" else []) + [True] * 32
    assert model.training
    assert metrics["optimizer_step"] == 32
    assert [r["optimizer_step"] for r in records] == list(range(1, 33))
    assert metrics["train/mean_total_reward"] == 0.5
    if clip is not None:
        assert records[0]["update/clip_fraction"] == 0
        assert 0 < metrics["train/clip_fraction"] <= 1
        expected = 256 if method == "gspo" else metrics["train/trained_tokens"]
        assert metrics["train/clip_count_total"] == expected


@pytest.mark.parametrize(
    "flags",
    [
        ["--train_batch_size", "4"],
        ["--train_batch_size", "24"],
        ["--train_batch_size", "8", "--gradient_accumulation_steps", "32"],
        ["--importance_reweighting_method", "gspo", "--cliprange", "nan"],
    ],
)
def test_invalid_off_policy_config(monkeypatch, flags):
    monkeypatch.setattr(sys, "argv", ["grpo", *flags])
    with pytest.raises(SystemExit):
        loop.parse_args()
