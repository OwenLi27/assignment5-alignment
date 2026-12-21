#!/usr/bin/env bash
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
output=${1:-/tmp/cs336-prompting-baselines.tar.gz}
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
export COPYFILE_DISABLE=1

mkdir -p "$stage/cs336-baseline"
tar -C "$repo" -cf - README.md AGENTS.md pyproject.toml uv.lock .python-version \
  cs336_alignment/{__init__,prompting_baselines,vllm_utils,drgrpo_grader}.py \
  cs336_alignment/prompts data/gsm8k/test.jsonl |
  tar -C "$stage/cs336-baseline" -xf -
cp "$here"/{prepare-autodl.sh,cache-model.sh,fetch-olmo.mjs,run-first-baseline.sh} "$stage/"
cp -R "$here/.single-gpu-bin" "$stage/"
chmod +x "$stage/.single-gpu-bin/vllm"
tar -czf "$output" -C "$stage" .
echo "$output"
