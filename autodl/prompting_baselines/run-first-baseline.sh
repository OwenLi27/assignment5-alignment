#!/bin/bash
set -eu
cd /root/autodl-tmp/cs336-baseline
export HF_HOME=/root/autodl-tmp/.cache/huggingface
export HF_HUB_OFFLINE=1
export NO_PROXY="localhost,127.0.0.1,${NO_PROXY:-}"
export no_proxy="$NO_PROXY"
export PATH="$PWD/.venv/bin:$PATH"
bash /root/autodl-tmp/prepare-autodl.sh --smoke-only
export PATH="/root/autodl-tmp/.single-gpu-bin:$PATH"
python -u -m cs336_alignment.prompting_baselines
echo 'Baseline process completed.'
