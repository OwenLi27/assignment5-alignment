#!/usr/bin/env bash
set -euo pipefail

cd /root/autodl-tmp
bundle=cs336-baseline.tar.gz
workdir=cs336-baseline
if [[ ! -f "$workdir/uv.lock" ]]; then
  tar -xzf "$bundle"
fi
cd "$workdir"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
df -h .
export UV_CACHE_DIR=/root/autodl-tmp/.cache/uv
export UV_PYTHON_INSTALL_DIR=/root/autodl-tmp/.local/uv-python
export HF_HOME=/root/autodl-tmp/.cache/huggingface
export NO_PROXY="localhost,127.0.0.1,${NO_PROXY:-}"
export no_proxy="$NO_PROXY"
export TMPDIR=/root/autodl-tmp/.cache/cs336-tmp
mkdir -p "$TMPDIR"

if [[ "${1:-}" != "--smoke-only" ]]; then
  if ! command -v uv >/dev/null; then
    python3 -m venv /root/autodl-tmp/.cs336-uv
    /root/autodl-tmp/.cs336-uv/bin/pip install uv
    export PATH="/root/autodl-tmp/.cs336-uv/bin:$PATH"
  fi
  uv sync --locked --extra gpu --python 3.12
fi
export PATH="$PWD/.venv/bin:$PATH"
vllm --version
if [[ "${1:-}" == "--install-only" ]]; then
  exit 0
fi

model=allenai/OLMo-2-0425-1B
port=18765
if (exec 3<>"/dev/tcp/127.0.0.1/$port") 2>/dev/null; then
  echo "Port $port is busy."
  exit 1
fi
logfile=$(mktemp "$PWD/vllm-smoke-XXXXXX.log")
echo "Starting vLLM. Log: $logfile"
CUDA_VISIBLE_DEVICES=0 vllm serve "$model" --dtype bfloat16 --host 127.0.0.1 --port "$port" >"$logfile" 2>&1 &
server_pid=$!
cleanup() { kill "$server_pid" 2>/dev/null || true; wait "$server_pid" 2>/dev/null || true; }
trap cleanup EXIT
trap "exit 130" INT
trap "exit 143" TERM
deadline=$((SECONDS + 1200))
until curl -fsS --noproxy "*" --max-time 3 "http://127.0.0.1:$port/health" >/dev/null 2>&1; do
  if ! kill -0 "$server_pid" 2>/dev/null || (( SECONDS >= deadline )); then
    tail -n 60 "$logfile"
    exit 1
  fi
  sleep 3
done
curl -fsS --noproxy "*" --max-time 120 "http://127.0.0.1:$port/v1/completions" -H "Content-Type: application/json" -d '{"model":"allenai/OLMo-2-0425-1B","prompt":"Hello","max_tokens":4,"temperature":0}'
echo
echo "Smoke test complete. The temporary vLLM server will now stop."
