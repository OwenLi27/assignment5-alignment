#!/usr/bin/env bash
# Single-node, dual RTX 5090 settings used for the GSM8K runs.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export NCCL_P2P_DISABLE=1 NCCL_CUMEM_HOST_ENABLE=0 NCCL_IB_DISABLE=1
export NCCL_SOCKET_IFNAME=lo NCCL_DEBUG="${NCCL_DEBUG:-INFO}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" TOKENIZERS_PARALLELISM=false
export NO_PROXY="localhost,127.0.0.1,${NO_PROXY:-}"
export no_proxy="localhost,127.0.0.1,${no_proxy:-}"
python_bin="${PYTHON:-${VIRTUAL_ENV:-.venv}/bin/python}"

phase=${1:-}
case "$phase" in
    smoke|pilot|formal) shift ;;
    *) echo "Usage: $0 {smoke|pilot|formal} [training options]" >&2; exit 2 ;;
esac

run() {
    local seed=$1 steps=$2
    shift 2
    "$python_bin" -u -m cs336_alignment.grpo_standard_training_loop \
        --seed "$seed" --num_rollout_steps "$steps" --output_dir "outputs/grpo/$phase" \
        --wandb_mode disabled --vllm_port "$((18765 + RANDOM % 10000))" \
        --vllm_gpu_memory_utilization 0.65 --gradient_checkpointing "$@"
}

case "$phase" in
    smoke)
        run 336 1 --n_val_examples 8 --val_subset_path outputs/grpo/smoke-val.jsonl \
            --rollout_batch_size 16 --group_size 8 --gradient_accumulation_steps 8 \
            --sampling_max_tokens 64 "$@" ;;
    pilot) run 336 50 "$@" ;;
    formal)
        # Separate the seed list from the Python flags to avoid repeating a single seed.
        for arg in "$@"; do
            case "$arg" in
                --seed|--seed=*) echo "Use SEEDS to select formal seeds" >&2; exit 2 ;;
            esac
        done
        read -r -a seeds <<< "${SEEDS:-336 337 338 339}"
        for seed in "${seeds[@]}"; do
            run "$seed" 200 "$@"
        done ;;
esac
