#!/usr/bin/env bash
set -euo pipefail

cd /root/autodl-tmp
export HF_HOME="$PWD/.cache/huggingface"
repo=allenai/OLMo-2-0425-1B
revision=a1847dff35000b4271fa70afc5db10fd29fedbdf
cache="$HF_HOME/hub/models--allenai--OLMo-2-0425-1B"

# Fetch the small files for the exact snapshot expected by fetch-olmo.mjs.
cs336-baseline/.venv/bin/hf download "$repo" --revision "$revision" \
  config.json generation_config.json merges.txt model.safetensors.index.json \
  special_tokens_map.json tokenizer.json tokenizer_config.json vocab.json
node fetch-olmo.mjs

# The assignment opens the model by name with the default revision (main).
mkdir -p "$cache/refs"
ref=$(mktemp "$cache/refs/.main-XXXXXX")
printf '%s' "$revision" > "$ref"
mv "$ref" "$cache/refs/main"
