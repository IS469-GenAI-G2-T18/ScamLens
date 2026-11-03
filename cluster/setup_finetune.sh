#!/bin/bash
# One-time setup on the login node (GPU nodes are offline). Safe to run again.
# Started by the Cluster page in the web app, which reads the log and the marker file.
set -euo pipefail

: "${SCAMLENS_DIR:?}"
MODEL="${MODEL:-Qwen/Qwen2.5-14B-Instruct}"
rm -f "$SCAMLENS_DIR/setup.ok"

module load Python/3.12.8-GCCcore-13.3.0
export HF_HOME="${HF_HOME:-$HOME/scratch/hf}"

# vLLM and the training packages need different torch/transformers versions, so they get separate venvs.
if [ ! -x ~/venvs/vllm/bin/vllm ]; then
  echo "== Installing vLLM (about 10 minutes)"
  python3 -m venv ~/venvs/vllm
  ~/venvs/vllm/bin/pip install --upgrade pip
  ~/venvs/vllm/bin/pip install vllm
fi

echo "== Installing training packages"
[ -x ~/venvs/finetune/bin/python ] || python3 -m venv ~/venvs/finetune
~/venvs/finetune/bin/pip install --upgrade pip
~/venvs/finetune/bin/pip install torch "transformers>=4.45,<5" "peft>=0.13" "accelerate>=1.0" "bitsandbytes>=0.44" safetensors

echo "== Downloading $MODEL"
~/venvs/finetune/bin/python -c "import sys; from huggingface_hub import snapshot_download; snapshot_download(sys.argv[1])" "$MODEL"

if [ ! -s ~/.vllm_key ]; then
  echo "== Creating ~/.vllm_key"
  (umask 077 && openssl rand -hex 16 > ~/.vllm_key)
fi

touch "$SCAMLENS_DIR/setup.ok"
echo "== Setup finished"
