#!/bin/bash
# Serves an open LLM with tool calling on one GPU, as an OpenAI-compatible API on port 8000.
# Submit from the cluster login node:   sbatch cluster/serve_llm.sbatch
#
# CHECK SMU's cluster docs and adjust: partition/account names, GPU type, time limit,
# and whether you need `module load` lines. These differ between clusters.

#SBATCH --job-name=scamlens-llm
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=vllm-%j.log
##SBATCH --partition=<gpu partition>     # remove one '#' and fill in if required
##SBATCH --account=<your project>

set -euo pipefail

source ~/venvs/vllm/bin/activate
export HF_HOME="${HF_HOME:-$HOME/scratch/hf}"   # model weights are big; keep them off your home quota
: "${VLLM_API_KEY:?Set VLLM_API_KEY before sbatch, e.g. export VLLM_API_KEY=some-long-random-string}"

# 14B needs ~30 GB of GPU memory (A100 40/80GB). On a 24 GB GPU use Qwen/Qwen2.5-7B-Instruct.
MODEL="${MODEL:-Qwen/Qwen2.5-14B-Instruct}"

echo "Node: $(hostname)  Model: $MODEL"
echo "Tunnel from your laptop:  ssh -N -L 8000:$(hostname):8000 <you>@<login-node>"

vllm serve "$MODEL" \
  --host 0.0.0.0 --port 8000 \
  --api-key "$VLLM_API_KEY" \
  --max-model-len 16384 \
  --enable-auto-tool-choice --tool-call-parser hermes \
  --generation-config vllm
