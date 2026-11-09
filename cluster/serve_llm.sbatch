#!/bin/bash
# Serves an open LLM with tool calling on one GPU, as an OpenAI-compatible API on a free port.
# The port is printed in the log ("Port: N"), and the web app's tunnel reads it from there.
# Submit from the cluster login node:   sbatch cluster/serve_llm.sbatch
#
# CHECK SMU's cluster docs and adjust: partition/account names, GPU type, time limit,
# and whether you need `module load` lines. These differ between clusters.

#SBATCH --job-name=scamlens-llm
#SBATCH --partition=student
# Always name the GPU type: plain gpu:1 can land on an 11 GB GTX 1080 Ti, which vLLM can't use.
# 48 GB options: gpu:a40:1 (node avenue, tested: NVIDIA A40, 46068 MiB) or gpu:l40s:1 (node lucas, a bit faster).
# 96 GB option:  gpu:rtx_pro_6000_blackwell_max:1 (node block; needs a recent vLLM build for Blackwell).
#SBATCH --gres=gpu:a40:1
# Your QOS caps CPUs per job (sbatch error: QOSMaxCpuPerJobLimit). vLLM runs on the GPU and needs few CPUs.
# Check your limits: sacctmgr show qos format=name%20,maxtrespu%40,maxtres%40 -p
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
# student partition: max 24:00:00, no default (so --time is required). Shorter jobs usually start sooner.
# PreemptMode=REQUEUE: a higher-priority job can stop this one and Slurm restarts it later, possibly on
# a different node. If ScamLens suddenly can't connect, run `squeue -u $USER` and redo the SSH tunnel.
#SBATCH --time=08:00:00
#SBATCH --output=vllm-%j.log
##SBATCH --account=<your project>       # remove one '#' and fill in if required

set -euo pipefail

# vLLM needs Python 3.10-3.12. The system python3 is 3.9 and the module default is 3.14, so name the version.
# The venv must be created with this same module loaded:
#   module load Python/3.12.8-GCCcore-13.3.0 && python3 -m venv ~/venvs/vllm
module load Python/3.12.8-GCCcore-13.3.0
source ~/venvs/vllm/bin/activate
export HF_HOME="${HF_HOME:-$HOME/scratch/hf}"   # model weights are big; keep them off your home quota
# Download the model once on the login node first, then never go online from the GPU node:
#   python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-14B')"
export HF_HUB_OFFLINE=1
# GPU nodes have no CUDA compiler (nvcc), so FlashInfer's sampler can't compile at startup
# ("RuntimeError: Could not find nvcc"). Use PyTorch's sampler instead; no real speed difference here.
export VLLM_USE_FLASHINFER_SAMPLER=0
: "${VLLM_API_KEY:?Set VLLM_API_KEY before sbatch, e.g. export VLLM_API_KEY=some-long-random-string}"

# 14B needs ~30 GB of GPU memory, so it fits an L40S/A40 (48 GB) with room left for parallel requests.
# On a 3090 (24 GB) use Qwen/Qwen3-14B-AWQ or Qwen/Qwen3-8B instead.
MODEL="${MODEL:-Qwen/Qwen3-14B}"

# Set by the web app per model family (cluster/client.py, serve_profile). Qwen models use hermes.
TOOL_PARSER="${TOOL_PARSER:-hermes}"
read -r -a EXTRA_ARGS <<< "${VLLM_EXTRA_ARGS:-}"

# GPU nodes are shared, and a fixed port like 8000 may already belong to someone else's server.
# Then the tunnel would reach their server, which refuses our key. So take a port that is free right now.
# A requeued job runs this again and may get another port; the web app reads the last "Node:" line.
PORT="${VLLM_PORT:-$(python -c 'import socket; s = socket.socket(); s.bind(("", 0)); print(s.getsockname()[1])')}"

echo "Node: $(hostname)  Model: $MODEL  Port: $PORT"
echo "Tool parser: $TOOL_PARSER  Extra vLLM settings: ${EXTRA_ARGS[*]:-none}"
echo "Tunnel from your laptop:  ssh -N -L 8000:$(hostname):$PORT <you>@<login-node>"

# Optional fine-tuned adapters, served next to the base model: LORA_MODULES="name=/path/to/adapter name2=/path/2".
# Requests pick one by sending its name as the model. Adapters must be trained on $MODEL.
LORA_ARGS=()
if [ -n "${LORA_MODULES:-}" ]; then
  read -r -a modules <<< "$LORA_MODULES"
  LORA_ARGS=(--enable-lora --max-lora-rank 64 --lora-modules "${modules[@]}")
  echo "Adapters: ${modules[*]}"
fi

vllm serve "$MODEL" \
  --host 0.0.0.0 --port "$PORT" \
  --api-key "$VLLM_API_KEY" \
  --max-model-len 16384 \
  --enable-auto-tool-choice --tool-call-parser "$TOOL_PARSER" \
  --generation-config vllm \
  ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} \
  ${LORA_ARGS[@]+"${LORA_ARGS[@]}"}
