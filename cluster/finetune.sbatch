#!/bin/bash
# QLoRA fine-tuning job. The web app's Fine-tune page submits this and sets the variables below.
# A requeued job (PreemptMode=REQUEUE) resumes from the latest checkpoint in RUN_DIR, with the same params.json.

#SBATCH --job-name=scamlens-finetune
#SBATCH --partition=student
# Always name the GPU type: plain gpu:1 can land on an 11 GB GTX 1080 Ti. 14B in 4-bit trains well within 48 GB.
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --requeue

set -euo pipefail

module load Python/3.12.8-GCCcore-13.3.0
source ~/venvs/finetune/bin/activate
export HF_HOME="${HF_HOME:-$HOME/scratch/hf}"
export HF_HUB_OFFLINE=1   # GPU nodes are offline; setup_finetune.sh downloads the model on the login node

: "${SCAMLENS_DIR:?}" "${MODEL:?}" "${DATASET:?}" "${RUN_DIR:?}" "${ADAPTER_DIR:?}"

# An optional test file is uploaded next to the dataset. It is only used for the evaluation after training.
TEST_ARGS=()
if [ -f "$RUN_DIR/test.jsonl" ]; then
  TEST_ARGS=(--test-dataset "$RUN_DIR/test.jsonl")
fi

echo "Node: $(hostname)  Model: $MODEL  Dataset: $DATASET"
python "$SCAMLENS_DIR/scripts/finetune.py" \
  --config "$RUN_DIR/params.json" \
  --model "$MODEL" --dataset "$DATASET" --run-dir "$RUN_DIR" --adapter-dir "$ADAPTER_DIR" \
  ${TEST_ARGS[@]+"${TEST_ARGS[@]}"}
