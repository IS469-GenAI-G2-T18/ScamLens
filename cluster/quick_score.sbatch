#!/bin/bash
# quick_score BERT fine-tuning job. The web app's Fine-tune page (quick_score) submits this and sets the variables below.
# A requeued job (PreemptMode=REQUEUE) resumes from the latest checkpoint in RUN_DIR, with the same params.json.

#SBATCH --job-name=scamlens-qscore
#SBATCH --partition=student
# Always name the GPU type: plain gpu:1 can land on an old card. DistilBERT/BERT need only a few GB.
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --requeue

set -euo pipefail

module load Python/3.12.8-GCCcore-13.3.0
source ~/venvs/finetune/bin/activate
export HF_HOME="${HF_HOME:-$HOME/scratch/hf}"
export HF_HUB_OFFLINE=1   # GPU nodes are offline; the app downloads the base model on the login node first

: "${SCAMLENS_DIR:?}" "${MODEL:?}" "${DATASET:?}" "${RUN_DIR:?}" "${MODEL_DIR:?}"

# An optional test file is uploaded next to the dataset. It is only scored after training.
TEST_ARGS=()
if [ -f "$RUN_DIR/test.jsonl" ]; then
  TEST_ARGS=(--test-dataset "$RUN_DIR/test.jsonl")
fi

echo "Node: $(hostname)  Model: $MODEL  Dataset: $DATASET"
python "$SCAMLENS_DIR/scripts/quick_score_train.py" \
  --config "$RUN_DIR/params.json" \
  --dataset "$DATASET" --run-dir "$RUN_DIR" --model-dir "$MODEL_DIR" \
  ${TEST_ARGS[@]+"${TEST_ARGS[@]}"}
