#!/bin/bash
# SLURM job: score one configuration on one split (no training).
# Run from the qwen-vl-finetune folder, for example:
#   sbatch cluster/eval_slurm.sh                                           # baseline on val
#   SPLIT=test OUT=runs/baseline_test sbatch cluster/eval_slurm.sh         # baseline on test
#   SPLIT=test ADAPTER=saves/qwen3vl-8b-pp2-lora OUT=runs/lora_test sbatch cluster/eval_slurm.sh
#SBATCH --job-name=qwen3vl-pp2-eval
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
##SBATCH --partition=gpu
##SBATCH --account=YOUR_ACCOUNT

set -euo pipefail
mkdir -p logs
ENV_DIR=${ENV_DIR:-$HOME/envs/qwenvl}
DATA=${DATA:-$PWD/data_pp2}
SPLIT=${SPLIT:-val}
ADAPTER=${ADAPTER:-}
OUT=${OUT:-runs/baseline_$SPLIT}
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}

source "$ENV_DIR/bin/activate"
PROMPT_FILE=${PROMPT_FILE:-}
python evaluate_pairs.py --data "$DATA/$SPLIT.jsonl" --out "$OUT" ${ADAPTER:+--adapter "$ADAPTER"} ${PROMPT_FILE:+--prompt-file "$PROMPT_FILE"}
