#!/bin/bash
# SLURM job: score one configuration on one split (no training).
# Used by both tracks. Run from the repo root, for example:
#   sbatch finetune/cluster/eval_slurm.sh                                                  # baseline on val
#   SPLIT=test OUT=results/baseline/test sbatch finetune/cluster/eval_slurm.sh             # baseline on test
#   SPLIT=test ADAPTER=saves/final_s1 OUT=results/finetune/ft_s1_test sbatch finetune/cluster/eval_slurm.sh
#   SPLIT=test PROMPT_FILE=prompts/optimized.txt OUT=results/prompt_opt/opt_test sbatch finetune/cluster/eval_slurm.sh
#SBATCH --job-name=qwen3vl-pp2-eval
#SBATCH --nodes=1
# PACE ICE: same GPU type as training, so every configuration is scored alike
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
# PACE ICE (max 16 h)
#SBATCH --partition=ice-gpu
##SBATCH --account=YOUR_ACCOUNT

set -euo pipefail
mkdir -p logs
ENV_DIR=${ENV_DIR:-$HOME/envs/qwenvl}
DATA=${DATA:-$PWD/data_pp2}
SPLIT=${SPLIT:-val}
ADAPTER=${ADAPTER:-}
OUT=${OUT:-results/baseline/$SPLIT}
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}

source "$ENV_DIR/bin/activate"
python finetune/cluster/check_env.py --gpu --data "$DATA"   # fail in seconds if the env or data is broken
PROMPT_FILE=${PROMPT_FILE:-}
MODEL=${MODEL:-}                        # e.g. Qwen/Qwen3-VL-32B-Instruct for the larger zero-shot reference
BATCH=${BATCH:-8}
python -m ppsafety.scoring --data "$DATA/$SPLIT.jsonl" --out "$OUT" --batch-size "$BATCH" ${MODEL:+--model "$MODEL"} ${ADAPTER:+--adapter "$ADAPTER"} ${PROMPT_FILE:+--prompt-file "$PROMPT_FILE"}
