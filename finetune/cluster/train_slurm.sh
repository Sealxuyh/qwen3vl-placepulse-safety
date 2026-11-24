#!/bin/bash
# SLURM job: LoRA fine-tune Qwen3-VL-8B-Instruct with LLaMA-Factory, then score the validation pairs.
# Submit from the repo root:   sbatch finetune/cluster/train_slurm.sh
# Change partition/account/GPU type to what your cluster offers (see `sinfo`).
#SBATCH --job-name=qwen3vl-pp2-lora
#SBATCH --nodes=1
# PACE ICE: 80 GB H100. Keep the same GPU type for every run (scoring numerics)
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
# ICE allows 16 h; a 2-epoch run should need less (check the first log)
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
# PACE ICE (max 16 h)
#SBATCH --partition=ice-gpu
##SBATCH --account=YOUR_ACCOUNT

set -euo pipefail
mkdir -p logs

# ---------- paths (edit) ----------
ENV_DIR=${ENV_DIR:-$HOME/envs/qwenvl}
DATA=${DATA:-$PWD/data_pp2}             # output of python -m ppsafety.prepare (docs/WORKFLOW.md step 2)
RUN=${RUN:-$PWD/saves/qwen3vl-8b-pp2-lora}
LF_ARGS=${LF_ARGS:-}                    # extra overrides, e.g. "learning_rate=5e-5 lora_rank=32 seed=1"
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}
# ----------------------------------
# training runs from finetune/cluster, so make relative paths absolute (relative to the repo root)
DATA=$(realpath -m "$DATA")
RUN=$(realpath -m "$RUN")

# module load anaconda3
source "$ENV_DIR/bin/activate"
python finetune/cluster/check_env.py --gpu --data "$DATA"   # fail in seconds if the env or data is broken
nvidia-smi
cp finetune/cluster/dataset_info.json "$DATA/llamafactory/"

# 1) train (torchrun over all GPUs SLURM gave this job)
NGPU=$(nvidia-smi -L | wc -l)
DS_ARG=""
if [ "$NGPU" -gt 1 ]; then DS_ARG="deepspeed=ds_z2.json"; fi   # ZeRO-2 only helps with several GPUs
cd finetune/cluster
FORCE_TORCHRUN=1 NPROC_PER_NODE=$NGPU llamafactory-cli train qwen3vl_8b_lora_sft.yaml \
  dataset_dir="$DATA/llamafactory" output_dir="$RUN" $DS_ARG $LF_ARGS
cd ../..

# 2) score on validation only; the test split is scored once at the end (workflow step 7)
python -m ppsafety.scoring --data "$DATA/val.jsonl" --adapter "$RUN" --out "results/finetune/$(basename "$RUN")_val"
