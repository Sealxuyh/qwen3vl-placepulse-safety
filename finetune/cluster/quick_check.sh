#!/bin/bash
# Five-minute end-to-end check of the training pipeline: environment, 2 LLaMA-Factory training steps,
# saving the adapter, and scoring 4 validation pairs with it. Run it before any real training job.
#
# Interactive (see errors immediately, rerun after a fix without queueing again):
#   salloc --partition=ice-gpu --gres=gpu:l40s:1 --cpus-per-task=8 --mem=64G --time=00:45:00
#   bash finetune/cluster/quick_check.sh
#   exit                                   # give the GPU back
# Or as a short batch job (short jobs usually start sooner):
#   sbatch finetune/cluster/quick_check.sh
#SBATCH --job-name=qwen3vl-pp2-quickcheck
#SBATCH --nodes=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=ice-gpu

set -euo pipefail
mkdir -p logs
ENV_DIR=${ENV_DIR:-$HOME/envs/qwenvl}
DATA=$(realpath -m "${DATA:-$PWD/data_pp2}")
RUN=$(realpath -m "saves/quick_check")
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}

source "$ENV_DIR/bin/activate"
echo "== 1/3 environment"
python finetune/cluster/check_env.py --gpu --data "$DATA"
cp finetune/cluster/dataset_info.json "$DATA/llamafactory/"

echo "== 2/3 two training steps with LLaMA-Factory (same YAML as the real runs)"
rm -rf "$RUN"
cd finetune/cluster
FORCE_TORCHRUN=1 NPROC_PER_NODE=1 llamafactory-cli train qwen3vl_8b_lora_sft.yaml \
  dataset_dir="$DATA/llamafactory" output_dir="$RUN" \
  max_samples=32 max_steps=2 logging_steps=1 save_steps=2   # (no eval_strategy=no: the CLI reads "no" as False)
cd ../..
test -f "$RUN/adapter_model.safetensors" && echo "adapter saved: $RUN"

echo "== 3/3 scoring 4 validation pairs with the adapter"
python -m ppsafety.scoring --data "$DATA/val.jsonl" --adapter "$RUN" --limit 4 --batch-size 4 \
  --out results/finetune/quick_check_val

echo
echo "QUICK CHECK PASSED: the real training job should run."
