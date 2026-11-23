#!/bin/bash
# One-time environment setup on the cluster (run on a login node, or an interactive GPU node
# if login nodes have no internet/CUDA). Adjust the module line to your cluster.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)   # this repository

# module load anaconda3            # e.g. on Georgia Tech PACE/ICE; check `module avail`
ENV_DIR=${ENV_DIR:-$HOME/envs/qwenvl}
WORK=${WORK:-$HOME/qwen-vl-finetune}

python3 -m venv "$ENV_DIR"
source "$ENV_DIR/bin/activate"
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126   # match the cluster's CUDA driver

mkdir -p "$WORK" && cd "$WORK"
[ -d LlamaFactory ] || git clone --depth 1 https://github.com/hiyouga/LlamaFactory.git
cd LlamaFactory
pip install -e .
pip install -r requirements/metrics.txt -r requirements/deepspeed.txt
pip install bitsandbytes peft        # QLoRA option + ppsafety.scoring
pip install -e "$REPO"               # the shared ppsafety package (python -m ppsafety.*)
# pip install flash-attn --no-build-isolation   # optional, Ampere/Hopper only

# Pre-download the model once (put HF_HOME on scratch/project storage, not $HOME, if quota is small)
huggingface-cli download Qwen/Qwen3-VL-8B-Instruct
echo "done: activate with  source $ENV_DIR/bin/activate"
