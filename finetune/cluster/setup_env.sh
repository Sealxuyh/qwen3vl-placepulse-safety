#!/bin/bash
# One-time environment setup on the cluster (run on a login node, or an interactive GPU node
# if login nodes have no internet/CUDA). Adjust the module line to your cluster.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)   # this repository

# module load anaconda3            # e.g. on Georgia Tech PACE/ICE; check `module avail`
ENV_DIR=${ENV_DIR:-$HOME/envs/qwenvl}
WORK=${WORK:-$HOME/qwen-vl-finetune}
# LLaMA-Factory needs Python >= 3.11. If the cluster's python3 is older (PACE ICE anaconda3 is 3.10),
# make a 3.11 interpreter once and pass it in:
#   conda create -y -p ~/scratch/envs/py311 python=3.11
#   PYTHON=~/scratch/envs/py311/bin/python3 bash finetune/cluster/setup_env.sh
PYTHON=${PYTHON:-python3}
if ! "$PYTHON" -c 'import sys; sys.exit(sys.version_info < (3, 11))'; then
  echo "ERROR: $PYTHON is $("$PYTHON" -V 2>&1); LLaMA-Factory needs Python >= 3.11 (see the comment above)." >&2
  exit 1
fi

"$PYTHON" -m venv "$ENV_DIR"
source "$ENV_DIR/bin/activate"
pip install --upgrade pip
# torch, torchvision and torchaudio must come from the same CUDA build. The cu126 index has torchaudio
# only up to 2.11, and LLaMA-Factory imports torchaudio, so pin the trio to 2.11 (cu126).
pip install "torch==2.11.0" torchvision "torchaudio==2.11.0" --index-url https://download.pytorch.org/whl/cu126

mkdir -p "$WORK" && cd "$WORK"
[ -d LlamaFactory ] || git clone --depth 1 https://github.com/hiyouga/LlamaFactory.git
cd LlamaFactory
pip install -e .
pip install -r requirements/metrics.txt -r requirements/deepspeed.txt
pip install bitsandbytes peft        # QLoRA option + ppsafety.scoring
pip install -e "$REPO"               # the shared ppsafety package (python -m ppsafety.*)
# pip install flash-attn --no-build-isolation   # optional, Ampere/Hopper only

# check that nothing above replaced the CUDA 12.6 torch trio
python -c "import torch, torchvision, torchaudio; print(torch.__version__, torchvision.__version__, torchaudio.__version__)"
python -c "from transformers import AutoProcessor, AutoModelForImageTextToText; import peft, llamafactory; print('imports ok')"

# Pre-download the model once (put HF_HOME on scratch/project storage, not $HOME, if quota is small)
if command -v hf >/dev/null; then hf download Qwen/Qwen3-VL-8B-Instruct; else huggingface-cli download Qwen/Qwen3-VL-8B-Instruct; fi   # newer huggingface_hub: hf
echo "done: activate with  source $ENV_DIR/bin/activate"
