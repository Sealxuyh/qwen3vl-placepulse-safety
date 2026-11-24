# Running the fine-tuning on PACE ICE

Replace GT_USERNAME with your Georgia Tech username. Lines marked "check" depend on current ICE policy; confirm them with `pace-quota`, `sinfo` and the PACE ICE documentation.

## 0. Before you start
- Merge the reorganize-two-tracks branch into main on GitHub (or clone that branch in step 2).
- Big files go to **scratch**, not home: the model (about 17.5 GB), the Python environment (about 10 GB), the images (2.5 GB) and the adapters and checkpoints. Home quotas on ICE are small. Run `pace-quota` to see your limits (check).
- Code lives in home: ~/cse8803/project.

## 1. Let ICE pull your private repo (once)
On ICE:

    ssh-keygen -t ed25519 -C "GT_USERNAME@ice"      # press Enter for the defaults
    cat ~/.ssh/id_ed25519.pub

Copy the printed line to GitHub: Settings, SSH and GPG keys, New SSH key. Then test with `ssh -T git@github.com`.

## 2. Get the code

    cd ~/cse8803/project
    git clone git@github.com:Sealxuyh/qwen3vl-placepulse-safety.git
    cd qwen3vl-placepulse-safety
    # if the branch is not merged yet:  git checkout reorganize-two-tracks

Adapters and checkpoints are written to `saves/` in the repo folder (LLaMA-Factory keeps up to 3 checkpoints per run, each with optimizer state), so point that folder at scratch:

    mkdir -p ~/scratch/saves && ln -s ~/scratch/saves saves

## 3. Upload and unpack the data
From PowerShell on your PC (about 2.6 GB; it asks for your GT password and Duo):

    scp "C:\Users\hai\OneDrive - Georgia Institute of Technology\06_Research_PRJ_2026_LLM\place-pulse-2.0.zip" GT_USERNAME@login-ice.pace.gatech.edu:~/scratch/

Then on ICE:

    mkdir -p ~/scratch/place-pulse-2.0
    unzip -q ~/scratch/place-pulse-2.0.zip -d ~/scratch/place-pulse-2.0 -x "__MACOSX/*"
    ls ~/scratch/place-pulse-2.0      # expect images/ votes.tsv studies.tsv qscores.tsv locations.tsv places.tsv

The zip has these at its top level, so they land directly in ~/scratch/place-pulse-2.0.

## 4. Build the environment (once)
Put the environment, the Hugging Face cache and the split files on scratch. Add these lines to ~/.bashrc and open a new shell (or `source ~/.bashrc`). `sbatch` passes your environment to the job, so every job sees them:

    export HF_HOME=~/scratch/hf_cache
    export ENV_DIR=~/scratch/envs/qwenvl
    export DATA=~/scratch/data_pp2

Then, from the repo root:

    module load anaconda3            # or the python module ICE provides (check: module avail)
    conda create -y -p ~/scratch/envs/py311 python=3.11     # LLaMA-Factory needs Python >= 3.11; ICE's anaconda3 is 3.10
    PYTHON=~/scratch/envs/py311/bin/python3 WORK=~/scratch bash finetune/cluster/setup_env.sh
    source $ENV_DIR/bin/activate

setup_env.sh creates the environment in ENV_DIR, clones LLaMA-Factory into WORK, installs PyTorch (CUDA 12.6), LLaMA-Factory, DeepSpeed and this repo's `ppsafety` package (`pip install -e`), and downloads Qwen/Qwen3-VL-8B-Instruct into HF_HOME. If the login node is slow or kills the install, run it inside an interactive job instead (step 6 shows how to ask for one).

## 5. Rebuild the splits

    python -m ppsafety.prepare --votes ~/scratch/place-pulse-2.0/votes.tsv --images ~/scratch/place-pulse-2.0/images --out $DATA --cities "atlanta,boston,chicago,denver,houston,losangeles,minneapolis,montreal,newyork,philadelphia,portland,sanfrancisco,toronto,washingtondc,seattle" --split city --test-cities "atlanta,houston,montreal,philadelphia" --val-cities "denver,portland"
    cat $DATA/split_summary.json     # must say train 20584, val 644, test 5603

Check that the test pairs are exactly the ones from the PC:

    python -c "import json;print('\n'.join(json.loads(l)['pair_id'] for l in open('$DATA/test.jsonl')))" | sha256sum
    # must print ee065125f5b476f431347e7e24a8b12e86342cdd7e15829a971fbfd18c8144a2

## 6. Point the job scripts at ICE
See what GPUs and partitions exist:

    sinfo -o "%P %G %l" | sort -u

Edit the #SBATCH lines at the top of finetune/cluster/train_slurm.sh and finetune/cluster/eval_slurm.sh:
- GPU: an H100 or A100 if listed, for example `#SBATCH --gres=gpu:H100:1` (check the exact name in the sinfo output). bf16 LoRA needs at least 40 GB.
- Time: ICE caps job length (check). train_slurm.sh asks for 8 hours; that should cover one 2-epoch run on an H100/A100 (estimate; the first run's log gives the real time per epoch).
- The partition and account lines are commented out (`##SBATCH`); leave them that way unless ICE requires them (check).

DATA comes from your environment (step 4), so the scripts need no path edits. Commit the #SBATCH changes and push them to main, so the settings are saved.

Quick interactive test before submitting jobs (check the GPU name):

    salloc --gres=gpu:H100:1 --cpus-per-task=8 --mem=64G --time=01:00:00
    nvidia-smi
    source $ENV_DIR/bin/activate
    python -m ppsafety.scoring --data $DATA/val.jsonl --limit 20 --out ~/scratch/runs/check
    exit

## 7. Run
From the repo root (the job scripts use relative paths: logs/, saves/, results/):

    mkdir -p logs                                               # SLURM needs it before the job starts
    RUN=saves/test LF_ARGS="max_samples=200 num_train_epochs=1" sbatch finetune/cluster/train_slurm.sh   # short end-to-end test
    sbatch finetune/cluster/eval_slurm.sh                       # baseline on all 644 validation pairs -> results/baseline/val/
    sbatch finetune/cluster/train_slurm.sh                      # first fine-tuning run (lr 5e-5, 2 epochs) -> results/finetune/qwen3vl-8b-pp2-lora_val/
    squeue -u $USER                                             # watch the queue
    tail -f logs/*.out                                          # follow a job's log

Send me the two metrics.json files (baseline and fine-tuned validation) and the training time from the log, and we'll plan the sweep from there (docs/WORKFLOW.md, step 5).
