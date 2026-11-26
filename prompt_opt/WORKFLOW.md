# Prompt optimization: step-by-step (Hyebin)

Goal: find a better instruction prompt for the **unchanged** Qwen3-VL-8B-Instruct, then score it on the frozen test set **exactly the way the fine-tuning track was scored**, so the two results can be compared pair by pair. The rules are in [README.md](README.md) and [../docs/COLLABORATION.md](../docs/COLLABORATION.md).

Reference numbers you should be able to reproduce (bf16 model, H100, batch size 8):

| Configuration | Split | Accuracy | Swap consistency | A-rate |
|---|---|---|---|---|
| Baseline prompt | val (644 pairs) | 0.655 | 0.879 | 0.561 |
| Baseline prompt | test (5,603 pairs) | 0.630 | 0.824 | 0.559 |
| Fine-tuned (LoRA, mean of 3 seeds) | test | 0.656 | 0.943 | 0.513 |

## 1. Set up on PACE ICE (once)

Log in with `ssh GT_USERNAME@login-ice.pace.gatech.edu` (GT VPN off campus). Big files (model, environment, data) go to `~/scratch`; home quotas are small. [../docs/PACE_ICE.md](../docs/PACE_ICE.md) has more detail on each step.

**1a. Get the code.** Add an SSH key to GitHub (`ssh-keygen -t ed25519`, press Enter at every question, paste `~/.ssh/id_ed25519.pub` into GitHub, Settings, SSH and GPG keys), then:

    mkdir -p ~/scratch/cse8803 && cd ~/scratch/cse8803
    git clone git@github.com:Sealxuyh/qwen3vl-placepulse-safety.git
    cd qwen3vl-placepulse-safety
    git config --global pull.ff only

**1b. Get the data.** Download `place-pulse-2.0.zip` from the link Yuhan shares, copy it to `~/scratch/` (e.g. `scp place-pulse-2.0.zip GT_USERNAME@login-ice.pace.gatech.edu:~/scratch/` from your computer), then on ICE:

    mkdir -p ~/scratch/place-pulse-2.0
    unzip -q ~/scratch/place-pulse-2.0.zip -d ~/scratch/place-pulse-2.0 -x "__MACOSX/*"     # takes 5-15 min
    ls ~/scratch/place-pulse-2.0/images | wc -l                                                # 110988

**1c. Settings for every shell and job.** Add these lines to `~/.bashrc`, then `source ~/.bashrc`:

    export HF_HOME=~/scratch/hf_cache          # where the model is downloaded
    export ENV_DIR=~/scratch/envs/qwenvl       # the Python environment
    export DATA=~/scratch/data_pp2             # the split files
    alias sbatch='sbatch --mail-type=END,FAIL --mail-user=GT_USERNAME@gatech.edu'   # email when a job ends

**1d. Environment and model download.** ICE's own Python is 3.10; LLaMA-Factory and the scripts need 3.11, so make one with conda first. `setup_env.sh` then builds the environment (PyTorch 2.11 for CUDA 12.6, transformers, PEFT, LLaMA-Factory, this repo's `ppsafety` package) and **downloads the model** `Qwen/Qwen3-VL-8B-Instruct` (17.5 GB, public on Hugging Face, a few minutes) into `$HF_HOME`:

    module load anaconda3
    conda create -y -p ~/scratch/envs/py311 python=3.11
    PYTHON=~/scratch/envs/py311/bin/python3 WORK=~/scratch bash finetune/cluster/setup_env.sh
    source $ENV_DIR/bin/activate

If the model download step was interrupted, run it on its own: `source $ENV_DIR/bin/activate && hf download Qwen/Qwen3-VL-8B-Instruct`. The model is never committed to git; everyone downloads the same public weights.

**1e. Splits.**

    python -m ppsafety.prepare --votes ~/scratch/place-pulse-2.0/votes.tsv --images ~/scratch/place-pulse-2.0/images --out $DATA --cities "atlanta,boston,chicago,denver,houston,losangeles,minneapolis,montreal,newyork,philadelphia,portland,sanfrancisco,toronto,washingtondc,seattle" --split city --test-cities "atlanta,houston,montreal,philadelphia" --val-cities "denver,portland"
    python -c "import json;print('\n'.join(json.loads(l)['pair_id'] for l in open('$DATA/test.jsonl')))" | sha256sum

The first must report train 20584 / val 644 / test 5603; the hash must be `ee065125f5b476f431347e7e24a8b12e86342cdd7e15829a971fbfd18c8144a2` (same test pairs as Yuhan).

**1f. Check everything.** `python finetune/cluster/check_env.py --data $DATA` must end with `environment OK` (it also confirms the model is in your cache). Then `mkdir -p logs`.

From now on, always work from the repo folder with the environment active:

    cd ~/scratch/cse8803/qwen3vl-placepulse-safety && source $ENV_DIR/bin/activate && git pull

## 2. Reproduce the baseline on validation (sanity check)

    sbatch --time=01:00:00 finetune/cluster/eval_slurm.sh        # -> results/baseline/val/metrics.json

Accuracy should come out at **0.655** (swap 0.879), give or take 0.002 (a pair or two can flip with a different GPU or library build). If it does, your setup scores like Yuhan's. If it is further off, stop and compare environments before optimizing anything.

## 3. Search for prompts (train and val only)

Each candidate is a plain `.txt` file that replaces only the instruction. It must end by asking for a single letter A or B. Put candidates in a folder, e.g. `prompt_opt/round1/` (copy `candidates/00_baseline.txt` in as the reference).

Score a folder of candidates as a GPU job (the model is loaded once for all prompts):

    sbatch --partition=ice-gpu --gres=gpu:h100:1 --cpus-per-task=8 --mem=64G --time=02:00:00 \
      --output=logs/%x-%j.out --job-name=pe-score \
      --wrap "source $ENV_DIR/bin/activate && python -m prompt_opt.score_prompts --prompts prompt_opt/round1 --data $DATA/train.jsonl --limit 300 --seed 1 --out results/prompt_opt/round1_train300"

- Search on a fixed **train** subset (`--limit 300 --seed 1`, the same pairs for every prompt); use `errors.csv` of each prompt for error reflection (PromptAgent-style).
- Check finalists on **val** (`--data $DATA/val.jsonl`, all 644 pairs) and pick the final prompt there.
- For many quick iterations, an interactive GPU session avoids queueing each time: `salloc --partition=ice-gpu --gres=gpu:h100:1 --cpus-per-task=8 --mem=64G --time=02:00:00`, then run the `python -m prompt_opt.score_prompts ...` line directly.
- Keep the defaults: model `Qwen/Qwen3-VL-8B-Instruct` (bf16), batch size 8, H100. Never use `test.jsonl` here (the script refuses it).
- Log each round (candidates, data, best val accuracy) in `prompt_opt/LOG.md`.

**Commit as you go** (your own folder, straight to `main`, no review needed). Commit prompts, your optimizer code and the small summaries; never data, images, model files or `predictions.csv` (they contain image paths and are large):

    git pull
    cp results/prompt_opt/round1_val/leaderboard.csv prompt_opt/round1/leaderboard_val.csv    # small summary, optional
    git add prompt_opt/
    git status                     # check: only prompt_opt/ files, no .csv from results/, no images
    git commit -m "Prompt round 1: N candidates, best val acc X.XXX"
    git push

## 4. Freeze the final prompt

    git pull
    cp prompt_opt/round<N>/<best>.txt prompts/optimized.txt
    git add prompts/optimized.txt prompt_opt/ && git commit -m "Final optimized prompt (val acc X.XXX)" && git push

Tell Yuhan. From now on the prompt does not change.

## 5. Score on test, once

Baseline on test (should reproduce **0.630**, within about 0.002), then the optimized prompt, same script, same GPU type:

    SPLIT=test OUT=results/baseline/test sbatch --time=02:00:00 finetune/cluster/eval_slurm.sh
    SPLIT=test PROMPT_FILE=prompts/optimized.txt OUT=results/prompt_opt/optimized_test sbatch --time=02:00:00 finetune/cluster/eval_slurm.sh

## 6. Compare (CPU, seconds)

    python -m ppsafety.compare results/baseline/test/predictions.csv results/prompt_opt/optimized_test/predictions.csv | tee results/prompt_opt/test_compare.txt

This prints the gain with a 95% CI, McNemar p, the paired t-test and whether the preregistered rule (>= 2 points, p < 0.05) is met: the same output Yuhan reported for fine-tuning. Commit the results (not the predictions):

    git pull
    cp results/prompt_opt/test_compare.txt prompt_opt/test_compare.txt
    cp results/prompt_opt/optimized_test/metrics.json prompt_opt/test_metrics_optimized.json
    cp results/baseline/test/metrics.json prompt_opt/test_metrics_baseline_rerun.json
    git add prompt_opt/ && git commit -m "Prompt optimization: test results" && git push

## 7. Combined condition

Yuhan scores the fine-tuned adapters with `prompts/optimized.txt` (`ADAPTER=saves/final_s1 PROMPT_FILE=prompts/optimized.txt ...`). Nothing else needed from you.
