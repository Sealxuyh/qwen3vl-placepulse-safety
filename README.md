# Fine-tuning vs prompt optimization for perceived street safety (Qwen3-VL, Place Pulse 2.0)

CSE 8803 project (Yuhan and Hyebin).

## The study

**Question.** A multimodal LLM can judge which of two street-view images looks safer, but how well does it agree with people? We compare two ways of adapting **Qwen3-VL-8B-Instruct** to human safety perceptions: changing the model's weights (LoRA fine-tuning) and changing only the instruction (prompt optimization).

**Task.** Each item is one Place Pulse 2.0 vote: two street-view images from North American cities and the answer a person gave to "which place looks safer?". The model answers `A` or `B`. Ties are dropped.

**Four configurations**, all scored on the same frozen test set with the same scoring method:

| Configuration | Prompt | Weights |
|---|---|---|
| Baseline | preregistered fixed prompt (`prompts/baseline.txt`) | original |
| Prompt optimization | optimized prompt (`prompts/optimized.txt`) | original |
| Fine-tuning | preregistered fixed prompt | + LoRA adapter |
| Combined (optional) | optimized prompt | + LoRA adapter |

**Primary metric.** Pairwise accuracy: the share of test pairs where the model picks the same image as the voter. The model's answer is read from its next-token probability of `A` vs `B`, so every pair gets a valid answer. Each pair is also scored with the images swapped, which gives the secondary metric *swap consistency* (order stability) and the *A-rate* (position bias).

**Decision rule (preregistered).** A configuration counts as an improvement over the baseline if its test accuracy is at least 2 percentage points higher and the paired test gives p < 0.05. `python -m ppsafety.compare` reports the difference with a 95% CI, McNemar's exact test and the preregistered paired t-test.

**Data.** North America, 15 cities, whole cities held out: train 10,292 pairs (20,584 with A/B-swapped copies), validation 644 pairs (Denver, Portland), test 5,603 pairs (Atlanta, Houston, Montreal, Philadelphia).

## Repository map

```
ppsafety/        shared and frozen: votes, prepare (splits), city_stats, prompts, scoring, compare
prompts/         baseline.txt (frozen); optimized.txt is added by the prompt track at the end
finetune/        fine-tuning track (Yuhan): local smoke test, Colab/Kaggle notebook, cluster/ jobs
prompt_opt/      prompt optimization track (Hyebin): candidates/, score_prompts.py
docs/            WORKFLOW.md (step-by-step plan), COLLABORATION.md (rules, ownership, git workflow), PACE_ICE.md (cluster setup)
results/         run outputs, gitignored except README.md
tests/           checks on the frozen pieces
```

Start with [docs/COLLABORATION.md](docs/COLLABORATION.md) for the rules both tracks follow, then [docs/WORKFLOW.md](docs/WORKFLOW.md) for the full plan.

## Setup

```bash
conda create -n cse8803 python=3.11 && conda activate cse8803     # or use an existing env
pip install torch --index-url https://download.pytorch.org/whl/cu126   # match your CUDA driver
pip install -e ".[model]"            # the ppsafety package + transformers, peft, bitsandbytes, accelerate
python tests/test_prompts.py         # sanity check
```
Data prep, `city_stats` and `compare` need only the standard library (`pip install -e .`). Data never goes in the repo; keep the images outside synced folders (for example `C:\Users\<you>\data\place-pulse-2.0`).

Build the splits (same arguments for everyone):
```bash
python -m ppsafety.prepare --votes DATA/votes.tsv --images DATA/images --out data_pp2 \
  --cities "atlanta,boston,chicago,denver,houston,losangeles,minneapolis,montreal,newyork,philadelphia,portland,sanfrancisco,toronto,washingtondc,seattle" \
  --split city --test-cities "atlanta,houston,montreal,philadelphia" --val-cities "denver,portland"
```

## Quickstart by track

**Baseline (either of us)**
```bash
python -m ppsafety.scoring --data data_pp2/val.jsonl --images DATA/images --out results/baseline/val
```

**Prompt optimization** ([prompt_opt/README.md](prompt_opt/README.md))
```bash
python -m prompt_opt.score_prompts --prompts prompt_opt/candidates --data data_pp2/val.jsonl \
    --images DATA/images --out results/prompt_opt/round1_val
```

**Fine-tuning** ([finetune/README.md](finetune/README.md))
```bash
python -m finetune.smoke_test_local --data <pp2-safety folder> --max-steps 300 --eval-every 100 --n-eval 0 --lr 5e-5 --out <run folder>
sbatch finetune/cluster/train_slurm.sh          # real runs on the cluster
```
On PACE ICE, set up with [docs/PACE_ICE.md](docs/PACE_ICE.md) first.

**Final comparison (once per configuration, on test)**
```bash
python -m ppsafety.scoring --data data_pp2/test.jsonl --out results/baseline/test
python -m ppsafety.scoring --data data_pp2/test.jsonl --prompt-file prompts/optimized.txt --out results/prompt_opt/optimized_test
python -m ppsafety.scoring --data data_pp2/test.jsonl --adapter saves/final_s1 --out results/finetune/ft_s1_test
python -m ppsafety.compare results/baseline/test/predictions.csv results/finetune/ft_s1_test/predictions.csv
```
