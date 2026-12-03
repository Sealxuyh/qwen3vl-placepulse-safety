# Adapting Qwen3-VL-8B to perceived street safety: fine-tuning vs prompt optimization

CSE 8803 (Fall 2026), Team 16: Hyebin Kim, Yuhan Xu. Report: `report/main.tex` (NeurIPS format).

We adapt **Qwen3-VL-8B-Instruct** to Place Pulse 2.0 pairwise safety judgments ("which of two street-view images looks safer?") with (1) automated prompt optimization and (2) LoRA fine-tuning, and compare both with a preregistered fixed-prompt baseline on 5,603 test pairs from four held-out cities. Every configuration is scored the same way: next-token probability of `A` vs `B`, each pair in both image orders.

## Headline results (test, 5,603 pairs)

| Configuration | Accuracy | Gain vs baseline [95% CI] | Paired t p | Swap consistency |
|---|---|---|---|---|
| Fixed prompt (baseline) | 0.630 | – | – | 0.824 |
| **LoRA fine-tuned, mean ± SD of seeds 1, 2, 3** | **0.656 ± 0.004** | **+2.7 ± 0.4** (each seed CI > 0) | each < 1e-3 | **0.943 ± 0.015** |
| Optimized prompt | TBD (prompt track) | | | |
| CLIP ViT-L/14 + logistic regression (reference) | 0.657 | +2.7 [1.5, 3.9] | 8e-6 | 1.000 |

Per-seed numbers, validation ablations and per-city results: `finetune/results_tables.md`; figures: `finetune/figures/`. CLIP baseline and image-ranking results: `analysis/results/`.

## Repository map

```
ppsafety/        shared code: votes (reader), prepare (splits), city_stats, prompts, scoring, compare
prompts/         baseline.txt (preregistered prompt); optimized.txt (final optimized prompt)
finetune/        LoRA fine-tuning: cluster/ (LLaMA-Factory config + SLURM jobs), local smoke test, notebook,
                 make_report.py (tables/figures), FINAL_CONFIG.md, results_tables.md, figures/
prompt_opt/      prompt optimization: score_prompts.py, candidates/, WORKFLOW.md
baselines/       clip_logreg.py (CLIP + logistic-regression reference baseline)
analysis/        ranking.py (Bradley-Terry image scores vs Place Pulse TrueSkill, Spearman)
report/          main.tex, refs.bib, figures/
docs/            WORKFLOW.md, PACE_ICE.md (cluster setup), COLLABORATION.md
tests/           test_prompts.py (baseline prompt is identical everywhere)
```

## 1. Setup

Linux + one NVIDIA GPU with at least 40 GB for bf16 (we used an H100 80GB; scoring alone also fits a 24 GB card). Python 3.11.

```bash
git clone https://github.com/Sealxuyh/qwen3vl-placepulse-safety.git && cd qwen3vl-placepulse-safety
# full training environment (LLaMA-Factory, pinned torch 2.11.0+cu126, model download):
PYTHON=python3.11 WORK=$HOME/work ENV_DIR=$HOME/envs/qwenvl bash finetune/cluster/setup_env.sh
source $HOME/envs/qwenvl/bin/activate
python finetune/cluster/check_env.py --data data_pp2      # after step 2; must end with "environment OK"
```
Scoring/evaluation only (no training): `pip install torch==2.11.0 torchvision torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu126 && pip install -e ".[model]"`.
Versions used for the reported results: torch 2.11.0+cu126, transformers 5.17.0, peft 0.18.1, accelerate 1.11.0, LlamaFactory 0.9.6.dev0.

## 2. Data

Place Pulse 2.0 is not redistributed here. Download the raw MIT Place Pulse 2.0 export `place-pulse-2.0.zip` (2.6 GB) from https://www.dropbox.com/scl/fi/j19aw939mvgz2prdfo722/place-pulse-2.0.zip?e=1 and unzip it so that `DATA/` contains `images/` (110,988 files named `<lat>_<lon>_<id>_<City>.JPG`), `votes.tsv`, `studies.tsv`, `qscores.tsv`, `locations.tsv`, `places.tsv`.

Build the splits (seed 42; ~1 minute):
```bash
python -m ppsafety.prepare --votes DATA/votes.tsv --images DATA/images --out data_pp2 \
  --cities "atlanta,boston,chicago,denver,houston,losangeles,minneapolis,montreal,newyork,philadelphia,portland,sanfrancisco,toronto,washingtondc,seattle" \
  --split city --test-cities "atlanta,houston,montreal,philadelphia" --val-cities "denver,portland"
cat data_pp2/split_summary.json        # train 20584 (incl. swaps) / val 644 / test 5603
python -c "import json;print('\n'.join(json.loads(l)['pair_id'] for l in open('data_pp2/test.jsonl')))" | sha256sum
# must print ee065125f5b476f431347e7e24a8b12e86342cdd7e15829a971fbfd18c8144a2
```

## 3. Reproduce the headline numbers from the released adapters (≈15 min per run on an H100)

Trained LoRA adapters (seeds 1, 2, 3; ~210 MB each): https://huggingface.co/Eigenyuhan/qwen3vl-8b-placepulse-safety-lora (one subfolder per seed). Download them to `saves/final_s1`, `saves/final_s2`, `saves/final_s3` with `hf download Eigenyuhan/qwen3vl-8b-placepulse-safety-lora --local-dir saves`, then:
```bash
python -m ppsafety.scoring --data data_pp2/test.jsonl --out results/baseline/test                 # 0.630
for s in 1 2 3; do
  python -m ppsafety.scoring --data data_pp2/test.jsonl --adapter saves/final_s$s --out results/finetune/ft_s${s}_test
  python -m ppsafety.compare results/baseline/test/predictions.csv results/finetune/ft_s${s}_test/predictions.csv
done                                                                                               # 0.652 / 0.659 / 0.658
```
On SLURM: `SPLIT=test OUT=results/baseline/test sbatch finetune/cluster/eval_slurm.sh` and `SPLIT=test ADAPTER=saves/final_s1 OUT=results/finetune/ft_s1_test sbatch finetune/cluster/eval_slurm.sh` (edit the `#SBATCH` partition/GPU lines for your cluster). Scoring is deterministic; on a different GPU type a few pairs near p=0.5 can flip.

## 4. Retrain the adapters (≈70 min each on one H100)

Final configuration (`finetune/FINAL_CONFIG.md`): `finetune/cluster/qwen3vl_8b_lora_sft.yaml` (LoRA r=16, α=32, dropout 0.05, lr 5e-5 cosine with 5% warmup, 2 epochs, batch 8 × 2 accumulation, bf16, answer-token loss) plus the vision encoder unfrozen:
```bash
mkdir -p logs
for s in 1 2 3; do
  RUN=saves/final_s$s LF_ARGS="freeze_vision_tower=false seed=$s" DATA=$PWD/data_pp2 sbatch finetune/cluster/train_slurm.sh
done
```
Each job trains with LLaMA-Factory, saves the adapter in `saves/final_s$s` and scores validation into `results/finetune/final_s${s}_val/`. Without SLURM, run the same lines of `train_slurm.sh` directly (`bash finetune/cluster/train_slurm.sh` works on a GPU machine). Validation ablations (Table 3 of the report): `RUN=saves/default`, `RUN=saves/lr1e-4 LF_ARGS="learning_rate=1e-4"`, `RUN=saves/r32 LF_ARGS="lora_rank=32 lora_alpha=64"`, `RUN=saves/vision LF_ARGS="freeze_vision_tower=false"` (seed 42).

## 5. Prompt optimization

TBD (prompt track): command that reproduces `prompts/optimized.txt`, then
```bash
python -m ppsafety.scoring --data data_pp2/test.jsonl --prompt-file prompts/optimized.txt --out results/prompt_opt/optimized_test
python -m ppsafety.compare results/baseline/test/predictions.csv results/prompt_opt/optimized_test/predictions.csv
```

## 6. Reference baselines and analyses

```bash
python -m baselines.clip_logreg --data data_pp2 --images DATA/images --out results/baseline_clip      # 0.657 (single GPU, < 1 h)
python -m analysis.ranking --pp2 DATA --run baseline=results/baseline/test/predictions.csv \
  --run ft_s1=results/finetune/ft_s1_test/predictions.csv --run ft_s2=results/finetune/ft_s2_test/predictions.csv \
  --run ft_s3=results/finetune/ft_s3_test/predictions.csv --out results/ranking
python -m finetune.make_report --root . --out report_out          # tables + figures from results/ and saves/
```

## Compute

One NVIDIA H100 80GB per job (Georgia Tech PACE ICE). Fine-tuning: 7 runs, 9.1 GPU-hours; scoring: 1.0 GPU-hour; CLIP baseline and local QLoRA pilots: RTX 3080 Laptop, ~2.5 hours. Details in the report appendix.
