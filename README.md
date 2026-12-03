# Adapting Qwen3-VL-8B to perceived street safety: fine-tuning vs prompt optimization

CSE 8803 (Fall 2026), Team 16: Hyebin Kim (prompt optimization), Yuhan Xu (fine-tuning). Report: `report/neurips_2026.tex` (NeurIPS format).

We adapt **Qwen3-VL-8B-Instruct** to Place Pulse 2.0 pairwise safety judgments ("which of two street-view images looks safer?") with (1) PromptAgent-style prompt optimization, which changes only the instruction, and (2) LoRA fine-tuning, which changes only the weights, and compare both with a fixed-instruction baseline on 5,603 test pairs from four held-out cities. Every configuration is scored the same way: next-token probability of `A` vs `B`, each pair in both image orders. A strategy counts as an improvement if it gains at least 2 percentage points over the baseline with paired t-test p < 0.05, for every seed.

## Headline results (test, 5,603 pairs)

| Configuration | Accuracy | Gain vs baseline (pp) | Paired t p | Swap consistency |
|---|---|---|---|---|
| Fixed prompt (baseline; H100 / A6000 run) | 0.630 / 0.630 | – | – | 0.824 / 0.825 |
| **LoRA fine-tuned, mean ± SD of seeds 1, 2, 3** | **0.656 ± 0.004** | **+2.66 ± 0.41** (2.20 / 2.95 / 2.84) | each < 1e-3 | **0.943 ± 0.015** |
| Optimized prompt, 32B optimizer, mean ± SD of 3 seeds | 0.637 ± 0.010 | +0.65 ± 0.97 (−0.25 / +1.68 / +0.54) | best 0.0025 | 0.897 ± 0.030 |
| Optimized prompt, 8B self-optimization, mean ± SD of 3 seeds | 0.628 ± 0.005 | −0.15 ± 0.48 | all > 0.1 | 0.832 ± 0.052 |
| CLIP ViT-L/14 + logistic regression (reference) | 0.657 | +2.73 [1.52, 3.94] | 8e-6 | 1.000 |

Fine-tuning meets the criterion for all three seeds; no optimized prompt does. Each method is compared with the baseline scored on its own GPU (fine-tuning: H100; prompt optimization: RTX A6000).

## Repository map

```
ppsafety/          shared code: votes (reader), prepare (splits), city_stats, prompts, scoring, compare
prompts/           baseline.txt (fixed instruction); selected/ (the six prompts selected by prompt optimization)
prompt_opt/        prompt optimization: promptagent_safety/ (search code + tests), score_prompts.py
repro/             prompt track: run.py (search/validation/test launcher), verify_results.py, historical runner
                   versions, tests, RUN_HISTORY.md, EXTERNAL_ARTIFACTS.md, AI_TOOLS.md (AI-assistance disclosure)
finetune/          LoRA fine-tuning: cluster/ (LLaMA-Factory config + SLURM jobs), QLoRA pilot script,
                   make_report.py (tables/figures), FINAL_CONFIG.md, results_tables.md, figures/
baselines/         clip_logreg.py (CLIP + logistic-regression reference)
analysis/          ranking.py (Bradley-Terry vs TrueSkill), order_bias.py, ft_stats.py; results/
results/           recorded outputs: final_test/ and prompt_opt/ (prompt track, A6000),
                   h100/ (baseline, fine-tuned seeds, ablations, CLIP, ranking)
report/            neurips_2026.tex, appendices, references.bib, figures/
docs/              PROMPT_OPT_SUBMISSION_README.md (detailed prompt-optimization guide)
tests/             test_prompts.py (baseline prompt is identical everywhere)
logs/              prompt-search logs (machine-specific paths replaced by <WORK>/ and <HOME>/)
```

## 0. Check the reported numbers on CPU (no data or model needed)

All per-pair predictions behind the report are in `results/`, so the statistics can be recomputed in a minute:

```bash
pip install -e . && pip install -r requirements-analysis.txt pandas
PYTHONUTF8=1 python -m repro.verify_results --scipy        # prompt track: accuracy, swap, A-rate, Student-t, McNemar
python analysis/ft_stats.py results/h100                    # fine-tuning: gains, bootstrap CIs, t-test, McNemar
python analysis/order_bias.py results/h100                  # order-bias decomposition of the fine-tuning gain
python tests/test_prompts.py
python -m unittest discover -s prompt_opt/promptagent_safety -p "test_*.py"
```

## 1. Setup

Linux + one NVIDIA GPU with at least 40 GB for bf16 (we used an H100 80GB for fine-tuning and RTX A6000 48GB GPUs for prompt optimization; scoring alone also fits a 24 GB card). Python 3.11.

```bash
git clone https://github.com/Sealxuyh/qwen3vl-placepulse-safety.git && cd qwen3vl-placepulse-safety
# full training environment (LLaMA-Factory, pinned torch 2.11.0+cu126, model download):
PYTHON=python3.11 WORK=$HOME/work ENV_DIR=$HOME/envs/qwenvl bash finetune/cluster/setup_env.sh
source $HOME/envs/qwenvl/bin/activate
python finetune/cluster/check_env.py --data data_pp2      # after step 2; must end with "environment OK"
```
Scoring/evaluation only (no training): `pip install torch==2.11.0 torchvision torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu126 && pip install -e ".[model]"`.
Versions used for the fine-tuning results: torch 2.11.0+cu126, transformers 5.17.0, peft 0.18.1, accelerate 1.11.0, LlamaFactory 0.9.6.dev0. Prompt optimization used torch 2.6.0+cu124 and transformers 4.57.1 (`repro/observed-prompt-environment.txt`); keep the two environments separate.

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

## 3. Fine-tuning: reproduce the test numbers from the released adapters (≈15 min per run on an H100)

Trained LoRA adapters (seeds 1, 2, 3; ~210 MB each): https://huggingface.co/Eigenyuhan/qwen3vl-8b-placepulse-safety-lora (one subfolder per seed). Download them to `saves/final_s1`, `saves/final_s2`, `saves/final_s3` with `hf download Eigenyuhan/qwen3vl-8b-placepulse-safety-lora --local-dir saves`, then:
```bash
python -m ppsafety.scoring --data data_pp2/test.jsonl --out runs/baseline/test                    # 0.630
for s in 1 2 3; do
  python -m ppsafety.scoring --data data_pp2/test.jsonl --adapter saves/final_s$s --out runs/finetune/ft_s${s}_test
  python -m ppsafety.compare runs/baseline/test/predictions.csv runs/finetune/ft_s${s}_test/predictions.csv
done                                                                                               # 0.652 / 0.659 / 0.658
```
On SLURM: `SPLIT=test OUT=runs/baseline/test sbatch finetune/cluster/eval_slurm.sh` and `SPLIT=test ADAPTER=saves/final_s1 OUT=runs/finetune/ft_s1_test sbatch finetune/cluster/eval_slurm.sh` (edit the `#SBATCH` partition/GPU lines for your cluster). Scoring is deterministic; on a different GPU type a few pairs near p=0.5 can flip. The recorded predictions are in `results/h100/`.

## 4. Fine-tuning: retrain the adapters (≈70 min each on one H100)

Final configuration (`finetune/FINAL_CONFIG.md`): `finetune/cluster/qwen3vl_8b_lora_sft.yaml` (LoRA r=16, α=32, dropout 0.05, lr 5e-5 cosine with 5% warmup, 2 epochs, batch 8 × 2 accumulation, bf16, answer-token loss) plus the vision encoder trained:
```bash
mkdir -p logs
for s in 1 2 3; do
  RUN=saves/final_s$s LF_ARGS="freeze_vision_tower=false seed=$s" DATA=$PWD/data_pp2 sbatch finetune/cluster/train_slurm.sh
done
```
Each job trains with LLaMA-Factory, saves the adapter in `saves/final_s$s` and scores validation into `results/finetune/final_s${s}_val/`. Without SLURM, run the same lines of `train_slurm.sh` directly (`bash finetune/cluster/train_slurm.sh` works on a GPU machine). Validation ablations: `RUN=saves/default`, `RUN=saves/lr1e-4 LF_ARGS="learning_rate=1e-4"`, `RUN=saves/r32 LF_ARGS="lora_rank=32 lora_alpha=64"`, `RUN=saves/vision LF_ARGS="freeze_vision_tower=false"` (seed 42).

## 5. Prompt optimization

Full guide: `docs/PROMPT_OPT_SUBMISSION_README.md`. Search uses Qwen3-VL-8B as the frozen target and either Qwen3-VL-32B (external optimizer, three GPUs) or the 8B model itself (self-optimization, one GPU): 10 MCTS iterations, width 3, depth 5, exploration 2.5, a fixed 150-pair reward set, five training errors per reflection; the final prompt is chosen on validation. `repro.run` prints the commands and runs them with `--execute`:

```bash
export PP_DATA=$PWD/data_pp2 PP_IMAGES=DATA/images PP_MODEL8=/path/Qwen3-VL-8B-Instruct PP_MODEL32=/path/Qwen3-VL-32B-Instruct
# search + validation selection, 32B optimizer, seed 1 (repeat for seeds 2, 3; use --optimizer 8 --gpus 0 for self-optimization)
python -m repro.run search     --optimizer 32 --seed 1 --data "$PP_DATA" --images "$PP_IMAGES" --target-model "$PP_MODEL8" \
  --optimizer-model "$PP_MODEL32" --gpus 0,1,2 --out runs/po32 --execute
python -m repro.run select-val --optimizer 32 --seed 1 --data "$PP_DATA" --images "$PP_IMAGES" --target-model "$PP_MODEL8" \
  --gpus 0 --out runs/po32 --execute
# test inference with the six recorded selected prompts (prompts/selected/), then verification
python -m repro.run test --data "$PP_DATA" --images "$PP_IMAGES" --target-model "$PP_MODEL8" --gpus 0 --out runs/reproduced_test --execute
python -m repro.verify_results --results runs/reproduced_test --scipy
```
A single selected prompt can also be scored with the shared scorer: `python -m ppsafety.scoring --data data_pp2/test.jsonl --prompt-file prompts/selected/pa32_s2.txt --out runs/pa32_s2_test`. The recorded predictions, metrics and comparisons are in `results/final_test/`; search manifests and costs in `results/prompt_opt/`. The full per-call search histories are in the prompt-track submission archive (their paths exceed the Windows path limit, so they are not in git).

## 6. Reference baselines and analyses

```bash
python -m baselines.clip_logreg --data data_pp2 --images DATA/images --out runs/baseline_clip            # 0.657 (single GPU, < 1 h)
python -m analysis.ranking --pp2 DATA --run baseline=results/h100/baseline/test/predictions.csv \
  --run ft_s1=results/h100/finetune/ft_s1_test/predictions.csv --run ft_s2=results/h100/finetune/ft_s2_test/predictions.csv \
  --run ft_s3=results/h100/finetune/ft_s3_test/predictions.csv --out runs/ranking
python -m finetune.make_report --root CLUSTER_DIR --out report_out   # tables + figures; CLUSTER_DIR holds results/{baseline,finetune} and saves/ as written by the SLURM jobs
```

## Compute

Fine-tuning: one NVIDIA H100 80GB per job (Georgia Tech PACE ICE); 7 training runs, 9.1 GPU-hours; scoring 1.0 GPU-hour; CLIP reference and a small QLoRA pilot on an RTX 3080 Laptop GPU. Prompt optimization: NVIDIA RTX A6000 48GB; search 34.2 GPU-hours (32B optimizer) and 5.1 GPU-hours (self-optimization), validation scoring about 21 GPU-hours. Details in the report appendices.
