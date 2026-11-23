# End-to-end workflow: data → splits → baseline → smoke test → fine-tuning → final evaluation

This is the step order for the whole project. The fine-tuning track (`finetune/`) follows steps 4-6; the prompt optimization track (`prompt_opt/`, see its README) runs in parallel after step 3, using train and val only. Both meet again at step 7. The shared rules are in [COLLABORATION.md](COLLABORATION.md).

One rule shapes the order: **the test set has to exist before anything is scored on it.** The study area and splits (step 2) are fixed before the baseline (step 3). After step 2, `test.jsonl` is frozen and is only read again in step 7.

Numbers marked *(measured)* come from our runs on the real data (Nov 2026). Everything else is an estimate.

---

## How the fine-tuning works (read this first)

**The task.** Each example is one Place Pulse vote: two street-view images and the answer a person gave to "which place looks safer?". We show the model

```
user:      Image A: <image>  Image B: <image>  <baseline prompt: "...Return only 'A' or 'B'">
assistant: A            (or B)
```

**What the model sees.** Qwen3-VL has two parts: a *vision encoder* that turns each ~400x300 image into about 110-120 visual tokens, and a *language model* (8B parameters) that reads those tokens plus the prompt and writes the answer. One pair plus the prompt is only about 350 tokens, so sequences are short. The model weights are what make it heavy.

**What LoRA changes.** We don't touch the 8B original weights. LoRA adds small trainable matrices (rank r=16) next to the attention and MLP layers of the language model. That's about 44M trainable parameters, 0.5% of the model *(measured)*. The vision encoder stays frozen by default. The output of training is an *adapter* (~170 MB) that is loaded on top of the base model.

**QLoRA vs LoRA.** QLoRA stores the frozen base model in 4-bit, so it fits on a 16 GB GPU (13.7 GB peak on our laptop RTX 3080, *measured*). Plain LoRA keeps the base model in bf16 (~17 GB weights, ~24-32 GB for training) and is a bit faster and more exact. On the cluster, use plain LoRA if the GPU has ≥40 GB, otherwise QLoRA (`quantization_bit: 4` in the YAML).

**What the loss means.** The loss is computed only on the answer (the letter, plus the end-of-turn token `<|im_end|>`). The prompt and images are masked out. The end-of-turn token is learned within a few steps and its loss goes to ~0. So the reported loss is roughly *(loss on the letter) / 2*:

| Reported loss | Meaning |
|---|---|
| ~0.9 or higher | still learning the answer format |
| **~0.35** (= ln 2 / 2) | **coin flip**: the format is learned, but it can't tell which image is safer |
| clearly below 0.35 on **validation** | real learning |
| far below 0.35 on train only, val flat or rising | overfitting |

Human Place Pulse votes are noisy (people disagree, and 12.5% of safety votes are ties, which we drop). Even a good model won't get the loss near 0. Small, steady drops below 0.35 on validation are what to look for.

**How accuracy is measured.** We don't generate free text. `ppsafety/scoring.py` reads the next-token probabilities of `A` and `B` and picks the larger one, so every pair gets a valid answer and a probability. Every pair is scored twice, once with the images swapped:

- `accuracy`: share of pairs where the model agrees with the human vote. This is the main metric.
- `swap_consistency`: share of pairs where swapping the images flips the answer, as it should. Low values mean the model is following position, not content.
- `pred_A_rate`: how often it answers "A". Far from 0.5 means position bias.

**Swap augmentation.** Every training pair also appears with the images reversed and the label flipped (`_swap` rows in `train.jsonl`). Labels are exactly 50/50 A/B, so "always A" can't win, and the model is pushed toward order-independent answers. Val and test keep the original order. The evaluator does the swapping itself.

**Hyperparameters in one line each.**
- *learning rate*: step size. Too high and it learns the bias, not the content. Default **5e-5** (cluster YAML); 1e-4 and 2e-5 are the sweep alternatives.
- *effective batch*: `per_device_batch x grad_accum x n_gpus` examples per update (16 in the cluster config).
- *steps per epoch*: train rows / effective batch. Our train file has 20,584 rows → ~1,290 steps per epoch at batch 16.
- *epochs*: 1-3. One-token answers overfit quickly, so watch val loss.

---

## Step 0. One-time setup on the cluster
On PACE ICE, follow [PACE_ICE.md](PACE_ICE.md) step by step (scratch storage, SSH key, data upload, environment, job settings). In short:
```bash
bash finetune/cluster/setup_env.sh # venv, LLaMA-Factory, this repo's ppsafety package, downloads Qwen/Qwen3-VL-8B-Instruct
source ~/envs/qwenvl/bin/activate
```

## Step 1. Get Place Pulse 2.0 and look at it
We use the raw MIT export (`place-pulse-2.0.zip`, 2.6 GB). It contains:
- `images/`: 110,988 images named `<lat>_<lon>_<id>_<City>.JPG` (~400x300, 56 cities). City names have no spaces (`NewYork`, `LosAngeles`, ...).
- `votes.tsv`: `_id, choice, left, right, study_id, timestamp, voter_uniqueid`. `choice` is `left`, `right` or `equal`.
- `studies.tsv`: maps `study_id` to the question. The safety study ("safer") has 506,165 votes *(measured)*.
- `qscores.tsv`, `locations.tsv`, `places.tsv`: not needed for training.

The scripts read either this export or the Dubey `votes.csv`. The format is detected from the header (`ppsafety/votes.py`). `studies.tsv` must sit next to `votes.tsv`.

```bash
python -m ppsafety.city_stats --votes data/place-pulse-2.0/votes.tsv --images data/place-pulse-2.0/images
```
This prints, per city, the image count and how many safety votes have both images in that city, then the North America total and the expected split sizes. Result *(measured)*: 15 North American cities, **40,376 non-tie pairs** with both images inside the region.

## Step 2. Choose the study area and freeze the splits
North America, whole cities held out. Test cities: Atlanta, Houston, Montreal, Philadelphia. Val cities: Denver, Portland.

```bash
python -m ppsafety.prepare --votes data/place-pulse-2.0/votes.tsv --images data/place-pulse-2.0/images --out data_pp2 \
  --cities "atlanta,boston,chicago,denver,houston,losangeles,minneapolis,montreal,newyork,philadelphia,portland,sanfrancisco,toronto,washingtondc,seattle" \
  --split city --test-cities "atlanta,houston,montreal,philadelphia" --val-cities "denver,portland"
cat data_pp2/split_summary.json                  # check test pair count
python -c "import json;print('
'.join(json.loads(l)['pair_id'] for l in open('data_pp2/test.jsonl')))" | sha256sum > data_pp2/test_pair_ids.sha256   # record it; paths differ per machine, pair_ids must not
```

Result *(measured)*:

| Split | Pairs | Share labelled "A" |
|---|---|---|
| train | 20,584 (10,292 unique + their swaps) | 0.500 |
| val | 644 | 0.483 |
| test | 5,603 | 0.479 |

23,837 region pairs were dropped because their two images fell in different splits (e.g. Atlanta vs Boston). That's the price of holding out whole cities.

Notes:
- **Val is small (644).** One pair is 0.16 points, and the 95% interval on val accuracy is about ±4 points. That's fine for choosing between clearly different settings, not for 1-point differences. To enlarge it, add a third val city (e.g. `--val-cities "denver,portland,seattle"`) **before** freezing test. That doesn't change test, but it shrinks train.
- **Run this step on the machine that trains.** The jsonl and LLaMA-Factory files store absolute image paths. Scoring (`--images`), the notebook and `finetune/smoke_test_local.py` re-point paths by file name, but LLaMA-Factory doesn't.
- Share `train.jsonl` and `val.jsonl` with Hyebin so prompt optimization uses exactly the same data. Nobody optimizes anything on `test.jsonl`.

## Step 3. Baseline (no adaptation, fixed preregistered prompt)
```bash
sbatch finetune/cluster/eval_slurm.sh                           # baseline on val -> results/baseline/val
```
Read `results/baseline/val/metrics.json` (`accuracy`, `swap_consistency`, `pred_A_rate`; see above). Smoke-test baseline on the first 100 val pairs *(measured, 4-bit)*: accuracy 0.64, swap consistency 0.81, A-rate 0.46. So the untuned model is already well above chance and fairly order-stable. Fine-tuning has to beat that without breaking the stability.

Baseline on **test** is fine to run now too (`SPLIT=test OUT=results/baseline/test sbatch finetune/cluster/eval_slurm.sh`), because nothing is tuned on it. Just don't look at its per-pair errors while developing prompts or models.

## Step 4. Smoke test (done: the pipeline works)
Purpose: prove that loading, scoring, training and saving run end to end before spending cluster hours. The accuracy it prints is not a result.

Two ways to run it, same data bundle (`pp2-safety.zip`: 800 train lines, 200 val lines, 1,851 images):
- **Local Windows / any CUDA GPU ≥16 GB:** `python -m finetune.smoke_test_local --data <pp2-safety folder> --out <run folder>` (Hugging Face + PEFT + bitsandbytes, 4-bit).
- **Colab / Kaggle T4:** `qwen3vl_8b_qlora_colab_kaggle.ipynb` (Unsloth).

Our local run *(measured, RTX 3080 Laptop 16 GB, 50 steps x 8 = 400 examples, lr 1e-4)*:

| | Baseline | After 50 steps |
|---|---|---|
| Accuracy (100 val pairs) | 0.64 | 0.56 |
| Swap consistency | 0.81 | 0.55 |
| A-rate | 0.46 | 0.70 |

Loss: 0.89 → 0.40 by step 10, then flat at ~0.33-0.35 to step 50. Peak VRAM 13.7 GB, ~12 s per step, 13 min total.

How to read it: the loss went from "learning the format" to the coin-flip plateau and stayed there. The model learned to answer with one letter, not which image is safer. Meanwhile the LoRA nudged it toward "A" and made it less order-stable, which cost accuracy. This is normal for 400 examples at lr 1e-4 and is exactly why the smoke test isn't a result. Lessons carried into step 5:
1. Use a lower learning rate: the cluster default is now 5e-5 (sweep 1e-4 and 2e-5).
2. Train for at least one full epoch (~1,290 steps), not 50.
3. Judge runs by val accuracy **and** swap consistency and A-rate, not by train loss.

Second local run *(measured, lr 5e-5, 300 steps = 3 epochs over the 800 rows, all 200 val pairs, 72 min)*:

| | Baseline | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---|---|---|---|
| Accuracy | 0.645 | 0.650 | 0.645 | 0.645 |
| Swap consistency | 0.81 | 0.85 | 0.875 | 0.92 |
| A-rate | 0.44 | 0.41 | 0.54 | 0.48 |

At 5e-5 there is no drift toward "A" and order stability improves, but 800 rows are too few to move accuracy. The full train set on the cluster is the real test.

## Step 5. Fine-tune on the cluster
```bash
sbatch finetune/cluster/train_slurm.sh          # default config (lr 5e-5) -> saves/qwen3vl-8b-pp2-lora, scored on val
```
Each job trains with LLaMA-Factory (`finetune/cluster/qwen3vl_8b_lora_sft.yaml`), then runs `python -m ppsafety.scoring` on val into `results/finetune/<run name>_val/`.

What to check in the first run's log before launching more:
- time per step and steps per epoch (sets the real GPU-hour budget)
- `loss` falling below ~0.35 and `eval_loss` (val, every 200 steps) following it. If `eval_loss` rises while `loss` falls, it's overfitting, so stop earlier or lower the learning rate.
- after the job: `results/finetune/<run name>_val/metrics.json` against the baseline (accuracy, swap consistency, A-rate)

Then a small sweep, scored **on validation only**. Each run is one job with overrides:
```bash
RUN=saves/lr2e-5  LF_ARGS="learning_rate=2e-5"            sbatch finetune/cluster/train_slurm.sh
RUN=saves/lr1e-4  LF_ARGS="learning_rate=1e-4"            sbatch finetune/cluster/train_slurm.sh
RUN=saves/ep1     LF_ARGS="num_train_epochs=1"            sbatch finetune/cluster/train_slurm.sh
RUN=saves/r32     LF_ARGS="lora_rank=32 lora_alpha=64"    sbatch finetune/cluster/train_slurm.sh
RUN=saves/vision  LF_ARGS="freeze_vision_tower=false"     sbatch finetune/cluster/train_slurm.sh
```
Change one thing at a time from the best run so far. Compare the `results/finetune/*_val/metrics.json` files and pick one configuration. Budget: about 6 to 10 training runs should fit in 30 to 50 GPU hours (estimate; the first run's log gives the real time per epoch).

## Step 6. Freeze the final configuration
Write down the chosen config. Retrain it with 3 seeds so you can report the spread:
```bash
for s in 1 2 3; do RUN=saves/final_s$s LF_ARGS="seed=$s <chosen overrides>" sbatch finetune/cluster/train_slurm.sh; done
```
Everything about the model is now fixed.

## Step 7. Final evaluation on test (once per configuration)
```bash
SPLIT=test OUT=results/baseline/test                                   sbatch finetune/cluster/eval_slurm.sh   # if not done in step 3
SPLIT=test OUT=results/finetune/ft_s1_test ADAPTER=saves/final_s1      sbatch finetune/cluster/eval_slurm.sh   # repeat for s2, s3
SPLIT=test OUT=results/prompt_opt/optimized_test PROMPT_FILE=prompts/optimized.txt  sbatch finetune/cluster/eval_slurm.sh   # prompt optimization
SPLIT=test OUT=results/combined/combo_s1_test PROMPT_FILE=prompts/optimized.txt ADAPTER=saves/final_s1 sbatch finetune/cluster/eval_slurm.sh  # combined
python -m ppsafety.compare results/baseline/test/predictions.csv results/finetune/ft_s1_test/predictions.csv
```
`ppsafety.compare` prints both accuracies, the difference in points with a 95% confidence interval, the McNemar p-value, the preregistered paired t-test, and whether the preregistered rule (≥2 points and p<0.05) is met. With 5,603 test pairs, a 2-point difference is detectable if the two models disagree on roughly 20% of pairs or fewer (estimate).

## Step 8. Secondary analyses (from the proposal)
- **Order stability:** `swap_consistency` in each `metrics.json`.
- **Image-level ranking:** turn the model's pairwise answers into image scores (TrueSkill or Bradley-Terry) and compare them with the Place Pulse scores (`qscores.tsv`) using Spearman correlation.
- **Per-city accuracy:** group `predictions.csv` by test city to see where adaptation helps.

---

### Checklist of what must not change after step 2
- the test pairs (check the pair_id hash against `test_pair_ids.sha256`)
- the baseline prompt (`BASELINE_PROMPT` in `ppsafety/prompts.py` = `prompts/baseline.txt`)
- the scoring method (A vs B logits) and image inputs, identical for every configuration
