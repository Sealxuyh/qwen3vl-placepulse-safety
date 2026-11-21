# End-to-end workflow: baseline → study area → fine-tuning → final evaluation

One rule shapes the order: **the test set has to exist before anything is scored on it.** You can't evaluate the baseline "on test data" until the study area and splits are fixed, so step 2 (area + splits) comes before step 3 (baseline). After step 2 the test file is frozen and only read again in step 7.

Run everything from the `qwen-vl-finetune` folder. Times and sizes below are estimates.

---

## Step 0. One-time setup on the cluster
```bash
bash cluster/setup_env.sh          # venv, LLaMA-Factory, downloads Qwen/Qwen3-VL-8B-Instruct
source ~/envs/qwenvl/bin/activate
```

## Step 1. Get Place Pulse 2.0 and look at it
You need the Dubey et al. release: `votes.csv` (columns `left_id, right_id, winner, left_lat, left_long, right_lat, right_long, category`) and the image folder (`<lat>_<lon>_<id>_<City>.JPG`, about 400x300). Kaggle mirrors exist; check they include both. The figshare copy uses different column names, so the scripts would need adapting.

```bash
python city_stats.py --votes data/votes.csv --images data/images
```
This prints, per city, the image count and the number of safety votes with both images in that city, then the region total and expected split sizes. Use it to confirm the North America plan and the exact city spellings.

## Step 2. Choose the study area and freeze the splits
Recommended: North America, whole cities held out. Choose test cities with about 35% of the region's images and validation cities with about 15%, aiming for **at least about 4,000 test pairs** (what a 2-point gain needs with McNemar, assuming about 20% of pairs are answered differently by the two models).

```bash
python prepare_place_pulse.py --votes data/votes.csv --images data/images --out data_pp2 \
  --cities "atlanta,boston,chicago,denver,houston,los angeles,minneapolis,montreal,new york,philadelphia,portland,san francisco,toronto,washington dc,seattle" \
  --split city --test-cities "atlanta,houston,montreal,philadelphia" --val-cities "denver,portland"
cat data_pp2/split_summary.json                  # check test pair count
sha256sum data_pp2/test.jsonl > data_pp2/test.sha256   # record it; the file must not change after this
```
Outputs: `train.jsonl` (with A/B-swapped copies), `val.jsonl`, `test.jsonl`, and the LLaMA-Factory files. Share `train.jsonl` and `val.jsonl` with Hyebin so prompt optimization uses exactly the same data. Nobody optimizes anything on `test.jsonl`.

## Step 3. Baseline (no adaptation, fixed preregistered prompt)
```bash
sbatch cluster/eval_slurm.sh                                    # baseline on val -> runs/baseline_val
```
Read `runs/baseline_val/metrics.json`:
- `accuracy`: the number fine-tuning has to beat.
- `pred_A_rate`: far from 0.5 means position bias.
- `swap_consistency`: how often the answer flips correctly when the images are swapped.

Baseline on **test** is fine to run now too (`SPLIT=test OUT=runs/baseline_test sbatch cluster/eval_slurm.sh`) because nothing is tuned on it. Just don't look at its per-pair errors while developing prompts or models.

## Step 4. Smoke test on Colab or Kaggle (optional, free)
Upload `data_pp2/train.jsonl`, `data_pp2/val.jsonl` and the images those files use. Run `qwen3vl_8b_qlora_colab_kaggle.ipynb` on a T4. It scores 100 validation pairs, trains for 60 steps, and scores again. You're checking that the pipeline runs and loss goes down; the accuracy it prints means little.

## Step 5. Fine-tune on the cluster
```bash
sbatch cluster/train_slurm.sh                   # default config -> saves/qwen3vl-8b-pp2-lora, scored on val
```
Then a small sweep, scored **on validation only**. Each run is one job with overrides:
```bash
RUN=saves/lr5e-5  LF_ARGS="learning_rate=5e-5"            sbatch cluster/train_slurm.sh
RUN=saves/lr2e-4  LF_ARGS="learning_rate=2e-4"            sbatch cluster/train_slurm.sh
RUN=saves/r32     LF_ARGS="lora_rank=32 lora_alpha=64"    sbatch cluster/train_slurm.sh
RUN=saves/vision  LF_ARGS="freeze_vision_tower=false"     sbatch cluster/train_slurm.sh
```
Compare the `eval_val/metrics.json` files and pick one configuration. Budget: about 6 to 10 training runs fits in 30 to 50 GPU hours with room to spare (estimate; the first run's log tells you the real time per epoch).

## Step 6. Freeze the final configuration
Write down the chosen config. Retrain it with 3 seeds so you can report the spread:
```bash
for s in 1 2 3; do RUN=saves/final_s$s LF_ARGS="seed=$s <chosen overrides>" sbatch cluster/train_slurm.sh; done
```
Everything about the model is now fixed.

## Step 7. Final evaluation on test (once per configuration)
```bash
SPLIT=test OUT=runs/baseline_test                          sbatch cluster/eval_slurm.sh   # if not done in step 3
SPLIT=test OUT=runs/ft_s1_test ADAPTER=saves/final_s1      sbatch cluster/eval_slurm.sh   # repeat for s2, s3
SPLIT=test OUT=runs/po_test PROMPT_FILE=optimized_prompt.txt  sbatch cluster/eval_slurm.sh   # prompt optimization
SPLIT=test OUT=runs/combo_test PROMPT_FILE=optimized_prompt.txt ADAPTER=saves/final_s1 sbatch cluster/eval_slurm.sh  # combined
python compare_runs.py runs/baseline_test/predictions.csv runs/ft_s1_test/predictions.csv
```
`compare_runs.py` prints both accuracies, the difference in points with a 95% confidence interval, the McNemar p-value, the preregistered paired t-test, and whether the preregistered rule (≥2 points and p<0.05) is met.

## Step 8. Secondary analyses (from the proposal)
- **Order stability:** `swap_consistency` in each `metrics.json`.
- **Image-level ranking:** turn the model's pairwise answers into image scores (TrueSkill or Bradley-Terry) and compare them with the Place Pulse scores using Spearman correlation.
- **Per-city accuracy:** group `predictions.csv` by test city to see where adaptation helps.

---

### Checklist of what must not change after step 2
- `test.jsonl` (check against `test.sha256`)
- the baseline prompt (`BASELINE_PROMPT` in `prepare_place_pulse.py`)
- scoring method (A vs B logits) and image inputs, identical for every configuration
