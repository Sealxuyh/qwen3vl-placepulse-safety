# Fine-tuning Qwen3-VL-8B for Place Pulse 2.0 pairwise safety

Model: **`Qwen/Qwen3-VL-8B-Instruct`** (the Instruct variant, not "Thinking", so the answer is a bare `A`/`B` with no reasoning block).
Method: **LoRA / QLoRA**, matching the proposal. Defaults chosen here:

| Stage | Toolkit | Precision | Why |
|---|---|---|---|
| Free test (Colab / Kaggle) | **Unsloth** | QLoRA, 4-bit base | Only way an 8B VLM trains comfortably on a 16 GB T4 |
| Cluster | **LLaMA-Factory** (+ DeepSpeed ZeRO-2) | LoRA, bf16 base | Config-file driven, native Qwen3-VL template, multi-GPU with no code |

Both use the **same data, prompt and answer format**, so the notebook is a faithful dry run of the cluster job.

**Start with [WORKFLOW.md](WORKFLOW.md)** for the full order of steps, from baseline to final test comparison.

## Files

| File | What it does |
|---|---|
| `city_stats.py` | Per-city image and comparison counts, plus expected split sizes for a region. |
| `prepare_place_pulse.py` | `votes.csv` + image folder -> `train/val/test.jsonl` and LLaMA-Factory json. Keeps `safety`, drops ties, optional city bbox, spatial or random split, adds A/B-swapped copies of train pairs. |
| `qwen3vl_8b_qlora_colab_kaggle.ipynb` | Free-GPU smoke test: baseline score -> short QLoRA run -> score again -> save adapter. |
| `cluster/setup_env.sh` | One-time venv + LLaMA-Factory + model download. |
| `cluster/train_slurm.sh` | SLURM job: prepare data, train, score val with and without the adapter. |
| `cluster/qwen3vl_8b_lora_sft.yaml` | Training hyperparameters (LoRA r=16, lr 1e-4, 2 epochs, bf16, ZeRO-2). |
| `cluster/dataset_info.json`, `cluster/ds_z2.json` | Dataset registration and DeepSpeed config for LLaMA-Factory. |
| `cluster/eval_slurm.sh` | SLURM job: score one configuration (baseline, adapter, or another prompt) on val or test. |
| `compare_runs.py` | Paired comparison of two runs on the same test pairs: difference with 95% CI, McNemar, preregistered t-test. |
| `evaluate_pairs.py` | Primary metric (pairwise accuracy) + order-swap consistency + A-rate, for base or base+LoRA. Writes per-pair CSV for the paired test. |

## Data format

One training example = one Place Pulse comparison, two images, one-letter answer. The fixed baseline prompt from your preregistration is used verbatim, so the fine-tuned model is evaluated exactly like the baseline.

LLaMA-Factory (sharegpt, one `<image>` per entry in `images`, in order):
```json
{"messages": [
   {"role": "user", "content": "Image A: <image>\nImage B: <image>\nYou are evaluating perceived streetscape safety. ... Return only 'A' if Image A appears safer or 'B' if Image B appears safer."},
   {"role": "assistant", "content": "A"}],
 "images": ["/path/left.JPG", "/path/right.JPG"]}
```
Unsloth / HF (same thing as content blocks): `[text "Image A: ", image, text "\nImage B: ", image, text "\n" + prompt]` -> assistant `"A"`.

Choices baked in:
- **Swap augmentation on train only.** Each train pair also appears with images reversed and the label flipped. This balances A/B 50/50 and directly targets the order-reversal stability you plan to measure. Val/test keep the original order; `evaluate_pairs.py` scores both orders itself.
- **Loss only on the answer token** (LLaMA-Factory does this by default; the notebook sets `train_on_responses_only`).
- **Scoring by logits, not free text.** The evaluator compares the next-token logits of `A` vs `B`. That is greedy decoding restricted to the two legal answers, so there are no unparseable outputs and you also get a probability per pair.
- **Spatial split is strict.** Images are assigned to train/val/test by ~1 km grid cell, and a pair is kept only if both images fall in the same split. That kills leakage but keeps only about r² of the pairs in a split of share r (a 15% test split keeps ~2% of pairs). Check `split_summary.json`; if test is too small for a 2 pp effect, raise the test ratio, or use `--split random` (images disjoint, not areas) or `--split pair` (no drops, but images can repeat across splits). Hyebin's data prep can replace this script entirely; the other files only need `train/val/test.jsonl` with `image_a, image_b, label, pair_id`.

## Choosing the study area (Place Pulse 2.0)

Place Pulse paired images from the whole 56-city pool, so most comparisons mix two cities. A single city has only on the order of 100-600 comparisons with both images inside it (estimate), which is too few. A region works: North America has roughly 30-40k non-tie safety comparisons with both images in the region.

Recommended: **North America, whole cities held out for test.** Put about 35% of the region's images in the test cities (Atlanta is a natural one) and about 15% in validation cities. Expected sizes: about 4k test pairs and about 9k train pairs (18k with swaps).

```bash
python city_stats.py --votes votes.csv --images images/          # per-city counts + expected split sizes
python prepare_place_pulse.py --votes votes.csv --images images/ --out pp2-na \
  --cities "atlanta,boston,chicago,denver,houston,los angeles,minneapolis,montreal,new york,philadelphia,portland,san francisco,toronto,washington dc,seattle" \
  --split city --test-cities "atlanta,houston,montreal,philadelphia" --val-cities "denver,portland"
```
The city names come from image file names (`<lat>_<lon>_<id>_<City>.JPG`); run `city_stats.py` first to see the exact spellings and choose test cities that add up to about 35% of the images.

## GPU memory (estimates, not measured on your data)

Place Pulse images are ~400x300, which Qwen3-VL turns into roughly 120 visual tokens each, so a pair plus the prompt is only ~350 tokens. Sequence length is not the bottleneck; model weights are.

| Setup | Weights | Training total (batch 4, grad. checkpointing) | Fits on |
|---|---|---|---|
| QLoRA, 4-bit (Unsloth) | ~6-7 GB | ~9-12 GB | **Colab/Kaggle T4 16 GB** (fp16) |
| QLoRA, 4-bit (LLaMA-Factory, `quantization_bit: 4`) | ~6-7 GB | ~12-16 GB | 16-24 GB cards |
| LoRA, bf16 | ~17-18 GB | ~24-32 GB | A100 40/80 GB, H100, L40S 48 GB |
| Full fine-tune, bf16 + AdamW | ~140 GB of states | — | Several 80 GB GPUs with ZeRO-3; not needed for this project |

- **Kaggle P100: avoid.** Current PyTorch CUDA 12.8+ wheels and bitsandbytes dropped Pascal (sm_60) support, so pick "GPU T4 x2" (Unsloth's free version uses one of the two).
- T4 has no bf16; the notebook switches to fp16 automatically. The cluster config assumes bf16 (Ampere or newer); on V100 set `bf16: false` and `fp16: true`.
- If the cluster only gives you 24 GB cards, uncomment `quantization_bit: 4` in the YAML.

## How to run

### 1. Free-GPU smoke test
1. Locally (or in a Colab cell): `python prepare_place_pulse.py --votes votes.csv --images images/ --out pp2-safety --bbox "min_lat,min_lon,max_lat,max_lon"`
2. Upload `pp2-safety/train.jsonl`, `pp2-safety/val.jsonl` and an `images/` folder (at least the images those files reference) as a private Kaggle dataset or to Google Drive.
3. Open `qwen3vl_8b_qlora_colab_kaggle.ipynb`, set `DATA_DIR`, Run all.

What "working" looks like: baseline accuracy printed, training loss going down, accuracy and swap consistency printed again, adapter saved. 60 steps on 800 pairs is a pipeline check, not a result.

### 2. Cluster
```bash
# copy this folder to the cluster, then once:
bash cluster/setup_env.sh
# build data_pp2/ with prepare_place_pulse.py (WORKFLOW.md step 2), edit the #SBATCH lines, then:
sbatch cluster/train_slurm.sh
```
More GPUs: change `--gres=gpu:N`; the script launches torchrun over all of them and ZeRO-2 shards the optimizer. Keep the effective batch (`per_device_train_batch_size x gradient_accumulation_steps x N`) near 16-64.

Final numbers: once hyperparameters are frozen on val, score each configuration on test once with `cluster/eval_slurm.sh` and compare runs with `compare_runs.py` (WORKFLOW.md step 7).

## What to tune (on val only)

1. Learning rate 5e-5 / 1e-4 / 2e-4 and epochs 1-3 (watch val loss; one-token labels overfit quickly).
2. LoRA rank 8 / 16 / 32.
3. `freeze_vision_tower: false` (or `finetune_vision_layers=True` in the notebook): lets the vision encoder adapt to street-scene cues. More memory, often worth one ablation for a perception task.
4. Training set size (one city vs more cities) if the 30-50 GPU-hour budget allows.

## Sources checked (Oct 2026)
- Unsloth Qwen3-VL (8B) vision notebook: https://github.com/unslothai/notebooks/blob/main/nb/Qwen3_VL_(8B)-Vision.ipynb (model id `unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit`, pinned `transformers==4.57.6`, `trl==0.22.2`)
- LLaMA-Factory Qwen3-VL example `examples/train_lora/qwen3vl_lora_sft.yaml`, template `qwen3_vl_nothink`, multimodal format in `data/README.md`: https://github.com/hiyouga/LlamaFactory
