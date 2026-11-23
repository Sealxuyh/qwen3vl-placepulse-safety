# Fine-tuning track (owner: Yuhan)

LoRA / QLoRA fine-tuning of **`Qwen/Qwen3-VL-8B-Instruct`** (the Instruct variant, so the answer is a bare `A`/`B` with no reasoning block) on Place Pulse 2.0 safety pairs, trained and scored with the **fixed baseline prompt**. Everything shared with the prompt track (data, splits, prompt, scoring, comparison) lives in [`ppsafety/`](../ppsafety) and must not be changed from here. See [docs/COLLABORATION.md](../docs/COLLABORATION.md).

| Stage | Toolkit | Precision | Where |
|---|---|---|---|
| Local smoke test | Hugging Face + PEFT + bitsandbytes | QLoRA, 4-bit base | `smoke_test_local.py` (Windows/Linux, ≥16 GB GPU) |
| Free-GPU smoke test | Unsloth | QLoRA, 4-bit base | `qwen3vl_8b_qlora_colab_kaggle.ipynb` (Colab/Kaggle T4) |
| Real runs | LLaMA-Factory (+ DeepSpeed ZeRO-2) | LoRA, bf16 base | `cluster/` (SLURM) |

All three use the same data, prompt and answer format. The full step order is in [docs/WORKFLOW.md](../docs/WORKFLOW.md).

## Files

| File | What it does |
|---|---|
| `smoke_test_local.py` | Baseline score → QLoRA training → score again → save adapter. Options for checkpoints and val scoring every N steps, per-pair prediction CSVs. |
| `qwen3vl_8b_qlora_colab_kaggle.ipynb` | Same smoke test with Unsloth on a free T4. |
| `cluster/setup_env.sh` | One-time venv + LLaMA-Factory + `pip install -e` of this repo + model download. |
| `cluster/train_slurm.sh` | SLURM job: train with LLaMA-Factory, then score val with `ppsafety.scoring` into `results/finetune/<run>_val/`. |
| `cluster/qwen3vl_8b_lora_sft.yaml` | Hyperparameters (LoRA r=16, lr 5e-5, 2 epochs, bf16, ZeRO-2). |
| `cluster/dataset_info.json`, `cluster/ds_z2.json` | Dataset registration and DeepSpeed config for LLaMA-Factory. |
| `cluster/eval_slurm.sh` | SLURM job used by **both** tracks: score one configuration (baseline, adapter, prompt file, or both) on val or test. |

## Training data format

One example = one Place Pulse comparison, two images, one-letter answer. `python -m ppsafety.prepare` writes the LLaMA-Factory files (sharegpt, one `<image>` per entry in `images`, in order):
```json
{"messages": [
   {"role": "user", "content": "Image A: <image>\nImage B: <image>\nYou are evaluating perceived streetscape safety. ... Return only 'A' if Image A appears safer or 'B' if Image B appears safer."},
   {"role": "assistant", "content": "A"}],
 "images": ["/path/left.JPG", "/path/right.JPG"]}
```
Choices baked in:
- **Swap augmentation on train only.** Each train pair also appears with the images reversed and the label flipped (50/50 A/B). Val/test keep the original order; scoring does both orders itself.
- **Loss only on the answer** (letter + end-of-turn token).
- **Scoring by logits, not free text** (see `ppsafety/scoring.py`).

## How to run

Local smoke test (from the repo root, conda env with the model stack):
```bash
python -m finetune.smoke_test_local --data C:/Users/hai/data/pp2-safety --max-steps 300 --eval-every 100 --n-eval 0 --lr 5e-5 --out C:/Users/hai/data/runs/smoke_3ep
```

Cluster (from the repo root):
```bash
bash finetune/cluster/setup_env.sh                  # once
# build data_pp2/ with python -m ppsafety.prepare (docs/WORKFLOW.md), edit the #SBATCH lines, then:
sbatch finetune/cluster/train_slurm.sh
RUN=saves/lr1e-4 LF_ARGS="learning_rate=1e-4" sbatch finetune/cluster/train_slurm.sh   # sweep example
```
More GPUs: change `--gres=gpu:N`; the script runs torchrun over all of them and ZeRO-2 shards the optimizer. Keep the effective batch (`per_device_train_batch_size x gradient_accumulation_steps x N`) near 16-64.

Adapters go to `saves/` (gitignored). Metrics and predictions go to `results/finetune/` (gitignored, see [results/README.md](../results/README.md)).

## GPU memory

| Setup | Weights | Training total | Fits on |
|---|---|---|---|
| QLoRA, 4-bit (HF/PEFT, batch 1) | ~7 GB | **13.7 GB peak** (measured, RTX 3080 Laptop) | 16 GB cards |
| QLoRA, 4-bit (Unsloth, batch 4) | ~6-7 GB | ~9-12 GB (estimate) | Colab/Kaggle T4 16 GB (fp16) |
| LoRA, bf16 (LLaMA-Factory) | ~17-18 GB | ~24-32 GB (estimate) | A100 40/80 GB, H100, L40S 48 GB |

- Kaggle P100: avoid (current PyTorch and bitsandbytes dropped Pascal). Use "GPU T4 x2".
- The cluster config assumes bf16 (Ampere or newer); on V100 set `bf16: false`, `fp16: true`. On 24 GB cards uncomment `quantization_bit: 4` in the YAML.

## What to tune (on val only)

1. Learning rate 2e-5 / 5e-5 (default) / 1e-4, epochs 1-3. One-letter answers overfit quickly.
2. LoRA rank 8 / 16 / 32.
3. `freeze_vision_tower: false`: lets the vision encoder adapt to street-scene cues. More memory; worth one ablation.

## Sources checked (Oct 2026)
- Unsloth Qwen3-VL (8B) vision notebook: https://github.com/unslothai/notebooks/blob/main/nb/Qwen3_VL_(8B)-Vision.ipynb (model id `unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit`, pinned `transformers==4.57.6`, `trl==0.22.2`)
- LLaMA-Factory Qwen3-VL example `examples/train_lora/qwen3vl_lora_sft.yaml`, template `qwen3_vl_nothink`: https://github.com/hiyouga/LlamaFactory
