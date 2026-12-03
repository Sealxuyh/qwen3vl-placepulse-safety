# LoRA fine-tuning

LoRA fine-tuning of `Qwen/Qwen3-VL-8B-Instruct` on Place Pulse 2.0 safety comparisons, trained and evaluated with the fixed baseline instruction (`prompts/baseline.txt`). Data preparation, scoring and statistics use the shared code in `ppsafety/`. Reproduction commands are in the root `README.md` (sections 3 and 4).

## Files

| File | Purpose |
|---|---|
| `cluster/setup_env.sh` | Creates the Python 3.11 environment (PyTorch 2.11.0 + CUDA 12.6, LLaMA-Factory), installs this repository, downloads the model. |
| `cluster/check_env.py` | Checks the environment, data and model before training. |
| `cluster/qwen3vl_8b_lora_sft.yaml` | LLaMA-Factory configuration (LoRA r=16, α=32, dropout 0.05, lr 5e-5 cosine, 2 epochs, batch 8 × 2, bf16, answer-only loss). |
| `cluster/dataset_info.json`, `cluster/ds_z2.json` | Dataset registration and DeepSpeed ZeRO-2 configuration (used only with more than one GPU). |
| `cluster/train_slurm.sh` | SLURM job: trains one adapter and scores the validation set. |
| `cluster/eval_slurm.sh` | SLURM job: scores one configuration (baseline, adapter and/or prompt file) on validation or test. |
| `smoke_test_local.py` | 4-bit QLoRA pilot on a single 16 GB GPU, used to choose the default learning rate. |
| `make_report.py` | Builds the fine-tuning tables and figures from the recorded predictions and training logs. |
| `FINAL_CONFIG.md`, `results_tables.md`, `figures/` | Selected configuration, result tables and figures. |

## Training data format

Each example is one comparison with two images and a one-letter answer, in LLaMA-Factory's sharegpt format (written by `python -m ppsafety.prepare`):

```json
{"messages": [
   {"role": "user", "content": "Image A: <image>\nImage B: <image>\nYou are evaluating perceived streetscape safety. ... Return only 'A' if Image A appears safer or 'B' if Image B appears safer."},
   {"role": "assistant", "content": "A"}],
 "images": ["<images>/left.JPG", "<images>/right.JPG"]}
```

- Every training comparison is included in both image orders, with the label reversed for the swapped copy; validation and test keep the original order, and scoring evaluates both orders.
- The loss is computed on the answer tokens only (the letter and the end-of-turn token).
- Evaluation reads the next-token logits of `A` and `B` (`ppsafety/scoring.py`); no text is generated.

## Configurations evaluated

Configuration selection used the validation set only (seed 42): the default configuration (vision encoder frozen, r=16, lr 5e-5), learning rate 1e-4, LoRA rank 32 (α=64), and the vision encoder trained. The last was selected and retrained with seeds 1, 2 and 3. Recorded predictions and metrics are in `results/h100/finetune/`; adapters are at https://huggingface.co/Eigenyuhan/qwen3vl-8b-placepulse-safety-lora.

## Hardware

Training: one NVIDIA H100 80GB per job, bf16 (about 70 minutes per run). The configuration assumes bf16 support (Ampere or newer). The QLoRA pilot peaked at 13.7 GB on an RTX 3080 Laptop GPU (16 GB).
