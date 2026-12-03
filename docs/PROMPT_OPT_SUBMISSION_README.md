# CSE 8803: Qwen3-VL Place Pulse safety — code submission

Hyebin Kim and Yuhan Xu, Georgia Institute of Technology.

This document describes the prompt-optimization track (Hyebin Kim) within the team repository; see the root `README.md` for the overall project and the fine-tuning track. The repository contains **no images or model weights** (the fine-tuned adapters are on Hugging Face, see `repro/EXTERNAL_ARTIFACTS.md`). Run commands from the repository root. On Windows, set `PYTHONUTF8=1` before running `repro.verify_results` so that the prompt files are read as UTF-8. Paths with `/home/...` inside recorded JSON/CSV/log files are historical provenance, not setup requirements.

## 1. Reproduce the reported prompt results on CPU (no dataset/model download)

Use Python 3.11. A new environment avoids changing an existing GPU setup.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m pip install -r requirements-analysis.txt
python -m repro.verify_results --scipy
```

This independently recalculates accuracy, swap consistency, A-rate, discordant counts, exact McNemar p-values, and Student-t p-values from archived predictions. It also checks frozen source hashes, prompt hashes, test-ID hash, unique IDs, labels, correctness flags and recorded metrics. Bootstrap intervals are read from archived comparison files, not resampled by this command.

Expected headline:

| Configuration | Test accuracy | Mean change vs baseline |
|---|---:|---:|
| Fixed-prompt baseline | 63.001963% | — |
| 32B optimizer, mean of 3 seeds | 63.656375% ± 0.969262 pp sample SD | +0.654411 pp |
| 8B self-optimizer, mean of 3 seeds | 62.847284% ± 0.482985 pp sample SD | −0.154679 pp |

No prompt seed meets both conditions of the success criterion (H2 in the report): observed accuracy gain ≥2 percentage points and paired t-test p<.05. The 32B seed-2 gain is +1.677673 pp, Student-t p=.00245877. The 8B seed-3 prompt is identical to baseline; baseline predictions are reused as its third seed (not discarded).

To save a new verification report without changing evidence:

```bash
python -m repro.verify_results --scipy --out analysis/verified
```

To recompute the archived 10,000-resample bootstrap for a run:

```bash
python -m ppsafety.compare results/final_test/baseline/predictions.csv results/final_test/pa32_s2/predictions.csv --boot 10000 --seed 0
```

The original frozen `compare.py` uses a normal approximation for the t-test p-value. Use `repro.verify_results --scipy` for Student-t p-values (df=5602). Original outputs remain intact. These are pair-record tests, not city/image-cluster-adjusted tests, and per-run p-values are unadjusted.

## 2. CPU checks

```bash
python tests/test_prompts.py
python -m unittest discover -s prompt_opt/promptagent_safety -p 'test_*.py' -v
python -m unittest discover -s repro/tests -p 'test_*.py' -v
```

No GPU inference or fine-tuning is performed by these checks. See `SUBMISSION_CHECKS.md` for the checks performed during packaging.

## 3. Obtain external data and model weights

### Place Pulse data

Go to the originating research group's [Urban Perception resources](https://centerforcollectivelearning.org/urbanperception), then **Resources → Place Pulse 2.0 dataset (Data)**. The link was listed on that page when checked on 2026-12-02; availability of the external download is not controlled by this submission. Obtain the original `place-pulse-2.0.zip`, extract it outside this code folder, and locate `votes.tsv` and `images/`. This workflow uses original images, not newly retrieved contemporary Street View imagery. The alternative CSV-only releases are not a drop-in replacement for the recorded TSV archive.

Set your own absolute paths:

```bash
export PP_DATA=/absolute/path/data_pp2
export PP_IMAGES=/absolute/path/place-pulse-2.0/images
export PP_VOTES=/absolute/path/place-pulse-2.0/votes.tsv
export PP_MODEL8=/absolute/path/models/Qwen3-VL-8B-Instruct
export PP_MODEL32=/absolute/path/models/Qwen3-VL-32B-Instruct
```

Generate the splits (no model needed):

```bash
python -m ppsafety.prepare --votes "$PP_VOTES" --images "$PP_IMAGES" --out "$PP_DATA" \
  --cities "atlanta,boston,chicago,denver,houston,losangeles,minneapolis,montreal,newyork,philadelphia,portland,sanfrancisco,toronto,washingtondc,seattle" \
  --split city --test-cities "atlanta,houston,montreal,philadelphia" \
  --val-cities "denver,portland" --seed 42
python -c 'import os; from repro.verify_results import check_split; from pathlib import Path; check_split(Path(os.environ["PP_DATA"])/"test.jsonl"); print("Frozen test IDs match")'
```

Expected counts: original training 10,292 (20,584 with swaps), validation 644, test 5,603. Test-ID SHA-256 (newline-separated, including final newline):

```
ee065125f5b476f431347e7e24a8b12e86342cdd7e15829a971fbfd18c8144a2
```

### Models and GPU environment

Official model repositories: [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) and [Qwen3-VL-32B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-32B-Instruct). Download complete local snapshots (weights, tokenizer and processor) before running the offline search. For example, in a shell without `HF_HUB_OFFLINE=1`:

```bash
python -m pip install huggingface_hub
python - <<'PYMODEL'
import os
from huggingface_hub import snapshot_download
snapshot_download("Qwen/Qwen3-VL-8B-Instruct", local_dir=os.environ["PP_MODEL8"])
snapshot_download("Qwen/Qwen3-VL-32B-Instruct", local_dir=os.environ["PP_MODEL32"],
                  revision="0cfaf48183f594c314753d30a4c4974bc75f3ccb")
PYMODEL
```

The recorded 32B download revision is pinned above. The exact 8B repository revision was not captured; configuration hashes are recorded in manifests but are not weight-file hashes. Search generation is therefore not claimed to reproduce bitwise across new snapshots/hardware.

For the observed prompt environment (Python 3.11, CUDA 12.4, PyTorch 2.6.0):

```bash
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r repro/observed-prompt-environment.txt
python -m pip install -e .
```

The package versions file records versions from run manifests; it is not a complete dependency lock. `requirements-analysis.txt` additionally enables the Student-t check. Fine-tuning uses its separate LLaMA-Factory setup; do not force prompt-environment versions into that stack.

## 4. Reproduce prompt search and validation

`repro.run` supplies every path explicitly and uses the current Python executable. It prints commands by default. **Add `--execute` to run them.** Output directories must be new; recorded results cannot be overwritten. Search and validation are separate processes. Commands choose the historical runner revision by optimizer and seed, matching recorded source hashes (see `repro/RUN_HISTORY.md`).

32B optimizer example, seed 1:

```bash
python -m repro.run search --optimizer 32 --seed 1 \
  --data "$PP_DATA" --images "$PP_IMAGES" --target-model "$PP_MODEL8" \
  --optimizer-model "$PP_MODEL32" --gpus 0,2,3 --out runs/po32 --execute
python -m repro.run select-val --optimizer 32 --seed 1 \
  --data "$PP_DATA" --images "$PP_IMAGES" --target-model "$PP_MODEL8" \
  --gpus 0 --out runs/po32 --execute
```

Repeat with `--seed 2` and `--seed 3`. The original server used physical GPUs 0,2,3 because peer transfer from physical GPU 1 failed diagnostics. On another machine supply your available three-GPU layout. Within that list, logical GPU 0 holds the 8B target and logical GPUs 1,2 hold the 32B optimizer. Recorded hardware: NVIDIA RTX A6000 48 GB, bf16, batch size 8.

8B self-optimizer example:

```bash
python -m repro.run search --optimizer 8 --seed 1 \
  --data "$PP_DATA" --images "$PP_IMAGES" --target-model "$PP_MODEL8" \
  --gpus 0 --out runs/po8 --execute
python -m repro.run select-val --optimizer 8 --seed 1 \
  --data "$PP_DATA" --images "$PP_IMAGES" --target-model "$PP_MODEL8" \
  --gpus 0 --out runs/po8 --execute
```

Repeat with seeds 2 and 3. Self-optimization shares the same loaded frozen 8B instance for generation and scoring; no second GPU or weight update is needed.

Each search uses 10 MCTS iterations, nominal width 3, depth 5, exploration weight 2.5, fixed train reward subset of 150, split seed 42, and five training mistakes per reflection. The remaining 10,142 original training records form the error pool. Greedy generation uses at most 1,024 new tokens. Reward is original-order accuracy; both orders are recorded. Validation selects among all unique tree prompts plus baseline on 644 records; no validation/test feedback enters search.

Historical strict runners may stop on a malformed generation if a new environment produces different text. They are preserved deliberately rather than silently changing the method to obtain a favorable result. The final robust runner remains at `prompt_opt/promptagent_safety/run_promptagent.py`; using it for every seed is a new protocol, not an exact reproduction of the recorded searches.

## 5. Re-run final inference with the already frozen reported prompts

This uses **archived selected prompts**, not prompts from a newly run search. It verifies the test ID hash and prompt hashes, then evaluates six distinct prompts sequentially. It never chooses a seed using test accuracy.

```bash
python -u -m repro.run test \
  --data "$PP_DATA" --images "$PP_IMAGES" --target-model "$PP_MODEL8" \
  --gpus 0 --out runs/reproduced_test --execute
python -m repro.verify_results --results runs/reproduced_test --scipy
```

The verifier recalculates statistics from the new predictions; if archived comparison files are absent, it does not claim to have recomputed bootstrap intervals. Re-running inference for independent reproducibility is distinct from tuning on test outcomes. Do not optimize new prompts using test errors.

## 6. Fine-tuning track (supplied code and summary results)

See `finetune/README.md`, `finetune/FINAL_CONFIG.md`, and `finetune/cluster/`. The recorded final configuration differs from the YAML defaults: **freeze_vision_tower=false**, learning rate 5e-5, rank 16/alpha 32, two epochs, seeds 1/2/3. Use the override explicitly. After configuring the cluster environment and absolute dataset paths:

```bash
mkdir -p logs
for seed in 1 2 3; do
  DATA="$PP_DATA" RUN="$PWD/saves/final_s$seed" \
    LF_ARGS="freeze_vision_tower=false seed=$seed" \
    sbatch finetune/cluster/train_slurm.sh
done
```

The supplied SLURM files target PACE ICE/H100; adapt scheduler/account directives for another cluster. The LLaMA-Factory commit and full training environment are not pinned in the provided files. Do not interpret this as a bitwise replay guarantee.

Evaluate an available adapter with the fixed baseline prompt:

```bash
python -m ppsafety.scoring --data "$PP_DATA/test.jsonl" --images "$PP_IMAGES" \
  --model "$PP_MODEL8" --adapter /absolute/path/final_s1 \
  --prompt-file prompts/baseline.txt --batch-size 8 --out runs/ft_s1_test
```

The three fine-tuned adapters are available at https://huggingface.co/Eigenyuhan/qwen3vl-8b-placepulse-safety-lora (one subfolder per seed), and the fine-tuning per-pair predictions are in `results/h100/`. See the root `README.md` for the fine-tuning reproduction commands and `repro/EXTERNAL_ARTIFACTS.md` for all external downloads.

The fine-tuning baseline (H100) is 62.984116%, whereas the prompt-track baseline (RTX A6000) is 63.001963%. Keep these run-specific baselines distinct: each method is compared with the baseline scored on its own hardware.

## 7. Contents and provenance

- `ppsafety/`, `prompts/baseline.txt`: unchanged frozen shared implementation and prompt; hashes in `repro/frozen_sources.json`.
- `prompt_opt/promptagent_safety/`: actual final search code and CPU tests.
- `repro/runner_versions/`: exact historical case-fix and retry-only runners, with original SHA-256 matching run manifests.
- `repro/`: new packaging-only launch, verification, tests, and audit documentation.
- `results/final_test/`: original predictions, metrics and comparisons; summaries are verified from per-pair records.
- `results/prompt_opt/`: manifest and cost records of the six completed searches and their validation runs, plus the frozen selected prompts. The full search histories (per-call optimizer records, reward caches, validation leaderboards) are kept in the prompt-track submission archive; their file paths exceed the Windows path limit, so they are not in git.
- `results/h100/`: fine-tuning track predictions and metrics (H100 baseline, three seeds, validation ablations, CLIP reference, ranking).
- `finetune/`: supplied code, notebook, cluster configuration and summary metrics (not checkpoints).
- `logs/`, `repro/diagnostics/`: completion/failure logs and diagnostic cost/manifest evidence. Failed and smoke runs are excluded from headline metrics.
- `docs/archive/`: original README snapshots. Some older workflow documents describe proposal-stage plans; this root README and `repro/RUN_HISTORY.md` define the submitted prompt workflow.

No new GPU experiments were performed while preparing this submission. See `repro/AI_TOOLS.md` for assistance disclosure and `SUBMISSION_CHECKS.md` for verification scope. The original MIT license is retained. Dataset/model licensing follows the external providers.
