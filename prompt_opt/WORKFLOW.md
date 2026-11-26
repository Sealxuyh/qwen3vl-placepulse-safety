# Prompt optimization: step-by-step (Hyebin)

Goal: find a better instruction prompt for the **unchanged** Qwen3-VL-8B-Instruct, then score it on the frozen test set **exactly the way the fine-tuning track was scored**, so the two results can be compared pair by pair. The rules are in [README.md](README.md) and [../docs/COLLABORATION.md](../docs/COLLABORATION.md).

Reference numbers you should be able to reproduce (bf16 model, H100, batch size 8):

| Configuration | Split | Accuracy | Swap consistency | A-rate |
|---|---|---|---|---|
| Baseline prompt | val (644 pairs) | 0.655 | 0.879 | 0.561 |
| Baseline prompt | test (5,603 pairs) | 0.630 | 0.824 | 0.559 |
| Fine-tuned (LoRA, mean of 3 seeds) | test | 0.656 | 0.943 | 0.513 |

## 1. Set up (once)

On PACE ICE, follow [../docs/PACE_ICE.md](../docs/PACE_ICE.md) steps 1-5 with your own username: SSH key, clone, upload `place-pulse-2.0.zip` (Yuhan shares it), environment, splits.

- `python -m ppsafety.prepare ...` must give train 20584 / val 644 / test 5603, and the test pair-id hash must be `ee065125f5b476f431347e7e24a8b12e86342cdd7e15829a971fbfd18c8144a2`. Same hash = same test pairs as Yuhan.
- Check the environment: `python finetune/cluster/check_env.py --data $DATA` must end with `environment OK`.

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

## 4. Freeze the final prompt

    cp prompt_opt/round<N>/<best>.txt prompts/optimized.txt
    git add prompts/optimized.txt prompt_opt/ && git commit -m "Final optimized prompt (val acc X.XXX)" && git pull && git push

Tell Yuhan. From now on the prompt does not change.

## 5. Score on test, once

Baseline on test (should reproduce **0.630**, within about 0.002), then the optimized prompt, same script, same GPU type:

    SPLIT=test OUT=results/baseline/test sbatch --time=02:00:00 finetune/cluster/eval_slurm.sh
    SPLIT=test PROMPT_FILE=prompts/optimized.txt OUT=results/prompt_opt/optimized_test sbatch --time=02:00:00 finetune/cluster/eval_slurm.sh

## 6. Compare (CPU, seconds)

    python -m ppsafety.compare results/baseline/test/predictions.csv results/prompt_opt/optimized_test/predictions.csv | tee results/prompt_opt/test_compare.txt

This prints the gain with a 95% CI, McNemar p, the paired t-test and whether the preregistered rule (>= 2 points, p < 0.05) is met: the same output Yuhan reported for fine-tuning. Commit `test_compare.txt` and the metrics.json (not predictions) to `prompt_opt/`.

## 7. Combined condition

Yuhan scores the fine-tuned adapters with `prompts/optimized.txt` (`ADAPTER=saves/final_s1 PROMPT_FILE=prompts/optimized.txt ...`). Nothing else needed from you.
