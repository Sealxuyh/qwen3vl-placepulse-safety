# Prompt optimization track (owner: Hyebin)

Goal: find an instruction prompt that makes the **unchanged** Qwen3-VL-8B-Instruct agree with Place Pulse voters more often than the preregistered baseline prompt (for example with a PromptAgent-style search: generate candidates, score them, reflect on the errors, revise). The optimization method itself is yours; this folder gives you a fast, shared way to score candidates. **Step-by-step on PACE ICE: [WORKFLOW.md](WORKFLOW.md).**

## The contract (what keeps the comparison with fine-tuning fair)

1. **A prompt is plain text that replaces only the instruction.** `ppsafety.scoring` always sends `Image A: <image 1>`, then `Image B: <image 2>`, then your text. You can't change that framing, add example images, or add a system message.
2. **The prompt must ask for a single letter, A or B.** Scoring reads the model's next-token probability of `A` versus `B`, so any reasoning or preamble before the letter breaks it. (You may describe criteria to consider, as long as the answer is the bare letter.)
3. **Optimize with train and val only.** Use `train.jsonl` (or a subset) for the search and `val.jsonl` to choose between finalists. Never score candidates on `test.jsonl`, and don't look at test errors.
4. **The final prompt goes in `prompts/optimized.txt`.** It is scored once on test with the same command as every other configuration:
   `python -m ppsafety.scoring --data data_pp2/test.jsonl --prompt-file prompts/optimized.txt --out results/prompt_opt/optimized_test`
5. **The combined condition** is the fine-tuned adapter plus `prompts/optimized.txt`, scored the same way with `--adapter`.
6. Don't edit anything in `ppsafety/` or `prompts/baseline.txt`. If something there seems wrong, tell Yuhan first, since it changes both tracks' results.

## Scoring candidates

Put each candidate in its own `.txt` file in a folder (`candidates/00_baseline.txt` is the baseline, for reference), then:

```bash
# from the repo root, after: pip install -e ".[model]"
python -m prompt_opt.score_prompts --prompts prompt_opt/candidates --data data_pp2/val.jsonl \
    --images <your image folder> --out results/prompt_opt/round1_val
```

- `--limit 200 --seed 1` scores a fixed random subset (the same pairs for every prompt). Useful on `train.jsonl` to keep the search cheap.
- On a 16 GB GPU, add `--model unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit --batch-size 2` (pre-quantized 4-bit). Use the full bf16 model (default) for the final numbers, as the fine-tuning track does.
- `--images` re-points image paths by file name, so the jsonl files from another machine work as long as you have the images.

Output in `--out`:

| File | Contents |
|---|---|
| `leaderboard.csv` | one row per prompt: accuracy, swap consistency, A-rate, time; sorted by accuracy |
| `<prompt>/predictions.csv` | every pair: ids, image paths, voter label, P(A) in both image orders, prediction, correct, consistent |
| `<prompt>/errors.csv` | only the wrong pairs (input for error reflection) |
| `<prompt>/metrics.json` | the summary plus the exact prompt text |

From Python (for an optimizer loop that keeps the model in memory):
```python
from ppsafety import scoring
model, processor = scoring.load_model("Qwen/Qwen3-VL-8B-Instruct")
rows = scoring.load_rows("data_pp2/train.jsonl", image_dir="data/images", limit=200, seed=1)
p, p_swapped = scoring.score_rows(model, processor, rows, prompt_text, batch_size=8)
summary, per_pair = scoring.metrics(rows, p, p_swapped)
```

## What to report

Keep a short log of each round (which candidates, data subset, best val accuracy) in `prompt_opt/LOG.md`, and commit candidate prompt files you want to keep. Large outputs stay in `results/` (not committed).

Speed reference (measured, 4-bit, RTX 3080 Laptop, batch 1): about 0.4-0.6 s per pair per image order, so 200 val pairs in both orders take 3-4 minutes per prompt. A bf16 model on an A100 with batch 8 should be much faster (estimate).
