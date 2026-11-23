#!/usr/bin/env python3
"""Score every candidate prompt (*.txt) in a folder with the shared scoring method.

Loads Qwen3-VL once, then for each prompt file scores the same pairs in both image orders
(ppsafety.scoring), and writes:

  <out>/leaderboard.csv               one row per prompt, sorted by accuracy
  <out>/<prompt name>/predictions.csv  every pair (same columns as ppsafety.scoring)
  <out>/<prompt name>/errors.csv       only the pairs the prompt got wrong (for error reflection)
  <out>/<prompt name>/metrics.json

Use train or val only. The test split is scored once, at the end, with ppsafety.scoring.

  python -m prompt_opt.score_prompts --prompts prompt_opt/candidates --data data_pp2/val.jsonl \
      --images data/place-pulse-2.0/images --out results/prompt_opt/round1_val
  python -m prompt_opt.score_prompts --prompts prompt_opt/candidates --data data_pp2/train.jsonl \
      --limit 200 --seed 1 --out results/prompt_opt/round1_train200          # cheap search subset
  # on a 16 GB GPU, use the pre-quantized model:
  python -m prompt_opt.score_prompts ... --model unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit --batch-size 2
"""
import argparse
import csv
import glob
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ppsafety import scoring  # noqa: E402
from ppsafety.prompts import load_prompt  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="Score every .txt prompt in a folder on the same pairs (model loaded once).")
    ap.add_argument("--prompts", required=True, help="folder of candidate prompt .txt files (or a single .txt file)")
    ap.add_argument("--data", required=True, help="train.jsonl or val.jsonl (never test.jsonl during optimization)")
    ap.add_argument("--images", default=None, help="image folder; paths in the jsonl that don't exist are re-pointed here by file name")
    ap.add_argument("--out", required=True, help="output folder, e.g. results/prompt_opt/<round name>")
    ap.add_argument("--limit", type=int, default=None, help="score only this many pairs")
    ap.add_argument("--seed", type=int, default=None, help="with --limit: random subset with this seed (same subset for every prompt)")
    ap.add_argument("--model", default=scoring.DEFAULT_MODEL)
    ap.add_argument("--adapter", default=None, help="LoRA adapter, for scoring prompts on the fine-tuned model (combined condition)")
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--allow-test", action="store_true", help="permit a test.jsonl file (final scoring only)")
    args = ap.parse_args()

    if os.path.basename(args.data).startswith("test") and not args.allow_test:
        sys.exit("refusing to optimize on the test split; use train or val (or --allow-test for the one final run)")

    files = [args.prompts] if args.prompts.endswith(".txt") else sorted(glob.glob(os.path.join(args.prompts, "*.txt")))
    if not files:
        sys.exit(f"no .txt prompt files in {args.prompts}")
    rows = scoring.load_rows(args.data, args.images, args.limit, args.seed)
    print(f"{len(files)} prompts x {len(rows)} pairs (x2 image orders) from {args.data}", flush=True)

    model, processor = scoring.load_model(args.model, args.adapter, args.load_in_4bit)
    os.makedirs(args.out, exist_ok=True)
    board = []
    for path in files:
        name = os.path.splitext(os.path.basename(path))[0]
        prompt = load_prompt(path)
        t = time.time()
        p, ps = scoring.score_rows(model, processor, rows, prompt, args.batch_size)
        res, per_pair = scoring.metrics(rows, p, ps)
        d = os.path.join(args.out, name)
        scoring.write_predictions(per_pair, os.path.join(d, "predictions.csv"))
        scoring.write_predictions([r for r in per_pair if not r["correct"]], os.path.join(d, "errors.csv"))
        res.update({"prompt_name": name, "prompt_file": path, "data": args.data, "limit": args.limit,
                    "seed": args.seed, "model": args.model, "adapter": args.adapter,
                    "seconds": round(time.time() - t, 1), "prompt": prompt})
        with open(os.path.join(d, "metrics.json"), "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        board.append(res)
        print(f"{name}: acc {res['accuracy']:.3f} | swap {res['swap_consistency']:.3f} | "
              f"A-rate {res['pred_A_rate']:.3f} | {res['seconds']}s", flush=True)

    board.sort(key=lambda r: -r["accuracy"])
    cols = ["prompt_name", "n", "accuracy", "swap_consistency", "pred_A_rate", "seconds", "prompt_file"]
    with open(os.path.join(args.out, "leaderboard.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(board)
    print("leaderboard:", os.path.join(args.out, "leaderboard.csv"))


if __name__ == "__main__":
    main()
