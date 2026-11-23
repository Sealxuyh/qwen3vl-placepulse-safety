#!/usr/bin/env python3
"""The one scoring method for every configuration (baseline, prompt-optimized, fine-tuned, combined).

For each pair the model sees "Image A: <img> Image B: <img> <prompt>" and we read the next-token
logits for "A" vs "B" (greedy decoding restricted to the two valid answers, so there are no
unparseable outputs). Every pair is also scored with the images swapped, which gives the
order-reversal stability metric from the proposal.

Command line (writes <out>/metrics.json and <out>/predictions.csv):

  python -m ppsafety.scoring --data data_pp2/val.jsonl --out results/baseline/val
  python -m ppsafety.scoring --data data_pp2/test.jsonl --adapter saves/final_s1 --out results/finetune/ft_s1_test
  python -m ppsafety.scoring --data data_pp2/val.jsonl --prompt-file prompts/optimized.txt --out results/prompt_opt/opt_val

From Python (load the model once, score many prompts):

  from ppsafety import scoring
  model, processor = scoring.load_model("Qwen/Qwen3-VL-8B-Instruct")
  rows = scoring.load_rows("data_pp2/val.jsonl", image_dir="data/images")
  p, ps = scoring.score_rows(model, processor, rows, prompt, batch_size=8)
  m, per_pair = scoring.metrics(rows, p, ps)
"""
import argparse
import csv
import json
import os
import random

# keep transformers from importing TensorFlow/Keras if they are installed in the same env
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")

import torch  # noqa: E402
from PIL import Image  # noqa: E402

from ppsafety.prompts import BASELINE_PROMPT, load_prompt  # noqa: E402

DEFAULT_MODEL = "Qwen/Qwen3-VL-8B-Instruct"
PREDICTION_COLUMNS = ["pair_id", "image_a", "image_b", "label", "p_A", "p_A_swapped",
                      "pred", "pred_swapped", "correct", "consistent"]


def build_messages(prompt=BASELINE_PROMPT):
    """Fixed framing: Image A, then Image B, then the instruction. Only `prompt` may change."""
    return [{"role": "user", "content": [
        {"type": "text", "text": "Image A: "},
        {"type": "image"},
        {"type": "text", "text": "\nImage B: "},
        {"type": "image"},
        {"type": "text", "text": "\n" + prompt},
    ]}]


def load_rows(path, image_dir=None, limit=None, seed=None, drop_swaps=True):
    """Read a pairs .jsonl. Image paths that don't exist are re-pointed to image_dir by file name.
    seed: shuffle before taking `limit` rows (a reproducible random subset); otherwise the first rows."""
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()]
    if drop_swaps:
        rows = [r for r in rows if not r["pair_id"].endswith("_swap")]
    if image_dir:
        for r in rows:
            for k in ("image_a", "image_b"):
                if not os.path.exists(r[k]):
                    r[k] = os.path.join(image_dir, os.path.basename(r[k].replace("\\", "/")))
    if seed is not None:
        random.Random(seed).shuffle(rows)
    return rows[:limit] if limit else rows


def load_model(model=DEFAULT_MODEL, adapter=None, load_in_4bit=False, device_map="auto"):
    """Returns (model, processor) ready for scoring. Pre-quantized 4-bit repos (e.g.
    unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit) load as 4-bit without load_in_4bit."""
    from transformers import AutoModelForImageTextToText, AutoProcessor
    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    kw = {"torch_dtype": dtype, "device_map": device_map, "attn_implementation": "sdpa"}
    if load_in_4bit:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=dtype)
    m = AutoModelForImageTextToText.from_pretrained(model, **kw)
    if adapter:
        from peft import PeftModel
        m = PeftModel.from_pretrained(m, adapter)
    m.eval()
    try:
        processor = AutoProcessor.from_pretrained(model)
    except Exception:  # noqa: BLE001  (some quantized repos ship no processor)
        processor = AutoProcessor.from_pretrained(DEFAULT_MODEL)
    processor.tokenizer.padding_side = "left"
    return m, processor


def answer_token_ids(processor):
    tok = processor.tokenizer
    return tok.encode("A", add_special_tokens=False)[0], tok.encode("B", add_special_tokens=False)[0]


@torch.no_grad()
def score(model, processor, pairs, id_a, id_b, batch_size, prompt):
    """Returns P(A) for each (img_a_path, img_b_path)."""
    text = processor.apply_chat_template(build_messages(prompt), tokenize=False, add_generation_prompt=True)
    probs = []
    for i in range(0, len(pairs), batch_size):
        chunk = pairs[i:i + batch_size]
        images = [[Image.open(a).convert("RGB"), Image.open(b).convert("RGB")] for a, b in chunk]
        inputs = processor(text=[text] * len(chunk), images=images, padding=True, return_tensors="pt").to(model.device)
        logits = model(**inputs).logits[:, -1, :]
        two = torch.stack([logits[:, id_a], logits[:, id_b]], dim=-1).float()
        probs += two.softmax(-1)[:, 0].tolist()
    return probs


def score_rows(model, processor, rows, prompt=BASELINE_PROMPT, batch_size=8):
    """Score rows in the given order and with the images swapped. Returns (p_orig, p_swap)."""
    model.eval()
    id_a, id_b = answer_token_ids(processor)
    p_orig = score(model, processor, [(r["image_a"], r["image_b"]) for r in rows], id_a, id_b, batch_size, prompt)
    p_swap = score(model, processor, [(r["image_b"], r["image_a"]) for r in rows], id_a, id_b, batch_size, prompt)
    return p_orig, p_swap


def metrics(rows, p_orig, p_swap):
    """Returns (summary dict, per-pair list). A pair is consistent if swapping the images flips the letter."""
    per_pair, correct, consistent, said_a = [], 0, 0, 0
    for r, pa, ps in zip(rows, p_orig, p_swap):
        pred, pred_sw = ("A" if pa >= 0.5 else "B"), ("A" if ps >= 0.5 else "B")
        c, k = int(pred == r["label"]), int(pred != pred_sw)
        correct += c
        consistent += k
        said_a += pred == "A"
        per_pair.append({"pair_id": r["pair_id"], "image_a": r["image_a"], "image_b": r["image_b"],
                         "label": r["label"], "p_A": round(pa, 4), "p_A_swapped": round(ps, 4),
                         "pred": pred, "pred_swapped": pred_sw, "correct": c, "consistent": k})
    n = max(len(per_pair), 1)
    return {"n": len(per_pair), "accuracy": correct / n, "swap_consistency": consistent / n,
            "pred_A_rate": said_a / n}, per_pair


def write_predictions(per_pair, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=PREDICTION_COLUMNS)
        w.writeheader()
        w.writerows(per_pair)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", required=True, help="pairs .jsonl (val.jsonl or test.jsonl)")
    ap.add_argument("--images", default=None, help="image folder; paths that don't exist are re-pointed here by file name")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--adapter", default=None, help="LoRA folder (LLaMA-Factory output_dir or PEFT save)")
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--prompt-file", default=None, help="text file with another instruction (e.g. prompts/optimized.txt); default = baseline")
    ap.add_argument("--limit", type=int, default=None, help="score only this many pairs")
    ap.add_argument("--seed", type=int, default=None, help="with --limit: random subset with this seed instead of the first pairs")
    ap.add_argument("--out", default="results/scoring")
    args = ap.parse_args()

    prompt = load_prompt(args.prompt_file)
    rows = load_rows(args.data, args.images, args.limit, args.seed)
    model, processor = load_model(args.model, args.adapter, args.load_in_4bit)
    p_orig, p_swap = score_rows(model, processor, rows, prompt, args.batch_size)
    res, per_pair = metrics(rows, p_orig, p_swap)

    os.makedirs(args.out, exist_ok=True)
    write_predictions(per_pair, os.path.join(args.out, "predictions.csv"))
    res.update({"data": args.data, "model": args.model, "adapter": args.adapter,
                "prompt_file": args.prompt_file, "prompt": prompt})
    with open(os.path.join(args.out, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
