#!/usr/bin/env python3
"""Pairwise agreement accuracy for Qwen3-VL (base model or base + LoRA adapter).

For each pair the model sees "Image A: <img> Image B: <img> <baseline prompt>" and we read the
next-token logits for "A" vs "B" (equivalent to greedy decoding restricted to the two valid
answers, so there are no unparseable outputs). Every pair is also scored with the images
swapped, which gives the order-reversal stability metric from the proposal.

  python evaluate_pairs.py --data out/test.jsonl                         # baseline
  python evaluate_pairs.py --data out/test.jsonl --adapter saves/qwen3vl-8b-pp2-lora

Writes <out>/predictions.csv and prints accuracy, swap-consistency and the A-rate (position bias).
"""
import argparse
import csv
import json
import os

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from prepare_place_pulse import BASELINE_PROMPT


def build_messages(prompt=BASELINE_PROMPT):
    return [{"role": "user", "content": [
        {"type": "text", "text": "Image A: "},
        {"type": "image"},
        {"type": "text", "text": "\nImage B: "},
        {"type": "image"},
        {"type": "text", "text": "\n" + prompt},
    ]}]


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--adapter", default=None, help="LoRA folder (LLaMA-Factory output_dir or Unsloth save)")
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--prompt-file", default=None, help="text file with another prompt (e.g. the optimized one); default = baseline")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default="eval_out")
    args = ap.parse_args()

    prompt = open(args.prompt_file).read().strip() if args.prompt_file else BASELINE_PROMPT
    rows = [json.loads(l) for l in open(args.data)]
    rows = [r for r in rows if not r["pair_id"].endswith("_swap")][: args.limit]

    kw = {"torch_dtype": torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16, "device_map": "auto"}
    if args.load_in_4bit:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=kw["torch_dtype"])
    model = AutoModelForImageTextToText.from_pretrained(args.model, **kw)
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    processor = AutoProcessor.from_pretrained(args.model)
    processor.tokenizer.padding_side = "left"
    tok = processor.tokenizer
    id_a = tok.encode("A", add_special_tokens=False)[0]
    id_b = tok.encode("B", add_special_tokens=False)[0]

    p_orig = score(model, processor, [(r["image_a"], r["image_b"]) for r in rows], id_a, id_b, args.batch_size, prompt)
    p_swap = score(model, processor, [(r["image_b"], r["image_a"]) for r in rows], id_a, id_b, args.batch_size, prompt)

    os.makedirs(args.out, exist_ok=True)
    correct = consistent = said_a = 0
    with open(os.path.join(args.out, "predictions.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pair_id", "label", "pred", "p_A", "pred_swapped", "p_A_swapped", "correct", "consistent"])
        for r, pa, ps in zip(rows, p_orig, p_swap):
            pred = "A" if pa >= 0.5 else "B"
            pred_sw = "A" if ps >= 0.5 else "B"
            c = int(pred == r["label"])
            k = int(pred != pred_sw)  # swapping the images should flip the letter
            correct += c; consistent += k; said_a += pred == "A"
            w.writerow([r["pair_id"], r["label"], pred, round(pa, 4), pred_sw, round(ps, 4), c, k])
    n = len(rows)
    res = {"n": n, "accuracy": correct / n, "swap_consistency": consistent / n, "pred_A_rate": said_a / n,
           "model": args.model, "adapter": args.adapter, "prompt_file": args.prompt_file}
    json.dump(res, open(os.path.join(args.out, "metrics.json"), "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
