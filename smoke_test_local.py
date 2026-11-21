#!/usr/bin/env python3
"""Local QLoRA smoke test for Qwen3-VL-8B on Place Pulse pairs (plain HF + PEFT + bitsandbytes).

Mirrors qwen3vl_8b_qlora_colab_kaggle.ipynb without Unsloth, so it runs on native Windows
(sdpa attention, no flash-attn). Steps: score val pairs with the baseline prompt (both image
orders), add LoRA to the language model only, train a few steps on train.jsonl with the loss
only on the answer letter + end-of-turn token, score again, save the adapter.

  python smoke_test_local.py --data C:/Users/hai/data/pp2-safety --out C:/Users/hai/data/runs/smoke_local
  python smoke_test_local.py --max-steps 2 --n-eval 10          # quick check
"""
import argparse
import json
import os
import random
import time

# keep transformers from importing TensorFlow/Keras if they are installed in the same env
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")

import torch
from PIL import Image
from transformers import (AutoModelForImageTextToText, AutoProcessor, Trainer, TrainingArguments)

from evaluate_pairs import build_messages, score
from prepare_place_pulse import BASELINE_PROMPT

MODEL = "unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit"   # pre-quantized 4-bit Qwen/Qwen3-VL-8B-Instruct
FALLBACK_PROCESSOR = "Qwen/Qwen3-VL-8B-Instruct"
LORA_TARGETS = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"


def load_rows(path, image_dir):
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    for r in rows:  # re-point image paths to image_dir by file name (paths may come from another machine)
        for k in ("image_a", "image_b"):
            if not os.path.exists(r[k]):
                r[k] = os.path.join(image_dir, os.path.basename(r[k].replace("\\", "/")))
    return rows


def evaluate(model, processor, rows, id_a, id_b, tag):
    model.eval()
    t = time.time()
    p = score(model, processor, [(r["image_a"], r["image_b"]) for r in rows], id_a, id_b, 1, BASELINE_PROMPT)
    ps = score(model, processor, [(r["image_b"], r["image_a"]) for r in rows], id_a, id_b, 1, BASELINE_PROMPT)
    pred = ["A" if x >= 0.5 else "B" for x in p]
    pred_sw = ["A" if x >= 0.5 else "B" for x in ps]
    n = len(rows)
    res = {"tag": tag, "n": n,
           "accuracy": sum(a == r["label"] for a, r in zip(pred, rows)) / n,
           "swap_consistency": sum(a != b for a, b in zip(pred, pred_sw)) / n,
           "pred_A_rate": pred.count("A") / n,
           "eval_seconds": round(time.time() - t, 1)}
    print(json.dumps(res), flush=True)
    return res


class PairCollator:
    """Builds chat inputs with the assistant answer; loss only on the answer letter + <|im_end|>."""

    def __init__(self, processor):
        self.processor = processor
        tok = processor.tokenizer
        self.im_end = tok.convert_tokens_to_ids("<|im_end|>")
        self.assistant_hdr = tok.encode("<|im_start|>assistant\n", add_special_tokens=False)

    def __call__(self, rows):
        texts, images = [], []
        for r in rows:
            msgs = build_messages(BASELINE_PROMPT) + [
                {"role": "assistant", "content": [{"type": "text", "text": r["label"]}]}]
            texts.append(self.processor.apply_chat_template(msgs, tokenize=False))
            images.append([Image.open(r["image_a"]).convert("RGB"), Image.open(r["image_b"]).convert("RGB")])
        batch = self.processor(text=texts, images=images, padding=True, return_tensors="pt")
        labels = torch.full_like(batch["input_ids"], -100)
        h = len(self.assistant_hdr)
        for i, ids in enumerate(batch["input_ids"].tolist()):
            starts = [j + h for j in range(len(ids) - h + 1) if ids[j:j + h] == self.assistant_hdr]
            if not starts:
                raise ValueError("assistant header not found in training example")
            s = starts[-1]
            e = ids.index(self.im_end, s)  # end-of-turn after the answer
            labels[i, s:e + 1] = batch["input_ids"][i, s:e + 1]
        batch["labels"] = labels
        return batch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=r"C:\Users\hai\data\pp2-safety")
    ap.add_argument("--out", default=r"C:\Users\hai\data\runs\smoke_local")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--n-train", type=int, default=800)
    ap.add_argument("--n-eval", type=int, default=100)
    ap.add_argument("--max-steps", type=int, default=50)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max-pixels", type=int, default=None, help="cap image pixels if VRAM runs out")
    ap.add_argument("--seed", type=int, default=3407)
    args = ap.parse_args()

    t0 = time.time()
    image_dir = os.path.join(args.data, "images")
    train_rows = load_rows(os.path.join(args.data, "train.jsonl"), image_dir)
    random.Random(args.seed).shuffle(train_rows)
    train_rows = train_rows[: args.n_train]
    val_rows = [r for r in load_rows(os.path.join(args.data, "val.jsonl"), image_dir)
                if not r["pair_id"].endswith("_swap")][: args.n_eval]
    print(f"{len(train_rows)} train pairs | {len(val_rows)} val pairs", flush=True)

    try:
        processor = AutoProcessor.from_pretrained(args.model)
    except Exception as e:  # noqa: BLE001
        print("processor not in model repo, using", FALLBACK_PROCESSOR, "|", e)
        processor = AutoProcessor.from_pretrained(FALLBACK_PROCESSOR)
    if args.max_pixels:
        processor.image_processor.max_pixels = args.max_pixels
        if hasattr(processor.image_processor, "size"):
            processor.image_processor.size["longest_edge"] = args.max_pixels
    processor.tokenizer.padding_side = "left"
    tok = processor.tokenizer
    id_a = tok.encode("A", add_special_tokens=False)[0]
    id_b = tok.encode("B", add_special_tokens=False)[0]

    model = AutoModelForImageTextToText.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda:0")
    t_load = time.time() - t0
    print(f"loaded in {t_load:.0f}s | reserved {torch.cuda.max_memory_reserved() / 2**30:.2f} GB", flush=True)

    baseline = evaluate(model, processor, val_rows, id_a, id_b, "baseline")

    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                                            gradient_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
                                             target_modules=LORA_TARGETS, task_type="CAUSAL_LM"))
    model.print_trainable_parameters()

    targs = TrainingArguments(
        output_dir=os.path.join(args.out, "checkpoints"),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        optim="paged_adamw_8bit",
        bf16=True,
        logging_steps=5 if args.max_steps >= 10 else 1,
        dataloader_num_workers=0,
        save_strategy="no",
        report_to="none",
        remove_unused_columns=False,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        seed=args.seed,
    )
    trainer = Trainer(model=model, args=targs, train_dataset=train_rows, data_collator=PairCollator(processor))
    t = time.time()
    stats = trainer.train()
    t_train = time.time() - t
    losses = [{"step": h["step"], "loss": h["loss"]} for h in trainer.state.log_history if "loss" in h]
    print("losses:", losses, flush=True)

    after = evaluate(model, processor, val_rows, id_a, id_b, "after LoRA")
    peak = torch.cuda.max_memory_reserved() / 2**30
    summary = {"baseline": baseline, "after": after,
               "accuracy_change_pp": round(100 * (after["accuracy"] - baseline["accuracy"]), 1),
               "losses": losses, "train_metrics": stats.metrics,
               "peak_vram_reserved_gb": round(peak, 2), "load_seconds": round(t_load),
               "train_seconds": round(t_train), "total_seconds": round(time.time() - t0),
               "args": vars(args), "gpu": torch.cuda.get_device_name(0)}
    os.makedirs(args.out, exist_ok=True)
    model.save_pretrained(args.out)
    processor.save_pretrained(args.out)
    json.dump(summary, open(os.path.join(args.out, "smoketest_metrics.json"), "w"), indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("train_metrics", "args")}, indent=2))
    print("saved to", args.out)


if __name__ == "__main__":
    main()
