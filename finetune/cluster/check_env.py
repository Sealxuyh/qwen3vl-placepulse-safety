#!/usr/bin/env python3
"""Pre-flight check for cluster jobs: fails in seconds, with a clear message, instead of minutes into a job.

  python finetune/cluster/check_env.py            # on a login node: everything except the GPU
  python finetune/cluster/check_env.py --gpu      # inside a GPU job (train_slurm.sh / eval_slurm.sh run this)

Checks: torch / torchvision / torchaudio come from the same CUDA build; transformers, peft,
bitsandbytes, LLaMA-Factory and ppsafety import; the model is in the Hugging Face cache; the
split files and their images exist; with --gpu, CUDA works and supports bf16.
"""
import argparse
import importlib
import json
import os
import sys

os.environ.setdefault("USE_TF", "0")
problems = []


def ok(msg):
    print(f"  ok    {msg}")


def bad(msg):
    print(f"  FAIL  {msg}")
    problems.append(msg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", action="store_true", help="also check that a CUDA GPU is usable")
    ap.add_argument("--data", default=os.environ.get("DATA", "data_pp2"))
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    args = ap.parse_args()

    print(f"python {sys.version.split()[0]} at {sys.executable}")
    if sys.version_info < (3, 11):
        bad("Python < 3.11 (LLaMA-Factory needs >= 3.11); is the right env active?")

    print("torch stack")
    try:
        import torch
        import torchaudio
        import torchvision
        vs = {"torch": torch.__version__, "torchvision": torchvision.__version__, "torchaudio": torchaudio.__version__}
        builds = {v.split("+")[1] if "+" in v else "pypi-default" for v in vs.values()}
        (ok if len(builds) == 1 else bad)(f"{vs}  (CUDA builds: {sorted(builds)})")
        base = {k: v.split("+")[0].rsplit(".", 1)[0] for k, v in vs.items()}
        if base["torch"] != base["torchaudio"]:
            bad(f"torch {vs['torch']} and torchaudio {vs['torchaudio']} are different releases")
    except Exception as e:  # noqa: BLE001
        bad(f"torch stack import failed: {e!r}")

    print("libraries")
    for mod in ("transformers", "peft", "bitsandbytes", "accelerate", "llamafactory", "matplotlib", "ppsafety.scoring"):
        try:
            m = importlib.import_module(mod)
            ok(f"{mod} {getattr(m, '__version__', '')}")
        except Exception as e:  # noqa: BLE001
            bad(f"import {mod}: {e!r}")
    try:
        from transformers import AutoModelForImageTextToText, AutoProcessor  # noqa: F401
        ok("transformers AutoProcessor / AutoModelForImageTextToText")
    except Exception as e:  # noqa: BLE001
        bad(f"transformers model classes: {e!r}")

    print("model cache")
    try:
        from huggingface_hub import snapshot_download
        path = snapshot_download(args.model, local_files_only=True)
        ok(f"{args.model} at {path}  (HF_HOME={os.environ.get('HF_HOME', '<default>')})")
    except Exception as e:  # noqa: BLE001
        bad(f"{args.model} not in the cache ({e.__class__.__name__}); check HF_HOME or run: hf download {args.model}")

    print(f"data ({args.data})")
    for f in ("train.jsonl", "val.jsonl", "test.jsonl", "llamafactory/pp2_safety_train.json", "llamafactory/pp2_safety_val.json"):
        p = os.path.join(args.data, f)
        (ok if os.path.exists(p) else bad)(p)
    val = os.path.join(args.data, "val.jsonl")
    if os.path.exists(val):
        with open(val, encoding="utf-8") as fh:
            row = json.loads(fh.readline())
        for k in ("image_a", "image_b"):
            (ok if os.path.exists(row[k]) else bad)(f"image path from val.jsonl: {row[k]}")

    if args.gpu:
        print("gpu")
        try:
            import torch
            if not torch.cuda.is_available():
                bad("torch.cuda.is_available() is False")
            else:
                name = torch.cuda.get_device_name(0)
                mem = torch.cuda.get_device_properties(0).total_memory / 2**30
                ok(f"{name}, {mem:.0f} GB, CUDA {torch.version.cuda}")
                (ok if torch.cuda.is_bf16_supported() else bad)("bf16 supported")
                x = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16)
                torch.cuda.synchronize()
                ok(f"small bf16 matmul on GPU ({float((x @ x).float().abs().mean()):.2f})")
        except Exception as e:  # noqa: BLE001
            bad(f"GPU check: {e!r}")

    print()
    if problems:
        print(f"{len(problems)} problem(s); fix these before training:")
        for p in problems:
            print("  -", p)
        sys.exit(1)
    print("environment OK")


if __name__ == "__main__":
    main()
