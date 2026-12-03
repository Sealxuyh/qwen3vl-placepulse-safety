#!/usr/bin/env python3
"""Local multimodal PromptAgent-style search and separate validation selection.
Run from the repository using the existing ppsafety environment. See README.md.
"""
import argparse
import csv
import hashlib
import inspect
import json
import os
from pathlib import Path
import random
import re
import sys
import time
from importlib.metadata import version, PackageNotFoundError

from pa_core import MCTS, partition_train

ANSWER = "Return only 'A' if Image A appears safer or 'B' if Image B appears safer."


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prompt_hash(prompt):
    return hashlib.sha256(prompt.encode()).hexdigest()


def parse_prompt(text):
    matches = re.findall(r"<PROMPT>(.*?)</PROMPT>", text, flags=re.S)
    if len(matches) != 1:
        raise ValueError("Optimizer must return exactly one <PROMPT>...</PROMPT> block; raw call is saved")
    prompt = matches[0].strip()
    if not prompt.casefold().endswith(ANSWER.casefold()) or not 20 <= len(prompt.split()) <= 250:
        raise ValueError("Revised prompt must have 20..250 words and end with the fixed A/B instruction")
    if any(marker in prompt for marker in ("<|", "</PROMPT>", "<PROMPT>")):
        raise ValueError("Special chat tokens are not allowed in candidate instructions")
    return prompt


def deps():
    # Locate an existing repository ancestor; do not modify ppsafety.
    for root in [Path.cwd(), *Path(__file__).resolve().parents]:
        if (root / "ppsafety").is_dir():
            sys.path.insert(0, str(root))
            break
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ.setdefault("USE_TF", "0")
    from ppsafety import scoring
    from ppsafety.prompts import BASELINE_PROMPT
    import torch
    return scoring, BASELINE_PROMPT, torch


def sync(torch, devices):
    for device in devices:
        torch.cuda.synchronize(device)


class Target:
    def __init__(self, model_path, gpu, batch_size, out):
        self.scoring, self.baseline, self.torch = deps()
        self.gpu, self.batch_size, self.out = gpu, batch_size, Path(out)
        self.model_path = model_path
        start = time.perf_counter()
        self.model, self.processor = self.scoring.load_model(model_path, device_map={"": f"cuda:{gpu}"})
        sync(self.torch, [gpu])
        self.load_seconds = time.perf_counter() - start
        self.stats = {"reward": dict(seconds=0.0, pairs=0), "errors": dict(seconds=0.0, pairs=0),
                      "validation": dict(seconds=0.0, pairs=0)}
        self.reward_cache = {}

    def score(self, rows, prompt, category):
        sync(self.torch, [self.gpu])
        start = time.perf_counter()
        p, ps = self.scoring.score_rows(self.model, self.processor, rows, prompt, batch_size=self.batch_size)
        sync(self.torch, [self.gpu])
        self.stats[category]["seconds"] += time.perf_counter() - start
        self.stats[category]["pairs"] += len(rows)
        if len(p) != len(rows) or len(ps) != len(rows):
            raise RuntimeError("Incomplete target predictions")
        return p, ps

    def reward(self, rows, prompt):
        key = prompt_hash(prompt)
        if key not in self.reward_cache:
            p, ps = self.score(rows, prompt, "reward")
            m, per_pair = self.scoring.metrics(rows, p, ps)
            folder = self.out / "reward" / key
            folder.mkdir(parents=True)
            self.scoring.write_predictions(per_pair, str(folder / "predictions.csv"))
            write_json(folder / "metrics.json", dict(m, prompt=prompt, model=self.model_path))
            self.reward_cache[key] = m["accuracy"]
        return self.reward_cache[key]

    def errors(self, rows, prompt, rng, wanted=15):
        indices = list(range(len(rows)))
        rng.shuffle(indices)
        errors = []
        chunk_size = max(self.batch_size, 32)
        for offset in range(0, len(indices), chunk_size):
            chunk = [rows[i] for i in indices[offset:offset+chunk_size]]
            p, ps = self.score(chunk, prompt, "errors")
            for row, pa, swapped in zip(chunk, p, ps):
                pred = "A" if pa >= 0.5 else "B"
                if pred != row["label"]:
                    errors.append(dict(row, pred=pred, p_A=pa, p_A_swapped=swapped,
                                       prediction_probability=pa if pred == "A" else 1-pa))
            if len(errors) >= wanted:
                break
        return errors


class Optimizer:
    def __init__(self, args, target, out):
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.torch, self.out = target.torch, Path(out)
        self.calls = []
        self.max_tokens = args.max_new_tokens
        self.devices = [int(x) for x in args.optimizer_gpus.split(",")]
        same = Path(args.optimizer_model).resolve() == Path(args.target_model).resolve()
        self.shared = same
        start = time.perf_counter()
        if same:
            self.model, self.processor = target.model, target.processor
            self.devices = [target.gpu]
        else:
            if target.gpu in self.devices:
                raise ValueError("Use separate GPU indices for the 8B target and 32B optimizer")
            memory = {g: args.optimizer_memory for g in self.devices}
            self.model = AutoModelForImageTextToText.from_pretrained(
                args.optimizer_model, torch_dtype=self.torch.bfloat16,
                device_map="auto", max_memory=memory, attn_implementation="sdpa", local_files_only=True)
            self.processor = AutoProcessor.from_pretrained(args.optimizer_model, local_files_only=True)
            self.processor.tokenizer.padding_side = "left"
            placement = getattr(self.model, "hf_device_map", {})
            used = {str(v).removeprefix("cuda:") for v in placement.values()}
            if used - {str(g) for g in self.devices}:
                raise RuntimeError(f"Optimizer offloaded outside requested GPUs: {used}; adjust GPU memory settings")
        self.model.eval()
        sync(self.torch, self.devices)
        self.load_seconds = time.perf_counter() - start

    def generate(self, text, *, errors=None, call_type, parent_id, branch):
        from PIL import Image
        errors = errors or []
        content = [{"type": "text", "text": text}]
        images = []
        for i, row in enumerate(errors):
            content.append({"type": "text", "text": f"\nTraining error {i+1}. Image A: "})
            for key in ("image_a", "image_b"):
                if key == "image_b":
                    content.append({"type": "text", "text": "\nImage B: "})
                content.append({"type": "image"})
                with Image.open(row[key]) as image:
                    images.append(image.convert("RGB"))
            content.append({"type": "text", "text": (
                f"\nHuman label: {row['label']}; target prediction: {row['pred']}; "
                f"P(A): {row['p_A']:.6f}; probability of predicted answer: {row['prediction_probability']:.6f}.\n")})
        rendered = self.processor.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
        kw = dict(text=[rendered], padding=True, return_tensors="pt")
        if images:
            kw["images"] = [images]
        inputs = self.processor(**kw).to(self.model.device)
        n_input = inputs["input_ids"].shape[-1]
        sync(self.torch, self.devices)
        start = time.perf_counter()
        with self.torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=self.max_tokens, do_sample=False)
        sync(self.torch, self.devices)
        seconds = time.perf_counter() - start
        tokens = output[0, n_input:]
        answer = self.processor.decode(tokens, skip_special_tokens=True)
        record = dict(call=len(self.calls), type=call_type, parent_id=parent_id, branch=branch,
                      instruction=text, error_examples=errors, response=answer,
                      input_tokens=int(n_input), output_tokens=int(tokens.numel()),
                      elapsed_seconds=seconds, gpu_count=len(self.devices),
                      generation=dict(do_sample=False, max_new_tokens=self.max_tokens))
        self.calls.append(record)
        write_json(self.out / "optimizer_calls" / f"{record['call']:04d}.json", record)
        return answer


def metadata(args, scoring):
    packages = {}
    for name in ("torch", "transformers", "accelerate", "Pillow"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = "unknown"
    return dict(args=vars(args), packages=packages, scoring_sha256=sha(inspect.getfile(scoring)),
                runner_sha256=sha(__file__), core_sha256=sha(Path(__file__).with_name("pa_core.py")),
                test_used=False)


def cost_summary(target, optimizer=None):
    stats = {k: dict(v, active_gpu_hours=v["seconds"]/3600) for k, v in target.stats.items()}
    result = dict(target=stats, target_load_seconds=target.load_seconds)
    if optimizer:
        result["optimizer"] = dict(
            calls=len(optimizer.calls), input_tokens=sum(x["input_tokens"] for x in optimizer.calls),
            output_tokens=sum(x["output_tokens"] for x in optimizer.calls),
            active_gpu_hours=sum(x["elapsed_seconds"]*x["gpu_count"] for x in optimizer.calls)/3600,
            load_seconds=optimizer.load_seconds, gpu_indices=optimizer.devices)
    return result


def search(args):
    scoring, baseline, torch = deps()
    data = Path(args.data)
    # Search deliberately does not even open val.jsonl or test.jsonl.
    rows = scoring.load_rows(str(data / "train.jsonl"), image_dir=args.images, drop_swaps=True)
    reward, error_pool = partition_train(rows, reward_size=150, split_seed=args.split_seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    manifest = metadata(args, scoring)
    manifest.update(train_sha256=sha(data / "train.jsonl"), baseline_prompt=baseline,
                    reward_pair_ids=[r["pair_id"] for r in reward],
                    error_pool_pair_ids=[r["pair_id"] for r in error_pool],
                    target_config_sha256=sha(Path(args.target_model) / "config.json"),
                    optimizer_config_sha256=sha(Path(args.optimizer_model) / "config.json"),
                    variant="8B_self_optimizer" if Path(args.target_model).resolve() == Path(args.optimizer_model).resolve() else "external_optimizer",
                    reward_rule="original-order accuracy only; swapped predictions logged",
                    validation_selection="all unique generated prompts plus baseline; accuracy then swap then baseline then node_id")
    write_json(out / "manifest.json", manifest)
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    target = Target(args.target_model, args.target_gpu, args.batch_size, out)
    optimizer = Optimizer(args, target, out)
    start = time.perf_counter()

    def expand(node, path, width):
        errors = target.errors(error_pool, node.prompt, rng, wanted=5*width)
        if len(errors) < 5:
            write_json(out / f"terminal_node_{node.id}.json", dict(reason="fewer_than_five_training_errors", count=len(errors)))
            return []
        rng.shuffle(errors)
        children = []
        for branch in range(width):
            batch = errors[branch*5:(branch+1)*5] if len(errors) >= 5*width else rng.sample(errors, 5)
            assert len(batch) == 5
            text = (
                "You are improving an instruction for a frozen vision-language model that chooses "
                "which of two street scenes appears safer. Human labels reflect subjective perceived "
                "safety and may be noisy. Analyze the following five training mistakes using the "
                "actual images, labels, predictions and probabilities. Identify recurring visual "
                "reasoning failures and propose generalizable corrections. Do not infer unobserved "
                "crime rates or demographic traits; do not memorize individual images or A/B labels. "
                "Write a concise error analysis, not a replacement prompt yet.\nCURRENT PROMPT:\n" + node.prompt)
            reflection = optimizer.generate(text, errors=batch, call_type="reflection", parent_id=node.id, branch=branch)
            history = "\n\n".join(f"Depth {n.depth}: {n.prompt}" for n in path)
            rewrite = (
                "Revise the current streetscape safety instruction using the error analysis. "
                "Only the instruction changes: the target always receives Image A, Image B, then "
                "the instruction, and its first response token is scored as A versus B. "
                "Produce ONE generalizable prompt of 20 to 250 words. Do not include examples, "
                "training labels, filenames, cities, or instructions to explain/reason before answering. "
                "Return only <PROMPT>your instruction</PROMPT>. The instruction must end EXACTLY with:\n" + ANSWER +
                "\n\nPROMPT TRAJECTORY:\n" + history + "\n\nERROR ANALYSIS:\n" + reflection)
            request = rewrite
            for attempt in range(4):
                raw = optimizer.generate(
                    request, call_type="rewrite",
                    parent_id=node.id, branch=branch)
                try:
                    prompt = parse_prompt(raw)
                    break
                except ValueError as exc:
                    blocks = re.findall(r"<PROMPT>(.*?)</PROMPT>", raw, flags=re.S)
                    words = len(blocks[0].split()) if len(blocks) == 1 else None
                    write_json(
                        out / "format_retries" /
                        f"node_{node.id}_branch_{branch}_attempt_{attempt}.json",
                        dict(parent_id=node.id, branch=branch, attempt=attempt,
                             error=str(exc), word_count=words, response=raw))
                    if attempt == 3:
                        write_json(
                            out / "rejected_candidates" /
                            f"node_{node.id}_branch_{branch}.json",
                            dict(parent_id=node.id, branch=branch,
                                 reason=str(exc), response=raw,
                                 attempts=4))
                        print(
                            f"SKIP INVALID node={node.id} branch={branch+1}: "
                            "initial attempt and 3 repairs failed", flush=True)
                        prompt = None
                        break
                    print(
                        f"FORMAT RETRY node={node.id} branch={branch+1} "
                        f"retry={attempt+1}/3 words={words}: {exc}", flush=True)
                    request = (
                        rewrite
                        + "\n\nYour previous response failed format validation: "
                        + str(exc)
                        + f"\nDetected word count: {words}."
                        + "\nRepair the previous candidate while preserving its main intent. "
                        "Aim for 150-200 words, including the fixed final sentence. "
                        "Return exactly one <PROMPT>...</PROMPT> block, "
                        "with no special chat tokens or text outside the block. "
                        "End the instruction exactly with:\n" + ANSWER
                        + "\n\nPREVIOUS RESPONSE:\n" + raw)
            if prompt is None:
                continue
            score = target.reward(reward, prompt)
            children.append(dict(prompt=prompt, reward=score, reflection=reflection,
                                 error_ids=[r["pair_id"] for r in batch]))
            print(f"Expand node={node.id} depth={node.depth} branch={branch+1}/{width} reward={score:.4f}", flush=True)
        return children

    def checkpoint(state):
        write_json(out / "tree.json", state)
        write_json(out / "costs.json", cost_summary(target, optimizer))

    agent = MCTS(baseline, target.reward(reward, baseline), expand, seed=args.seed,
                 iterations=args.iterations, width=3, depth=args.depth, exploration=2.5)
    try:
        state = agent.run(checkpoint)
    except Exception:
        checkpoint(agent.state())
        raise
    costs = cost_summary(target, optimizer)
    costs["search_wall_seconds_excluding_load"] = time.perf_counter() - start
    costs["reserved_gpu_hours_excluding_load"] = costs["search_wall_seconds_excluding_load"] * len(set([target.gpu] + optimizer.devices)) / 3600
    write_json(out / "costs.json", costs)
    write_json(out / "search_complete.json", dict(nodes=len(state["nodes"]), iterations=len(state["paths"]), test_used=False))
    print(f"SEARCH COMPLETE: {out}. Run select-val next; no validation/test data used.", flush=True)


def select_val(args):
    scoring, baseline, torch = deps()
    search_dir, out = Path(args.search_dir), Path(args.out)
    if not (search_dir / "search_complete.json").exists():
        raise ValueError("Search is incomplete; cannot select a final candidate")
    manifest = json.loads((search_dir / "manifest.json").read_text())
    if manifest["scoring_sha256"] != sha(inspect.getfile(scoring)):
        raise ValueError("Frozen scoring.py changed since search")
    if Path(args.target_model).resolve() != Path(manifest["args"]["target_model"]).resolve():
        raise ValueError("Use the same target model as search")
    if sha(Path(args.target_model) / "config.json") != manifest["target_config_sha256"]:
        raise ValueError("Target model configuration changed")
    val_path = Path(args.data) / "val.jsonl"
    val = scoring.load_rows(str(val_path), image_dir=args.images, drop_swaps=True)
    if len(val) != 644:
        raise ValueError(f"Expected frozen val of 644 pairs, found {len(val)}")
    train_ids = set(manifest["reward_pair_ids"] + manifest["error_pool_pair_ids"])
    if train_ids & {r["pair_id"] for r in val}:
        raise ValueError("Validation overlaps training pair IDs")
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "manifest.json", dict(metadata(args, scoring), val_sha256=sha(val_path),
                                           search_manifest_sha256=sha(search_dir / "manifest.json")))
    target = Target(args.target_model, args.target_gpu, args.batch_size, out)
    nodes = json.loads((search_dir / "tree.json").read_text())["nodes"]
    unique = {}
    for node in nodes:
        unique.setdefault(node["prompt"], node)
    results = []
    for index, node in enumerate(unique.values()):
        print(f"VALIDATION candidate {index+1}/{len(unique)} node={node['id']}", flush=True)
        p, ps = target.score(val, node["prompt"], "validation")
        m, predictions = scoring.metrics(val, p, ps)
        folder = out / f"node_{node['id']:04d}"
        folder.mkdir()
        scoring.write_predictions(predictions, str(folder / "predictions.csv"))
        write_json(folder / "metrics.json", dict(m, prompt=node["prompt"], data=str(val_path), model=args.target_model))
        results.append(dict(node_id=node["id"], **m, prompt=node["prompt"]))
        write_json(out / "validation_progress.json", results)
    ranked = sorted(results, key=lambda r: (-r["accuracy"], -r["swap_consistency"], r["node_id"] != 0, r["node_id"]))
    fields = ["node_id", "n", "accuracy", "swap_consistency", "pred_A_rate"]
    with (out / "leaderboard.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fields, extrasaction="ignore")
        writer.writeheader(); writer.writerows(ranked)
    best = ranked[0]
    base = next(r for r in results if r["node_id"] == 0)
    (out / "optimized.txt").write_text(best["prompt"] + "\n", encoding="utf-8")
    write_json(out / "selection.json", dict(best, baseline_accuracy=base["accuracy"],
        gain_percentage_points=100*(best["accuracy"]-base["accuracy"]), test_used=False,
        note="Validation-selected; does not establish test improvement. Do not feed val errors to optimizer."))
    write_json(out / "costs.json", cost_summary(target))
    print("VALIDATION SELECTION COMPLETE\n" + json.dumps(best, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("search", "select-val"):
        p = sub.add_parser(command)
        p.add_argument("--data", default="/home/hkim3362/ICE/data_pp2")
        p.add_argument("--images", default="/home/hkim3362/ICE/place-pulse-2.0/images")
        p.add_argument("--target-model", default="/media/remap/hkim3362/ICE/models/Qwen3-VL-8B-Instruct")
        p.add_argument("--target-gpu", type=int, default=0)
        p.add_argument("--batch-size", type=int, default=8)
        p.add_argument("--out", required=True)
        if command == "search":
            p.add_argument("--optimizer-model", required=True)
            p.add_argument("--optimizer-gpus", default="1,2,3")
            p.add_argument("--optimizer-memory", default="40GiB", help="Weight allocation per optimizer GPU; leave room for activations")
            p.add_argument("--seed", type=int, default=1)
            p.add_argument("--split-seed", type=int, default=42)
            p.add_argument("--iterations", type=int, default=10)
            p.add_argument("--depth", type=int, default=5)
            p.add_argument("--max-new-tokens", type=int, default=1024)
        else:
            p.add_argument("--search-dir", required=True)
    args = parser.parse_args()
    if args.batch_size < 1 or args.target_gpu < 0:
        parser.error("Invalid batch size or GPU index")
    for path in [args.target_model] + ([args.optimizer_model] if args.command == "search" else []):
        if not (Path(path) / "config.json").is_file():
            parser.error(f"Local model directory not found: {path}")
    if Path(args.out).exists():
        parser.error("Output already exists; use a new --out. Automatic resume is not implemented.")
    if args.command == "search":
        if args.iterations < 1 or args.depth < 1 or args.max_new_tokens < 1:
            parser.error("iterations, depth and max-new-tokens must be positive")
        search(args)
    else:
        select_val(args)


if __name__ == "__main__":
    main()
