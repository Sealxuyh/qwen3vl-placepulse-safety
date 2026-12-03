"""Portable, explicit-path launcher. Prints commands by default; --execute runs them."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

from repro.verify_results import ROOT, check_split, require

RUNS = {
    ("32", 1): ("pa32_s1_casefix", "casefix"),
    ("32", 2): ("pa32_s2", "casefix"),
    ("32", 3): ("pa32_s3", "casefix"),
    ("8", 1): ("pa8_s1", "casefix"),
    ("8", 2): ("pa8_s2_retry", "retry"),
    ("8", 3): ("pa8_s3_skipinvalid", "skipinvalid"),
}


def runner_path(policy):
    return ROOT/("prompt_opt/promptagent_safety/run_promptagent.py" if policy == "skipinvalid"
                 else f"repro/runner_versions/{policy}.py")


def build_commands(args):
    base = ["--data", str(args.data), "--images", str(args.images),
            "--target-model", str(args.target_model), "--target-gpu", "0", "--batch-size", "8"]
    env = dict(os.environ)
    env["HF_HUB_OFFLINE"] = env["TRANSFORMERS_OFFLINE"] = "1"
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT), str(ROOT/"prompt_opt/promptagent_safety"), env.get("PYTHONPATH", "")])
    env["CUDA_VISIBLE_DEVICES"] = args.gpus
    commands = []
    if args.stage in ("search", "select-val"):
        require(args.optimizer is not None and args.seed is not None, "search/select-val require --optimizer and --seed")
        name, policy = RUNS[(args.optimizer, args.seed)]
        archived = json.loads((ROOT/"results/prompt_opt"/name/"manifest.json").read_text())
        require(hashlib.sha256(runner_path(policy).read_bytes()).hexdigest() == archived["runner_sha256"],
                "Historical runner does not match recorded source hash")
        prefix = [sys.executable, str(runner_path(policy)), args.stage] + base
        if args.stage == "search":
            opt = args.target_model if args.optimizer == "8" else args.optimizer_model
            require(opt is not None, "32B search requires --optimizer-model")
            if args.optimizer == "32":
                require(len(args.gpus.split(',')) == 3, "32B layout requires three visible GPUs: target + two optimizer GPUs")
            output = args.out/name
            require(not output.exists(), f"Output exists: {output}")
            commands.append(prefix + ["--optimizer-model", str(opt), "--optimizer-gpus", "0" if args.optimizer == "8" else "1,2",
                "--optimizer-memory", "40GiB", "--seed", str(args.seed), "--split-seed", "42",
                "--iterations", "10", "--depth", "5", "--max-new-tokens", "1024", "--out", str(output)])
        else:
            search_dir = args.out/name
            require((search_dir/"search_complete.json").is_file(), f"Search incomplete: {search_dir}")
            require(not (args.out/(name+'_val')).exists(), "Validation output already exists")
            commands.append(prefix + ["--search-dir", str(search_dir), "--out", str(args.out/(name+'_val'))])
    else:
        check_split(args.data/"test.jsonl")
        frozen = args.frozen
        manifest = json.loads((frozen/"manifest.json").read_text())
        names = ["baseline", "pa32_s1", "pa32_s2", "pa32_s3", "pa8_s1", "pa8_s2"]
        for name in names + ["pa8_s3"]:
            require(hashlib.sha256((frozen/f'{name}.txt').read_bytes()).hexdigest() == manifest["prompts"][name]["sha256"],
                    f"Frozen prompt modified: {name}")
        require((frozen/'pa8_s3.txt').read_bytes() == (frozen/'baseline.txt').read_bytes(), "Invalid baseline alias")
        for name in names:
            output = args.out/name
            require(not output.exists(), f"Output already exists: {output}; choose a new run directory")
            commands.append([sys.executable, "-m", "ppsafety.scoring", "--data", str(args.data/'test.jsonl'),
                "--images", str(args.images), "--model", str(args.target_model), "--batch-size", "8",
                "--prompt-file", str(frozen/f'{name}.txt'), "--out", str(output)])
    return commands, env


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=["search", "select-val", "test"])
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--target-model", type=Path, required=True)
    ap.add_argument("--optimizer-model", type=Path)
    ap.add_argument("--optimizer", choices=["8", "32"])
    ap.add_argument("--seed", type=int, choices=[1,2,3])
    ap.add_argument("--gpus", default="0", help="Physical CUDA_VISIBLE_DEVICES list")
    ap.add_argument("--out", type=Path, required=True, help="NEW experiment output root")
    ap.add_argument("--frozen", type=Path, default=ROOT/"results/prompt_opt/frozen_test_prompts")
    ap.add_argument("--execute", action="store_true")
    args = ap.parse_args()
    for name in ('data','images','target_model','optimizer_model','out','frozen'):
        value = getattr(args, name)
        if value is not None:
            setattr(args,name,value.expanduser().resolve())
    commands, env = build_commands(args)
    print('CUDA_VISIBLE_DEVICES='+env['CUDA_VISIBLE_DEVICES'], flush=True)
    for command in commands:
        print(shlex.join(command), flush=True)
        if args.execute:
            subprocess.run(command, cwd=ROOT, env=env, check=True)
    if not args.execute:
        print("DRY RUN ONLY. Add --execute to run. Historical policies can fail on new generated outputs; no silent policy changes.")


if __name__ == '__main__':
    main()
