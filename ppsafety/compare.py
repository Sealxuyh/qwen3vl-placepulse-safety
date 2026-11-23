#!/usr/bin/env python3
"""Paired comparison of two runs scored on the same pairs (predictions.csv from ppsafety.scoring).

  python -m ppsafety.compare results/baseline/test/predictions.csv results/finetune/ft_s1_test/predictions.csv

Prints both accuracies, the difference in percentage points with a paired bootstrap 95% CI,
the exact McNemar test (the right test for paired right/wrong outcomes), and the paired t-test
named in the preregistration, so both can be reported.
"""
import argparse
import csv
import json
import math
import random


def load(path):
    with open(path, newline="", encoding="utf-8") as f:
        return {r["pair_id"]: int(r["correct"]) for r in csv.DictReader(f)}


def mcnemar_exact(b, c):
    n, k = b + c, min(b, c)
    if n == 0:
        return 1.0
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def paired_t(d):
    n = len(d)
    mean = sum(d) / n
    var = sum((x - mean) ** 2 for x in d) / (n - 1)
    if var == 0:
        return float("nan"), float("nan")
    t = mean / math.sqrt(var / n)
    # normal approximation to the t distribution (n is in the thousands)
    p = math.erfc(abs(t) / math.sqrt(2))
    return t, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("baseline")
    ap.add_argument("treatment")
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    a, b = load(args.baseline), load(args.treatment)
    ids = sorted(set(a) & set(b))
    if len(ids) != len(a) or len(ids) != len(b):
        print(f"WARNING: runs share {len(ids)} pairs (baseline {len(a)}, treatment {len(b)})")
    x = [a[i] for i in ids]
    y = [b[i] for i in ids]
    d = [yi - xi for xi, yi in zip(x, y)]
    n = len(ids)
    only_t = sum(v == 1 for v in d)   # treatment right, baseline wrong
    only_b = sum(v == -1 for v in d)  # baseline right, treatment wrong

    rng = random.Random(args.seed)
    boots = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(args.boot))
    lo, hi = boots[int(0.025 * args.boot)], boots[int(0.975 * args.boot) - 1]
    t, pt = paired_t(d)

    res = {
        "n_pairs": n,
        "acc_baseline": sum(x) / n,
        "acc_treatment": sum(y) / n,
        "diff_pp": 100 * sum(d) / n,
        "diff_pp_95ci_bootstrap": [100 * lo, 100 * hi],
        "discordant_treatment_only_right": only_t,
        "discordant_baseline_only_right": only_b,
        "mcnemar_exact_p": mcnemar_exact(only_t, only_b),
        "paired_t": t,
        "paired_t_p": pt,
        "meets_preregistered_rule": (100 * sum(d) / n >= 2.0) and pt < 0.05,
    }
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
