#!/usr/bin/env python3
"""Secondary analysis: image-level safety scores from pairwise predictions (Bradley-Terry),
compared with Place Pulse 2.0 scores by Spearman rank correlation.

For each configuration, a Bradley-Terry model is fit to its predicted winners on the test pairs
(L2-regularised logistic regression on +1/-1 image indicators, no intercept). The same fit on the
human labels gives the reference ranking for the same pairs; Place Pulse's own TrueSkill safety
scores (qscores.tsv, fit on all safety votes) give a second, external reference.

  python -m analysis.ranking --pp2 DATA/place-pulse-2.0 \
      --run baseline=results/baseline/test/predictions.csv \
      --run finetuned_s1=results/finetune/ft_s1_test/predictions.csv ... --out results/ranking
"""
import argparse
import csv
import json
import os
import re

import numpy as np
from scipy.sparse import csr_matrix, vstack
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression

ID_RE = re.compile(r"[0-9a-f]{24}")
SAFETY_STUDY_WORD = "safer"


def img_id(path):
    return ID_RE.search(os.path.basename(path.replace("\\", "/"))).group(0)


def bt_scores(pairs, winners, ids, C=1.0):
    """pairs: list of (a, b) image ids; winners: 1 if a won else 0. Returns {id: score}."""
    col = {i: k for k, i in enumerate(ids)}
    rows, cols, vals = [], [], []
    for r, (a, b) in enumerate(pairs):
        rows += [r, r]
        cols += [col[a], col[b]]
        vals += [1.0, -1.0]
    X = csr_matrix((vals, (rows, cols)), shape=(len(pairs), len(ids)))
    y = np.asarray(winners)
    # duplicate with reversed sign so both classes appear and the fit is order-symmetric
    X2 = vstack([X, -X]).tocsr()
    y2 = np.concatenate([y, 1 - y])
    clf = LogisticRegression(C=C, fit_intercept=False, max_iter=5000).fit(X2, y2)
    return dict(zip(ids, clf.coef_[0]))


def load_trueskill(pp2):
    with open(os.path.join(pp2, "studies.tsv"), encoding="utf-8") as f:
        study = next(r["_id"] for r in csv.DictReader(f, delimiter="\t") if SAFETY_STUDY_WORD in r["study_question"].split())
    ts = {}
    with open(os.path.join(pp2, "qscores.tsv"), encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["study_id"] == study:
                ts[r["location_id"]] = float(r["trueskill.score"])
    return ts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pp2", required=True, help="Place Pulse 2.0 folder with studies.tsv and qscores.tsv")
    ap.add_argument("--run", action="append", required=True, help="name=path/to/predictions.csv (test split)")
    ap.add_argument("--min-pairs", type=int, default=3, help="only rank images that appear in at least this many test pairs")
    ap.add_argument("--out", default="results/ranking")
    args = ap.parse_args()

    runs = dict(r.split("=", 1) for r in args.run)
    preds = {}
    for name, path in runs.items():
        with open(path, newline="", encoding="utf-8") as f:
            preds[name] = {r["pair_id"]: r for r in csv.DictReader(f)}
    first = next(iter(preds.values()))
    pids = sorted(first)
    pairs = [(img_id(first[p]["image_a"]), img_id(first[p]["image_b"])) for p in pids]
    ids = sorted({i for ab in pairs for i in ab})
    count = {i: 0 for i in ids}
    for a, b in pairs:
        count[a] += 1
        count[b] += 1
    keep = [i for i in ids if count[i] >= args.min_pairs]

    human = bt_scores(pairs, [1 if first[p]["label"] == "A" else 0 for p in pids], ids)
    ts = load_trueskill(args.pp2)
    keep_ts = [i for i in keep if i in ts]
    res = {"n_test_pairs": len(pids), "n_images": len(ids), f"n_images_with_{args.min_pairs}+_pairs": len(keep),
           "human_bt_vs_trueskill": spearmanr([human[i] for i in keep_ts], [ts[i] for i in keep_ts]).correlation,
           "runs": {}}
    for name, pr in preds.items():
        # predicted winner from the original order; for the fine-tuned seeds, pass each seed as its own run
        s = bt_scores(pairs, [1 if float(pr[p]["p_A"]) >= 0.5 else 0 for p in pids], ids)
        res["runs"][name] = {
            "spearman_vs_human_bt": spearmanr([s[i] for i in keep], [human[i] for i in keep]).correlation,
            "spearman_vs_trueskill": spearmanr([s[i] for i in keep_ts], [ts[i] for i in keep_ts]).correlation,
            "n_images": len(keep), "n_images_with_trueskill": len(keep_ts)}
    os.makedirs(args.out, exist_ok=True)
    json.dump(res, open(os.path.join(args.out, "ranking.json"), "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
