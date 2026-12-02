#!/usr/bin/env python3
"""Reference baseline: logistic regression on frozen CLIP image embeddings (no language model).

For a pair (A, B) the feature is e(A) - e(B), where e is the L2-normalised CLIP image embedding.
The classifier has no intercept, so swapping the images flips the prediction exactly
(P(A | A,B) = 1 - P(A | B,A)): it is order-consistent by construction. C is chosen on val.

  python -m baselines.clip_logreg --data data_pp2 --images DATA/images --out results/baseline_clip

Writes <out>/{val,test}/predictions.csv and metrics.json in the same format as ppsafety.scoring,
so python -m ppsafety.compare works on them.
"""
import argparse
import json
import os
import sys

os.environ.setdefault("USE_TF", "0")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from ppsafety import scoring  # noqa: E402


def embed(paths, model_name, batch, device):
    from transformers import CLIPModel, CLIPProcessor
    model = CLIPModel.from_pretrained(model_name, torch_dtype=torch.float16 if device == "cuda" else torch.float32).to(device).eval()
    proc = CLIPProcessor.from_pretrained(model_name)
    out = {}
    with torch.no_grad():
        for i in range(0, len(paths), batch):
            chunk = paths[i:i + batch]
            ims = [Image.open(p).convert("RGB") for p in chunk]
            x = proc(images=ims, return_tensors="pt")["pixel_values"].to(device, model.dtype)
            e = model.get_image_features(pixel_values=x)
            e = torch.nn.functional.normalize(e.float(), dim=-1).cpu().numpy()
            out.update(zip(chunk, e))
            if (i // batch) % 50 == 0:
                print(f"embedded {min(i + batch, len(paths))}/{len(paths)}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder with train/val/test.jsonl from ppsafety.prepare")
    ap.add_argument("--images", default=None, help="image folder (re-points paths by file name)")
    ap.add_argument("--out", default="results/baseline_clip")
    ap.add_argument("--clip", default="openai/clip-vit-large-patch14")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    from sklearn.linear_model import LogisticRegression

    rows = {s: scoring.load_rows(os.path.join(args.data, f"{s}.jsonl"), args.images, drop_swaps=(s != "train"))
            for s in ("train", "val", "test")}
    paths = sorted({r[k] for rs in rows.values() for r in rs for k in ("image_a", "image_b")})
    print(f"{len(paths)} unique images; train rows {len(rows['train'])} (incl. swaps), val {len(rows['val'])}, test {len(rows['test'])}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    emb = embed(paths, args.clip, args.batch, device)

    X = lambda rs: np.stack([emb[r["image_a"]] - emb[r["image_b"]] for r in rs])  # noqa: E731
    y = lambda rs: np.array([1 if r["label"] == "A" else 0 for r in rs])  # noqa: E731
    Xtr, ytr, Xva, yva = X(rows["train"]), y(rows["train"]), X(rows["val"]), y(rows["val"])
    best = None
    for C in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0):
        clf = LogisticRegression(C=C, fit_intercept=False, max_iter=5000, random_state=args.seed).fit(Xtr, ytr)
        acc = float((clf.predict(Xva) == yva).mean())
        print(f"C={C}: val acc {acc:.4f}")
        if best is None or acc > best[0]:
            best = (acc, C, clf)
    acc_val, C, clf = best
    print(f"chosen C={C} (val acc {acc_val:.4f})")

    for split in ("val", "test"):
        rs = rows[split]
        p = clf.predict_proba(X(rs))[:, 1].tolist()
        ps = [1 - v for v in p]  # swapping A and B negates the feature
        m, per_pair = scoring.metrics(rs, p, ps)
        d = os.path.join(args.out, split)
        scoring.write_predictions(per_pair, os.path.join(d, "predictions.csv"))
        m.update({"model": f"logistic regression on {args.clip} embedding differences", "C": C,
                  "train_rows": len(rows["train"]), "data": os.path.join(args.data, f"{split}.jsonl")})
        json.dump(m, open(os.path.join(d, "metrics.json"), "w"), indent=2)
        print(split, json.dumps(m))


if __name__ == "__main__":
    main()
