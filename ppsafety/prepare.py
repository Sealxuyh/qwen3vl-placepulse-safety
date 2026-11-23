#!/usr/bin/env python3
"""Turn Place Pulse 2.0 safety votes into pairwise A/B training files for Qwen3-VL.

Inputs
  --votes      Place Pulse 2.0 votes, in either format (detected from the header):
               - raw MIT export votes.tsv (choice,left,right,study_id,...) with studies.tsv
                 in the same folder; coordinates are read from the image file names
               - Dubey votes.csv
                 (columns: left_id,right_id,winner,left_lat,left_long,right_lat,right_long,category)
  --images     folder with the street-view images. The image id (24 hex chars) is found
               anywhere in the file name, so both "<id>.JPG" and "<lat>_<lon>_<id>_<city>.JPG" work.

Outputs (in --out)
  train.jsonl / val.jsonl / test.jsonl   one pair per line:
      {"pair_id", "image_a", "image_b", "label": "A"|"B", "left_id", "right_id"}
  llamafactory/pp2_safety_{train,val}.json   sharegpt-style files for LLaMA-Factory
  split_summary.json

Splitting
  --split spatial (default): every *image* is assigned to a split by the grid cell
  (--cell-km) its location falls in, and a pair is kept only if both images are in the
  same split. No image or neighbourhood appears in two splits.
  --split random: images are assigned to splits at random (still no image overlap).
  --split city: whole cities are held out (--val-cities / --test-cities); the rest is train.
  --split pair: pairs are assigned at random. Nothing is dropped, but the same image can
  appear in train and test.
  Note: with image-level splits a pair survives only if both images land in the same split,
  so a split with share r keeps about r^2 of its pairs (0.15 -> ~2%). Check split_summary.json
  and widen --ratios or --cell-km if val/test are too small.

The fixed baseline prompt from the preregistration is used verbatim, so the fine-tuned
model is trained and evaluated with exactly the baseline prompt.
"""
import argparse
import json
import math
import os
import random
import re
from collections import Counter

from pp_votes import iter_votes

BASELINE_PROMPT = (
    "You are evaluating perceived streetscape safety. You will be shown two street view "
    "images, Image A and Image B. Based only on the visible streetscape environment, "
    "determine which location appears safer. Return only 'A' if Image A appears safer "
    "or 'B' if Image B appears safer."
)

ID_RE = re.compile(r"[0-9a-f]{24}", re.IGNORECASE)


def city_from_name(fname):
    """'<lat>_<lon>_<id>_<City Name>.JPG' -> 'city name' (None if the file name has no city)."""
    m = ID_RE.search(fname)
    if not m:
        return None
    rest = os.path.splitext(fname[m.end():])[0].strip("_ ")
    return rest.replace("_", " ").lower() or None


def index_images(root):
    index = {}
    for dirpath, _, files in os.walk(root):
        for f in files:
            if not f.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            m = ID_RE.search(f)
            key = m.group(0).lower() if m else os.path.splitext(f)[0].lower()
            index[key] = os.path.abspath(os.path.join(dirpath, f))
    return index


def cell_of(lat, lon, cell_km):
    dlat = cell_km / 111.0
    dlon = cell_km / (111.0 * max(math.cos(math.radians(lat)), 1e-3))
    return (math.floor(lat / dlat), math.floor(lon / dlon))


def to_llamafactory(rows):
    out = []
    for r in rows:
        out.append({
            "messages": [
                {"role": "user", "content": f"Image A: <image>\nImage B: <image>\n{BASELINE_PROMPT}"},
                {"role": "assistant", "content": r["label"]},
            ],
            "images": [r["image_a"], r["image_b"]],
        })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--votes", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--category", default="safety")
    ap.add_argument("--bbox", default=None,
                    help="min_lat,min_lon,max_lat,max_lon to keep one city/region (both images must be inside)")
    ap.add_argument("--cities", default=None,
                    help="comma-separated city names (from image file names); keep pairs whose BOTH images are in them")
    ap.add_argument("--split", choices=["spatial", "random", "pair", "city"], default="spatial")
    ap.add_argument("--val-cities", default="", help="for --split city")
    ap.add_argument("--test-cities", default="", help="for --split city")
    ap.add_argument("--cell-km", type=float, default=1.0)
    ap.add_argument("--ratios", default="0.7,0.15,0.15", help="train,val,test")
    ap.add_argument("--swap-augment", action="store_true", default=True,
                    help="add the A/B-swapped copy of every TRAIN pair (balances labels, fights position bias)")
    ap.add_argument("--no-swap-augment", dest="swap_augment", action="store_false")
    ap.add_argument("--max-pairs", type=int, default=None, help="cap pairs per split (quick tests)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    ratios = [float(x) for x in args.ratios.split(",")]
    bbox = [float(x) for x in args.bbox.split(",")] if args.bbox else None
    img_index = index_images(args.images)
    print(f"indexed {len(img_index)} images")
    city = {k: city_from_name(os.path.basename(v)) for k, v in img_index.items()}
    norm = lambda s: {c.strip().lower() for c in s.split(",") if c.strip()}
    keep_cities = norm(args.cities) if args.cities else None

    pairs, loc = [], {}
    stats = Counter()
    for r in iter_votes(args.votes, args.category, img_index):
        stats["votes_in_category"] += 1
        w = r["winner"]
        if w not in ("left", "right"):
            stats["dropped_ties"] += 1
            continue
        lid, rid = r["left_id"], r["right_id"]
        if lid not in img_index or rid not in img_index:
            stats["dropped_missing_image"] += 1
            continue
        llat, llon, rlat, rlon = r["llat"], r["llon"], r["rlat"], r["rlon"]
        if None in (llat, llon, rlat, rlon):
            stats["dropped_no_coordinates"] += 1
            continue
        if bbox and not all(bbox[0] <= la <= bbox[2] and bbox[1] <= lo <= bbox[3]
                            for la, lo in ((llat, llon), (rlat, rlon))):
            stats["dropped_outside_bbox"] += 1
            continue
        if keep_cities and not (city[lid] in keep_cities and city[rid] in keep_cities):
            stats["dropped_outside_cities"] += 1
            continue
        loc[lid], loc[rid] = (llat, llon), (rlat, rlon)
        pairs.append((lid, rid, "A" if w == "left" else "B"))

    # assign every image (or every grid cell) to a split
    names = ["train", "val", "test"]
    if args.split == "pair":
        units = list(range(len(pairs)))
        unit_of = None
    elif args.split == "spatial":
        units = sorted({cell_of(*loc[i], args.cell_km) for i in loc})
        unit_of = {i: cell_of(*loc[i], args.cell_km) for i in loc}
    elif args.split == "city":
        units = sorted({city[i] for i in loc}, key=str)
        unit_of = {i: city[i] for i in loc}
    else:
        units = sorted(loc)
        unit_of = {i: i for i in loc}
    rng.shuffle(units)
    cut1 = int(len(units) * ratios[0])
    cut2 = cut1 + int(len(units) * ratios[1])
    split_of_unit = {u: ("train" if k < cut1 else "val" if k < cut2 else "test") for k, u in enumerate(units)}
    if args.split == "city":
        val_c, test_c = norm(args.val_cities), norm(args.test_cities)
        split_of_unit = {u: ("test" if u in test_c else "val" if u in val_c else "train") for u in units}

    buckets = {n: [] for n in names}
    for k, (lid, rid, lab) in enumerate(pairs):
        if unit_of is None:
            s1 = s2 = split_of_unit[k]
        else:
            s1, s2 = split_of_unit[unit_of[lid]], split_of_unit[unit_of[rid]]
        if s1 != s2:
            stats["dropped_cross_split"] += 1
            continue
        buckets[s1].append({"pair_id": f"{lid}_{rid}_{k}", "image_a": img_index[lid], "image_b": img_index[rid],
                            "label": lab, "left_id": lid, "right_id": rid})

    os.makedirs(os.path.join(args.out, "llamafactory"), exist_ok=True)
    summary = {"args": vars(args), "stats": dict(stats)}
    for n in names:
        rows = buckets[n]
        rng.shuffle(rows)
        if args.max_pairs:
            rows = rows[: args.max_pairs]
        if n == "train" and args.swap_augment:
            rows = rows + [dict(r, image_a=r["image_b"], image_b=r["image_a"],
                                label="B" if r["label"] == "A" else "A",
                                pair_id=r["pair_id"] + "_swap") for r in rows]
            rng.shuffle(rows)
        with open(os.path.join(args.out, f"{n}.jsonl"), "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        if n in ("train", "val"):
            with open(os.path.join(args.out, "llamafactory", f"pp2_safety_{n}.json"), "w") as f:
                json.dump(to_llamafactory(rows), f)
        summary[n] = {"pairs": len(rows), "label_A_share": round(sum(r["label"] == "A" for r in rows) / max(len(rows), 1), 3)}

    if stats["dropped_cross_split"] > 0.5 * len(pairs):
        print(f"WARNING: {stats['dropped_cross_split']} of {len(pairs)} pairs crossed splits and were dropped")
    with open(os.path.join(args.out, "split_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
