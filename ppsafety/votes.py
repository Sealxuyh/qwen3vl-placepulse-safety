"""Read Place Pulse 2.0 votes from either of the two published formats.

  * Raw MIT export: votes.tsv (tab-separated; _id, choice, left, right, study_id, ...)
    with studies.tsv in the same folder (maps study_id -> study_question).
    Coordinates come from the image file names ("<lat>_<lon>_<id>_<City>.JPG").
  * Dubey et al. votes.csv: left_id, right_id, winner, left_lat, left_long,
    right_lat, right_long, category.

iter_votes() yields one dict per vote in the requested category:
  {"left_id", "right_id", "winner" ("left"|"right"|"equal"), "llat", "llon", "rlat", "rlon"}
ids are lowercased; coordinates are None when unknown.
"""
import csv
import os

# --category value -> word that appears in studies.tsv study_question
CATEGORY_WORD = {
    "safety": "safer",
    "lively": "livelier",
    "wealthy": "wealthier",
    "beautiful": "beautiful",
    "boring": "boring",
    "depressing": "depressing",
}


def _coords_from_name(path):
    """'<lat>_<lon>_...' basename -> (lat, lon), or (None, None)."""
    if not path:
        return None, None
    parts = os.path.basename(path).split("_")
    try:
        return float(parts[0]), float(parts[1])
    except (IndexError, ValueError):
        return None, None


def _float_or_none(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _raw_study_ids(votes_path, category):
    word = CATEGORY_WORD.get(category.strip().lower(), category.strip().lower())
    studies_path = os.path.join(os.path.dirname(os.path.abspath(votes_path)), "studies.tsv")
    with open(studies_path, newline="", encoding="utf-8") as f:
        ids = {r["_id"].strip() for r in csv.DictReader(f, delimiter="\t")
               if word in r["study_question"].strip().lower().split()}
    if not ids:
        raise ValueError(f"no study in {studies_path} has '{word}' in its study_question")
    return ids


def iter_votes(votes_path, category, img_index):
    """Yield votes of one category from votes.tsv (raw MIT export) or votes.csv (Dubey)."""
    with open(votes_path, newline="", encoding="utf-8") as f:
        header = f.readline()
    raw = "\t" in header and "study_id" in header

    if raw:
        study_ids = _raw_study_ids(votes_path, category)
        coords = {}

        def coord(i):
            if i not in coords:
                coords[i] = _coords_from_name(img_index.get(i))
            return coords[i]

        with open(votes_path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                if r["study_id"].strip() not in study_ids:
                    continue
                lid, rid = r["left"].strip().lower(), r["right"].strip().lower()
                (llat, llon), (rlat, rlon) = coord(lid), coord(rid)
                yield {"left_id": lid, "right_id": rid, "winner": r["choice"].strip().lower(),
                       "llat": llat, "llon": llon, "rlat": rlat, "rlon": rlon}
    else:
        cat = category.strip().lower()
        with open(votes_path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["category"].strip().lower() != cat:
                    continue
                yield {"left_id": r["left_id"].strip().lower(), "right_id": r["right_id"].strip().lower(),
                       "winner": r["winner"].strip().lower(),
                       "llat": _float_or_none(r.get("left_lat")), "llon": _float_or_none(r.get("left_long")),
                       "rlat": _float_or_none(r.get("right_lat")), "rlon": _float_or_none(r.get("right_long"))}
