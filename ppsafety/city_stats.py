#!/usr/bin/env python3
"""Count Place Pulse 2.0 safety comparisons per city and per region, to pick a study area.

Place Pulse paired images from the whole 56-city pool, so most comparisons mix two cities.
What matters for a study area is how many comparisons have BOTH images inside it, and how
many survive an image-disjoint train/val/test split. This prints exactly that.

  python -m ppsafety.city_stats --votes votes.tsv --images images/ [--region "boston,newyork,chicago,..."]

--votes accepts the raw MIT export votes.tsv (studies.tsv must sit next to it) or the
Dubey votes.csv; the format is detected from the header.
"""
import argparse
import os
from collections import Counter

from ppsafety.prepare import city_from_name, index_images
from ppsafety.votes import iter_votes

# spellings as they appear in the image file names (no spaces), e.g. ..._NewYork.JPG -> "newyork"
NORTH_AMERICA = ["atlanta", "boston", "chicago", "denver", "houston", "losangeles", "minneapolis",
                 "montreal", "newyork", "philadelphia", "portland", "sanfrancisco", "toronto",
                 "washingtondc", "seattle"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--votes", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--category", default="safety")
    ap.add_argument("--region", default=",".join(NORTH_AMERICA), help="comma-separated city names")
    args = ap.parse_args()

    idx = index_images(args.images)
    city = {k: city_from_name(os.path.basename(v)) for k, v in idx.items()}
    region = {c.strip().lower() for c in args.region.split(",") if c.strip()}

    imgs, within, touching = Counter(city.values()), Counter(), Counter()
    total = ties = region_pairs = 0
    for r in iter_votes(args.votes, args.category, idx):
        total += 1
        if r["winner"] not in ("left", "right"):
            ties += 1
            continue
        a, b = city.get(r["left_id"]), city.get(r["right_id"])
        touching[a] += 1
        if b != a:
            touching[b] += 1
        if a == b:
            within[a] += 1
        if a in region and b in region:
            region_pairs += 1

    print(f"{args.category}: {total} votes, {ties} ties ({100 * ties / max(total, 1):.1f}%)\n")
    print(f"{'city':<20}{'images':>8}{'both imgs in city':>19}{'>=1 img in city':>17}")
    for c, n in sorted(imgs.items(), key=lambda x: -within[x[0]]):
        print(f"{str(c):<20}{n:>8}{within[c]:>19}{touching[c]:>17}")
    found = sorted(region & set(imgs))
    print(f"\nregion ({len(found)} cities found: {', '.join(found)}): {region_pairs} non-tie pairs with both images inside")
    print("expected pairs per split for an image-disjoint split (pairs x share^2):")
    for tr, va, te in ((0.7, 0.15, 0.15), (0.6, 0.15, 0.25), (0.5, 0.2, 0.3)):
        print(f"  {tr:.2f}/{va:.2f}/{te:.2f} -> train {int(region_pairs * tr * tr)}, "
              f"val {int(region_pairs * va * va)}, test {int(region_pairs * te * te)}")


if __name__ == "__main__":
    main()
