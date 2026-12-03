"""Verify archived prediction evidence and recompute statistics without models or images."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]
NAMES = ("baseline", "pa32_s1", "pa32_s2", "pa32_s3", "pa8_s1", "pa8_s2")
TEST_HASH = "ee065125f5b476f431347e7e24a8b12e86342cdd7e15829a971fbfd18c8144a2"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_predictions(path):
    with Path(path).open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    ids = [r["pair_id"] for r in rows]
    require(len(ids) == len(set(ids)), f"Duplicate pair_id: {path}")
    require(bool(rows), f"Empty predictions: {path}")
    for row in rows:
        require(row["label"] in ("A", "B"), "Invalid reference label")
        require(row["pred"] in ("A", "B") and row["pred_swapped"] in ("A", "B"), "Invalid prediction")
        require(int(row["correct"]) == int(row["label"] == row["pred"]), "Incorrect correctness flag")
        require(int(row["consistent"]) == int(row["pred"] != row["pred_swapped"]), "Incorrect consistency flag")
    return rows


def check_split(path):
    with Path(path).open(encoding="utf-8") as f:
        ids = [json.loads(line)["pair_id"] for line in f if line.strip()]
    require(len(ids) == len(set(ids)) == 5603, "Expected 5603 unique test records")
    actual = hashlib.sha256(("\n".join(ids) + "\n").encode()).hexdigest()
    require(actual == TEST_HASH, "Frozen test ID hash mismatch")
    return ids


def verify(results, frozen, scipy_stats=False):
    from ppsafety.compare import mcnemar_exact
    manifest = json.loads((frozen / "manifest.json").read_text())
    for name, entry in manifest["prompts"].items():
        require(digest(frozen / f"{name}.txt") == entry["sha256"], f"Prompt hash mismatch: {name}")
    require((frozen / "baseline.txt").read_bytes() == (frozen / "pa8_s3.txt").read_bytes(),
            "Cannot reuse baseline for pa8_s3: prompts differ")
    tables, summary, comparisons = {}, [], {}
    for name in NAMES:
        rows = read_predictions(results / name / "predictions.csv")
        ids = [r["pair_id"] for r in rows]
        require(len(rows) == 5603, f"Wrong record count: {name}")
        require(hashlib.sha256(("\n".join(ids) + "\n").encode()).hexdigest() == TEST_HASH,
                f"Test ID hash mismatch: {name}")
        labels = {r["pair_id"]: r["label"] for r in rows}
        if tables:
            require(labels == {r["pair_id"]: r["label"] for r in tables["baseline"]}, "Label mismatch")
        tables[name] = rows
        metrics = json.loads((results / name / "metrics.json").read_text())
        require(metrics["n"] == 5603, "Metrics count mismatch")
        require(metrics["adapter"] is None, "Unexpected adapter in prompt track")
        require(metrics["prompt"].strip() == (frozen / f"{name}.txt").read_text().strip(), "Scored prompt mismatch")
        computed = {
            "accuracy": sum(int(r["correct"]) for r in rows) / len(rows),
            "swap_consistency": sum(int(r["consistent"]) for r in rows) / len(rows),
            "pred_A_rate": sum(r["pred"] == "A" for r in rows) / len(rows),
        }
        for key, value in computed.items():
            require(math.isclose(value, metrics[key], abs_tol=1e-12), f"Metric mismatch: {name}/{key}")
        summary.append(dict(configuration=name, n=len(rows), **computed))
    summary.append(dict(summary[0], configuration="pa8_s3", source="baseline"))
    for row in summary:
        row["gain_pp"] = 100 * (row["accuracy"] - summary[0]["accuracy"])
    if scipy_stats:
        from scipy.stats import t as student_t
    for name in NAMES[1:]:
        a = {r["pair_id"]: int(r["correct"]) for r in tables["baseline"]}
        b = {r["pair_id"]: int(r["correct"]) for r in tables[name]}
        d = [b[i] - a[i] for i in sorted(a)]
        only_t, only_b = d.count(1), d.count(-1)
        mean, variance = statistics.mean(d), statistics.variance(d)
        t = mean / math.sqrt(variance / len(d)) if variance else None
        p = float(2 * student_t.sf(abs(t), len(d)-1)) if scipy_stats and t is not None else None
        item = dict(n_pairs=len(d), diff_pp=100*mean,
                    discordant_treatment_only_right=only_t, discordant_baseline_only_right=only_b,
                    mcnemar_exact_p=mcnemar_exact(only_t, only_b), paired_t=t,
                    paired_t_p_student=p, meets_preregistered_rule=(100*mean >= 2 and p < .05) if p is not None else None)
        archived = results / "comparisons" / f"{name}.txt"
        if archived.exists():
            old = json.loads(archived.read_text())
            for key in ("n_pairs", "discordant_treatment_only_right", "discordant_baseline_only_right"):
                require(item[key] == old[key], f"Comparison evidence mismatch: {name}/{key}")
            require(math.isclose(item["diff_pp"], old["diff_pp"], abs_tol=1e-10), "Difference mismatch")
            item["archived_bootstrap_95ci_pp"] = old["diff_pp_95ci_bootstrap"]
            item["bootstrap_note"] = "Archived 10000-resample seed-0 CI; not recomputed by this verifier"
        comparisons[name] = item
    groups = {}
    by_name = {r["configuration"]: r for r in summary}
    for group in ("pa32", "pa8"):
        vals = [100*by_name[f"{group}_s{i}"]["accuracy"] for i in (1,2,3)]
        groups[group] = dict(mean_accuracy_pct=statistics.mean(vals), sample_sd_pp=statistics.stdev(vals))
    return dict(summary=summary, groups=groups, comparisons=comparisons)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, default=ROOT/"results/final_test")
    ap.add_argument("--frozen", type=Path, default=ROOT/"results/prompt_opt/frozen_test_prompts")
    ap.add_argument("--scipy", action="store_true", help="Recompute Student-t p-values (requires scipy)")
    ap.add_argument("--out", type=Path, help="Optional NEW output directory; never overwrite archived evidence")
    args = ap.parse_args()
    for rel, expected in json.loads((ROOT/"repro/frozen_sources.json").read_text()).items():
        require(digest(ROOT/rel) == expected, f"Frozen source changed: {rel}")
    report = verify(args.results, args.frozen, args.scipy)
    print("PASS: frozen sources/prompts and 5603 unique test IDs, labels, flags, metrics, and comparison counts.")
    print(f"{'Configuration':15} {'Acc%':>8} {'Gain pp':>9} {'Swap%':>8} {'A-rate%':>9}")
    for r in report["summary"]:
        print(f"{r['configuration']:15} {100*r['accuracy']:8.3f} {r['gain_pp']:+9.3f} "
              f"{100*r['swap_consistency']:8.3f} {100*r['pred_A_rate']:9.3f}")
    print(json.dumps(report["groups"], indent=2))
    if args.scipy:
        for name, r in report["comparisons"].items():
            print(f"{name}: Student-t p={r['paired_t_p_student']:.8f}; meets_rule={r['meets_preregistered_rule']}")
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
        (args.out/"verified_results.json").write_text(json.dumps(report, indent=2)+"\n")
    return report


if __name__ == "__main__":
    main()
