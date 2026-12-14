"""Aggregate per-rank mqsmla perf JSON into official-vs-TP8 comparison."""
from __future__ import annotations

import glob
import json
import os
import statistics

BASE = "/home/s00910136/tilelang_adapt/TP_adapt_outdir/profiles/perf/results"
OUT = "/home/s00910136/tilelang_adapt/TP_adapt_outdir/profiles/perf"

TAGS = {
    "official64": ("official64_n164_rank*.json", 1),
    "patched64": ("patched64_n164_rank*.json", 1),
    "tp8": ("tp8_n18_rank*.json", 8),
}
CASES = ["b1_s1", "b8_s1", "b16_s6", "fd_b1_s32"]


def load(tag, pattern, expected_ranks):
    files = sorted(glob.glob(os.path.join(BASE, pattern)))
    if len(files) != expected_ranks:
        raise SystemExit(f"{tag}: expected {expected_ranks} files, got {len(files)}")
    ranks = [json.load(open(f)) for f in files]
    return ranks


def agg(ranks, case, field, stat="median_ms"):
    vals = [r["cases"][case][field][stat] for r in ranks]
    return {
        "rank_median_ms": vals,
        "max_ms": max(vals),
        "mean_of_ranks_ms": statistics.fmean(vals),
        "min_ms": min(vals),
    }


def main():
    data = {tag: load(tag, pat, n) for tag, (pat, n) in TAGS.items()}
    summary = {"cases": {}}
    for case in CASES:
        row = {"fd_used": data["official64"][0]["cases"][case]["fd_used"]}
        for tag in TAGS:
            row[tag] = {
                field: agg(data[tag], case, field)
                for field in ("metadata", "attention_op", "combined")
            }
        off = row["official64"]["attention_op"]["max_ms"]
        pat = row["patched64"]["attention_op"]["max_ms"]
        tp8 = row["tp8"]["attention_op"]["max_ms"]
        row["ratios"] = {
            "patched64_vs_official": pat / off,
            "tp8_vs_official": tp8 / off,
            "tp8_vs_patched64": tp8 / pat,
        }
        off_c = row["official64"]["combined"]["max_ms"]
        tp8_c = row["tp8"]["combined"]["max_ms"]
        row["ratios"]["tp8_vs_official_combined"] = tp8_c / off_c
        summary["cases"][case] = row

    out_path = os.path.join(OUT, "perf_summary.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(
        f"{'case':12s} {'T':>4s} {'fd':>3s} | "
        f"{'official op':>11s} {'patched op':>10s} {'TP8 op max':>10s} | "
        f"{'tp8/off':>8s} {'pat/off':>8s} | {'off comb':>8s} {'tp8 comb':>8s}"
    )
    for case, row in summary["cases"].items():
        t = data["official64"][0]["cases"][case]["T1"]
        print(
            f"{case:12s} {t:4d} {row['fd_used']:3d} | "
            f"{row['official64']['attention_op']['max_ms']:10.3f}m "
            f"{row['patched64']['attention_op']['max_ms']:9.3f}m "
            f"{row['tp8']['attention_op']['max_ms']:9.3f}m | "
            f"{row['ratios']['tp8_vs_official']:8.3f} "
            f"{row['ratios']['patched64_vs_official']:8.3f} | "
            f"{row['official64']['combined']['max_ms']:7.3f}m "
            f"{row['tp8']['combined']['max_ms']:7.3f}m"
        )
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
