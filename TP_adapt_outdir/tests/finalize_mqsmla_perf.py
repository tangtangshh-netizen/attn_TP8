"""Build final official-64 vs TP8-8head performance comparison.

Uses the steady-state (inner-loop) paired A/B rounds, and the 8-rank run's
max-across-ranks for the TP step latency.
"""
from __future__ import annotations

import glob
import json
import os
import statistics

R = "/home/s00910136/tilelang_adapt/TP_adapt_outdir/profiles/perf/results"
OUT = "/home/s00910136/tilelang_adapt/TP_adapt_outdir/profiles/perf"
CASES = ["b1_s1", "b8_s1", "b16_s6", "fd_b1_s32"]
T = {"b1_s1": 1, "b8_s1": 8, "b16_s6": 96, "fd_b1_s32": 32}
FD = {"b1_s1": 0, "b8_s1": 0, "b16_s6": 0, "fd_b1_s32": 44}


def medians(pattern, case, field="attention_op"):
    vals = []
    for f in sorted(glob.glob(os.path.join(R, pattern))):
        d = json.load(open(f))
        vals.append(d["cases"][case][field]["median_ms"])
    return vals


def main():
    rows = {}
    for c in CASES:
        off_runs = medians(f"ab_off64_r*_n164_rank0.json", c)
        tp8_runs = medians(f"ab_tp8_r*_n18_rank0.json", c)
        x8_files = sorted(glob.glob(os.path.join(R, f"tp8_x8_steady_n18_rank*.json")))
        assert len(x8_files) == 8, len(x8_files)
        x8_op = []
        x8_comb = []
        for f in x8_files:
            d = json.load(open(f))
            x8_op.append(d["cases"][c]["attention_op"]["median_ms"])
            x8_comb.append(d["cases"][c]["combined"]["median_ms"])

        off = statistics.fmean(off_runs)
        tp8 = statistics.fmean(tp8_runs)
        x8_max = max(x8_op)
        x8_comb_max = max(x8_comb)
        rows[c] = {
            "T1": T[c],
            "fd_used": FD[c],
            "official64_op_ms_mean_of_rounds": off,
            "official64_op_rounds": off_runs,
            "tp8_single_op_ms_mean_of_rounds": tp8,
            "tp8_single_op_rounds": tp8_runs,
            "tp8_x8_op_rank_medians_ms": x8_op,
            "tp8_x8_op_max_ms": x8_max,
            "tp8_x8_combined_max_ms": x8_comb_max,
            "speedup_single_vs_official": off / tp8,
            "speedup_x8max_vs_official": off / x8_max,
            "reduction_x8max_pct": (1 - x8_max / off) * 100,
        }

    with open(os.path.join(OUT, "perf_final.json"), "w") as f:
        json.dump(rows, f, indent=2)

    print(
        f"{'case':12s} {'T':>3s} {'fd':>3s} | {'off64':>7s} {'tp8_1':>7s} "
        f"{'tp8_x8max':>9s} | {'spd_1':>6s} {'spd_x8':>6s} {'save%':>6s}"
    )
    for c, r in rows.items():
        print(
            f"{c:12s} {r['T1']:3d} {r['fd_used']:3d} | "
            f"{r['official64_op_ms_mean_of_rounds']:7.3f} "
            f"{r['tp8_single_op_ms_mean_of_rounds']:7.3f} "
            f"{r['tp8_x8_op_max_ms']:9.3f} | "
            f"{r['speedup_single_vs_official']:6.3f} "
            f"{r['speedup_x8max_vs_official']:6.3f} "
            f"{r['reduction_x8max_pct']:6.1f}"
        )


if __name__ == "__main__":
    main()
