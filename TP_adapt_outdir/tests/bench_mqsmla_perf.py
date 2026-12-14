"""Performance benchmark for DS41 mqsmla: official 64-head vs TP8 8-head shard.

Measurements follow spec §10.6: metadata, attention op, and combined step are
timed separately with NPU events after warmup. For TP8, run one process/rank
per NPU and aggregate the *maximum* across ranks (the TP-step latency), as the
spec requires. HCCL / output projection are NOT included.

Run through torchrun (8 independent ranks, no process group needed):
  torchrun --nproc_per_node=8 --master_port=... bench_mqsmla_perf.py \
      --tag patched64 --n1 64 --iters 30

Official baseline: prepend profiles/perf/official_site to PYTHONPATH so `ops`
resolves to the pristine package (original __init__ + baseline sources +
shipped _native).

Output: profiles/perf/results/<tag>_n1<n1>_rank<r>.json
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time

HERE = "/home/s00910136/tilelang_adapt/TP_adapt_outdir/tests"
sys.path.insert(0, HERE)

import torch  # noqa: E402

from tp8_harness import build_inputs, _pa_tensor  # noqa: E402
import test_constants as C  # noqa: E402
import ops  # noqa: E402
import ops.mixed_quant_sparse_flash_mla as op  # noqa: E402
import ops.mixed_quant_sparse_flash_mla_metadata as md  # noqa: E402

OUT_DIR = (
    "/home/s00910136/tilelang_adapt/TP_adapt_outdir/profiles/perf/results"
)

# Same KV/sparse topology across all cases; only query shape changes.
BASE = dict(S2=4096, S2C=1024, K1=128, K2=512, seed=7)
CASES = [
    dict(name="b1_s1", B=1, S1=1),
    dict(name="b8_s1", B=8, S1=1),
    dict(name="b16_s6", B=16, S1=6),
    dict(name="fd_b1_s32", B=1, S1=32),
]


def stats(xs):
    xs = sorted(float(x) for x in xs)
    n = len(xs)
    return {
        "n": n,
        "mean_ms": statistics.fmean(xs),
        "median_ms": xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2]),
        "p90_ms": xs[min(n - 1, int(round(0.9 * (n - 1))))],
        "min_ms": xs[0],
        "max_ms": xs[-1],
    }


def time_region(fn, warmup, iters, inner=1):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    samples = []
    for _ in range(iters):
        start = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        start.record()
        for _ in range(inner):
            fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) / inner)
    return stats(samples), samples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--n1", type=int, choices=(8, 64), required=True)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--inner", type=int, default=1,
                    help="calls per event interval; elapsed is divided by inner")
    ap.add_argument("--cases", default="", help="comma-separated case names filter")
    ap.add_argument("--sweep", default="",
                    help="comma-separated S1 values for B=1 latency sweep")
    ap.add_argument("--mode", default="ORI_CMP_SPARSE")
    args = ap.parse_args()

    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    torch.npu.set_device(local_rank)
    device = f"npu:{local_rank}"

    wanted = {s for s in args.cases.split(",") if s}
    cases = [c for c in CASES if not wanted or c["name"] in wanted]
    if args.sweep:
        cases = [
            dict(name=f"s{s1}", B=1, S1=int(s1))
            for s1 in args.sweep.split(",") if s1
        ]

    print(
        f"[perf rank {rank}] ops={ops.__file__} n1={args.n1} "
        f"device={device} iters={args.iters}",
        flush=True,
    )

    result = {
        "tag": args.tag,
        "n1": args.n1,
        "rank": rank,
        "mode": args.mode,
        "ops_file": ops.__file__,
        "cases": {},
    }

    for case in cases:
        params = dict(BASE, B=case["B"], S1=case["S1"])
        ref, pa = build_inputs(args.mode, params)
        has_cmp = args.mode != "ORI_SPARSE"
        has_ori = True

        q = ref["q"]
        sinks = ref["sinks"]
        if args.n1 == 8:
            h0 = rank * 8
            q = q[:, h0 : h0 + 8, :].contiguous()
            sinks = sinks[h0 : h0 + 8].contiguous()
        q_d = q.npu()
        sinks_d = sinks.npu()
        cu_d = ref["cu_seqlens_q"].npu()

        ori_kv = _pa_tensor(pa["ori"], C.KV_ROW_BYTES_ORI).npu()
        cmp_kv = _pa_tensor(pa["cmp"], C.KV_ROW_BYTES_CMP).npu() if has_cmp else None
        t1 = q.shape[0]
        ori_idx = ref["ori_sparse_indices"].reshape(t1, 1, -1).npu()
        cmp_idx = (
            ref["cmp_sparse_indices"].reshape(t1, 1, -1).npu()
            if has_cmp else None
        )
        ori_len = ref["ori_topk_length"].reshape(t1, 1).npu()
        cmp_len = (
            ref["cmp_topk_length"].reshape(t1, 1).npu() if has_cmp else None
        )
        ori_bt = pa["ori"]["block_table"].npu()
        cmp_bt = pa["cmp"]["block_table"].npu() if has_cmp else None
        md_ori = ori_len
        md_cmp = (
            cmp_len if cmp_len is not None
            else torch.zeros((t1, 1), dtype=torch.int32).npu()
        )

        box = {}

        def build_metadata():
            box["meta"] = md.mixed_quant_sparse_flash_mla_metadata(
                md_ori,
                md_cmp,
                cu_seqlens_q=cu_d,
                num_heads_q=args.n1,
                num_heads_kv=1,
                head_dim=C.D,
                quant_mode=1,
                has_cmp_kv=has_cmp,
            )
            return box["meta"]

        build_metadata()
        torch.npu.synchronize()
        fd_used = int(box["meta"][900].item())

        out = torch.empty_like(q_d)
        lse = torch.empty((0,), dtype=torch.float32).npu()

        def call_op(metadata):
            op.mixed_quant_sparse_flash_mla(
                q=q_d,
                ori_kv=ori_kv,
                cmp_kv=cmp_kv,
                ori_sparse_indices=ori_idx,
                cmp_sparse_indices=cmp_idx,
                ori_block_table=ori_bt,
                cmp_block_table=cmp_bt,
                cu_seqlens_q=cu_d,
                ori_topk_length=ori_len,
                cmp_topk_length=cmp_len,
                sinks=sinks_d,
                metadata=metadata,
                quant_mode=1,
                softmax_scale=ref["softmax_scale"],
                return_softmax_lse=False,
                out=out,
                lse=lse,
            )

        # Warm the selected AOT variant before any timed region.
        call_op(box["meta"])
        torch.npu.synchronize()

        meta_stats, _ = time_region(
            build_metadata, args.warmup, args.iters, args.inner
        )
        # metadata timing replaces box["meta"]; use the latest for op timing.
        op_stats, _ = time_region(
            lambda: call_op(box["meta"]), args.warmup, args.iters, args.inner
        )

        def combined():
            m = build_metadata()
            call_op(m)

        comb_stats, _ = time_region(
            combined, args.warmup, args.iters, args.inner
        )

        entry = {
            "B": case["B"],
            "S1": case["S1"],
            "T1": int(t1),
            "fd_used": fd_used,
            "metadata": meta_stats,
            "attention_op": op_stats,
            "combined": comb_stats,
        }
        result["cases"][case["name"]] = entry
        print(
            f"[perf rank {rank}] {case['name']:12s} T={t1:3d} fd={fd_used:2d} "
            f"meta={meta_stats['median_ms']:.3f}ms "
            f"op={op_stats['median_ms']:.3f}ms "
            f"combined={comb_stats['median_ms']:.3f}ms",
            flush=True,
        )

    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(
        OUT_DIR, f"{args.tag}_n1{args.n1}_rank{rank}.json"
    )
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"[perf rank {rank}] wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
