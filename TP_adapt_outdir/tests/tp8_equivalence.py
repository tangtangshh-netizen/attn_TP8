"""TP8 global-shard equivalence verification for mixed_quant_sparse_flash_mla.

Runs a 64-head full case, then 8 shards of 8-head (each computing only its
local 8 Q heads), concatenates the 8 shards, and verifies:
  (1) concatenated 8-head output == 64-head full output  (shard equivalence)
  (2) each shard matches its per-shard CPU golden         (correctness)
  (3) empty rows are exact zero
  (4) LSE (if requested) matches
Uses fixed seed -> make_inputs is deterministic, so the 64-head run and the 8
shard runs see identical inputs.

Usage (inside shh_tilelang_adapt):
  export PYTHONPATH=/home/s00910136/tilelang_adapt/TP_adapt_outdir/tests
  python3 tp8_equivalence.py --device npu:0
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, "/home/s00910136/tilelang_adapt/TP_adapt_outdir/tests")
sys.path.insert(
    0,
    "/home/s00910136/tilelang_adapt/ops-transformer/"
    "experimental/attention/mixed_quant_sparse_flash_mla_dsl/tests",
)
os.environ.setdefault("ASCEND_RT_VISIBLE_DEVICES", "0")

import torch  # noqa: E402

import test_constants as C  # noqa: E402
from tp8_harness import run_case, bf16_pass, build_inputs  # noqa: E402


SMALL = dict(S1=2, S2=4096, S2C=1024, K1=128, K2=512, B=1, seed=7)
# Empirically forces FD on the deployed metadata (fdUsedVecNum=44).
FD_SHAPE = dict(S1=32, S2=4096, S2C=1024, K1=128, K2=512, B=1, seed=7)

CASES = [
    ("ORI_SPARSE", SMALL, "small"),
    ("CMP_SPARSE", SMALL, "small"),
    ("ORI_CMP_SPARSE", SMALL, "small"),
    ("ORI_CMP_SPARSE", FD_SHAPE, "fd"),
]


def _reshape(out_flat, n1):
    t1 = out_flat.shape[0] // n1
    return out_flat.reshape(t1, n1, C.D)


def check_case(mode, params, tag, device, return_lse):
    print(f"\n===== case: mode={mode} tag={tag} =====")
    has_ori = mode != "CMP_SPARSE"
    has_cmp = mode != "ORI_SPARSE"

    # 64-head full reference.
    r64 = run_case(mode, 64, shard=None, params=params,
                   return_lse=return_lse, device=device)
    out64 = _reshape(r64["out"], 64)          # [T1, 64, D]
    t1 = out64.shape[0]

    # 8 shards -> concatenate.
    out8 = torch.empty_like(out64)
    per_shard_pass = []
    shard_lses = []
    for k in range(8):
        rk = run_case(mode, 8, shard=k, params=params,
                      return_lse=return_lse, device=device)
        ok = _reshape(rk["out"], 8)            # [T1, 8, D]
        out8[:, k * 8 : k * 8 + 8, :] = ok
        per_shard_pass.append(bf16_pass(rk["out"], rk["golden"]))
        if return_lse:
            shard_lses.append(rk["lse"].reshape(1, t1, 8))

    # (1) shard equivalence: out8 vs out64
    eq_pass = bf16_pass(out8.reshape(-1, C.D), out64.reshape(-1, C.D))
    eq_max = (out8.float() - out64.float()).abs().max().item()

    # (2) per-shard golden pass (already computed)
    min_shard = min(per_shard_pass)

    # (3) empty rows exact zero
    ref, _ = build_inputs(mode, params)
    empty = ref["ori_topk_length"].reshape(-1) == 0 if has_ori else torch.zeros(t1, dtype=torch.bool)
    if has_cmp:
        empty = empty & (ref["cmp_topk_length"].reshape(-1) == 0)
    empty_ok = True
    if bool(empty.any()):
        eo = out8[empty]
        empty_ok = bool(torch.count_nonzero(eo) == 0)

    # (4) LSE equivalence: concat shard LSEs vs 64-head LSE.
    lse_ok = True
    lse_msg = "n/a"
    if return_lse:
        lse64 = r64["lse"].reshape(1, t1, 64)
        lse8 = torch.cat(shard_lses, dim=2)        # [1, T1, 64]
        lse_max = (lse8.float() - lse64.float()).abs().max().item()
        # LSE is fp32 log-sum-exp; require tight match (it drives renormalization).
        lse_ok = bool(lse_max < 1e-2)
        lse_msg = f"lse_max_abs={lse_max:.4g}"

    fd = r64["fd_used"]
    print(
        f"  result: fdUsedVecNum={fd}  "
        f"shard_eq_pass={eq_pass:.3f}%  eq_max_abs={eq_max:.4g}  "
        f"min_shard_golden_pass={min_shard:.3f}%  empty_zero={empty_ok}  {lse_msg}"
    )
    ok = (eq_pass >= 99.5) and (min_shard >= 99.5) and empty_ok and (eq_max < 1.0) and lse_ok
    print(f"  {'PASS' if ok else 'FAIL'}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="npu:0")
    ap.add_argument("--no-lse", action="store_true")
    args = ap.parse_args()
    torch.npu.set_device(args.device)

    results = []
    run_cases = []
    for mode, params, tag in CASES:
        if mode == "CMP_SPARSE":
            print(f"\n===== case: mode={mode} tag={tag} =====")
            print("  SKIPPED: CMP_SPARSE (cmp-only) unsupported by deployed DS41: "
                  "ori_kv required; skipped")
            continue
        run_cases.append((mode, params, tag))
        results.append(check_case(mode, params, tag, args.device,
                                  return_lse=not args.no_lse))
    print("\n===== SUMMARY =====")
    for (mode, params, tag), ok in zip(run_cases, results):
        print(f"  {tag:5s} {mode:16s} -> {'PASS' if ok else 'FAIL'}")
    n_pass = sum(results)
    print(f"{n_pass}/{len(results)} cases passed")
    sys.exit(0 if n_pass == len(results) else 1)


if __name__ == "__main__":
    main()
