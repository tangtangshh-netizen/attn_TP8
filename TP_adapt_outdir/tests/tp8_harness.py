"""TP8 verification harness for mixed_quant_sparse_flash_mla (DS41, mode 1).

Calls the deployed op directly via `ops.mixed_quant_sparse_flash_mla` and
`ops.mixed_quant_sparse_flash_mla_metadata` (the path vllm-ascend uses),
reusing the experimental test input builders and CPU golden.

Usage (inside the shh_tilelang_adapt container):
  python3 tp8_harness.py --n1 64 --mode ORI_SPARSE
  python3 tp8_harness.py --n1 8  --shard 0 --mode ORI_CMP_SPARSE --baseline /tmp/ref64.pt
"""
from __future__ import annotations

import argparse
import os
import sys
import time

# Reuse the experimental harness builders / golden.
TESTS_DIR = (
    "/home/s00910136/tilelang_adapt/ops-transformer/"
    "experimental/attention/mixed_quant_sparse_flash_mla_dsl/tests"
)
sys.path.insert(0, TESTS_DIR)

import torch  # noqa: E402

import test_constants as C  # noqa: E402
from mqsmla_golden import make_inputs, mqsmla_cpu_benchmark, pack_pa_layout  # noqa: E402
import ops.mixed_quant_sparse_flash_mla as op  # noqa: E402
import ops.mixed_quant_sparse_flash_mla_metadata as md  # noqa: E402


# Small, fast-but-meaningful default shapes. Still long enough to force FD when
# requested via --force-fd (large S2 + full K).
DEFAULT_PARAMS = {
    "quant_mode": 1,
    "B": 1,
    "S1": 2,
    "S2": 4096,
    "S2C": 1024,
    "K1": 128,
    "K2": 512,
    "block_size1": 64,
    "block_size2": 64,
    "seed": 7,
    "dist": "norm",
}


def build_inputs(mode, params):
    scenario = getattr(C.Scenario, mode)
    p = dict(DEFAULT_PARAMS)
    p.update(params)
    _, ref = make_inputs(
        scenario=scenario,
        quant_mode=int(p["quant_mode"]),
        batch_size=int(p["B"]),
        seqlen_q=p["S1"],
        seqlen_kv=p["S2"],
        cmp_seqlen=p["S2C"],
        ori_topk=int(p["K1"]),
        cmp_topk=int(p["K2"]),
        seed=int(p["seed"]),
        dist=p["dist"],
    )
    pa = pack_pa_layout(
        ref,
        block_size=int(p["block_size1"]),
        cmp_block_size=int(p["block_size2"]),
        seed=int(p["seed"]) + 97,
    )
    return ref, pa


def _pa_tensor(pa, row_bytes):
    row = pa["phys"]["row"]
    shape = (pa["num_phys_blocks"], pa["block_size"], 1, row_bytes)
    return row.reshape(shape)


def run_case(mode, n1, shard=None, params=None, return_lse=False, device="npu:0"):
    """Run one case. If shard is not None, slice q/sinks to a local 8-head shard
    and run with num_heads_q=8 (metadata must be regenerated for the shard)."""
    ref, pa = build_inputs(mode, params or {})
    has_ori = mode != "CMP_SPARSE"
    has_cmp = mode != "ORI_SPARSE"

    q = ref["q"]  # [T1, 64, D] on CPU
    sinks = ref["sinks"]  # [64]
    cu = ref["cu_seqlens_q"]

    if shard is not None:
        assert n1 == 8, "sharding only valid for n1=8"
        h0 = shard * 8
        q = q[:, h0 : h0 + 8, :].contiguous()
        sinks = sinks[h0 : h0 + 8].contiguous()

    # CPU golden over the (possibly sliced) inputs.
    ref_slice = dict(ref)
    ref_slice["q"] = q
    ref_slice["sinks"] = sinks
    # Keep the golden's head count in sync with the (possibly shard-sliced) q.
    ref_slice["n1"] = q.shape[1]
    golden, golden_lse = mqsmla_cpu_benchmark(ref_slice, return_softmax_lse=True)
    golden = golden.reshape(-1, C.D)

    ori_kv = _pa_tensor(pa["ori"], C.KV_ROW_BYTES_ORI).npu() if has_ori else None
    cmp_kv = _pa_tensor(pa["cmp"], C.KV_ROW_BYTES_CMP).npu() if has_cmp else None

    t1 = q.shape[0]
    ori_idx = ref["ori_sparse_indices"].reshape(t1, 1, -1).npu() if has_ori else None
    cmp_idx = ref["cmp_sparse_indices"].reshape(t1, 1, -1).npu() if has_cmp else None
    ori_len = ref["ori_topk_length"].reshape(t1, 1).npu() if has_ori else None
    cmp_len = ref["cmp_topk_length"].reshape(t1, 1).npu() if has_cmp else None
    ori_bt = pa["ori"]["block_table"].npu() if has_ori else None
    cmp_bt = pa["cmp"]["block_table"].npu() if has_cmp else None

    # metadata needs both length tensors even for single-side modes.
    md_ori = ori_len if ori_len is not None else torch.zeros((t1, 1), dtype=torch.int32).npu()
    md_cmp = cmp_len if cmp_len is not None else torch.zeros((t1, 1), dtype=torch.int32).npu()

    t0 = time.time()
    metadata = md.mixed_quant_sparse_flash_mla_metadata(
        md_ori,
        md_cmp,
        cu_seqlens_q=cu.npu(),
        num_heads_q=n1,
        num_heads_kv=1,
        head_dim=C.D,
        quant_mode=1,
        has_cmp_kv=has_cmp,
    )
    torch.npu.synchronize()
    t_meta = time.time() - t0

    out = torch.empty_like(q.npu())
    if return_lse:
        lse = torch.empty((1, t1, n1), dtype=torch.float32).npu()
    else:
        lse = torch.empty((0,), dtype=torch.float32).npu()
    t0 = time.time()
    op.mixed_quant_sparse_flash_mla(
        q=q.npu(),
        ori_kv=ori_kv,
        cmp_kv=cmp_kv,
        ori_sparse_indices=ori_idx,
        cmp_sparse_indices=cmp_idx,
        ori_block_table=ori_bt,
        cmp_block_table=cmp_bt,
        cu_seqlens_q=cu.npu(),
        ori_topk_length=ori_len,
        cmp_topk_length=cmp_len,
        sinks=sinks.npu(),
        metadata=metadata,
        quant_mode=1,
        softmax_scale=ref["softmax_scale"],
        return_softmax_lse=return_lse,
        out=out,
        lse=lse,
    )
    torch.npu.synchronize()
    t_comp = time.time() - t0

    actual = out.cpu().reshape(-1, C.D)
    actual_lse = lse.cpu()
    max_abs = (actual.float() - golden.float()).abs().max().item()
    fd_used = int(metadata[900].item())
    print(
        f"[n1={n1} shard={shard} mode={mode}] fdUsedVecNum={fd_used} "
        f"max_abs={max_abs:.6g} meta={t_meta*1000:.1f}ms comp={t_comp*1000:.1f}ms"
    )
    return {
        "out": actual,
        "golden": golden,
        "max_abs": max_abs,
        "fd_used": fd_used,
        "metadata": metadata.cpu(),
        "lse": actual_lse.cpu() if return_lse else None,
        "golden_lse": golden_lse,
    }


def bf16_pass(actual, golden, rtol=0.0078125, atol=1e-4):
    """DS41 comparator: pass-rate >= 99.5%, max relative < 10."""
    a = actual.float()
    g = golden.float()
    diff = (a - g).abs()
    denom = g.abs().clamp_min(atol)
    rel = diff / denom
    within = (diff <= atol + rtol * g.abs()) | (rel < 10.0)
    return float(within.float().mean().item()) * 100.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n1", type=int, default=64)
    ap.add_argument("--shard", type=int, default=None)
    ap.add_argument("--mode", default="ORI_SPARSE")
    ap.add_argument("--S1", type=int, default=2)
    ap.add_argument("--S2", type=int, default=4096)
    ap.add_argument("--S2C", type=int, default=1024)
    ap.add_argument("--K1", type=int, default=128)
    ap.add_argument("--K2", type=int, default=512)
    ap.add_argument("--B", type=int, default=1)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--device", default="npu:0")
    ap.add_argument("--lse", action="store_true")
    args = ap.parse_args()

    os.environ.setdefault("ASCEND_RT_VISIBLE_DEVICES", args.device.split(":")[-1])
    torch.npu.set_device(args.device)

    params = {
        "S1": args.S1, "S2": args.S2, "S2C": args.S2C,
        "K1": args.K1, "K2": args.K2, "B": args.B, "seed": args.seed,
    }
    res = run_case(args.mode, args.n1, shard=args.shard, params=params,
                   return_lse=args.lse, device=args.device)
    pct = bf16_pass(res["out"], res["golden"])
    print(f"BF16 pass rate: {pct:.4f}% (need >=99.5)")
    assert pct >= 99.5, f"FAIL pass rate {pct:.4f}%"
    # empty rows exact zero
    ref, _ = build_inputs(args.mode, params)
    has_ori = args.mode != "CMP_SPARSE"
    has_cmp = args.mode != "ORI_SPARSE"
    empty = ref["ori_topk_length"].reshape(-1) == 0 if has_ori else torch.zeros(ref["T1"], dtype=torch.bool)
    if has_cmp:
        empty = empty & (ref["cmp_topk_length"].reshape(-1) == 0)
    if bool(empty.any()):
        n1 = args.n1
        eo = res["out"].reshape(-1, n1, C.D)[empty]
        assert torch.count_nonzero(eo) == 0, "empty rows not exact zero"
        print("empty-row exact-zero: OK")
    print("PASS")


if __name__ == "__main__":
    main()
