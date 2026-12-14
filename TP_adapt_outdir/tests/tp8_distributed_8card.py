"""Real 8-rank TP8 shard verification on 8 NPUs (HCCL).

Each torchrun rank owns one NPU and computes one contiguous 8-head shard of the
same deterministic 64-head case.  Inputs (q/sinks/KV/indices/lengths/block
tables) are generated from a fixed seed on every rank; their digests are
all-gathered and compared to prove ranks saw identical logical inputs.  Shard
outputs are all-gathered over HCCL, concatenated in rank order, and compared
with rank 0's 64-head full reference and with each rank's CPU golden.

This is the multi-rank operator-level TP8 test, NOT the five-layer model e2e
from spec §10.5 (that test does not exist yet).

Usage (host or container):
  ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  CANNBOTDSL_NATIVE_BINARY_MODE=require \
  torchrun --nproc_per_node=8 --master_port=29621 \
    tests/tp8_distributed_8card.py
"""
from __future__ import annotations

import hashlib
import os
import sys

HERE = "/home/s00910136/tilelang_adapt/TP_adapt_outdir/tests"
sys.path.insert(0, HERE)
os.environ.setdefault("ASCEND_RT_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7")

import torch  # noqa: E402
import torch_npu  # noqa: F401
import torch.distributed as dist  # noqa: E402

# Importing tp8_harness first inserts the upstream tests dir into sys.path.
from tp8_harness import run_case, bf16_pass, build_inputs  # noqa: E402
import test_constants as C  # noqa: E402

SMALL = dict(S1=2, S2=4096, S2C=1024, K1=128, K2=512, B=1, seed=7)
FD_SHAPE = dict(S1=32, S2=4096, S2C=1024, K1=128, K2=512, B=1, seed=7)

CASES = [
    ("ORI_SPARSE", SMALL, "small"),
    ("ORI_CMP_SPARSE", SMALL, "small"),
    ("ORI_CMP_SPARSE", FD_SHAPE, "fd"),
]

HASH_FIELDS = (
    "ori_sparse_indices",
    "cmp_sparse_indices",
    "ori_topk_length",
    "cmp_topk_length",
    "cu_seqlens_q",
)


def _sha256(t):
    if t is None:
        return bytes(32)
    b = t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(b).digest()


def input_fingerprint(ref, pa, has_ori, has_cmp):
    """Return (224-byte digest vector, int64 shape vector) for cross-rank check."""
    tensors = []
    for name in HASH_FIELDS:
        t = ref.get(name)
        if name.startswith("ori_") and not has_ori:
            t = None
        if name.startswith("cmp_") and not has_cmp:
            t = None
        tensors.append(t)
    tensors.append(pa["ori"]["block_table"] if has_ori else None)
    tensors.append(pa["cmp"]["block_table"] if has_cmp else None)

    digest = b"".join(_sha256(t) for t in tensors)
    shapes = torch.tensor(
        [-1 if t is None else t.numel() for t in tensors], dtype=torch.int64
    )
    return digest, shapes


def main():
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local = int(os.environ.get("LOCAL_RANK", rank))
    assert world == 8, f"this test expects world_size=8, got {world}"

    torch.npu.set_device(local)
    device = f"npu:{local}"
    dist.init_process_group("hccl", rank=rank, world_size=world)

    all_ok = True
    try:
        for mode, params, tag in CASES:
            has_ori = mode != "CMP_SPARSE"
            has_cmp = mode != "ORI_SPARSE"
            print(f"[rank {rank}] === {mode} {tag} start ===", flush=True)

            ref, pa = build_inputs(mode, params)
            digest, shapes = input_fingerprint(ref, pa, has_ori, has_cmp)

            # 1) Cross-rank input identity (indices/lengths/cu/block tables).
            dig_t = torch.tensor(list(digest), dtype=torch.uint8, device=device)
            dig_gather = [torch.zeros_like(dig_t) for _ in range(world)]
            dist.all_gather(dig_gather, dig_t)
            shp_gather = [torch.zeros_like(shapes, device=device) for _ in range(world)]
            dist.all_gather(shp_gather, shapes.to(device))
            inputs_identical = all(
                torch.equal(dig_gather[0], dig_gather[r])
                and torch.equal(shp_gather[0], shp_gather[r])
                for r in range(1, world)
            )

            # 2) Local 8-head shard on this rank's NPU.
            rk = run_case(
                mode, 8, shard=rank, params=params,
                return_lse=False, device=device,
            )
            local_pass = bf16_pass(rk["out"], rk["golden"])

            # 3) rank 0 computes the global 64-head reference.
            ref64_out = None
            if rank == 0:
                r64 = run_case(
                    mode, 64, shard=None, params=params,
                    return_lse=False, device=device,
                )
                ref64_out = r64["out"]

            # 4) HCCL all-gather shard outputs and rebuild [T1, 64, D].
            out_dev = rk["out"].to(device)
            out_gather = [torch.zeros_like(out_dev) for _ in range(world)]
            dist.all_gather(out_gather, out_dev)

            case_flag = torch.zeros(1, dtype=torch.int64, device=device)
            if rank == 0:
                t1 = ref64_out.shape[0] // 64
                shards = [o.cpu().reshape(t1, 8, C.D) for o in out_gather]
                out8 = torch.cat(shards, dim=1)              # [T1, 64, D] CPU
                out64 = ref64_out.reshape(t1, 64, C.D)       # CPU
                eq_pass = bf16_pass(
                    out8.reshape(-1, C.D), out64.reshape(-1, C.D)
                )
                eq_max = (out8.float() - out64.float()).abs().max().item()

                empty = (
                    ref["ori_topk_length"].reshape(-1) == 0
                    if has_ori else torch.zeros(t1, dtype=torch.bool)
                )
                if has_cmp:
                    empty = empty & (ref["cmp_topk_length"].reshape(-1) == 0)
                empty_ok = True
                if bool(empty.any()):
                    empty_ok = bool(torch.count_nonzero(out8[empty]) == 0)

                min_shard = 100.0  # filled from ranks below
                local_passes = [0.0] * world
                local_passes[0] = local_pass
                pass_t = torch.tensor([local_pass], dtype=torch.float32, device=device)
                pass_gather = [torch.zeros_like(pass_t) for _ in range(world)]
                # Gather per-rank golden pass rates for the aggregate decision.
                dist.all_gather(pass_gather, pass_t)
                min_shard = min(float(p.item()) for p in pass_gather)

                ok = (
                    inputs_identical
                    and eq_pass >= 99.5
                    and min_shard >= 99.5
                    and empty_ok
                    and eq_max < 1.0
                )
                case_flag[0] = 1 if ok else 0
                print(
                    f"[rank 0] {tag} {mode}: inputs_identical={inputs_identical} "
                    f"shard_eq_pass={eq_pass:.3f}% eq_max_abs={eq_max:.4g} "
                    f"min_shard_golden_pass={min_shard:.3f}% empty_zero={empty_ok} "
                    f"-> {'PASS' if ok else 'FAIL'}",
                    flush=True,
                )
            else:
                # Keep collective order identical: ranks 1..7 join pass gather.
                pass_t = torch.tensor([local_pass], dtype=torch.float32, device=device)
                pass_gather = [torch.zeros_like(pass_t) for _ in range(world)]
                dist.all_gather(pass_gather, pass_t)

            dist.broadcast(case_flag, src=0)
            if int(case_flag.item()) != 1:
                all_ok = False
            dist.barrier()

        if rank == 0:
            print(
                f"\n===== 8-RANK SUMMARY: {'ALL PASS' if all_ok else 'FAILED'} "
                f"({len(CASES)} cases) =====",
                flush=True,
            )
        flag = torch.tensor([1 if all_ok else 0], dtype=torch.int64, device=device)
        dist.all_reduce(flag, op=dist.ReduceOp.MIN)
        if int(flag.item()) != 1:
            sys.exit(1)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
