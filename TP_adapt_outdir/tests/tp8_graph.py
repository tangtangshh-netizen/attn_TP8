"""ACL Graph capture/replay verification for the 8-head DS41 kernel (P3).

Two stages:
  1. smoke_graph()  - trivial matmul capture/replay to validate the
     torch.npu.graph API in this environment (runs even before the 8-head
     kernel is deployed).
  2. mqsmla_graph() - warm the 8-head JIT kernel with eager calls, capture a
     graph, replay, and assert replay output == eager output.

Usage (inside shh_tilelang_adapt, after deploying patched DS41):
  export PYTHONPATH=/home/s00910136/tilelang_adapt/TP_adapt_outdir/tests
  python3 tp8_graph.py --device npu:0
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
from tp8_harness import build_inputs, _pa_tensor  # noqa: E402
import ops.mixed_quant_sparse_flash_mla as op  # noqa: E402
import ops.mixed_quant_sparse_flash_mla_metadata as md  # noqa: E402


def smoke_graph(device="npu:0"):
    torch.npu.set_device(device)
    a = torch.randn(128, 128, device=device, dtype=torch.bfloat16)
    b = torch.randn(128, 128, device=device, dtype=torch.bfloat16)
    # warmup
    s = torch.npu.Stream(device)
    s.wait_stream(torch.npu.current_stream(device))
    with torch.npu.stream(s):
        for _ in range(3):
            c = a @ b
    torch.npu.current_stream(device).wait_stream(s)
    # capture
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        c = a @ b
    torch.npu.synchronize()
    eager = (a @ b).float()
    g.replay()
    torch.npu.synchronize()
    max_abs = (c.float() - eager).abs().max().item()
    ok = max_abs == 0.0
    print(f"[smoke] graph replay max_abs={max_abs} -> {'PASS' if ok else 'FAIL'}")
    return ok


def _build_static_case(mode, n1, shard, params, device):
    """Allocate static inputs for one (mode, n1, shard); return callable + out ref."""
    ref, pa = build_inputs(mode, params)
    has_ori = mode != "CMP_SPARSE"
    has_cmp = mode != "ORI_SPARSE"
    q = ref["q"]
    sinks = ref["sinks"]
    cu = ref["cu_seqlens_q"]
    if shard is not None:
        h0 = shard * 8
        q = q[:, h0 : h0 + 8, :].contiguous()
        sinks = sinks[h0 : h0 + 8].contiguous()
    t1 = q.shape[0]
    ori_idx = ref["ori_sparse_indices"].reshape(t1, 1, -1) if has_ori else None
    cmp_idx = ref["cmp_sparse_indices"].reshape(t1, 1, -1) if has_cmp else None
    ori_len = ref["ori_topk_length"].reshape(t1, 1) if has_ori else None
    cmp_len = ref["cmp_topk_length"].reshape(t1, 1) if has_cmp else None
    ori_bt = pa["ori"]["block_table"] if has_ori else None
    cmp_bt = pa["cmp"]["block_table"] if has_cmp else None
    ori_kv = _pa_tensor(pa["ori"], C.KV_ROW_BYTES_ORI) if has_ori else None
    cmp_kv = _pa_tensor(pa["cmp"], C.KV_ROW_BYTES_CMP) if has_cmp else None
    md_ori = ori_len if ori_len is not None else torch.zeros((t1, 1), dtype=torch.int32)
    md_cmp = cmp_len if cmp_len is not None else torch.zeros((t1, 1), dtype=torch.int32)

    def to_dev(t):
        return None if t is None else t.npu()

    q_d = to_dev(q)
    sinks_d = to_dev(sinks)
    cu_d = to_dev(cu)
    metadata = md.mixed_quant_sparse_flash_mla_metadata(
        to_dev(md_ori), to_dev(md_cmp), cu_seqlens_q=cu_d,
        num_heads_q=n1, num_heads_kv=1, head_dim=C.D,
        quant_mode=1, has_cmp_kv=has_cmp,
    )
    out = torch.empty_like(q_d)
    lse = torch.empty((0,), dtype=torch.float32).npu()
    args = dict(
        q=q_d, ori_kv=to_dev(ori_kv), cmp_kv=to_dev(cmp_kv),
        ori_sparse_indices=to_dev(ori_idx), cmp_sparse_indices=to_dev(cmp_idx),
        ori_block_table=to_dev(ori_bt), cmp_block_table=to_dev(cmp_bt),
        cu_seqlens_q=cu_d, ori_topk_length=to_dev(ori_len),
        cmp_topk_length=to_dev(cmp_len), sinks=sinks_d, metadata=metadata,
        quant_mode=1, softmax_scale=ref["softmax_scale"],
        return_softmax_lse=False, out=out, lse=lse,
    )
    return args, out


def mqsmla_graph(mode, n1, shard, params, device="npu:0", warmup=3):
    torch.npu.set_device(device)
    args, out = _build_static_case(mode, n1, shard, params, device)
    # eager reference (also JIT-compiles the kernel)
    for _ in range(warmup):
        op.mixed_quant_sparse_flash_mla(**args)
    torch.npu.synchronize()
    eager = out.detach().clone()

    # capture
    s = torch.npu.Stream(device)
    s.wait_stream(torch.npu.current_stream(device))
    with torch.npu.stream(s):
        op.mixed_quant_sparse_flash_mla(**args)
    torch.npu.current_stream(device).wait_stream(s)
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        op.mixed_quant_sparse_flash_mla(**args)
    torch.npu.synchronize()
    captured = out.detach().clone()
    # replay several times; output buffer is overwritten each replay
    for _ in range(3):
        g.replay()
    torch.npu.synchronize()
    replayed = out.detach().clone()
    max_eager_vs_capture = (captured.float() - eager.float()).abs().max().item()
    max_capture_vs_replay = (replayed.float() - captured.float()).abs().max().item()
    ok = max_eager_vs_capture == 0.0 and max_capture_vs_replay == 0.0
    print(
        f"[mqsmla n1={n1} shard={shard} mode={mode}] "
        f"eager_vs_capture={max_eager_vs_capture} capture_vs_replay={max_capture_vs_replay} "
        f"-> {'PASS' if ok else 'FAIL'}"
    )
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="npu:0")
    ap.add_argument("--smoke-only", action="store_true")
    args = ap.parse_args()
    results = [smoke_graph(args.device)]
    if not args.smoke_only:
        params = dict(S1=2, S2=4096, S2C=1024, K1=128, K2=512, B=1, seed=7)
        results.append(mqsmla_graph("ORI_CMP_SPARSE", 8, 0, params, args.device))
        params_fd = dict(S1=32, S2=4096, S2C=1024, K1=128, K2=512, B=1, seed=7)
        results.append(mqsmla_graph("ORI_CMP_SPARSE", 8, 0, params_fd, args.device))
    print("\nSUMMARY:", "ALL PASS" if all(results) else "FAIL",
          f"({sum(results)}/{len(results)})")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
