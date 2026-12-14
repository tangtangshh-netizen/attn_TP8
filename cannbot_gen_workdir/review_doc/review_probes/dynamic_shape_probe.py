from __future__ import annotations
import importlib.util
import sys
from pathlib import Path

import torch

ROOT = Path("/home/s00910136/tilelang_adapt/cannbot_gen_workdir/mixed_quant_sparse_flash_mla")
spec = importlib.util.spec_from_file_location("mqsmla_review_test_dyn", ROOT / "test_mixed_quant_sparse_flash_mla.py")
tests = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = tests
spec.loader.exec_module(tests)

# Two distinct T values with the same H/K/page geometry. This probes whether
# the host cache and JIT output allocation specialize on the actual row count.
for seq_q in (1, 2):
    inputs, ref = tests.golden.make_inputs(
        tests.C.Scenario.ORI_CMP_SPARSE,
        batch_size=1,
        seqlen_q=seq_q,
        seqlen_kv=1024,
        cmp_seqlen=512,
        n1=8,
        ori_topk=128,
        cmp_topk=512,
        seed=31,
    )
    packed = tests.golden.pack_pa_layout(ref, block_size=64, cmp_block_size=64, seed=131)
    args = dict(
        q=tests._to_npu(ref["q"]),
        ori_kv=tests._to_npu(packed["ori"]["phys"]["row"]).reshape(
            packed["ori"]["num_phys_blocks"], 64, 1, tests.C.KV_ROW_BYTES_ORI),
        cmp_kv=tests._to_npu(packed["cmp"]["phys"]["row"]).reshape(
            packed["cmp"]["num_phys_blocks"], 64, 1, tests.C.KV_ROW_BYTES_CMP),
        ori_sparse_indices=tests._to_npu(ref["ori_sparse_indices"].reshape(seq_q, 1, -1)),
        cmp_sparse_indices=tests._to_npu(ref["cmp_sparse_indices"].reshape(seq_q, 1, -1)),
        ori_block_table=tests._to_npu(packed["ori"]["block_table"]),
        cmp_block_table=tests._to_npu(packed["cmp"]["block_table"]),
        cu_seqlens_q=tests._to_npu(ref["cu_seqlens_q"]),
        ori_topk_length=tests._to_npu(ref["ori_topk_length"].reshape(seq_q, 1)),
        cmp_topk_length=tests._to_npu(ref["cmp_topk_length"].reshape(seq_q, 1)),
        sinks=tests._to_npu(ref["sinks"]),
        metadata=torch.zeros(1024, dtype=torch.int32, device="npu"),
        quant_mode=1,
        softmax_scale=float(ref["softmax_scale"]),
        return_softmax_lse=True,
    )
    out, lse = tests.mixed_quant_sparse_flash_mla_tilelang(**args)
    expected, expected_lse = tests.golden.mqsmla_cpu_benchmark(ref, return_softmax_lse=True)
    rate, max_abs = tests._compare_output(out, expected, f"DYN_T{seq_q}")
    lse_err = float((lse.cpu() - expected_lse).abs().max())
    assert rate >= 99.5 and lse_err < 1e-5
    print(f"DYNAMIC_T_PASS T={seq_q} rate={rate} max_abs={max_abs} lse={lse_err}", flush=True)
