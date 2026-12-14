from __future__ import annotations
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path("/home/s00910136/tilelang_adapt/cannbot_gen_workdir/mixed_quant_sparse_flash_mla")
spec = importlib.util.spec_from_file_location("mqsmla_review_test_qsmla", ROOT / "test_mixed_quant_sparse_flash_mla.py")
tests = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = tests
spec.loader.exec_module(tests)

sys.path.insert(0, "/home/s00910136/ds_opti_issue/vllm-ascend")
import vllm_ascend.ops.packaged_attention as packaged

PATCHED = Path("/home/s00910136/tilelang_adapt/TP_adapt_outdir/patched/vllm_ascend/mixed_quant_attention.py")
spec2 = importlib.util.spec_from_file_location("mqsmla_patched_qsmla", PATCHED)
mqa = importlib.util.module_from_spec(spec2)
sys.modules[spec2.name] = mqa
spec2.loader.exec_module(mqa)

original_get = packaged._get_dsl_ops
packaged._get_dsl_ops = lambda name: (
    (tests.mixed_quant_sparse_flash_mla_tilelang, None)
    if name == "mixed_quant_sparse_flash_mla"
    else original_get(name)
)
mqa.ops = packaged
mqa.wait_for_device_metadata = lambda *args, **kwargs: None

args = tests._c1_device_inputs()
q = args["q"]
meta = args["metadata"]
swa = SimpleNamespace(
    ori_sparse_indices=args["ori_sparse_indices"],
    ori_topk_length=args["ori_topk_length"],
    block_table=args["ori_block_table"],
    query_start_loc=args["cu_seqlens_q"],
    seq_lens=None,
    a5_smla_plans={0: meta},
    a5_smla_num_heads=8,
)
metadata = SimpleNamespace(
    swa=swa,
    attention=SimpleNamespace(compress_ratio=0, block_table=None, cache_seq_lens=None),
)
out = mqa.qsmla(
    q,
    args["ori_kv"],
    None,
    metadata,
    None,
    window_size=128,
    sinks=args["sinks"],
    softmax_scale=args["softmax_scale"],
    compressed_lengths=None,
)
torch.npu.synchronize()
assert out.shape == q.shape
expected, _ = tests.golden.mqsmla_cpu_benchmark(
    {
        **tests.golden.make_inputs(
            tests.C.Scenario.ORI_SPARSE,
            batch_size=1,
            seqlen_q=1,
            seqlen_kv=256,
            n1=8,
            ori_topk=128,
            seed=23,
        )[1],
        "q": q.cpu(),
        "sinks": args["sinks"].cpu(),
    },
    return_softmax_lse=True,
)
rate, max_abs = tests._compare_output(out, expected, "QSMLA")
assert rate >= 99.5
print("PATCHED_QSMLA_PASS", tuple(out.shape), rate, max_abs, flush=True)
