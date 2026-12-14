from __future__ import annotations
import importlib.util
import sys
from pathlib import Path

import torch

ROOT = Path("/home/s00910136/tilelang_adapt/cannbot_gen_workdir/mixed_quant_sparse_flash_mla")
spec = importlib.util.spec_from_file_location("mqsmla_review_test_vllm", ROOT / "test_mixed_quant_sparse_flash_mla.py")
tests = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = tests
spec.loader.exec_module(tests)

sys.path.insert(0, "/home/s00910136/ds_opti_issue/vllm-ascend")
import vllm_ascend.ops.packaged_attention as packaged

original_get = packaged._get_dsl_ops

def fake_get(name):
    if name == "mixed_quant_sparse_flash_mla":
        return tests.mixed_quant_sparse_flash_mla_tilelang, None
    return original_get(name)

packaged._get_dsl_ops = fake_get
args = tests._c1_device_inputs()
q = args.pop("q")
args.pop("return_softmax_lse")
# The torch schema takes quant_mode and all other values as keyword arguments.
out, lse = packaged.mixed_quant_sparse_flash_mla(q, return_softmax_lse=False, **args)
torch.npu.synchronize()
assert out.shape == q.shape and out.dtype == torch.bfloat16
assert lse.shape == (0,)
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
rate, max_abs = tests._compare_output(out, expected, "VLLM_DISPATCH")
assert rate >= 99.5
print("VLLM_TORCH_DISPATCH_PASS", out.shape, lse.shape, rate, max_abs, flush=True)
