from __future__ import annotations
import importlib.util
import sys
from pathlib import Path

import torch

ROOT = Path("/home/s00910136/tilelang_adapt/cannbot_gen_workdir/mixed_quant_sparse_flash_mla")
spec = importlib.util.spec_from_file_location("mqsmla_review_test_pad", ROOT / "test_mixed_quant_sparse_flash_mla.py")
tests = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = tests
spec.loader.exec_module(tests)

# One real query row plus one graph-padding row. cu ends at 1 while physical
# q/indices/lengths have T=2. The padding row has zero ORI/CMP length.
inputs, ref = tests.golden.make_inputs(
    tests.C.Scenario.ORI_CMP_SPARSE,
    batch_size=1,
    seqlen_q=1,
    seqlen_kv=256,
    cmp_seqlen=128,
    n1=8,
    ori_topk=128,
    cmp_topk=512,
    seed=41,
)
packed = tests.golden.pack_pa_layout(ref, block_size=64, cmp_block_size=64, seed=141)
q = torch.cat([ref["q"], torch.zeros_like(ref["q"])], dim=0).contiguous()
sinks = ref["sinks"]
ori_idx = torch.cat([ref["ori_sparse_indices"], torch.full((1, 128), -1, dtype=torch.int32)], dim=0)
cmp_idx = torch.cat([ref["cmp_sparse_indices"], torch.full((1, 512), -1, dtype=torch.int32)], dim=0)
ori_len = torch.tensor([[ref["ori_topk_length"][0].item()], [0]], dtype=torch.int32)
cmp_len = torch.tensor([[ref["cmp_topk_length"][0].item()], [0]], dtype=torch.int32)
cu = ref["cu_seqlens_q"]
assert cu.tolist() == [0, 1]


def npu(x):
    return x.contiguous().npu()


out, lse = tests.mixed_quant_sparse_flash_mla_tilelang(
    npu(q),
    ori_kv=npu(packed["ori"]["phys"]["row"]).reshape(packed["ori"]["num_phys_blocks"], 64, 1, 544),
    cmp_kv=npu(packed["cmp"]["phys"]["row"]).reshape(packed["cmp"]["num_phys_blocks"], 64, 1, 320),
    ori_sparse_indices=npu(ori_idx.reshape(2, 1, -1)),
    cmp_sparse_indices=npu(cmp_idx.reshape(2, 1, -1)),
    ori_block_table=npu(packed["ori"]["block_table"]),
    cmp_block_table=npu(packed["cmp"]["block_table"]),
    cu_seqlens_q=npu(cu),
    ori_topk_length=npu(ori_len),
    cmp_topk_length=npu(cmp_len),
    sinks=npu(sinks),
    metadata=torch.zeros(1024, dtype=torch.int32, device="npu"),
    quant_mode=1,
    softmax_scale=float(ref["softmax_scale"]),
    return_softmax_lse=True,
)
torch.npu.synchronize()
expected_real, expected_lse_real = tests.golden.mqsmla_cpu_benchmark(ref, return_softmax_lse=True)
actual_real = out[:1].cpu()
rate, max_abs = tests._compare_output(actual_real, expected_real, "PAD_REAL")
assert rate >= 99.5
assert torch.count_nonzero(out[1].cpu()) == 0
assert torch.equal(lse.cpu()[0, 1], sinks)
print("GRAPH_STYLE_PADDING_PASS real_rate", rate, "max_abs", max_abs,
      "pad_nonzero", int(torch.count_nonzero(out[1].cpu())), flush=True)
