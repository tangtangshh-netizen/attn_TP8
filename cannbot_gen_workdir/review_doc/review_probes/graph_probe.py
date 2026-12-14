from __future__ import annotations
import importlib.util
import sys
from pathlib import Path

import torch

ROOT = Path("/home/s00910136/tilelang_adapt/cannbot_gen_workdir/mixed_quant_sparse_flash_mla")
spec = importlib.util.spec_from_file_location("mqsmla_review_test", ROOT / "test_mixed_quant_sparse_flash_mla.py")
tests = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = tests
spec.loader.exec_module(tests)

torch.npu.set_device(0)
args = tests._c1_device_inputs()
args["return_softmax_lse"] = False
q = args["q"]
out = torch.empty_like(q)
lse = torch.empty(0, dtype=torch.float32, device=q.device)


def call():
    return tests.mixed_quant_sparse_flash_mla_tilelang(**args, out=out, lse=lse)


for _ in range(3):
    call()
torch.npu.synchronize()
eager = out.detach().clone()
start = torch.npu.Event(enable_timing=True)
end = torch.npu.Event(enable_timing=True)
start.record()
call()
end.record()
torch.npu.synchronize()
print("eager event ms", start.elapsed_time(end), flush=True)

try:
    graph = torch.npu.NPUGraph()
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        call()
    torch.npu.current_stream().wait_stream(stream)
    with torch.npu.graph(graph):
        call()
    torch.npu.synchronize()
    captured = out.detach().clone()
    graph.replay()
    torch.npu.synchronize()
    replayed = out.detach().clone()
    print(
        "GRAPH PASS capture max",
        (captured.float() - eager.float()).abs().max().item(),
        "replay max",
        (replayed.float() - captured.float()).abs().max().item(),
        flush=True,
    )
except Exception as exc:
    import traceback

    traceback.print_exc()
    print("GRAPH FAIL", repr(exc), flush=True)
    raise
