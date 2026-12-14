import sys, torch
sys.path.insert(0, "/home/s00910136/tilelang_adapt/TP_adapt_outdir/tests")
from tp8_harness import run_case, bf16_pass
torch.npu.set_device("npu:0")
FD = dict(S1=32, S2=4096, S2C=1024, K1=128, K2=512, B=1, seed=7)
for n1, shard in [(64, None), (8, 0)]:
    r = run_case("ORI_CMP_SPARSE", n1, shard=shard, params=FD, return_lse=False, device="npu:0")
    out = r["out"]
    isnan = bool(torch.isnan(out.float()).any().item())
    isinf = bool(torch.isinf(out.float()).any().item())
    pct = bf16_pass(out, r["golden"])
    print("n1=%d shard=%s fdUsed=%d nan=%s inf=%s max_abs=%.6g pass=%.4f%%" % (
        n1, str(shard), r["fd_used"], isnan, isinf, r["max_abs"], pct))
print("DONE")
