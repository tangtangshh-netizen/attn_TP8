"""NPU precision and public-contract tests for explicit-sparse TileLang MLA."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
TESTS_DIR = (
    REPO_ROOT
    / "ops-transformer/experimental/attention/"
    / "mixed_quant_sparse_flash_mla_dsl/tests"
)
sys.path.insert(0, str(TESTS_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import mqsmla_golden as golden  # noqa: E402
import test_constants as C  # noqa: E402
from mixed_quant_sparse_flash_mla import (  # noqa: E402
    mixed_quant_sparse_flash_mla_tilelang,
)


def _to_npu(value):
    if value is None:
        return None
    if isinstance(value, dict):
        return {key: _to_npu(item) for key, item in value.items()}
    if isinstance(value, torch.Tensor):
        return value.contiguous().to("npu")
    return value


def _compare_output(actual, expected, case):
    real = actual.detach().cpu().float().numpy().reshape(-1)
    ref = expected.detach().cpu().float().numpy().reshape(-1)
    assert actual.shape == expected.shape, (actual.shape, expected.shape)
    assert actual.dtype == torch.bfloat16, actual.dtype
    assert np.isfinite(real).all(), f"{case}: non-finite output"

    close = np.isclose(real, ref, rtol=0.0078125, atol=1e-4, equal_nan=True)
    bad = ~close
    pass_rate = float(close.sum()) / close.size * 100.0
    max_abs = float(np.abs(real - ref).max())
    max_relative = 0.0
    if bad.any():
        diff = np.abs(ref - real)
        scale = np.maximum(np.maximum(np.abs(real), np.abs(ref)), 1.0 / (1 << 14) / 0.005)
        relative = diff[bad] / (scale[bad] + 10e-10)
        max_relative = float(relative.max())
    print(
        f"[{case}] output pass={pass_rate:.6f}% max_abs={max_abs:.9g} "
        f"max_relative_bad={max_relative:.9g} bad={int(bad.sum())}/{real.size}",
        flush=True,
    )
    assert pass_rate >= 99.5, f"{case}: output pass rate {pass_rate}"
    assert max_relative < 10.0, f"{case}: max relative {max_relative}"
    return pass_rate, max_abs


def _run_case(case, make_ref):
    inputs, ref = make_ref()
    packed = golden.pack_pa_layout(ref, block_size=64)
    expected_out, expected_lse = golden.mqsmla_cpu_benchmark(
        ref, return_softmax_lse=True
    )

    rows = ref["T1"]
    heads = ref["n1"]
    metadata = torch.zeros(C.MQSMLA_METADATA_TOTAL_SIZE, dtype=torch.int32)
    q = _to_npu(inputs["q"])
    sinks = _to_npu(inputs["sinks"])
    cu = _to_npu(inputs["cu_seqlens_q"])

    ori = _to_npu(packed["ori"]["phys"]["row"]).reshape(
        packed["ori"]["num_phys_blocks"],
        packed["ori"]["block_size"],
        1,
        C.KV_ROW_BYTES_ORI,
    )
    ori_table = _to_npu(packed["ori"]["block_table"])
    ori_indices = _to_npu(ref["ori_sparse_indices"].reshape(rows, 1, -1))
    ori_lengths = _to_npu(
        inputs.get("ori_topk_length", ref["ori_topk_length"])
    )
    if ori_lengths is not None:
        ori_lengths = ori_lengths.reshape(rows, 1)

    if "cmp" in packed:
        cmp = _to_npu(packed["cmp"]["phys"]["row"]).reshape(
            packed["cmp"]["num_phys_blocks"],
            packed["cmp"]["block_size"],
            1,
            C.KV_ROW_BYTES_CMP,
        )
        cmp_table = _to_npu(packed["cmp"]["block_table"])
        cmp_indices = _to_npu(ref["cmp_sparse_indices"].reshape(rows, 1, -1))
        cmp_lengths = _to_npu(
            inputs.get("cmp_topk_length", ref["cmp_topk_length"])
        )
        if cmp_lengths is not None:
            cmp_lengths = cmp_lengths.reshape(rows, 1)
    else:
        cmp = cmp_table = cmp_indices = cmp_lengths = None

    scale = float(ref["softmax_scale"])
    torch.npu.synchronize()
    start = time.time()
    actual_out, actual_lse = mixed_quant_sparse_flash_mla_tilelang(
        q,
        ori_kv=ori,
        cmp_kv=cmp,
        ori_sparse_indices=ori_indices,
        cmp_sparse_indices=cmp_indices,
        ori_block_table=ori_table,
        cmp_block_table=cmp_table,
        cu_seqlens_q=cu,
        seqused_q=_to_npu(inputs.get("seqused_q")),
        ori_topk_length=ori_lengths,
        cmp_topk_length=cmp_lengths,
        sinks=sinks,
        metadata=_to_npu(metadata),
        quant_mode=1,
        softmax_scale=scale,
        layout_q="TND",
        layout_kv="PA_BBND",
        return_softmax_lse=True,
    )
    torch.npu.synchronize()
    elapsed = time.time() - start
    print(f"[{case}] kernel+first-jit wall={elapsed:.3f}s", flush=True)

    assert tuple(actual_out.shape) == (rows, heads, C.D)
    assert tuple(actual_lse.shape) == (1, rows, heads)
    pass_rate, max_abs = _compare_output(actual_out, expected_out, case)

    lse_real = actual_lse.detach().cpu()
    lse_ref = expected_lse.detach().cpu()
    lse_error = (lse_real - lse_ref).abs()
    finite_ref = torch.isfinite(lse_ref)
    max_lse_error = float(lse_error[finite_ref].max()) if finite_ref.any() else 0.0
    max_lse_nan = int(torch.isnan(lse_real).sum())
    nonfinite_match = bool(
        torch.equal(lse_real[~finite_ref], lse_ref[~finite_ref])
    )
    print(
        f"[{case}] lse max_abs_finite={max_lse_error:.9g} nan={max_lse_nan} "
        f"nonfinite_ref_exact={nonfinite_match} "
        f"actual_range=[{float(lse_real.min()):.6g},{float(lse_real.max()):.6g}]",
        flush=True,
    )
    assert max_lse_nan == 0
    assert nonfinite_match, f"{case}: non-finite LSE mismatch"
    assert max_lse_error < 1e-5, f"{case}: LSE max abs {max_lse_error}"

    ori_lengths_cpu = (
        ref["ori_topk_length"]
        if ref["ori_topk_length"] is not None
        else torch.full((rows,), ref["ori_sparse_indices"].shape[1])
    )
    cmp_lengths_cpu = (
        ref["cmp_topk_length"]
        if "cmp" in ref and ref["cmp_topk_length"] is not None
        else (
            torch.full((rows,), ref["cmp_sparse_indices"].shape[1])
            if "cmp" in ref
            else None
        )
    )
    empty_rows = [
        row
        for row in range(rows)
        if int(ori_lengths_cpu[row]) == 0
        and (cmp_lengths_cpu is None or int(cmp_lengths_cpu[row]) == 0)
    ]
    empty_nonzero = {}
    empty_lse_error = {}
    for row in empty_rows:
        row_out = actual_out[row].detach().cpu()
        expected_sinks = ref["sinks"].detach().cpu()
        actual_row_lse = lse_real[0, row]
        lse_exact = torch.equal(actual_row_lse, expected_sinks)
        empty_nonzero[row] = int(torch.count_nonzero(row_out))
        empty_lse_error[row] = 0.0 if lse_exact else float("inf")
        assert empty_nonzero[row] == 0, (case, row, empty_nonzero[row])
        assert lse_exact, (case, row, actual_row_lse, expected_sinks)
    if empty_rows:
        print(
            f"[{case}] empty_rows={empty_rows} output_nonzero={empty_nonzero} "
            f"lse_exact_error={empty_lse_error}",
            flush=True,
        )

    # Also exercise the public no-LSE contract on C1 without a second golden.
    if case == "C1":
        out0, lse0 = mixed_quant_sparse_flash_mla_tilelang(
            q,
            ori_kv=ori,
            ori_sparse_indices=ori_indices,
            ori_block_table=ori_table,
            cu_seqlens_q=cu,
            ori_topk_length=ori_lengths,
            sinks=sinks,
            metadata=_to_npu(metadata),
            quant_mode=1,
            softmax_scale=scale,
            return_softmax_lse=False,
        )
        assert tuple(lse0.shape) == (0,) and lse0.dtype == torch.float32
        assert torch.equal(out0, actual_out)

        out_alloc = torch.empty_like(actual_out)
        lse_alloc = torch.empty_like(actual_lse)
        returned_out, returned_lse = mixed_quant_sparse_flash_mla_tilelang(
            q,
            ori_kv=ori,
            ori_sparse_indices=ori_indices,
            ori_block_table=ori_table,
            cu_seqlens_q=cu,
            ori_topk_length=ori_lengths,
            sinks=sinks,
            metadata=_to_npu(metadata),
            quant_mode=1,
            softmax_scale=scale,
            return_softmax_lse=True,
            out=out_alloc,
            lse=lse_alloc,
        )
        assert returned_out is out_alloc and returned_lse is lse_alloc
        assert torch.equal(out_alloc, actual_out)
        assert torch.equal(lse_alloc, actual_lse)

    return {
        "case": case,
        "pass_rate": pass_rate,
        "max_abs": max_abs,
        "lse_max_abs": max_lse_error,
        "empty_rows": empty_rows,
        "empty_nonzero": empty_nonzero,
        "empty_lse_error": empty_lse_error,
    }


def run_c1():
    def make():
        inputs, ref = golden.make_inputs(
            C.Scenario.ORI_SPARSE,
            batch_size=1,
            seqlen_q=2,
            seqlen_kv=4096,
            n1=8,
            ori_topk=128,
            seed=7,
        )
        # None means the full explicit index width; exercise that host path.
        inputs["ori_topk_length"] = None
        ref["ori_topk_length"] = None
        return inputs, ref

    return _run_case("C1", make)


def run_c2():
    def make():
        inputs, ref = golden.make_inputs(
            C.Scenario.ORI_CMP_SPARSE,
            batch_size=1,
            seqlen_q=2,
            seqlen_kv=4096,
            cmp_seqlen=1024,
            n1=8,
            ori_topk=128,
            cmp_topk=512,
            seed=7,
        )
        return inputs, ref

    return _run_case("C2", make)


def run_c4():
    ori_lengths = torch.tensor([[0], [17], [128]], dtype=torch.int32)
    cmp_lengths = torch.tensor([[0], [37], [512]], dtype=torch.int32)

    def make():
        inputs, ref = golden.make_inputs(
            C.Scenario.ORI_CMP_SPARSE,
            batch_size=2,
            seqlen_q=torch.tensor([1, 2], dtype=torch.int32),
            seqlen_kv=torch.tensor([256, 384], dtype=torch.int32),
            cmp_seqlen=torch.tensor([512, 768], dtype=torch.int32),
            n1=8,
            ori_topk=128,
            cmp_topk=512,
            ori_topk_length=ori_lengths,
            cmp_topk_length=cmp_lengths,
            cu_seqlens_q=torch.tensor([0, 1, 3], dtype=torch.int32),
            seed=7,
        )
        return inputs, ref

    result = _run_case("C4", make)

    # Exercise the -inf sink special case for an entirely empty row.  The CPU
    # golden uses the same convention (zero output and exactly -inf LSE).
    def make_neg_inf():
        inputs, ref = make()
        ref["sinks"][:] = -torch.inf
        inputs["sinks"] = ref["sinks"]
        return inputs, ref

    neg = _run_case("C4_NEG_INF_SINK", make_neg_inf)
    assert neg["empty_rows"] == [0]
    return result


def run_c3():
    def make():
        inputs, ref = golden.make_inputs(
            C.Scenario.ORI_CMP_SPARSE,
            batch_size=1,
            seqlen_q=32,
            seqlen_kv=4096,
            cmp_seqlen=1024,
            n1=8,
            ori_topk=128,
            cmp_topk=512,
            seed=7,
        )
        return inputs, ref

    return _run_case("C3", make)


def run_c5():
    inputs, global_ref = golden.make_inputs(
        C.Scenario.ORI_CMP_SPARSE,
        batch_size=1,
        seqlen_q=2,
        seqlen_kv=4096,
        cmp_seqlen=1024,
        n1=64,
        ori_topk=128,
        cmp_topk=512,
        seed=7,
    )
    packed = golden.pack_pa_layout(global_ref, block_size=64)

    rows = global_ref["T1"]
    heads = global_ref["n1"]
    shard_heads = 8
    metadata = torch.zeros(C.MQSMLA_METADATA_TOTAL_SIZE, dtype=torch.int32)
    cu = _to_npu(inputs["cu_seqlens_q"])
    ori = _to_npu(packed["ori"]["phys"]["row"]).reshape(
        packed["ori"]["num_phys_blocks"],
        packed["ori"]["block_size"],
        1,
        C.KV_ROW_BYTES_ORI,
    )
    cmp = _to_npu(packed["cmp"]["phys"]["row"]).reshape(
        packed["cmp"]["num_phys_blocks"],
        packed["cmp"]["block_size"],
        1,
        C.KV_ROW_BYTES_CMP,
    )
    ori_table = _to_npu(packed["ori"]["block_table"])
    cmp_table = _to_npu(packed["cmp"]["block_table"])
    ori_indices = _to_npu(
        global_ref["ori_sparse_indices"].reshape(rows, 1, -1)
    )
    cmp_indices = _to_npu(
        global_ref["cmp_sparse_indices"].reshape(rows, 1, -1)
    )
    ori_lengths = _to_npu(global_ref["ori_topk_length"].reshape(rows, 1))
    cmp_lengths = _to_npu(global_ref["cmp_topk_length"].reshape(rows, 1))
    scale = float(global_ref["softmax_scale"])
    global_q = global_ref["q"]
    global_sinks = global_ref["sinks"]

    outputs = []
    lses = []
    expected_outputs = []
    expected_lses = []
    shard_results = []
    for shard in range(heads // shard_heads):
        h0 = shard * shard_heads
        h1 = h0 + shard_heads
        q_shard_cpu = global_q[:, h0:h1, :]
        sinks_shard_cpu = global_sinks[h0:h1].clone()
        global_ref["q"] = q_shard_cpu
        global_ref["sinks"] = sinks_shard_cpu
        global_ref["n1"] = shard_heads
        expected_shard, expected_lse_shard = golden.mqsmla_cpu_benchmark(
            global_ref, return_softmax_lse=True
        )
        expected_outputs.append(expected_shard)
        expected_lses.append(expected_lse_shard)

        q_shard = _to_npu(q_shard_cpu)
        sinks_shard = _to_npu(sinks_shard_cpu)
        out, lse = mixed_quant_sparse_flash_mla_tilelang(
            q_shard,
            ori_kv=ori,
            cmp_kv=cmp,
            ori_sparse_indices=ori_indices,
            cmp_sparse_indices=cmp_indices,
            ori_block_table=ori_table,
            cmp_block_table=cmp_table,
            cu_seqlens_q=cu,
            ori_topk_length=ori_lengths,
            cmp_topk_length=cmp_lengths,
            sinks=sinks_shard,
            metadata=_to_npu(metadata),
            quant_mode=1,
            softmax_scale=scale,
            layout_q="TND",
            layout_kv="PA_BBND",
            return_softmax_lse=True,
        )
        torch.npu.synchronize()
        assert out.shape == (rows, shard_heads, C.D)
        assert lse.shape == (1, rows, shard_heads)
        shard_expected = expected_shard
        pass_rate, max_abs = _compare_output(
            out, shard_expected, f"C5_shard{shard}"
        )
        lse_error = (lse.cpu() - expected_lse_shard).abs()
        max_lse_error = float(lse_error.max())
        assert max_lse_error < 1e-5
        shard_results.append(
            {
                "shard": shard,
                "pass_rate": pass_rate,
                "max_abs": max_abs,
                "lse_max_abs": max_lse_error,
            }
        )
        outputs.append(out.cpu())
        lses.append(lse.cpu())

    joined = torch.cat(outputs, dim=1)
    joined_lse = torch.cat(lses, dim=2)
    expected_global = torch.cat(expected_outputs, dim=1)
    expected_lse_global = torch.cat(expected_lses, dim=2)
    overall_pass, overall_max_abs = _compare_output(
        joined, expected_global, "C5_joined"
    )
    overall_lse_error = float(
        (joined_lse - expected_lse_global).abs().max()
    )
    assert overall_pass >= 99.5
    assert overall_lse_error < 1e-5
    print(
        f"[C5] joined shape={tuple(joined.shape)} "
        f"lse_shape={tuple(joined_lse.shape)} "
        f"overall_lse_max_abs={overall_lse_error:.9g}",
        flush=True,
    )
    return {
        "case": "C5",
        "pass_rate": overall_pass,
        "max_abs": overall_max_abs,
        "lse_max_abs": overall_lse_error,
        "shards": shard_results,
    }


def run_nondivisible_width():
    """Cover padded columns beyond the actual indices tensor width."""
    inputs, ref = golden.make_inputs(
        C.Scenario.ORI_SPARSE,
        batch_size=1,
        seqlen_q=2,
        seqlen_kv=1024,
        n1=8,
        ori_topk=130,
        seed=11,
    )
    ref["ori_topk_length"] = torch.tensor([[130], [17]], dtype=torch.int32)
    inputs["ori_topk_length"] = ref["ori_topk_length"]
    return _run_case("WIDTH130", lambda: (inputs, ref))


def test_c1():
    run_c1()


def test_c2():
    run_c2()


def test_c4():
    run_c4()


def test_c3():
    run_c3()


def test_c5():
    run_c5()


def test_nondivisible_width():
    run_nondivisible_width()


def _c1_device_inputs():
    inputs, ref = golden.make_inputs(
        C.Scenario.ORI_SPARSE,
        batch_size=1,
        seqlen_q=1,
        seqlen_kv=256,
        n1=8,
        ori_topk=128,
        seed=23,
    )
    packed = golden.pack_pa_layout(ref, block_size=64, seed=123)
    rows = ref["T1"]
    args = dict(
        q=_to_npu(ref["q"]),
        ori_kv=_to_npu(packed["ori"]["phys"]["row"]).reshape(
            packed["ori"]["num_phys_blocks"], 64, 1, C.KV_ROW_BYTES_ORI
        ),
        ori_sparse_indices=_to_npu(
            ref["ori_sparse_indices"].reshape(rows, 1, -1)
        ),
        ori_block_table=_to_npu(packed["ori"]["block_table"]),
        cu_seqlens_q=_to_npu(ref["cu_seqlens_q"]),
        ori_topk_length=_to_npu(ref["ori_topk_length"].reshape(rows, 1)),
        sinks=_to_npu(ref["sinks"]),
        metadata=torch.zeros(C.MQSMLA_METADATA_TOTAL_SIZE, dtype=torch.int32, device="npu"),
        quant_mode=1,
        softmax_scale=float(ref["softmax_scale"]),
        return_softmax_lse=True,
    )
    return args


def test_invalid_input_rejected_before_launch():
    base = _c1_device_inputs()
    cases = []

    bad_q = dict(base)
    bad_q["q"] = base["q"].to(torch.float16)
    cases.append((bad_q, ValueError, "BF16"))

    bad_sinks = dict(base)
    bad_sinks["sinks"] = base["sinks"][:4]
    cases.append((bad_sinks, ValueError, "sinks"))

    bad_metadata = dict(base)
    bad_metadata["metadata"] = torch.zeros(16, dtype=torch.int32, device="npu")
    cases.append((bad_metadata, ValueError, "1024"))

    missing_ori = dict(base)
    missing_ori["ori_sparse_indices"] = None
    cases.append((missing_ori, ValueError, "ORI"))

    bad_mode = dict(base)
    bad_mode["quant_mode"] = 4
    cases.append((bad_mode, ValueError, "quant_mode"))

    for kwargs, exc_type, message in cases:
        with pytest.raises(exc_type, match=message):
            mixed_quant_sparse_flash_mla_tilelang(**kwargs)

    # This is intentionally not in **kwargs: unsupported mask/window controls
    # must not be silently ignored by the explicit-prefix implementation.
    with pytest.raises(TypeError):
        mixed_quant_sparse_flash_mla_tilelang(**base, ori_win_left=127)


def test_out_lse_write_and_inputs_unchanged():
    args = _c1_device_inputs()
    protected_names = (
        "q", "sinks", "ori_kv", "ori_sparse_indices",
        "ori_block_table", "cu_seqlens_q", "ori_topk_length",
    )
    before = {name: args[name].clone() for name in protected_names}
    out = torch.full_like(args["q"], 7.0)
    lse = torch.full((1, 1, 8), 123.0, dtype=torch.float32, device="npu")
    returned_out, returned_lse = mixed_quant_sparse_flash_mla_tilelang(
        **args, out=out, lse=lse
    )
    torch.npu.synchronize()

    assert returned_out is out and returned_lse is lse
    assert torch.isfinite(out).all()
    assert torch.isfinite(lse).all()
    for name in protected_names:
        assert torch.equal(args[name], before[name]), f"{name} was modified"

    expected_out, expected_lse = golden.mqsmla_cpu_benchmark(
        {
            **golden.make_inputs(
                C.Scenario.ORI_SPARSE,
                batch_size=1,
                seqlen_q=1,
                seqlen_kv=256,
                n1=8,
                ori_topk=128,
                seed=23,
            )[1],
            "q": before["q"].cpu(),
            "sinks": before["sinks"].cpu(),
        },
        return_softmax_lse=True,
    )
    pass_rate, _ = _compare_output(out, expected_out, "STATE_OUT")
    assert pass_rate >= 99.5
    assert float((lse.cpu() - expected_lse).abs().max()) < 1e-5


def main():
    selected = os.environ.get(
        "MQSMLA_TEST_CASES", "C1,C2,C3,C4,C5,WIDTH130"
    ).split(",")
    runners = {
        "C1": run_c1,
        "C2": run_c2,
        "C3": run_c3,
        "C4": run_c4,
        "C5": run_c5,
        "WIDTH130": run_nondivisible_width,
    }
    results = []
    for name in selected:
        name = name.strip()
        if name not in runners:
            raise ValueError(name)
        results.append(runners[name]())
    print("SUMMARY", results, flush=True)


if __name__ == "__main__":
    main()
