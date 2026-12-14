# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TP8 head-isolation regressions for the A5 SMLA path.

Covers the boundary guards added so 8-head (TP8) and 64-head (TP1) plans can
never be confused: the runtime q head count must match both the sinks shape and
the metadata plan's recorded ``a5_smla_num_heads`` sidecar.
"""
from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.models.deepseek_v41 import mixed_quant_attention as mqa


def _metadata(num_heads, ratio=0, tokens=1):
    return SimpleNamespace(
        swa=SimpleNamespace(
            a5_smla_plans={ratio: torch.zeros(1024, dtype=torch.int32)},
            a5_smla_num_heads=num_heads,
            ori_sparse_indices=torch.zeros((tokens, 1, 128), dtype=torch.int32),
            ori_topk_length=torch.full((tokens, 1), 6, dtype=torch.int32),
            block_table=torch.zeros((1, 1), dtype=torch.int32),
            query_start_loc=torch.tensor([0, tokens], dtype=torch.int32),
            seq_lens=torch.tensor([6], dtype=torch.int32),
        ),
        attention=SimpleNamespace(compress_ratio=ratio, block_table=None, cache_seq_lens=None),
    )


def _patch(monkeypatch, captured):
    monkeypatch.setattr(mqa, "wait_for_device_metadata", lambda *a, **k: None)

    def fake_mla(query, **kwargs):
        captured["q_heads"] = query.shape[1]
        captured["metadata"] = kwargs["metadata"]
        return query, None

    monkeypatch.setattr(mqa.ops, "mixed_quant_sparse_flash_mla", fake_mla)


def test_qsmla_rejects_sink_head_mismatch(monkeypatch):
    captured = {}
    _patch(monkeypatch, captured)
    metadata = _metadata(num_heads=8)
    # q has 8 heads but sinks declares 64 -> must reject before the kernel runs.
    with pytest.raises(ValueError, match="qsmla sinks shape"):
        mqa.qsmla(
            torch.zeros((1, 8, 512)),
            torch.empty(1),
            None,
            metadata,
            None,
            window_size=128,
            sinks=torch.zeros(64),
            softmax_scale=1,
        )
    assert not captured  # kernel never invoked


def test_qsmla_rejects_sidecar_head_mismatch(monkeypatch):
    captured = {}
    _patch(monkeypatch, captured)
    metadata = _metadata(num_heads=64)
    # Plan was built for 64 heads but runtime q has 8 -> stale/cross-head plan.
    with pytest.raises(RuntimeError, match="plan head count mismatch"):
        mqa.qsmla(
            torch.zeros((1, 8, 512)),
            torch.empty(1),
            None,
            metadata,
            None,
            window_size=128,
            sinks=torch.zeros(8),
            softmax_scale=1,
        )
    assert not captured


def test_qsmla_accepts_matching_8_head_plan(monkeypatch):
    captured = {}
    _patch(monkeypatch, captured)
    metadata = _metadata(num_heads=8)
    q = torch.zeros((3, 8, 512))
    out = mqa.qsmla(
        q,
        torch.empty(1),
        None,
        metadata,
        None,
        window_size=128,
        sinks=torch.zeros(8),
        softmax_scale=1,
    )
    assert out is q
    assert captured["q_heads"] == 8
    assert captured["metadata"] is metadata.swa.a5_smla_plans[0]
