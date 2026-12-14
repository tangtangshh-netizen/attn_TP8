# TP8 Adaptation Report — `mixed_quant_sparse_flash_mla` (DeepSeek-V4.1-Flash MLA)

Back-ports the main-line arch35 DSL's **small-head / `head_bucket=32`** capability
into the deployed DS41 package so that under TP8 each rank computing only **8
local Q heads** (G=64, P=8, H=8) is accepted and correct, while keeping DS41's
`quant_mode=1` ABI and the fixed 64-head FD workspace stride.

Spec: `design_TP_doc/mixed_quant_sparse_flash_mla_TP8_软件规格书.md`.
Reference (read-only, not modified):
`ops-transformer/attention/mixed_quant_sparse_flash_mla/op_dsl/arch35/mixed_quant_sparse_flash_mla.py`.

---

## 1. Executive summary

- **8-head (TP8) is verified correct on NPU via JIT** across SWA, CSA, the
  active-FD path (`fdUsedVecNum=44`), empty-row zeroing, LSE, and ACL graph
  capture/replay (bit-exact). **64-head has no regression.**
- **Two non-trivial bugs were found and fixed** during NPU verification by
  diffing the port against the main-line arch35 reference: a `tile_slice`
  compile failure (regressed 64-head too) and an 8-head FD-reduction `nan`.
- **AOT native rebuild / require-mode is UNBLOCKED and NPU-verified.** The
  deployed `ops/` package is itself the compilable source; rebuilt 72 mqsmla
  variants (60 six-head + 12 bucket-32) into `ops/_native_tp8_mqsmla` via
  `cannbot_dsl.aot.build` and registered it incrementally. Under
  `CANNBOTDSL_NATIVE_BINARY_MODE=require`, 64-head regression, 8-head
  equivalence and 8-head ACL graph all PASS with zero `NativeBinaryError`
  (see §5; log `logs/p3_native_require_after_aot.log`).
- **8-card HCCL and multi-rank operator-level TP8 are VERIFIED (2026-12-13).**
  All eight NPUs report `OK` (including NPU5); an 8-rank all_reduce/all_gather
  check passed (`logs/p4_hccl_8rank_retry.log`), and the new
  `tests/tp8_distributed_8card.py` passed 3/3 cases (including FD
  `fdUsed=44`) under `CANNBOTDSL_NATIVE_BINARY_MODE=require`, with identical
  cross-rank inputs, 100% shard-vs-64-head equality and zero
  `NativeBinaryError` (`logs/p4_tp8_distributed_8card.log`). The earlier
  "card 5 dead / hardware blocked" statement is obsolete.
- **Minimal 5-layer model forward smoke PASSED for TP1 and TP8 (2026-12-13,
  BF16 dummy weights, eager).** A locally truncated DS41 config keeps the
  64×512 attention geometry and SWA/ratio-2/candidate topology; all 8 TP8
  ranks report `n_local_heads=[8]`, with zero `NativeBinaryError`
  (`logs/model_smoke/tp1_bf16.log`, `tp8_bf16.log`, `tp8_heads.log`;
  reproducible via `tests/model_smoke/`).
- **Full model-level TP8 e2e (spec §10.5) is NOT implemented yet.** The required
  `test_dsv41_mqsmla_tp8.py` does not exist in either host or container
  vllm-ascend; the upstream NVIDIA `test_layers.py` cannot run on Ascend
  directly. The smoke is not a numerical-equivalence test: stock dummy
  weights are initialized per-rank from local shapes, so TP1 and TP8 do not
  share weights. A global-64-head deterministic loader + TP1 reference,
  DSpark and 1000-replay coverage remain. A separate FP8 dummy-weight run hit
  an unrelated `_wo_a_bmm` / `npu_transpose_quant_batchmatmul` IndexError
  before attention-output projection; BF16 was used to isolate the TP8 path.

---

## 2. Changes made

All deliverables live under `TP_adapt_outdir/`. Diffs are in `diffs/`; patched
sources in `patched/`; full rationale in `patched/CHANGELOG.md`.

| Area | File | What changed |
|---|---|---|
| DS41 compute | `patched/ops_pkg/mixed_quant_sparse_flash_mla.py` | Back-port small-head (`full_heads=False`, `head_bucket=32`, dynamic `N1=1..32`) into Vector/MqsmlaKernel; `_compile_mqsmla` declares dynamic `heads` for bucket 32; host gate accepts `n1 in (8,64)`; `head_bucket` in cache key; bucket-32 restricted to `addr_mode='off'`; `export_mqsmla` iterates `(64,32)`. Module `N1=64` unchanged (FD stride never compressed). No `tp_size`/`tp_rank`/`head_offset`/HCCL. |
| DS41 metadata | `patched/ops_pkg/mixed_quant_sparse_flash_mla_metadata.py` | Plumb runtime `num_heads_q` scalar into the AICPU kernel; make FD head-range dispatch dynamic (`[0,4)/[4,8)` for 8 heads, `[0,32)/[32,64)` for 64); validation accepts `{8,64}`; `_get_compiled_metadata` mtime-guards the stale prebuilt `.so` and JIT-recompiles/persists when source is newer (Bug 1). |
| vllm-ascend | `patched/vllm_ascend/dsa_v41.py` | `a5_smla_num_heads` field; head-invariant `_a5_num_heads` pinned on first build; `plan_key` includes `:h{n_local_heads}`; gate `n_local_heads in (8,64)`; pass `num_heads_q=n_local_heads`. |
| vllm-ascend | `patched/vllm_ascend/mixed_quant_attention.py` | boundary guard at top of `qsmla()`. |
| vllm test | `patched/vllm_ascend/test_a5_tp8_head_isolation.py` | 3 new unit tests for 8/64 head plan isolation + qsmla rejection. |
| experimental (optional) | `patched/experimental/metadata_python.py` | FD ranges dynamic from `num_heads_q` (default 64 for backward compat). Only needed for `--verify-metadata-backends`; harness uses deployed AICPU metadata directly. |

Diff files: `diffs/ds41_compute.patch`, `diffs/ds41_metadata.patch`,
`diffs/vllm_dsa_v41.patch`, `diffs/vllm_mixed_quant_attention.patch`,
`diffs/experimental_metadata_python.patch`.

---

## 3. Verification results (measured on Ascend 950, card 0)

All numbers are from real NPU runs. Default/JIT mode results below; AOT
require-mode is now verified too (see §5). Logs in `logs/`.

### 3.1 Full suite (`tests/run_verify.sh`) — `logs/run_verify_FINAL.log`

```
VERIFY SUMMARY
64-head regression : PASS
8-head equivalence : PASS
8-head graph       : PASS
```

### 3.2 Detailed results

| Check | Result | Log |
|---|---|---|
| 64-head regression (ORI_CMP_SPARSE, fdUsed=0) | **PASS** — BF16 100.0000%, max_abs 0.000244 | `p1_64head_regression.log` |
| 8-head equivalence ORI_SPARSE small (fdUsed=0) | **PASS** — shard_eq 100%, eq_max 0, golden 100%, empty_zero=True, lse_max 0 | `p1_8head_equivalence.log` |
| 8-head equivalence ORI_CMP_SPARSE small (fdUsed=0) | **PASS** — shard_eq 100%, eq_max 0 | `p1_8head_equivalence.log` |
| 8-head equivalence ORI_CMP_SPARSE **FD** (fdUsed=44) | **PASS** — shard_eq 100%, eq_max 0, golden 100%, empty_zero=True, lse_max 0 | `p1_8head_equivalence.log` |
| 8-head ACL graph capture/replay (small) | **PASS** — eager_vs_capture 0.0, capture_vs_replay 0.0 | `p3_graph_8head.log` |
| 8-head ACL graph capture/replay (FD shape) | **PASS** — eager_vs_capture 0.0, capture_vs_replay 0.0 | `p3_graph_8head.log` |
| FD nan regression (64 vs 8, fdUsed=44) | both `nan=False`, pass 100% | `fd_nan_fix_diag.log` |

Equivalence method: a 64-head full run + 8 shards of 8-head (each computing
only its local 8 heads) on identical deterministic inputs (fixed seed →
`make_inputs` is deterministic); the 8 shards are concatenated and compared to
the 64-head full output **and** to a per-shard CPU golden. Pass criteria:
BF16≥99.5%, eq_max<1.0, empty rows exact zero, lse_max<1e-2.

`CMP_SPARSE` (cmp-only) is **SKIPPED**, not failed: the deployed op hard-requires
`ori_kv` (`if ori_kv is None: raise`), a check byte-identical in baseline and
patched — cmp-only / `has_ori=False` is not exposed by this DS41 version
(out of TP8 scope). See `p1_8head_equivalence.log`.

### 3.3 vllm-ascend unit tests (P2) — `logs/p2_vllm_ut.log`
**18 passed** (15 existing + 3 new `test_a5_tp8_head_isolation.py`).

---

## 4. Bugs found & fixed during NPU verification

Both found by reproducing the failure and diffing the port against the main-line
arch35 reference (which compiles and is the source of truth for small-head
codegen under cannbot_dsl 0.8.2). Full detail in `patched/CHANGELOG.md` §6.

- **Bug 3 — `tile_slice` compile failure (also regressed 64-head).** The port
  used explicit `tile_slice(tensor, (count, dim), (offset,0))` /
  `make_layout((count,...))` with a runtime `count`, which lowers to a dynamic
  `cannir.tile` leaf with no alignment declaration → verifier rejects
  (`tile leaf 0 must be a positive compile-time constant or carry a TileType
  alignment declaration`). Two such sites in `Vector.fd_reduce` are not
  `full_heads`-gated, so 64-head regressed. Fix: use Python slice indexing
  (`tensor[off:off+count, ...]`, which carries alignment) and main-line's
  `rr.vgather_reg` gather; gate/align all small-head write paths to main-line.
- **Bug 4 — 8-head FD reduction output `nan`.** `Vector.softmax_rest_full`
  lacked main-line's `head_rows` bound on the score loops and the wider
  `state_mask`, so for 8-head (4 valid heads per AIV half) rows 4..15 were
  computed from uninitialized lanes, staged into the FD workspace, and poisoned
  the unmasked 16-lane max/sum reduction. Only the FD path read those lanes;
  64-head (all 16 valid) and 8-head non-FD were unaffected. Fix: align
  `softmax_rest_full` to main-line (`head_rows`, `state_mask`, bounded loops).

De-risk that confirmed feasibility before fixing: main-line arch35's
`_compile_mqsmla(head_bucket=64)` and `(head_bucket=32)` both compile under the
deployed cannbot_dsl 0.8.2, so dynamic-N1 is supported when written the
main-line way — the bugs were purely port divergences.

---

## 5. Honestly blocked items

These are **not** verified and cannot be verified in this environment; they are
documented rather than claimed as passing.

1. **AOT native rebuild / require-mode — UNBLOCKED and NPU-verified.**
   The prior "blocked" diagnosis (no DS41 source repo / `run-build.sh`) was
   wrong: the deployed `ops/` package *is* the compilable source, and
   `cannbot_dsl.aot.build()` compiles in-container. Rebuilt **72 mqsmla
   variants** (60 six-head `head_bucket=64` + 12 bucket-32 `head_bucket=32`,
   bucket-32 restricted to `addr_mode='off'`) from the patched source into
   `ops/_native_tp8_mqsmla`, then appended a second
   `register_directory(...)` to `ops/__init__.py` (the original `_native`
   keeps serving the other 3 ops; repeated registration is inert). Reproducible
   build: `tests/aot_build_mqsmla.py`.

   **Environment bug that had to be worked around** (container `shh_tilelang_adapt`,
   not the operator): two cannbot-dsl installs coexist with inconsistent naming
   — CANN-bundled 0.8.4 (package dir `cannbotdsl`) is first on `sys.path` and
   is what `importlib_metadata.distribution("cannbot-dsl")` returns, while the
   actually-imported package is 0.8.2 (package dir `cannbot_dsl`). 0.8.2's
   `_runtime_identity()` (`core/compiler/cache_key.py`) has internally
   inconsistent hardcoded prefixes: the `.so` filter accepts `cannbot_dsl` /
   `cannbot_dsl.libs` but the Python-package guard checks
   `"cannbotdsl/__init__.py"` (no underscore). So for the 0.8.4 dist the `.so`
   entries are filtered out (`"no native runtime"`) and for the 0.8.2 dist the
   package guard fails (`"no Python package"`). `compile_to_artifact` swallows
   that, leaves `cache_key=None`, and `publication.Collection.record` then
   rejects every artifact with `collection requires a persistent,
   content-addressed Provider` — reproduced on the unmodified shipped op `qli`,
   proving it is environmental, not caused by our patch. Fix (reversible):
   patched `cache_key.py` L369 to also accept `cannbot_dsl/__init__.py`
   (backup `cache_key.py.bak_tp8`), and the build script selects the 0.8.2 dist
   matching the imported package and monkeypatches `_runtime_distribution` to
   return it. Note also the attachment's `collectors=[site]` is wrong —
   `collectors` is a single path (`discover` does `Path(collectors).resolve`),
   so pass `collectors=site`.

   **Verified under `CANNBOTDSL_NATIVE_BINARY_MODE=require`**
   (`logs/p3_native_require_after_aot.log`, all on card 0):
   - 64-head regression → PASS (BF16 100%, max_abs 2.4e-4)
   - 8-head equivalence (ORI_SPARSE / ORI_CMP_SPARSE small, ORI_CMP_SPARSE FD
     fdUsed=44) → 3/3 PASS, shard_eq 100%, eq_max 0
   - 8-head ACL graph capture/replay → ALL PASS (eager==capture==replay)
   - **`NativeBinaryError` count: 0**; **`required but not found` count: 0**
     (previously both 64- and 8-head raised this).

2. **8-card status — hardware unblocked; operator-level verified, model-level
   e2e still missing.** On 2026-12-13 all 8 NPUs were `OK` and 8-rank HCCL
   all_reduce/all_gather passed. `tests/tp8_distributed_8card.py` (one rank per
   NPU, one 8-head shard per rank, HCCL result aggregation) passed 3/3 cases
   including FD under require-mode AOT; see
   `logs/p4_hccl_8rank_retry.log` and `logs/p4_tp8_distributed_8card.log`.
   **Model smoke:** a 5-layer BF16 dummy-weight model now completes a real
   vLLM/vllm-ascend forward at both TP1 and TP8; all TP8 ranks use 8 local
   heads (`logs/model_smoke/tp1_bf16.log`, `tp8_heads.log`).
   **Still open:** the spec §10.5 same-weight TP1-reference numerical comparison
   + DSpark + 1000-replay e2e. `tests/e2e/pull_request/eight_card/test_dsv41_mqsmla_tp8.py`
   was never created, and the upstream `test_layers.py` is NVIDIA-only, so the
   Ascend version must be implemented. Caveat: concurrent HCCL benchmarks by
   another user on cards 4–7 caused transient `16666 already bound` / AICPU
   `threadArray nullptr` init failures; run multi-rank tests on exclusive cards
   with a distinct `HCCL_IF_BASE_PORT`.

3. **LSE AOT (`return_softmax_lse=True`) — not published, not in TP8 scope.**
   vllm TP8 uses `return_softmax_lse=False`. Spec requires the host to reject
   LSE unless an LSE profile is published; not exercised.

---

## 6. Deliverables inventory (`TP_adapt_outdir/`)

```
patched/        patched sources (compute, metadata, vllm, experimental) + CHANGELOG.md
diffs/          unified diffs vs baseline for every source change
logs/           all NPU verification logs + environment + require-mode demo
profiles/       native_keys_tp8.md, tp8_mqsmla_profile.proposed.json
report/         this report
tests/          tp8_harness.py, tp8_equivalence.py, tp8_graph.py,
                deploy_ds41.sh, run_verify.sh, _diag_nan.py
baseline/       pre-port snapshots (for diffing)
```

Reproduce verification:
```bash
# host: deploy patched compute+metadata into container
bash TP_adapt_outdir/tests/deploy_ds41.sh
# host: run full suite (64-head regression, 8-head equivalence incl. FD, 8-head graph)
cd TP_adapt_outdir && DEVICE=npu:0 bash tests/run_verify.sh
```

---

## 7. Constraints confirmed preserved

- Module constant `N1 = 64` unchanged → FD workspace stride (`FD_O_ELEMS=N1*D`,
  `FD_MS_ELEMS=2*N1`) never compressed to 8 (verified at deploy: `module N1 = 64`).
- `quant_mode=1` enforced (unchanged).
- No `tp_size`/`tp_rank`/`head_offset`/HCCL in any signature — TP8 head
  partitioning is done by the caller slicing `q`/`sinks` to local heads, not by
  the op.
- Bucket-32 restricted to `addr_mode='off'`; `head_bucket` is in the compile
  cache key (8 and 64 never share a binary).
- Main-line reference and host `ops-transformer` were not modified.
