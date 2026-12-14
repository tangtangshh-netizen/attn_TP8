# mqsmla TP8 (8 local Q heads) Back-port — Patch Changelog

Back-ports the main-line arch35 DSL's **small-head / head_bucket=32** capability
into the deployed DS41 `mqsmla` compute + metadata so **TP8 (8 local Q heads)**
works on Ascend 950, while **keeping DS41's `quant_mode=1` ABI**.

Authoritative spec: `design_TP_doc/mixed_quant_sparse_flash_mla_TP8_软件规格书.md`
(§7 supported-head-matrix, §16 FD/AIV layout). References below cite the
constraints numbered in the task handoff.

---

## 1. Compute — `ops_pkg/mixed_quant_sparse_flash_mla.py`

### 1.1 Module / Matmul (kept `N1=64` as the fixed FD stride)
- Module const `N1` comment updated to "Maximum Q heads / fixed FD stride"
  (baseline L137). `N1=64` is **not** changed — it is the fixed FD workspace slot
  stride (constraint 4: FD is never compressed).
- Added `_FD_LSE_NEG_INF = _FD_NEG_INF` alias (baseline lacked the constant; the
  zeroed-empty-row LSE path is currently dead in DS41, so aliasing is safe).
- `Matmul.__init__` gains `full_heads=True`; `Matmul.load_q_wide` non-full branch
  loads `lower=(q.shape[0]+1)//2` rows into `q_lo[0:lower]` and
  `upper=q.shape[0]//2` into `q_hi[0:upper]` (constraint 5: 16-lane staging with
  unused lanes isolated).

### 1.2 `Vector` small-head write/gather paths (the 3 write paths — see §4)
- `__init__` gains `full_heads=True, has_sinks=True, num_heads=64`.
- New `head_count()` / `head_start()`: two-AIV split
  **left = `(N1+1)//2`, right = `N1//2`** (constraint 10).
- New `_finalize_tail_o(o_tile_gm, half)`: writes only `count=head_count()` rows
  at runtime `out_h0=head_start()` (patched L898).
- New `_store_lse(...)`: full → `tile_vec_m` rows; non-full → `count` rows
  (patched L908).
- New `load_sinks(sinks_gm)`: non-full loads `[h0, h0+count)` slice
  (patched L922).
- `finalize_o` wraps existing logic in `if const_expr(self.full_heads)`;
  `else` → `_finalize_tail_o` (patched L946).
- `finalize_empty` gains `zero_lse=False`; non-full output branch zeros only
  `count` rows (patched L974); LSE uses `_store_lse` with
  `_FD_LSE_NEG_INF` / sinks / zeros (patched L988).
- `update_o` overrides `head_rows = head_count()` when not full (constraint 5).
- `fd_reduce(self, ..., sub, h0, count)` (patched L1052): `local_start` computed
  from `h0`/`sub`; LSE → `_fd_lse_to_ub(..., local_start, count)` then store
  `count` rows at `row*num_heads+h0`; output → `tile_slice(out_gm,(count,D),
  (row*num_heads+h0,0))` from `tile_slice(out_view,(count,D),(local_start,0))`.
  FD **workspace** reads keep the fixed `N1 // tile_vec_m` stride (constraint 4).
- `_fd_acc_max_save` / `_fd_acc_sum` gain `sub`; index reads use
  `sub * tile_vec_m` (not `subblock_idx * tile_vec_m`).
- `_fd_lse_to_ub(self, lse_buf, local_start, count)`: non-full gather copies
  `[local_start:local_start+count]` to the front of `lse_buf`.

### 1.3 `MqsmlaKernel` plumbing
- `__call__` sets `self._num_heads = sinks_gm.shape[1]`,
  `self._query_rows = ori_idx_gm.shape[0]`; `__init__` gains `full_heads` and
  forwards to `Matmul`.
- New `num_heads()` accessor; `query_view` / new `output_view` reshape
  `[T*N1, D]` → `[T, N1, D]` using runtime `num_heads()` for the non-full path
  (constraint 9: Q/O flatten uses actual `T*N1`, out shape follows q, LSE `[N2,T,N1]`).
- Sinks load replaced with `self.vector.load_sinks(self._sinks)`.
- Empty-row & `stage_update` LSE base uses `m_idx*num_heads + subblock_idx*((num_heads+1)//2)`.
- FD dispatch (patched L1592-1634): reads runtime `fd_h0`/`fd_heads` from metadata;
  splits `[fd_h0, fd_h0+fd_heads)` at `half_heads=(num_heads+1)//2` into `sub=0/1`
  chunks, calling `fd_reduce(..., sub, head, chunk_end-head)`. Robust to ranges
  that cross the AIV boundary.

### 1.4 Compile / cache / export (constraints 7–8)
- `_head_bucket(num_heads)` → `64 if num_heads==64 else 32` (patched L3514).
- `_select_addr_mode(..., num_heads=64)` early-returns `"off"` when
  `num_heads != 64` (constraint 6: 64-only address-mode optimizations gated).
- `_get_compiled_kernel(..., num_heads=64)` (patched L3576) forwards `num_heads`
  to `_select_addr_mode` and `head_bucket=_head_bucket(num_heads)` to
  `_get_compiled_variant`.
- `_get_compiled_variant(..., head_bucket=64)` (patched L3608): guard raises if
  `head_bucket != 64 and addr_mode != "off"`; **cache `key` includes `head_bucket`**
  (constraint 7).
- `_compile_mqsmla(..., head_bucket=64)` (patched ~L3645):
  `heads = N1 if head_bucket==64 else Dim("N1", min=1, max=head_bucket)`
  (patched L3657-3660); all Q / cmp-Q / sinks / LSE `TensorSpec`s use `heads`
  (constraint 9); trailing `head_bucket` Constexpr passed to `cannbot_dsl.compile`.
  **`head_bucket` is compile-time only** — it is NOT added to the runtime
  `compiled(...)` launch in the public function.

### 1.5 Public function + host gate
- **Host gate** (baseline L2948 → patched L3135):
  `if n1 != N1:` → `if n1 not in (8, N1):` with updated message
  (constraint 2: host validation = `{8, 64}` only). `quant_mode=1` enforcement
  (patched L3121) is unchanged (constraint 1).
- `sinks` validation already uses dynamic `(n1,)` (patched L3226) — no change.
- Public function passes `num_heads=n1` to the workspace `_select_addr_mode` call
  (per prior edit) **and** to `_get_compiled_kernel(...)` (baseline L3583 →
  patched L3820, added `num_heads=n1` at L3830).
- Error/help text `num_heads_q=64` → `num_heads_q in {8, 64}` (patched L3236).

### 1.6 Export (constraint 8)
- `export_mqsmla` (baseline L3613 → patched L3853): loop now iterates
  `head_bucket in (64, 32)` (patched L3861); bucket 32 restricts `addr_modes` to
  `("off",)` (the `_get_compiled_variant` guard enforces this too).

---

## 2. Metadata — `ops_pkg/mixed_quant_sparse_flash_mla_metadata.py`

`MQSMLA_METADATA_TOTAL_SIZE = 1024` and all FA/FD buffer sizing constants are
**unchanged** (constraint 8: fixed-size FA/FD buffer). Only the FD **head-range**
fields become dynamic.

### 2.1 Plumb `num_heads_q` into the AICPU kernel
- `_MqsmlaMetadataArgs` gains `num_heads_q: I32` (baseline class ended at
  `support_fd: I32` L128 → new field patched L129). It is a **runtime scalar**, so
  the single cached AICPU binary serves both 8 and 64 (no recompile, no cache-key
  change).
- Public function launch adds `num_heads_q=int(num_heads_q)` (baseline `support_fd=(`
  L635 → patched L663).

### 2.2 FD head-range dispatch — `_md_selective_fd_72` (constraint 10)
- Baseline L266-267 hard-coded `FD_M_START = 32*half`, `FD_M_NUM = 32`.
- Patched L260-274: `half_heads = (a.num_heads_q + 1) // 2`;
  `FD_M_START = half * half_heads`;
  `FD_M_NUM = half_heads + (a.num_heads_q - 2*half_heads) * half`.
  → 64 heads: `[0,32)/[32,64)`; 8 heads: `[0,4)/[4,8)`; seamless cover `[0,N1)`.

### 2.3 FD head-range dispatch — general kernel `_mqsmla_metadata_kernel` (constraint 10)
- Baseline L477 comment + L492-493 hard-coded `(j%2)*32` / `32`.
- Patched L484-489: comment + `half_heads = (a.num_heads_q + 1) // 2`.
- Patched L503-506: `FD_M_START = (j%2)*half_heads`;
  `FD_M_NUM = half_heads + (a.num_heads_q - 2*half_heads)*(j%2)`.
  Pure arithmetic (no runtime branch) — AICPU-JIT friendly.

### 2.4 Validation gate
- Baseline L580-583: `if (...) != (64, 1, 512, 1):` →
  patched L593-604: accepts `num_heads_q in (8, 64)` with
  `num_heads_kv=1, head_dim=512, quant_mode=1` (constraint 1: `quant_mode=1` kept;
  constraint 2: host gate `{8, 64}`).

### 2.5 Test/reference side — `experimental/.../tests/metadata_python.py` (sync with §2.2 / §2.3)
- The main-line **Python test-golden** metadata builder must mirror the deployed
  metadata patch; otherwise 8-head golden comparisons fail because the golden
  still splits the FD range at the hard-coded `32` boundary.
- Baseline `_md_selective_fd_72`: `FD_M_START = 32 * half`, `FD_M_NUM = 32`;
  baseline general `_plan`: `FD_M_START = (j % 2) * 32`, `FD_M_NUM = 32`.
- Patched: both sites compute `fd_left = (num_heads_q + 1) // 2`,
  `fd_right = num_heads_q // 2` and dispatch accordingly; `build_metadata(...)`
  gains a `num_heads_q=64` kwarg plumbed into the args struct. (diff: +10 / −4)
- Location note: this file lives under `ops-transformer/` (a **read-only
  reference** by project rule). The change is an **uncommitted working-tree
  modification** — `git -C ops-transformer status` shows ` M`, mtime
  2026-12-11 11:27, and it pre-dates the current session. An identical copy is
  archived at `TP_adapt_outdir/patched/experimental/metadata_python.py`; the
  pre-change version is backed up at
  `TP_adapt_outdir/baseline/experimental/metadata_python.py.orig`.
  Revertible via
  `git -C ops-transformer checkout -- experimental/attention/mixed_quant_sparse_flash_mla_dsl/tests/metadata_python.py`.

---

## 3. `py_compile` result

`/usr/bin/python3 -m py_compile` passes for both patched files.
**Note:** `py_compile` checks syntax only — annotations like
`cannbot_dsl.Constexpr[int]` are not evaluated, so a clean compile does **not**
prove runtime/NPU correctness (that is the lead's NPU verification scope).

---

## 4. Risks / NEEDS NPU VERIFICATION

All four are write-path / indexing hazards where an off-by-one would corrupt
output silently. They mirror the exact areas main-line touched and are copied
faithfully, but DS41's fork diverges in module naming and a few constants, so
NPU confirmation is required:

1. **Normal output write** — `Vector._finalize_tail_o` (patched L898) +
   `MqsmlaKernel.output_view` (runtime-strided `[T, N1, D]` reshape). Verify
   N1=8 writes exactly heads `[0,4)` from AIV0 and `[4,8)` from AIV1, no overlap,
   no out-of-bounds past `N1`.
2. **Empty-row output write** — `Vector.finalize_empty` non-full branch
   (patched L974): zeros only `count` real rows; must not overwrite valid
   neighboring heads. Verify LSE (sinks / neg-inf) is stored at the right base.
3. **FD reduction write** — `Vector.fd_reduce` (patched L1052) +
   `_fd_lse_to_ub` gather. Verify the fixed 64-stride FD workspace is read with
   the right `sub` half and only `count` rows are written to runtime-strided
   output/LSE. Confirm `local_start` indexing for both halves.
4. **AIV head split** — `head_count`/`head_start` (patched L882) and the kernel
   FD dispatch `sub`/`chunk_end` loop (patched L1609). Verify 8-head produces
   `[0,4)/[4,8)` (left `(N1+1)//2=4`, right `N1//2=4`) and that the FD metadata
   `[fd_h0, fd_h0+fd_heads)` ranges from §2 are consumed correctly by this loop
   (including the cross-half-split safety path).

Also verify: `tile_vec_m=16` staging loads only valid Q rows (`load_q_wide`
non-full branch) and that unused UB lanes never leak to GM.

---

## 5. NEEDS LEAD DECISION / documented deviations

1. **`_head_bucket` simplification** — main-line supports 3 buckets
   (`32` for ≤32, `63` for 33–63, `64` for ==64). DS41 gates `{8, 64}` only, so
   the simplified `64 vs 32` is sufficient and the `63` bucket is dead code under
   the host gate. If a future release opens 9–63 heads, add the `63` bucket
   (main-line `_head_bucket` is the reference).
2. **`_FD_LSE_NEG_INF` aliased to `_FD_NEG_INF`** — baseline lacked the constant;
   the zeroed-empty-row LSE path is currently dead in DS41 (no `seqused_q`
   zeroed-empty-row branch). If that path is later enabled, confirm
   `_FD_LSE_NEG_INF` (NaN vs neg-inf) semantics match the intended behavior —
   main-line uses a distinct NaN constant.
3. **AICPU kernel JIT with new scalar field + stale-binary guard** —
   `num_heads_q: I32` is added to `_MqsmlaMetadataArgs` and passed as a launch
   kwarg, following the exact pattern of existing scalars (`rows`, `blocks`, …).
   **Correction:** a prebuilt binary *does* ship at
   `ops/_aicpu/mqsmla_metadata_kernel.so`, and `_get_compiled_metadata`
   originally loaded it unconditionally — which would silently ignore the new
   scalar (the launch accepts unknown kwargs without erroring) and run the old
   64-head FD split. `_get_compiled_metadata` was patched to load the `.so`
   only when it is newer than this source file; otherwise it JIT-recompiles
   from the current source and persists the fresh binary. Verified the
   `cannbot_dsl.aicpu` toolchain accepts the added scalar (JIT compiles in
   ~1–40 s and executes the dynamic FD split).
4. **`SELECTIVE_FD_72` plan with N1=8** — the 72-row/32-block selective plan is
   head-count-agnostic except for the FD split (now fixed to `[0,4)/[4,8)`).
   Confirm the lead wants this plan enabled for 8 heads or whether it should be
   gated to N1=64.

---

## 6. Bug fixes applied during NPU verification (post initial port)

The initial port compiled neither bucket. Two compile/correctness bugs were
found and fixed by diffing against the main-line arch35 reference:

### 6.1 Bug 3 — `tile_slice` on a runtime-shaped dynamic dim (compile failure)
- **Symptom:** both 64-head (regression!) and 8-head failed JIT compile with
  `cannir.tile_slice op tile leaf 0 must be a positive compile-time constant or
  carry a TileType alignment declaration` on a slice with dynamic shape
  `tile<(-1, 512)>`.
- **Root cause:** the port rewrote main-line's small-head GM writes using
  explicit `tile_slice(tensor, (count, dim), (offset, 0))` /
  `make_layout((count, ...))` where `count` is a runtime value; in cannbot_dsl
  0.8.2 this lowers to a dynamic `cannir.tile` leaf with no alignment
  declaration, which the verifier rejects. Two such sites in `Vector.fd_reduce`
  are **not** gated by `full_heads`, so the bad IR was emitted for the 64-head
  variant too (the 64-head regression). (`full_heads` does fold to a real
  Python `bool` constexpr, so pruning was not the cause.)
- **Fix:** aligned the port to main-line's proven form — replace explicit
  runtime-count `tile_slice`/`make_layout` with Python slice indexing
  (`tensor[off:off+count, ...]`, which carries the alignment declaration) in
  `_finalize_tail_o`, `_store_lse`, `load_sinks`, `finalize_empty`, and the two
  ungated `fd_reduce` sites; replace the broken `Buffer`+`mem_copy` gather in
  `_fd_lse_to_ub` with `rr.vgather_reg(lse, rr.varange(local_start, ...))` +
  `update_mask(count)`; make `head_count` `@jit` and `head_start` pure
  arithmetic; add the missing `.view(num_heads(), tile_d)` collapse in
  `MqsmlaKernel.output_view` small-head branch.

### 6.2 Bug 4 — 8-head FD reduction produced `nan` (correctness)
- **Symptom:** 8-head with active FD (`fdUsedVecNum=44`, shape S1=32) output
  contained `nan` (BF16 pass 71.45%); 64-head FD was correct (100%); 8-head
  non-FD was correct.
- **Root cause:** `Vector.softmax_rest_full` was missing main-line's `head_rows`
  local (main-line L804–806) that bounds the per-head-row score loops
  (main-line L881/L938) and the wider `state_mask = update_mask(2*tile_vec_m)`
  store mask. The port looped over all `tile_vec_m=16` rows, so for 8-head
  (each AIV half owns only `count=4` valid heads) rows 4..15 were computed from
  uninitialized lanes and staged into `sm_max`/`sm_sum`. `stage_partial` stages
  all 16 lanes into the FD workspace and `_fd_acc_max_save`/`_fd_acc_sum` reduce
  over all 16 lanes unmasked → garbage poisoned max/sum → `nan` in `res_o` and
  `vlog(sm_sum)`. Non-FD only reads the valid `count` lanes (via
  `_finalize_tail_o`), so it was unaffected; 64-head has all 16 lanes valid.
- **Fix:** aligned `softmax_rest_full` to main-line — add `head_rows` local
  (bound to `head_count()` for the non-full path), add the wider `state_mask`
  for the 4 init/rescale stores, and bound both score loops to `head_rows`.

After both fixes: 64-head and 8-head both compile; 8-head FD is `nan=False`,
pass 100%. See §7 for measured results.

---

## 7. Verification (measured on Ascend 950, card 0)

All results are from real NPU runs; logs under `TP_adapt_outdir/logs/`:

| Check | Result | Log |
|---|---|---|
| 64-head regression (ORI_CMP_SPARSE) | PASS, BF16 100%, max_abs 2.4e-4 | `p1_64head_regression.log` |
| 8-head equivalence ORI_SPARSE small (fdUsed=0) | PASS, shard_eq 100%, eq_max 0, empty_zero, lse_max 0 | `p1_8head_equivalence.log` |
| 8-head equivalence ORI_CMP_SPARSE small (fdUsed=0) | PASS, shard_eq 100%, eq_max 0 | `p1_8head_equivalence.log` |
| 8-head equivalence ORI_CMP_SPARSE **FD** (fdUsed=44) | PASS, shard_eq 100%, eq_max 0, empty_zero, lse_max 0 | `p1_8head_equivalence.log` |
| 8-head ACL graph capture/replay (small + FD) | PASS, eager==capture==replay (max_abs 0.0) | `p3_graph_8head.log` |
| FD-path nan regression check (64 vs 8) | both `nan=False`, pass 100% | `fd_nan_fix_diag.log` |
| CMP_SPARSE (cmp-only) | SKIPPED — deployed DS41 hard-requires ori_kv (out of scope) | `p1_8head_equivalence.log` |
| **require-mode: 64-head regression** (`CANNBOTDSL_NATIVE_BINARY_MODE=require`) | **PASS**, BF16 100%, max_abs 2.4e-4, **zero `NativeBinaryError`** | `p3_native_require_after_aot.log` |
| **require-mode: 8-head equivalence + ACL graph** | **PASS** — 3/3 equivalence (incl. FD fdUsed=44) + graph ALL PASS, **zero `NativeBinaryError`** | `p3_native_require_after_aot.log` |

`CMP_SPARSE` was skipped (not failed): the deployed op raises
`if ori_kv is None: raise ValueError("ori_kv is required")` — this check is
byte-identical in baseline and patched (pre-existing deployed-op limitation;
cmp-only / has_ori=False is not exposed by this DS41 version).

### vllm-ascend unit tests (P2)
18 passed (15 existing + 3 new `test_a5_tp8_head_isolation.py`). Log:
`p2_vllm_ut.log`.

---

## 8. Honestly blocked items (not verified / cannot verify here)

1. **AOT native rebuild / require-mode — UNBLOCKED and NPU-verified (post-port).**
   The deployed `ops/` package is the compilable source; rebuilt 72 mqsmla
   variants (60 six-head + 12 bucket-32) from the patched compute source into
   `ops/_native_tp8_mqsmla` via `cannbot_dsl.aot.build` and registered it
   incrementally in `ops/__init__.py`. Reproducible: `tests/aot_build_mqsmla.py`.
   Required working around a container cannbot-dsl dual-install / naming bug
   (0.8.4 metadata vs 0.8.2 import; `cache_key._runtime_identity` prefix
   inconsistency — patched L369, backup `cache_key.py.bak_tp8`) and the
   attachment's wrong `collectors=[site]` (must be `collectors=site`). Require
   mode verified: 64-head / 8-head equivalence / 8-head graph all PASS with
   **zero `NativeBinaryError`** (`logs/p3_native_require_after_aot.log`). See
   report §5 for the full root-cause write-up.
2. **8-card — hardware UNBLOCKED; multi-rank operator-level TP8 VERIFIED.**
   On 2026-12-13 all eight NPUs report `OK` (NPU5 included) and an 8-rank HCCL
   all_reduce/all_gather check passed (`logs/p4_hccl_8rank_retry.log`). New
   `tests/tp8_distributed_8card.py` runs one rank per NPU, each computing its
   own 8-head shard, and passes 3/3 cases (ORI_SPARSE, ORI_CMP_SPARSE small,
   and FD `fdUsed=44`) under `CANNBOTDSL_NATIVE_BINARY_MODE=require`:
   cross-rank inputs identical, shard-vs-64-head pass 100% / eq_max 0,
   per-rank golden 100%, `NativeBinaryError=0`
   (`logs/p4_tp8_distributed_8card.log`). The old "card 5 dead / all runs
   single-card" statement is obsolete.
3. **Minimal 5-layer model forward smoke — TP1 and TP8 PASS (2026-12-13).**
   `tests/model_smoke/` builds a local truncated DS41 config (64×512 attention
   geometry unchanged; experts/FFN reduced only to fit memory) with BF16 dummy
   weights and runs real vLLM + vllm-ascend prefill/decode eager. TP8
   initialized all 8 HCCL ranks and every rank reported `n_local_heads=[8]`.
   Logs: `logs/model_smoke/tp1_bf16.log`, `tp8_bf16.log`, `tp8_heads.log`;
   zero `NativeBinaryError`. This is **not** a numerical TP1-vs-TP8
   equivalence result because stock dummy weights differ between TP1 and TP8.
4. **Full model-level 8-card e2e (spec §10.5) — NOT IMPLEMENTED.**
   `tests/e2e/pull_request/eight_card/test_dsv41_mqsmla_tp8.py` does not exist
   in host or container vllm-ascend; the upstream NVIDIA `test_layers.py`
   (`vllm.models.deepseek_v41.nvidia.*`, capability 103) cannot run on Ascend.
   A global-64-head deterministic weight loader + TP1 hidden/logits reference,
   DSpark target/draft and 1000-replay coverage still need an Ascend-native
   implementation. Separately, an FP8 dummy-weight run hit an unrelated
   `_wo_a_bmm` / `npu_transpose_quant_batchmatmul` IndexError at prefill;
   BF16 was used to isolate the TP8 attention path.
5. **LSE (`return_softmax_lse=True`) AOT — not published / not in TP8 scope.**
   vllm TP8 uses `return_softmax_lse=False`. The host side must reject LSE
   unless an LSE profile is published (spec §661); not exercised.
