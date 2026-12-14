# DS41 mqsmla — TP8 Native Binary Key List

The deployed DS41 compile cache key (see `ops/mixed_quant_sparse_flash_mla.py`,
`_get_compiled_variant`) is the tuple:

```
(has_cmp, has_ori_length, has_cmp_length, has_lse, addr_mode, head_bucket)
```

This matches the main-line key (spec §"完整 native key") minus DS41's unused
`layout_kv` / `pa_fast` / `has_ori` fields (DS41 is PA_BBND-only and requires
ori_kv, so those are constant). `head_bucket` is the new TP8 dimension.

## Variants the TP8 back-port adds / requires (head_bucket = 32)

`export_mqsmla` iterates `head_bucket in (64, 32)`; bucket 32 is restricted to
`addr_mode = "off"` (enforced by `_get_compiled_variant` guard). Full enumeration
for bucket 32 (12 variants):

| # | has_cmp | has_ori_length | has_cmp_length | has_lse | addr_mode | head_bucket | vllm TP8? |
|---|---------|----------------|----------------|---------|-----------|-------------|-----------|
| 1 | True    | True           | True           | True    | off       | 32          | no (LSE)  |
| 2 | True    | True           | True           | False   | off       | 32          | **yes**   |
| 3 | True    | True           | False          | True    | off       | 32          | no (LSE)  |
| 4 | True    | True           | False          | False   | off       | 32          | **yes**   |
| 5 | True    | False          | True           | True    | off       | 32          | no (LSE)  |
| 6 | True    | False          | True           | False   | off       | 32          | **yes**   |
| 7 | True    | False          | False          | True    | off       | 32          | no (LSE)  |
| 8 | True    | False          | False          | False   | off       | 32          | **yes**   |
| 9 | False   | True           | False          | True    | off       | 32          | no (LSE)  |
|10 | False   | True           | False          | False   | off       | 32          | **yes***  |
|11 | False   | False          | False          | True    | off       | 32          | no (LSE)  |
|12 | False   | False          | False          | False   | off       | 32          | **yes***  |

`*` has_cmp=False (ori-only) — exported for completeness, but DeepSeek MLA vllm
TP8 uses ori+cmp KV, so the realistic TP8 set is variants 2/4/6/8 (has_cmp=True,
has_lse=False).

vllm TP8 sets `return_softmax_lse=False` (spec: LSE only tested when an LSE
profile is explicitly published; not in TP8 scope), so the 6 `has_lse=False`
rows (2,4,6,8,10,12) are the ones that must hit `installed_hit` under require
mode.

## Shipped state (honest)

- The installed DS41 wheel ships **60 precompiled AOT variants** under
  `ops/_native/operators/mqsmla/variants/`, **all built from the original
  64-head-only source** (head_bucket=64 only).
- Patching the compute source changes the source digest → every `binary_key`
  changes, so even the 64-head variants no longer match a shipped AOT under
  require mode.
- **No bucket-32 AOT variant is shipped.** Under
  `CANNBOTDSL_NATIVE_BINARY_MODE=require`, an 8-head call raises
  `NativeBinaryError: Native binary required but not found` (see
  `logs/p3_native_require.log`).
- Require-mode control: with the **baseline (unpatched) source**, a 64-head
  call under require mode **does hit** an installed binary (exit 0, PASS,
  ~4.5s — uses AOT), proving the mechanism and the shipped 64-head AOT are
  valid; only the patched/32-bucket binaries are missing.

## Missing binary_keys observed at runtime (patched source)

These are SHA256 digests of (patched source + call contract); they change if the
source changes again, so they are illustrative, not stable:

- 64-head (patched): `08dd55a377c450171317df22c35f22bb32813a24df9191653c0bf8a854b2daeb`
- 8-head  (patched): `b785c85b8d4c33598737bd7ebd2c2332effd213ca747e62ac97cf360c508d1d9`

## Unblocking (out of scope — blocked)

To make require-mode hit for TP8, rebuild the native wheel from the patched
source with a profile that includes the bucket-32 variants above:

```
CANNBOTDSL_DS41_PROFILES=<ABSOLUTE_TP8_PROFILE_JSON> ./run-build.sh --group ds41
```

This is **blocked** in the current environment: the DS41 source repo and the
native build chain (`run-build.sh`, `build_cannbotdsl.py` invocation) are not
present — only the installed package is available. Only JIT (default mode) is
verified here.
