# 代码格式与必要检视报告

## 1. 检视概览

- **生成时间**：2026-12-14 23:20 CST
- **检查对象**：`cannbot_gen_workdir/mixed_quant_sparse_flash_mla/` 下的 `mixed_quant_sparse_flash_mla.py`、`test_mixed_quant_sparse_flash_mla.py`、`design.md`
- **文件类型**：Python、TileLang DSL、Markdown
- **代码侧别**：Kernel + Host 混合；Markdown N/A
- **检视规则**：`tilelang-red-line.md`、`tilelang-moe-quant.md`、`tilelang-perf.md`、`python-secure.md`、`doc-style.md`。17 组、42 个文件—条例项均已提交；G01 的 3 个条例各有一份补验重复 YAML。assembler 原始统计为总 45、PASS 25、FAIL 7、SUSPICIOUS 13；按 `(group, canonical_id)` 去重后为 **42 项：PASS 25、FAIL 5、SUSPICIOUS 12**。重复项不代表新增问题。接入专项见 `vllm_integration_review.md`。
- **条例结果数**：42（去重；原始 YAML 45，含 G01 三份重复提交）
- **格式检查YAML数**：1

## 2. 检查摘要

- 格式检查结果：PARTIAL 1

| 语言 | 文件数 | Lint问题数 | 格式问题数 | 必要Review问题数 |
|---|---:|---:|---:|---:|
| Python / TileLang | 2 | 9 | 2 | 18 |
| C/C++ | 0 | — | 0 | 0 |
| Markdown | 0 | — | — | 2 |
| 其他/无法分类 | — | — | — | 0 |
| **合计** | 2 | 9 | 2 | 20 |

### 格式检查工具

| 工具 | 版本/状态 |
|---|---|
| ruff | 0.16.8（available） |
| clang-format | not_applicable |

### 未检查文件

- ../cannbot_gen_workdir/mixed_quant_sparse_flash_mla/design.md：Markdown 不运行格式工具，由 references/doc-style.md 检视

## 3. Python Lint与格式问题

### ../cannbot_gen_workdir/mixed_quant_sparse_flash_mla/mixed_quant_sparse_flash_mla.py

#### Lint问题（按Ruff代码分组）

| Ruff代码 | 总数 | 示例（最多3处） | 描述 | 修复建议 |
|---|---:|---|---|---|
| C408 | 1 | L328:             side_args = dict( | Unnecessary `dict()` call (rewrite as a literal) | Rewrite as a literal |
| I001 | 1 | L13: import math | Import block is un-sorted or un-formatted | Organize imports |
| RUF059 | 1 | L495:     rows, heads, dim = q.shape | Unpacked variable `dim` is never used | Prefix it with an underscore or any other dummy variable pattern |
| SIM117 | 1 | L217:         with T.SimtVF(threads=128): | Use a single `with` statement with multiple contexts instead of nested `with` statements | Combine `with` statements |

#### 格式问题

- 具体问题：需要Ruff格式化

```diff
--- /home/s00910136/tilelang_adapt/cannbot_gen_workdir/mixed_quant_sparse_flash_mla/mixed_quant_sparse_flash_mla.py
+++ /home/s00910136/tilelang_adapt/cannbot_gen_workdir/mixed_quant_sparse_flash_mla/mixed_quant_sparse_flash_mla.py
@@ -125,12 +125,8 @@
                 with T.SimtVF(threads=128):
                     for d in T.Parallel(HEAD_DIM):
                         group = d // group_size
-                        scale_lo = T.Cast(
-                            "uint16", raw[scale_offset + 2 * group]
-                        )
-                        scale_hi = T.Cast(
-                            "uint16", raw[scale_offset + 2 * group + 1]
-                        )
+                        scale_lo = T.Cast("uint16", raw[scale_offset + 2 * group])
+                        scale_hi = T.Cast("uint16", raw[scale_offset + 2 * group + 1])
                         scale_bits = scale_lo | (scale_hi << 8)
                         scale = T.reinterpret("bfloat16", scale_bits)
 
@@ -145,35 +141,17 @@
                                 (packed >> 4) & 15,
                             )
                             magnitude = code & 7
-                            value_f32 = T.if_then_else(
-                                magnitude == 1, 0.5, 0.0
-                            )
-                            value_f32 = T.if_then_else(
-                                magnitude == 2, 1.0, value_f32
-                            )
-                            value_f32 = T.if_then_else(
-                                magnitude == 3, 1.5, value_f32
-                            )
-                            value_f32 = T.if_then_else(
-                                magnitude == 4, 2.0, value_f32
-                            )
-                            value_f32 = T.if_then_else(
-                                magnitude == 5, 3.0, value_f32
-                            )
-                            value_f32 = T.if_then_else(
-                                magnitude == 6, 4.0, value_f32
-                            )
-                            value_f32 = T.if_then_else(
-                                magnitude == 7, 6.0, value_f32
-                            )
-                            value_f32 = T.if_then_else(
-                                code >= 8, -value_f32, value_f32
-                            )
+                            value_f32 = T.if_then_else(magnitude == 1, 0.5, 0.0)
+                            value_f32 = T.if_then_else(magnitude == 2, 1.0, value_f32)
+                            value_f32 = T.if_then_else(magnitude == 3, 1.5, value_f32)
+                            value_f32 = T.if_then_else(magnitude == 4, 2.0, value_f32)
+                            value_f32 = T.if_then_else(magnitude == 5, 3.0, value_f32)
```
> diff 共 138 行，仅展示前 50 行；其余 88 行保留在汇总 format YAML。


### ../cannbot_gen_workdir/mixed_quant_sparse_flash_mla/test_mixed_quant_sparse_flash_mla.py

#### Lint问题（按Ruff代码分组）

| Ruff代码 | 总数 | 示例（最多3处） | 描述 | 修复建议 |
|---|---:|---|---|---|
| C408 | 1 | L526:     args = dict( | Unnecessary `dict()` call (rewrite as a literal) | Rewrite as a literal |
| RUF059 | 1 | L515:     inputs, ref = golden.make_inputs( | Unpacked variable `inputs` is never used | Prefix it with an underscore or any other dummy variable pattern |
| RUF100 | 3 | L23: import mqsmla_golden as golden  # noqa: E402；L24: import test_constants as C  # noqa: E402；L25: from mixed_quant_sparse_flash_mla import (  # noqa: E402 | Unused `noqa` directive (non-enabled: `E402`) | Remove unused `noqa` directive |

#### 格式问题

- 具体问题：需要Ruff格式化

```diff
--- /home/s00910136/tilelang_adapt/cannbot_gen_workdir/mixed_quant_sparse_flash_mla/test_mixed_quant_sparse_flash_mla.py
+++ /home/s00910136/tilelang_adapt/cannbot_gen_workdir/mixed_quant_sparse_flash_mla/test_mixed_quant_sparse_flash_mla.py
@@ -51,7 +51,9 @@
     max_relative = 0.0
     if bad.any():
         diff = np.abs(ref - real)
-        scale = np.maximum(np.maximum(np.abs(real), np.abs(ref)), 1.0 / (1 << 14) / 0.005)
+        scale = np.maximum(
+            np.maximum(np.abs(real), np.abs(ref)), 1.0 / (1 << 14) / 0.005
+        )
         relative = diff[bad] / (scale[bad] + 10e-10)
         max_relative = float(relative.max())
     print(
@@ -86,9 +88,7 @@
     )
     ori_table = _to_npu(packed["ori"]["block_table"])
     ori_indices = _to_npu(ref["ori_sparse_indices"].reshape(rows, 1, -1))
-    ori_lengths = _to_npu(
-        inputs.get("ori_topk_length", ref["ori_topk_length"])
-    )
+    ori_lengths = _to_npu(inputs.get("ori_topk_length", ref["ori_topk_length"]))
     if ori_lengths is not None:
         ori_lengths = ori_lengths.reshape(rows, 1)
 
@@ -101,9 +101,7 @@
         )
         cmp_table = _to_npu(packed["cmp"]["block_table"])
         cmp_indices = _to_npu(ref["cmp_sparse_indices"].reshape(rows, 1, -1))
-        cmp_lengths = _to_npu(
-            inputs.get("cmp_topk_length", ref["cmp_topk_length"])
-        )
+        cmp_lengths = _to_npu(inputs.get("cmp_topk_length", ref["cmp_topk_length"]))
         if cmp_lengths is not None:
             cmp_lengths = cmp_lengths.reshape(rows, 1)
     else:
@@ -146,9 +144,7 @@
     finite_ref = torch.isfinite(lse_ref)
     max_lse_error = float(lse_error[finite_ref].max()) if finite_ref.any() else 0.0
     max_lse_nan = int(torch.isnan(lse_real).sum())
-    nonfinite_match = bool(
-        torch.equal(lse_real[~finite_ref], lse_ref[~finite_ref])
-    )
+    nonfinite_match = bool(torch.equal(lse_real[~finite_ref], lse_ref[~finite_ref]))
     print(
         f"[{case}] lse max_abs_finite={max_lse_error:.9g} nan={max_lse_nan} "
         f"nonfinite_ref_exact={nonfinite_match} "
@@ -371,12 +367,8 @@
     )
     ori_table = _to_npu(packed["ori"]["block_table"])
     cmp_table = _to_npu(packed["cmp"]["block_table"])
```
> diff 共 130 行，仅展示前 50 行；其余 80 行保留在汇总 format YAML。


## 4. C/C++格式问题

未发现 C/C++ 格式问题。

## 5. 必要代码检视统计

| 状态 | 条例结果数 | 占比 |
|---|---:|---:|
| PASS | 25 | 55.6% |
| FAIL | 7 | 15.6% |
| SUSPICIOUS | 13 | 28.9% |

### 已通过条例

`doc-style/D1`, `doc-style/D2`, `python-secure/1.1`, `python-secure/2.1`, `tilelang-moe-quant/MQ-03`, `tilelang-moe-quant/MQ-04`, `tilelang-moe-quant/MQ-04`, `tilelang-moe-quant/MQ-05`, `tilelang-moe-quant/MQ-05`, `tilelang-moe-quant/MQ-06`, `tilelang-perf/PERF-1`, `tilelang-perf/PERF-2`, `tilelang-perf/PERF-3`, `tilelang-perf/PERF-6`, `tilelang-perf/PERF-6`, `tilelang-perf/PREC-1`, `tilelang-perf/PREC-2`, `tilelang-perf/PREC-3`, `tilelang-perf/PREC-4`, `tilelang-perf/TIL-3`, `tilelang-red-line/1`, `tilelang-red-line/2`, `tilelang-red-line/4`, `tilelang-red-line/5`, `tilelang-red-line/5`

## 6. 发现问题（HIGH置信度）

### [tilelang-perf/PREC-2] 除零保护

- **状态**：FAIL | **置信度**：HIGH
- **问题描述**：ori/cmp_kv 的 page_size 来自外部 tensor shape，却直接作为 logical // page_size 和 logical % page_size 的除数；公开 Host 路径没有要求 page_size > 0，有效 index 分支可达时缺少非零保护。
- **文件**：/home/s00910136/tilelang_adapt/cannbot_gen_workdir/mixed_quant_sparse_flash_mla/mixed_quant_sparse_flash_mla.py
- **行号**：108-123
- **问题片段**：

```python
if col < T.min(index_width, length[0]):
    T.buffer_store(batch_id, 0, 0)
    for b in range(batch):
        if row >= cu[b + 1]:
            T.buffer_store(batch_id, b + 1, 0)

    T.copy(indices[row, 0, col], index[0])
    logical = index[0]
    logical_page = logical // page_size
    page_offset = logical % page_size
    T.copy(block_table[batch_id[0], logical_page], physical[0])

    T.copy(
        kv[physical[0], page_offset, 0, 0:row_bytes],
        raw[0:row_bytes],
    )
```

- **假设检验证据**：

**正向证据**

| 证据类型 | 分值 | 证据描述 |
|---|---:|---|
| 规范直接违反 | 40 | PREC-2 明确要求 shape 来源的除数在使用前由 wrapper 校验或 Kernel guard 保证非零，并要求按 tilelang-red-line.md 的除数来源表追踪。主文件 L403 将 kv.shape[1] 赋给 page_size，L116-L117 直接执行 // 和 %，不属于非零编译期常量或已限定为正的 specialization 参数。 |
| 上下文防御缺失 | 20 | 已检查公开入口 L481-L544、_validate_common L369-L386 和 _run_side_gather L402-L442。L405-L412 仅检查 dtype、record 末维、indices shape、lengths shape 和 table 维数，没有 page_size > 0；L108 的 guard 只约束 col，不约束除数 page_size。 |
| 可达数据流 | 20 | 公开 ori_kv/cmp_kv 经 L545-L569 传入 _run_side_gather，L403 读取其第二维，L429-L440 作为 page_size 传入 builder。调用方提供第二维为 0 的 KV shape，并令 index_width 与 length 使 L108 条件成立，即可到达 L116-L117；当前公开参数检查未拒绝该输入。 |

自信值 = clamp(Σ正向 + Σ负向, 0, 100) = 80%；80% 为 FAIL 阈值。

- **修复建议**：在 _run_side_gather 启动 kernel 前显式校验 kv.shape[1] > 0，并在必要时同时校验其他外部 shape 除数；不要用 index/length 前缀 guard 代替 page_size 非零检查。

### [tilelang-red-line/1] 确保除法和余数运算不会导致除以零

- **状态**：FAIL | **置信度**：HIGH
- **问题描述**：ori/cmp_kv 的 page_size 来自外部 tensor shape，却直接作为 logical // page_size 和 logical % page_size 的除数；公开 Host 路径没有要求 page_size > 0，kernel guard 也只检查列是否位于 index/length 前缀内，不能排除 page_size 为零。
- **文件**：/home/s00910136/tilelang_adapt/cannbot_gen_workdir/mixed_quant_sparse_flash_mla/mixed_quant_sparse_flash_mla.py
- **行号**：108-123
- **问题片段**：

```python
if col < T.min(index_width, length[0]):
    T.buffer_store(batch_id, 0, 0)
    for b in range(batch):
        if row >= cu[b + 1]:
            T.buffer_store(batch_id, b + 1, 0)

    T.copy(indices[row, 0, col], index[0])
    logical = index[0]
    logical_page = logical // page_size
    page_offset = logical % page_size
    T.copy(block_table[batch_id[0], logical_page], physical[0])

    T.copy(
        kv[physical[0], page_offset, 0, 0:row_bytes],
        raw[0:row_bytes],
    )
```

- **假设检验证据**：

**正向证据**

| 证据类型 | 分值 | 证据描述 |
|---|---:|---|
| 规范直接违反 | 40 | tilelang-red-line.md 条例 1 明确规定，用户 Tensor shape 来源的除数必须有 wrapper 校验或 kernel guard。主文件 L402-L403 将 kv.shape[1] 取为 page_size，L414-L440 传入 builder，L116-L117 直接执行 // 和 %； L405-L412 未检查 page_size 为正。 |
| 上下文防御缺失 | 20 | 已检查公开入口 L485-L544、_validate_common L369-L386 和 _run_side_gather L402-L442，均没有 page_size > 0 或 kv.shape[1] > 0 的检查；L108 的前缀条件只约束 col，不约束除数 page_size。 |
| 可达数据流 | 20 | 公开 ori_kv 仅要求非 None、uint8 且末维为 544（L374-L375、L403-L406）。 调用方提供零 page_size 的 shape 时，该值经 L403、L422、L437 到达 L116-L117；提供正 index_width 和正 ori_topk_length 即可使 L108 分支成立。 |

自信值 = clamp(Σ正向 + Σ负向, 0, 100) = 80%；80% 为 FAIL 阈值。

- **修复建议**：在 _run_side_gather 启动 kernel 前显式校验 kv.shape[1] > 0（并同时校验 pages、table 等相关 shape 的必要范围），或在 kernel 中于任何 //、% 运算和 GM 访问之前提供覆盖该路径的非零保护；不要把合法输入隐含为正 page_size。

### [tilelang-red-line/1] 确保除法和余数运算不会导致除以零

- **状态**：FAIL | **置信度**：HIGH
- **问题描述**：page_size 来自公开 kv.shape[1]，未被限制为正数，却直接作为 logical // page_size 与 logical % page_size 的除数。公开入口可接受 page_size=0 的 KV shape；在合法构造的 其余参数下，有效 index 会执行到这两条运算，导致除零。
- **文件**：/home/s00910136/tilelang_adapt/cannbot_gen_workdir/mixed_quant_sparse_flash_mla/mixed_quant_sparse_flash_mla.py
- **行号**：108-118
- **问题片段**：

```python
if col < T.min(index_width, length[0]):
    T.buffer_store(batch_id, 0, 0)
    for b in range(batch):
        if row >= cu[b + 1]:
            T.buffer_store(batch_id, b + 1, 0)

    T.copy(indices[row, 0, col], index[0])
    logical = index[0]
    logical_page = logical // page_size
    page_offset = logical % page_size
    T.copy(block_table[batch_id[0], logical_page], physical[0])
```

- **假设检验证据**：

**正向证据**

| 证据类型 | 分值 | 证据描述 |
|---|---:|---|
| 规范直接违反 | 40 | 正式文件 L116-L117 直接使用动态 page_size 作为 // 和 % 的除数；L403 显示该值由 kv.shape[1] 取得，L405-L406 只检查 uint8 dtype 与末维 row_bytes，没有非零检查。 |
| 上下文防御缺失 | 20 | 已检查公开入口 L481-L533、_validate_common L369-L386 与 _run_side_gather L402-L412：均未验证 page_size > 0。正式测试的坏输入用例 L546-L577 也未覆盖该约束。 |
| 可达数据流 | 20 | 公开入口的 ori_kv/cmp_kv 在 L545-L569 传入 _run_side_gather；后者 L403 读取 kv.shape[1]，L429-L440 将其作为 page_size 传给 kernel，并在 L442 启动。有效 index 前缀由 L108 的 col 与 length 条件控制，满足该条件后即到达 L116-L117。 |

自信值 = clamp(Σ正向 + Σ负向, 0, 100) = 80%；80% 为 FAIL 阈值。

- **修复建议**：在 Host 启动任何 kernel 前校验 ORI/CMP kv.shape[1] 为正数（并同时校验后续访存所需的 上界）；不要仅依赖测试中使用的 64-byte page。

### [tilelang-red-line/2] 外部数据作为索引时必须确保在范围内

- **状态**：FAIL | **置信度**：HIGH
- **问题描述**：有效前缀内的 ori/cmp_sparse_indices 值未经 0 <= logical < batch 内 KV token 范围检查，就用于 logical // page_size、block_table 第二维索引和后续 kv 页内偏移；block_table 读出的 physical 也未检查 0 <= physical < pages。 L108 只保护 index tensor 的列位置，不保护这些外部数值，非法值可先触发越界 table/KV 访问。
- **文件**：/home/s00910136/tilelang_adapt/cannbot_gen_workdir/mixed_quant_sparse_flash_mla/mixed_quant_sparse_flash_mla.py
- **行号**：108-123
- **问题片段**：

```python
if col < T.min(index_width, length[0]):
    T.buffer_store(batch_id, 0, 0)
    for b in range(batch):
        if row >= cu[b + 1]:
            T.buffer_store(batch_id, b + 1, 0)

    T.copy(indices[row, 0, col], index[0])
    logical = index[0]
    logical_page = logical // page_size
    page_offset = logical % page_size
    T.copy(block_table[batch_id[0], logical_page], physical[0])

    T.copy(
        kv[physical[0], page_offset, 0, 0:row_bytes],
        raw[0:row_bytes],
    )
```

- **假设检验证据**：

**正向证据**

| 证据类型 | 分值 | 证据描述 |
|---|---:|---|
| 规范直接违反 | 40 | tilelang-red-line.md 条例 2 的正确示例要求在 GM load 前显式检查 0 <= index[row] < num_rows。此处 L114-L123 将外部 index 和 block table 值直接用于动态 GM 索引，唯一外层条件 L108 是 col 与 index_width、 length 的比较，并不覆盖 logical、logical_page、page_offset 或 physical 的值域。 |
| 上下文防御缺失 | 20 | 已检查 _validate_common L369-L386、_run_side_gather L402-L412 和公开 入口 L495-L569：仅校验 indices/table 的 dtype、部分 rank/shape 以及 ORI/CMP 宽度为正，没有 logical 上下界、logical_page < table_width、 page_offset 范围或 physical < pages 的 Host 校验；kernel 内也没有 相应分支。 |
| 可达数据流 | 20 | 公开 ori_sparse_indices 和 ori_block_table 是调用方可提供的 int32 tensor。L496 只读取 index_width，L545-L556 将原 tensor 传入 gather； L114、L118 和 L120-L123 分别读取并使用其内容。将有效前缀中的 logical 设为负数或足够大的值，或将 physical 设为越界值，即可到达这些访问。 |

自信值 = clamp(Σ正向 + Σ负向, 0, 100) = 80%；80% 为 FAIL 阈值。

- **修复建议**：在任何 block_table/KV GM load 前，对有效前缀内的 logical 校验非负且小于该 batch 的逻辑 KV 容量，并校验 logical_page < table_width、page_offset 合法； 对 table 读出的 physical 校验 0 <= physical < pages。若非法 index 按契约 必须拒绝，应在 Host 或 kernel 的受保护路径中显式处理，不能仅依赖调用方注释。

### [tilelang-red-line/2] 外部数据作为索引时必须确保在范围内

- **状态**：FAIL | **置信度**：HIGH
- **问题描述**：外部 int32 sparse index 未经非负、逻辑上界或 block-table 范围检查就用于读取 block_table；读出的 physical page 也未经 pages 范围检查就用于 paged KV load。 越界值位于有效 length 前缀时，所有保护条件均缺失，非法 GM load 发生在任何输出 mask 之前，可访问错误地址。
- **文件**：/home/s00910136/tilelang_adapt/cannbot_gen_workdir/mixed_quant_sparse_flash_mla/mixed_quant_sparse_flash_mla.py
- **行号**：108-123
- **问题片段**：

```python
if col < T.min(index_width, length[0]):
    T.buffer_store(batch_id, 0, 0)
    for b in range(batch):
        if row >= cu[b + 1]:
            T.buffer_store(batch_id, b + 1, 0)

    T.copy(indices[row, 0, col], index[0])
    logical = index[0]
    logical_page = logical // page_size
    page_offset = logical % page_size
    T.copy(block_table[batch_id[0], logical_page], physical[0])

    T.copy(
        kv[physical[0], page_offset, 0, 0:row_bytes],
        raw[0:row_bytes],
    )
```

- **假设检验证据**：

**正向证据**

| 证据类型 | 分值 | 证据描述 |
|---|---:|---|
| 规范直接违反 | 40 | 正式文件 L114-L118 将外部 indices 的值经除法后直接用作 block_table 索引； L118 读出的 physical 又在 L120-L123 直接用作 kv 第一维索引。L108 只限制列号 小于 index_width 和 length，并不限制 index 或 physical 的值域，也没有在 GM load 前执行 0 <= index/physical 及上界判断。 |
| 上下文防御缺失 | 20 | _run_side_gather L402-L412 仅校验 shape/dtype；公开入口 L495-L525 仅校验 index 宽度为正并补 length，_validate_common L369-L386 不检查 index、length、 block_table 或 cu 的数值范围。设计 L47 和 L158 将有效前缀内非法 index 交由 调用方保证，但这不是已核实的 wrapper 或 kernel 防护。 |
| 可达数据流 | 20 | ori_sparse_indices/cmp_sparse_indices 是公开入口参数，分别经 L545-L569 和 L442 传入 kernel。对任意满足 0 <= col < min(index_width,length[row]) 的列， L108 分支都会到达 L114-L123；公开入口未排除该路径中的负 index、超大 logical page 或超大 physical page。 |

自信值 = clamp(Σ正向 + Σ负向, 0, 100) = 80%；80% 为 FAIL 阈值。

- **修复建议**：在 block_table 和 kv 的实际读取前分别校验 logical 对应的 page/offset、logical_page 与 physical page 均在范围内；无效项不得先执行越界 GM load。若由上层元数据保证， 需在全部公开入口证明并校验同一约束，同时覆盖 length 与 cu_seqlens_q 对访问路径的影响。

### [tilelang-moe-quant/MQ-03] 稳定 TopK、mask 和归一化语义

- **状态**：FAIL | **置信度**：HIGH
- **问题描述**：有效前缀长度未与索引宽度取 min。attention 用原始 topk_length 计算每个 tile 的有效列数，而 gather 在 index_width 之外停止读取并写零。对于非 128 对齐的索引宽度，当 length > index_width 时，这些零 K 列会被 attention 当作有效 token 参与 softmax 分母和 online-max，改变输出与 LSE。公开文档明确要求实际长度取 length 与索引最后一维宽度的较小值；CPU golden 则拒绝 length > width，当前公开入口两种语义都未实现。
- **文件**：/home/s00910136/tilelang_adapt/cannbot_gen_workdir/mixed_quant_sparse_flash_mla/mixed_quant_sparse_flash_mla.py
- **行号**：213-240
- **问题片段**：

```python
T.buffer_store(length, lengths[row, 0], 0)
with T.serial(tile_count) as tile_id:
    start = tile_id * TILE_N
    count = T.max(0, T.min(TILE_N, length[0] - start))
    with T.SimtVF(threads=128):
        with T.Parallel(TILE_N) as t:
            T.buffer_store(scores, -T.infinity("float32"), t)

    with T.serial(TILE_N) as t:
        T.evaluate(T.copy(kv[row, base + start + t, :], k_ub))
        with T.SimtVF(threads=128):
            with T.Parallel(HEAD_DIM) as d:
                T.buffer_store(
                    product,
                    T.cast(q_ub[d], "float32")
                    * T.cast(k_ub[d], "float32"),
                    d,
                )
            T.reduce_sum(product, dot, dim=0, clear=True)
            T.buffer_store(
                scores,
                T.if_then_else(
                    t < count,
                    dot[0] * softmax_scale,
                    -T.infinity("float32"),
                ),
                t,
            )
```

- **假设检验证据**：

**正向证据**

| 证据类型 | 分值 | 证据描述 |
|---|---:|---|
| 规范直接违反 | 40 | /home/s00910136/tilelang_adapt/ops-transformer/attention/mixed_quant_sparse_flash_mla/docs/torchapi_mixed_quant_sparse_flash_mla.md:257 规定“实际计算长度取该值与对应索引Tensor最后一维大小的较小值，超出索引宽度的部分不参与计算”。问题位置 line 216 直接使用未截断的 length[0]，而 /home/s00910136/tilelang_adapt/ops-transformer/experimental/attention/mixed_quant_sparse_flash_mla_dsl/tests/mqsmla_golden.py:173-174 对 length > width 直接 raise ValueError；实现既未按前者截断，也未按后者拒绝。 |
| 上下文防御缺失 | 20 | formal file lines 511-523 仅在 length 为 None 时生成全宽 tensor，用户提供的 ori_lengths/cmp_lengths 原样保留；lines 409-410 只检查 dtype 和 shape。attention 内 line 216 没有 index_width 上界，gather line 108 的 T.min(index_width, length[0]) 只限制索引读取，并未同步修正 attention 的 count。 |
| 可达数据流 | 20 | 用户提供的 ori_topk_length 经 formal file lines 515-516 赋给 ori_lengths，在 lines 545-556 传给 gather，并在 lines 581-587 原样传给 attention；cmp 路径 lines 517-523、557-569、581-587 同理。具体可达例子：index_width=130、padded_width=256、length=131 时，第二 tile 的 count=3；line 108 使 col=130 的 K 为零，但 line 235 的 t < count 将该列视为有效，而按公开契约应只有 col=128、129 两列有效。 |

自信值 = clamp(Σ正向 + Σ负向, 0, 100) = 80%；80% 为 FAIL 阈值。

- **修复建议**：在公开 wrapper 或 kernel 内统一计算 effective_length = min(max(length, 0), index_width)，并将同一有效值用于 gather 和 attention 的 count；若选择遵循 CPU golden，则在启动前明确拒绝 length > index_width。ORI 与 CMP 两条路径需保持一致。

### [python-secure/1.1] 对除法和模运算中的除数为 0 做保护

- **状态**：FAIL | **置信度**：HIGH
- **问题描述**：公开 Tensor shape 派生的 heads 与 page_size 均未校验为正数：heads 在 attention kernel 中用于 pid // heads 和 pid % heads，page_size 在 gather kernel 中用于 logical // page_size 和 logical % page_size；零值可经公开入口到达这些除法和取模位置。
- **文件**：/home/s00910136/tilelang_adapt/cannbot_gen_workdir/mixed_quant_sparse_flash_mla/mixed_quant_sparse_flash_mla.py
- **行号**：302-304
- **问题片段**：

```python
with T.Kernel(programs) as pid:
    row = pid // heads
    head = pid % heads
```

- **假设检验证据**：

**正向证据**

| 证据类型 | 分值 | 证据描述 |
|---|---:|---|
| 规范直接违反 | 40 | 第 303-304 行以 heads 作为 //、% 的除数，第 116-117 行以 page_size 作为 //、% 的除数； 这些变量均不是非零字面量，且除法前没有正数 guard。 |
| 上下文防御缺失 | 20 | 已检查第 369-386 行 _validate_common、第 389-412 行 _run_side_gather 以及第 495-569 行 公开入口：q 仅校验 BF16、三维和末维 512，kv 仅校验 uint8 与行宽，ori_width/cmp_width 的正数检查不覆盖 heads 或 page_size，调用链中不存在等价的正数断言。 |
| 可达数据流 | 20 | heads 直接来自公开 q.shape[1]（第 495 行），并在第 577-579 行传给 _build_attention； page_size 直接来自公开 ori_kv/cmp_kv 的 shape[1]（第 403 行），并在第 429-439 行传给 _build_gather。公开参数可构造零维长度且没有上游阻断。 |

自信值 = clamp(Σ正向 + Σ负向, 0, 100) = 80%；80% 为 FAIL 阈值。

- **修复建议**：在公开入口或构建 kernel 前校验 heads > 0，并在 _run_side_gather 中校验 page_size > 0； 保持检查位于对应 kernel 构建和执行之前，同时覆盖 ORI 与 CMP 两条 gather 路径。

## 7. 需关注（MED置信度）

### [doc-style/D3] 命令、代码和标识符格式清晰

- **状态**：SUSPICIOUS | **置信度**：MED
- **问题描述**：5.1 节把 B、S1、S2、S2C 和 BS 直接写成 make_inputs/pack_pa_layout 的调用参数，且没有标注为不可执行的示意伪代码。 这些关键字不在所引用 golden 函数的签名中；按文档复制调用会在输入生成前抛出 TypeError，无法复现所述 C1/C2 流程。
- **文件**：/home/s00910136/tilelang_adapt/cannbot_gen_workdir/mixed_quant_sparse_flash_mla/design.md
- **行号**：205-209
- **问题片段**：

```markdown
| 指定 case ID | 输入生成方式 | Golden / 比较规则 |
|---|---|---|
| C1 | `make_inputs(ORI_SPARSE,B=1,S1=2,S2=4096,n1=8,ori_topk=128,seed=7)` + `pack_pa_layout(BS=64)` | G1/G2 |
| C2 | `make_inputs(ORI_CMP_SPARSE,S1=2,S2=4096,S2C=1024,ori_topk=128,cmp_topk=512,seed=7)` | G1/G2 |
| C3 | 同 C2，`S1=32` | G1/G2；记录该形状在原生 metadata 上的 FD 计数，但不要求 TileLang 产生相同计数 |
```

- **假设检验证据**：

**正向证据**

| 证据类型 | 分值 | 证据描述 |
|---|---:|---|
| 规范直接违反 | 40 | design.md L207-L208 使用 B/S1/S2/S2C/BS 作为真实函数调用的关键字参数；所引 mqsmla_golden.py L315-L335 的 make_inputs 签名只有 batch_size、seqlen_q、seqlen_kv、cmp_seqlen 等参数，L496-L498 的 pack_pa_layout 使用 block_size， 两处均未提供这些别名或 **kwargs。 |
| 可复现验证 | 30 | 在 shh_tilelang_adapt 容器内导入当前 mqsmla_golden 后执行文档形式调用，make_inputs(..., B=1, S1=2, S2=4096, ...) 立即报 TypeError: got an unexpected keyword argument 'B'；pack_pa_layout(None, BS=64) 报 TypeError: got an unexpected keyword argument 'BS'。inspect.signature 同时确认实际参数名。 |

自信值 = clamp(Σ正向 + Σ负向, 0, 100) = 70%；80% 为 FAIL 阈值。

- **修复建议**：将示例改为可执行的真实关键字：batch_size=1、seqlen_q=2、seqlen_kv=4096、cmp_seqlen=1024， 并将 pack_pa_layout 的 BS=64 改为 block_size=64；同时说明 make_inputs 返回 (inputs, ref)， 把所得 ref 传给 pack_pa_layout，或明确将这些符号标为非执行的 case 参数表。

### [tilelang-perf/PREC-4] 特殊值和数值稳定性符合接口合约

- **状态**：SUSPICIOUS | **置信度**：MED
- **问题描述**：非空 tile 遇到极端负分与 -inf 或极负 sink 时，FP32 概率和可能下溢为 0； 实现没有 denominator 为 0 的保护或备用 max 路径，最终 acc/l_state 可能产生 NaN。 当前公开测试只明确覆盖空行的 -inf sink，极端有限值和 +inf/NaN 的接口语义仍需确认。
- **文件**：/home/s00910136/tilelang_adapt/cannbot_gen_workdir/mixed_quant_sparse_flash_mla/mixed_quant_sparse_flash_mla.py
- **行号**：242-262
- **问题片段**：

```python
with T.SimtVF(threads=128):
    T.reduce_max(scores, tile_max, dim=0, clear=True)
    old_m = m_state[0]
    candidate_m = T.max(old_m, T.max(tile_max[0], 0.0))
    new_m = T.if_then_else(count > 0, candidate_m, old_m)
    rescale = T.exp(old_m - new_m)
    # Also covers old_m == new_m == -inf for an empty -inf-sink row.
    rescale = T.if_then_else(old_m == new_m, 1.0, rescale)
    T.buffer_store(alpha, rescale, 0)
    T.buffer_store(m_state, new_m, 0)
    with T.Parallel(HEAD_DIM) as d:
        T.buffer_store(acc, acc[d] * alpha[0], d)
    with T.Parallel(TILE_N) as t:
        probability = T.if_then_else(
            t < count, T.exp(scores[t] - new_m), 0.0
        )
        T.buffer_store(scores, probability, t)
    T.reduce_sum(scores, tile_sum, dim=0, clear=True)
    T.buffer_store(
        l_state, l_state[0] * alpha[0] + tile_sum[0], 0
    )
```

- **假设检验证据**：

**正向证据**

| 证据类型 | 分值 | 证据描述 |
|---|---:|---|
| 上下文防御缺失 | 20 | 主文件 L259-L262 直接把 rescale 后的旧分母与 tile_sum 相加，L362 直接执行 acc[d] / l_state[0]；没有零分母下限、检测或重算路径。L378-L379 对 sinks 只校验 dtype 和 shape，没有有限性或取值范围约束。 |
| 可达数据流 | 20 | sinks 是公开入口传入的 FP32 tensor；TP8 规格 L372 明确要求覆盖 -inf。 对 count>0，L245 将 tile max 与 0 比较，因此 old_m=-inf、new_m=0； 若有效 scores 均小于约 -104，L256 的 exp 在 FP32 下溢为 0，alpha 也为 0， 于是 l_state=0 并到达 L362 的除法。 |
| 可复现验证 | 30 | 按源码分支执行 FP32 最小算术复现：old_m=-inf、count=1、score=-135.764496、 tile_max 经 max(...,0) 后 new_m=0，得到 alpha=0、p=0、l=0；随后 0/0 的结果为 NaN。该复现确认所指算术路径，不代表已在 NPU 上执行该极端用例。 |

自信值 = clamp(Σ正向 + Σ负向, 0, 100) = 70%；80% 为 FAIL 阈值。

- **修复建议**：先明确 sinks 极端值及全负 logits 的输出/LSE 契约并补充对拍；若要求有效非空行保持 数学语义，应在检测到零分母时使用不与固定 0 比较的实际 tile max 重算，或采用等价的 稳定归一化兜底，而不是直接除以 0。

## 8. 疑似（LOW置信度）

### [doc-style/D4] 路径、链接和事实引用有效

- **状态**：SUSPICIOUS | **置信度**：LOW
- **问题描述**：文档对 tile 边界执行方式的描述与当前实现不一致：文档称外层按 length 走到前缀末尾，length=0 时跳过所有 side/tile， 且无效 token 不读取 KV；实现按补齐后的 index 宽度计算 tile 数，空长度也会进入固定 tile，QK/PV 中均无条件执行 128 次 workspace KV copy。现有 score/probability 掩码使数学结果仍按有效前缀计算，因此该差异主要影响实际读取和循环行为， 不能据此声称实现会跳过这些无效工作。
- **文件**：/home/s00910136/tilelang_adapt/cannbot_gen_workdir/mixed_quant_sparse_flash_mla/design.md
- **行号**：156-158
- **问题片段**：

```markdown
### 3.4 边界处理与计算骨架

对每个 tile，`count=min(128,length-start)`；`t>=count` 不读取 index/KV，score 设 `-inf`、probability 设 0。length=0 时跳过所有 side/tile，保留 sink/初始状态。无效 index `-1` 若位于有效前缀内属于非法输入，按原契约由调用方保证；kernel 不将其静默映射到 page 0。
```

- **假设检验证据**：

**正向证据**

| 证据类型 | 分值 | 证据描述 |
|---|---:|---|
| 规范直接违反 | 40 | design.md L119 还称外层 start 直到 length，L164-L178 的伪代码也只对 t<count 解码和 PV；但当前 mixed_quant_sparse_flash_mla.py L289-L290 以 ori_width/cmp_width（实际传入补齐宽度）计算 tile_count， L214-L222 每个 tile 固定循环 TILE_N 并 copy workspace K，L266-L269 的 PV 阶段再次无条件 copy。 L233-L239 与 L254-L257 只对 score/probability 做无效车道掩码，并没有跳过上述 KV 读取或空 tile。 |
| 可达数据流 | 20 | 文档指定的 C4 在 test_mixed_quant_sparse_flash_mla.py L287-L305 中使用 ORI lengths [0,17,128]、 CMP lengths [0,37,512]，而 index 宽度分别为 128 和 512；因此短前缀及 length=0 的行会到达上述按补齐宽度 发射的固定循环，并非只在非法或不可达输入上存在差异。 |

自信值 = clamp(Σ正向 + Σ负向, 0, 100) = 60%；80% 为 FAIL 阈值。

- **修复建议**：按当前实现修正 §3.1、§3.4 和计算骨架：说明 tile 数来自补齐后的 index 宽度，短前缀和空行仍执行固定 tile 及 workspace KV copy，仅屏蔽无效 score/probability；若要求真正跳过无效 tile/KV，则需另行修改实现，不能只保留现有文字。

### [tilelang-red-line/3] 确保有符号整数运算不溢出

- **状态**：SUSPICIOUS | **置信度**：LOW
- **问题描述**：rows、heads、index_width、table/page shape 等来自公开 tensor shape，kernel 中存在 rows * padded_width、pid // heads、tile_id * 128、base + start + t、 row * total_width 相关动态地址/索引表达式。当前材料没有给出这些 shape 的 公开最大值，也没有核实 lowering 后各操作数的 IR dtype 与扩宽发生位置，因而 无法按条例排除大形状下 int32 中间乘法、加法或 flatten offset 溢出；需补充 最大 T/H/K/B/P/page_size 及 IR 位宽证据后确认。
- **文件**：/home/s00910136/tilelang_adapt/cannbot_gen_workdir/mixed_quant_sparse_flash_mla/mixed_quant_sparse_flash_mla.py
- **行号**：92-94
- **问题片段**：

```python
with T.Kernel(programs) as pid:
    row = pid // padded_width
    col = pid % padded_width
```

- **假设检验证据**：

**正向证据**

| 证据类型 | 分值 | 证据描述 |
|---|---:|---|
| 上下文防御缺失 | 20 | 主文件 L81 直接以 rows * padded_width 计算 programs，L92-L94 解码 pid；L214-L222 和 L266-L267 使用 tile_id * TILE_N、base + start + t 索引 workspace，L287、L302-L304 另有 rows * heads 与 pid // heads。 公开校验 L369-L412、L495-L544 未给出或限制这些 shape 的最大安全范围， 也未在乘法前显式扩宽；正式 design.md L41-L55 只声明 shape/dtype， 未提供最大 shape，因此无法证明合法输入范围内所有中间值安全。 |

自信值 = clamp(Σ正向 + Σ负向, 0, 100) = 20%；80% 为 FAIL 阈值。

- **修复建议**：先补充公开最大 rows/heads/index 宽度/batch/table/page 数和 page_size，逐项 核算 grid、tile 偏移及 GM flatten offset 的上界，并检查实际 lowering IR 的 operand dtype。若上界或 IR 表明可能超过 int32，应在乘法/加法前显式提升到 足够宽的有符号整数，并同步核查相关地址计算；若全部可证明安全，则记录边界 和 IR 证据后关闭此项。

### [tilelang-perf/TIL-2] 片上缓存容量不溢出

- **状态**：SUSPICIOUS | **置信度**：LOW
- **问题描述**：gather 程序把 batch+1 个 int32 的 cu_seqlens_q 整份分配到 shared/UB，batch 来自 block_table 行数且 Host 未设上界，因此该常驻数组随 batch 线性增长；极大但合法的 batch 形状可能使 UB 容量不足。attention 的固定 512/128 维数组本身未见超容量证据，当前代表 case 也没有溢出证据。
- **文件**：/home/s00910136/tilelang_adapt/cannbot_gen_workdir/mixed_quant_sparse_flash_mla/mixed_quant_sparse_flash_mla.py
- **行号**：95-104
- **问题片段**：

```python
raw = T.alloc_shared((row_bytes,), "uint8")
out = T.alloc_shared((HEAD_DIM,), "bfloat16")
cu = T.alloc_shared((batch + 1,), "int32")
length = T.alloc_shared((1,), "int32")
index = T.alloc_shared((1,), "int32")
physical = T.alloc_shared((1,), "int32")
batch_id = T.alloc_shared((1,), "int32")

T.copy(cu_seqlens_q, cu)
T.copy(lengths[row, 0], length[0])
```

- **假设检验证据**：

**正向证据**

| 证据类型 | 分值 | 证据描述 |
|---|---:|---|
| 上下文防御缺失 | 20 | _validate_common L376-L377 只检查 cu_seqlens_q 为 int32 一维；_run_side_gather L411-L422 只检查 block_table 为 int32 二维，并直接把 table.shape[0] 作为 batch 传入 builder。没有 batch 上限、cu 元素上限或针对 UB 预算的拒绝条件。 |
| 可达数据流 | 20 | 公开入口 L545-L556 将 ori_block_table 传入 _run_side_gather；后者在 L402 取得 table 并在 L420-L422 使用 table.shape[0]，最终进入 L88/L97 的 batch+1 形状。 每增加一个 batch，cu 增加 4 字节；当 batch 足够大时，仅该数组就会超过固定 UB。 |
| 权威目标约束 | 20 | 同任务设计文档 design.md L138 记录目标设备 ubuf_size=221184 bytes； cannbot/vendor/cannbot-skills/ops/ascendc-cross-gen-migration/routes/2201-to-3510/ references/ub-budget-guide.md L42-L62 说明 SIMT 模式还需预留 40KB。 因此 UB 是有限资源，而 cu 的形状没有对应的静态上界。 |

自信值 = clamp(Σ正向 + Σ负向, 0, 100) = 60%；80% 为 FAIL 阈值。

- **修复建议**：按目标可用 UB 为 batch+1 设定并校验明确上限；若需支持更大 batch，避免每个 gather task 保存整份 cu_seqlens_q，可改为按 row 定位 batch 时只读取所需前缀项或使用二分/游标查找。 同时以实际编译资源报告确认 reduction 临时区和寄存器占用。

### [tilelang-red-line/8] GM 内存偏移或大小必须使用足够宽的整数类型

- **状态**：SUSPICIOUS | **置信度**：LOW
- **问题描述**：PA_BBND KV 的 GM 地址由 logical、logical_page、page_offset 和 physical 等 int32 值参与计算，代码未在 page/stride 乘法前显式扩展到 64 位。公开入口和形状声明未给出 pages、page_size、table_width 或 row_bytes 组合的最大范围，也未将 GM 字节偏移限制在 int32 内；当前又未取得实际安装版本的 lowering IR，因此无法排除大型合法 KV pool 在 physical_page * page_size * row_bytes 或 flatten byte offset 处截断。最大 shape 不明确，按条例标记待确认。
- **文件**：/home/s00910136/tilelang_adapt/cannbot_gen_workdir/mixed_quant_sparse_flash_mla/mixed_quant_sparse_flash_mla.py
- **行号**：114-123
- **问题片段**：

```python
T.copy(indices[row, 0, col], index[0])
logical = index[0]
logical_page = logical // page_size
page_offset = logical % page_size
T.copy(block_table[batch_id[0], logical_page], physical[0])

T.copy(
    kv[physical[0], page_offset, 0, 0:row_bytes],
    raw[0:row_bytes],
)
```

- **假设检验证据**：

**正向证据**

| 证据类型 | 分值 | 证据描述 |
|---|---:|---|
| 上下文防御缺失 | 20 | 主文件 L114-L123 直接使用 int32 index/physical/page_offset 定位 block_table 和 KV，未见地址乘法前的 int64 转换。_validate_common L369-L386、_run_side_gather L402-L412 和公开入口 L495-L569 只检查 dtype、部分 rank/shape、宽度为正及必需参数，未限制 pages、page_size、table_width 或 KV pool 的最大字节数；design.md L41-L55 也只声明形状语义而未给出这些轴的公开最大值。 |
| 可达数据流 | 20 | ori_sparse_indices、ori_block_table 和 ori_kv 均为公开输入。_run_side_gather 在 L402-L412 后于 L442 将原 tensor 传入 kernel；有效前缀中的 index 在 L114-L118 读出 logical 和 physical，physical/page_offset 随即在 L120-L123 用于 kv GM 访问。对未设上界的大 physical page 数，page 索引本身可保持 int32，但 physical * page_size * row_bytes 的字节偏移可超过 signed int32；尚未证明该大 shape 在实际 lowering 或设备上可执行，因此不据此判 FAIL。 |

自信值 = clamp(Σ正向 + Σ负向, 0, 100) = 40%；80% 为 FAIL 阈值。

- **修复建议**：补充公开接口的 pages、page_size、table_width、T、K_o/K_c 最大值及最大 flatten 元素偏移和字节数，并核查实际安装 TileLang lowering 后这些地址表达式的 dtype。若合法输入可超过 int32，应在 physical/page_offset 与 page/row stride 相乘前显式扩展为足够宽的有符号整数；若选择窄类型支持范围，则必须在全部公开入口严格限制 tensor 元素数、字节数和相关 shape，并补充边界验证。

### [tilelang-perf/PERF-4] 单次搬运量和搬运次数合理

- **状态**：SUSPICIOUS | **置信度**：LOW
- **问题描述**：attention 在 QK 与 PV 阶段按单个 token 复制 512 维 BF16 KV，每次 1024 字节； 每个 tile 的两个阶段均固定循环 128 次，短前缀、尾 tile 和空 tile 也不缩短拷贝次数。 相邻 token 在 workspace 中连续，存在按 token 块批量搬运并减少指令次数的优化候选； 但缺少热点 profiling、实际 UB 容量和不同块大小的对比数据，不能认定为已证实的性能缺陷。
- **文件**：/home/s00910136/tilelang_adapt/cannbot_gen_workdir/mixed_quant_sparse_flash_mla/mixed_quant_sparse_flash_mla.py
- **行号**：214-267
- **问题片段**：

```python
with T.serial(tile_count) as tile_id:
    start = tile_id * TILE_N
    count = T.max(0, T.min(TILE_N, length[0] - start))
    with T.SimtVF(threads=128):
        with T.Parallel(TILE_N) as t:
            T.buffer_store(scores, -T.infinity("float32"), t)

    with T.serial(TILE_N) as t:
        T.evaluate(T.copy(kv[row, base + start + t, :], k_ub))
        with T.SimtVF(threads=128):
            with T.Parallel(HEAD_DIM) as d:
                T.buffer_store(
                    product,
                    T.cast(q_ub[d], "float32")
                    * T.cast(k_ub[d], "float32"),
                    d,
                )
            T.reduce_sum(product, dot, dim=0, clear=True)
            T.buffer_store(
                scores,
                T.if_then_else(
                    t < count,
                    dot[0] * softmax_scale,
                    -T.infinity("float32"),
                ),
                t,
            )

    with T.SimtVF(threads=128):
        T.reduce_max(scores, tile_max, dim=0, clear=True)
        old_m = m_state[0]
        candidate_m = T.max(old_m, T.max(tile_max[0], 0.0))
        new_m = T.if_then_else(count > 0, candidate_m, old_m)
        rescale = T.exp(old_m - new_m)
        # Also covers old_m == new_m == -inf for an empty -inf-sink row.
        rescale = T.if_then_else(old_m == new_m, 1.0, rescale)
        T.buffer_store(alpha, rescale, 0)
        T.buffer_store(m_state, new_m, 0)
        with T.Parallel(HEAD_DIM) as d:
            T.buffer_store(acc, acc[d] * alpha[0], d)
        with T.Parallel(TILE_N) as t:
            probability = T.if_then_else(
                t < count, T.exp(scores[t] - new_m), 0.0
            )
            T.buffer_store(scores, probability, t)
        T.reduce_sum(scores, tile_sum, dim=0, clear=True)
        T.buffer_store(
            l_state, l_state[0] * alpha[0] + tile_sum[0], 0
        )

    # The denominator uses FP32 exp values; PV explicitly rounds each
    # probability through BF16 before multiplying the BF16 KV values.
    with T.serial(TILE_N) as t:
        T.evaluate(T.copy(kv[row, base + start + t, :], k_ub))
```

- **假设检验证据**：

**正向证据**

| 证据类型 | 分值 | 证据描述 |
|---|---:|---|
| 可达数据流 | 20 | 公开入口接受任意正 index 宽度及每行 0 到 index_width 的有效长度；L214-L222 和 L266-L267 的拷贝循环固定为 TILE_N=128，count 只参与计算掩码。 因此短尾和空 tile 仍会到达全部单 token 拷贝，且每 token 为连续 512 维 BF16， 即 1024 字节。该事实定位了可减少搬运次数的候选路径，但未证明数量级退化。 |

自信值 = clamp(Σ正向 + Σ负向, 0, 100) = 20%；80% 为 FAIL 阈值。

- **修复建议**：在核实 UB 预算后，将相邻连续 K token 按适当块大小批量复制到 UB，并让 QK/PV 复用同一份数据；保留现有 padded workspace、有效长度掩码和尾块边界，并用代表长度 与 shape 的同口径 profiling 验证收益。

### [tilelang-perf/PERF-5] 避免 GM 重复读取

- **状态**：SUSPICIOUS | **置信度**：LOW
- **问题描述**：attention 对同一 workspace K token 在 QK 阶段和 PV 阶段分别发起一次 GM->UB copy； 两次读取的 row、base、start、t 和 512 维切片完全相同，中间没有改写该 workspace。 每个 row/head task 都存在这一重复流量，跨 head 也会再次读取同一行 KV。 可将 tile K 常驻 UB 以消除 QK/PV 间的重复读取，但一份 128x512 BF16 K tile 需要 131072 字节，另有对齐、版本和寄存器成本；目标 UB 容量、实际版本数及并行度 尚未核实，因此这里只提出复用候选，不认定为已证实的性能缺陷。
- **文件**：/home/s00910136/tilelang_adapt/cannbot_gen_workdir/mixed_quant_sparse_flash_mla/mixed_quant_sparse_flash_mla.py
- **行号**：221-267
- **问题片段**：

```python
with T.serial(TILE_N) as t:
    T.evaluate(T.copy(kv[row, base + start + t, :], k_ub))
    with T.SimtVF(threads=128):
        with T.Parallel(HEAD_DIM) as d:
            T.buffer_store(
                product,
                T.cast(q_ub[d], "float32")
                * T.cast(k_ub[d], "float32"),
                d,
            )
        T.reduce_sum(product, dot, dim=0, clear=True)
        T.buffer_store(
            scores,
            T.if_then_else(
                t < count,
                dot[0] * softmax_scale,
                -T.infinity("float32"),
            ),
            t,
        )

with T.SimtVF(threads=128):
    T.reduce_max(scores, tile_max, dim=0, clear=True)
    old_m = m_state[0]
    candidate_m = T.max(old_m, T.max(tile_max[0], 0.0))
    new_m = T.if_then_else(count > 0, candidate_m, old_m)
    rescale = T.exp(old_m - new_m)
    # Also covers old_m == new_m == -inf for an empty -inf-sink row.
    rescale = T.if_then_else(old_m == new_m, 1.0, rescale)
    T.buffer_store(alpha, rescale, 0)
    T.buffer_store(m_state, new_m, 0)
    with T.Parallel(HEAD_DIM) as d:
        T.buffer_store(acc, acc[d] * alpha[0], d)
    with T.Parallel(TILE_N) as t:
        probability = T.if_then_else(
            t < count, T.exp(scores[t] - new_m), 0.0
        )
        T.buffer_store(scores, probability, t)
    T.reduce_sum(scores, tile_sum, dim=0, clear=True)
    T.buffer_store(
        l_state, l_state[0] * alpha[0] + tile_sum[0], 0
    )

# The denominator uses FP32 exp values; PV explicitly rounds each
# probability through BF16 before multiplying the BF16 KV values.
with T.serial(TILE_N) as t:
    T.evaluate(T.copy(kv[row, base + start + t, :], k_ub))
```

- **假设检验证据**：

**正向证据**

| 证据类型 | 分值 | 证据描述 |
|---|---:|---|
| 可达数据流 | 20 | L222 与 L267 均读取 kv[row, base + start + t, :]，对应同一 row/head task 内同一 token 的相同 GM 地址；L221-L240 只更新 product、dot 和 scores， L242-L262 只更新 softmax 状态，未写 workspace。公开调用的每个 ORI/CMP tile 都会执行这两个循环，因此重复读取路径可达。按源码 shape 计算， 缓存一个 tile 的额外 K 存储为 128*512*2=131072 字节。 |

自信值 = clamp(Σ正向 + Σ负向, 0, 100) = 20%；80% 为 FAIL 阈值。

- **修复建议**：对代表性 K_o/K_c、行长和 H 统计实际 GM 流量并获取编译后的 UB 占用、buffer 版本与 task 并行度；若容量允许，保留当前 tile 的 K 数据供 QK/PV 共用，或评估 跨 head 共享 KV 的任务组织。若容量导致版本、occupancy 或流水收益下降，则保留 当前以重复读取换较小 UB footprint 的方案。

### [tilelang-red-line/6] 需要避免数据竞争

- **状态**：SUSPICIOUS | **置信度**：LOW
- **问题描述**：attention 的 online-softmax 状态在 128 线程的 T.SimtVF 内更新。m_state、l_state、alpha、tile_max 和 tile_sum 都是所有 lane 可访问的 UB 标量；其中 l_state[0] = l_state[0] * alpha[0] + tile_sum[0] 是对同一地址的非原子读改写，m_state/alpha 也被多个阶段共同读写。代码未使用 get_thread_binding 限定单一 lane，未见显式同步或原子操作。若这些普通标量语句按 lane 执行，多个线程会并发覆盖/累加同一状态，并影响后续 acc rescale、PV 以及最终 out/lse。设计文档第 154 行也明确要求在此类跨 Parallel 阶段共享 scalar state 的边界使用已核实同步原语或改为单线程持有状态。当前未能取得该版本完整 lowering 来证明编译器已将这些语句改为 uniform 控制代码或插入正确同步，因此需人工结合生成源码确认。
- **文件**：/home/s00910136/tilelang_adapt/cannbot_gen_workdir/mixed_quant_sparse_flash_mla/mixed_quant_sparse_flash_mla.py
- **行号**：242-262
- **问题片段**：

```python
with T.SimtVF(threads=128):
    T.reduce_max(scores, tile_max, dim=0, clear=True)
    old_m = m_state[0]
    candidate_m = T.max(old_m, T.max(tile_max[0], 0.0))
    new_m = T.if_then_else(count > 0, candidate_m, old_m)
    rescale = T.exp(old_m - new_m)
    # Also covers old_m == new_m == -inf for an empty -inf-sink row.
    rescale = T.if_then_else(old_m == new_m, 1.0, rescale)
    T.buffer_store(alpha, rescale, 0)
    T.buffer_store(m_state, new_m, 0)
    with T.Parallel(HEAD_DIM) as d:
        T.buffer_store(acc, acc[d] * alpha[0], d)
    with T.Parallel(TILE_N) as t:
        probability = T.if_then_else(
            t < count, T.exp(scores[t] - new_m), 0.0
        )
        T.buffer_store(scores, probability, t)
    T.reduce_sum(scores, tile_sum, dim=0, clear=True)
    T.buffer_store(
        l_state, l_state[0] * alpha[0] + tile_sum[0], 0
    )
```

- **假设检验证据**：

**正向证据**

| 证据类型 | 分值 | 证据描述 |
|---|---:|---|
| 上下文防御缺失 | 20 | 正式文件第 242-262 行没有 get_thread_binding/tid==0 守卫、atomic 或同步调用；第 322-326 行的初始化同样位于 T.SimtVF(threads=128) 内且无单 lane 条件。 |
| 权威目标约束 | 20 | TileLang v0.1.15 的 frame.py 将 SimtVF(128) 定义为 128 个线程；其 codegen_ascend.cc 的 SIMT_VF 分支生成 __simt_vf__ helper 并以 dim3(thread_x,thread_y,thread_z) 调用 asc_vf_call。CANN 9.2《核函数（Kernel）配置》说明 asc_vf_call 按 threadNums 启动线程执行 SIMT VF 函数，且 SIMT 以线程为单位并行执行。 |
| 规范直接违反 | 20 | 正式设计 design.md 第 154 行要求同一 SimtVF 内跨 Parallel 阶段共享 scalar state 时在阶段边界使用已核实同步原语或改写为单线程持有状态；当前源码未体现这两种显式处理。 |

**负向证据**

| 证据类型 | 分值 | 证据描述 |
|---|---:|---|
| 可复现验证 | -30 | 正式目录 pytest-evidence.json 记录同一 SHA256 源码的 8 个测试全部通过（8 passed，returncode=0），包含 C4 空行/多 batch 和非整除 width；supplemental-results.json 还记录 C6、H64 与 native 对照通过。这些结果不支持“所有 lane 每次都执行同一 RMW 并必然产生大规模错误”的强假设，提示可能存在未核实的 uniform 标量处理或阶段同步，但不能替代完整 lowering 证明。 |
| 权威目标约束 | -20 | TileLang v0.1.15 thread_storage_sync.cc 含 ThreadSyncInserter 和基于共享存储冲突插入 tvm_storage_sync 的逻辑；但本次只核到通用同步框架，尚未取得当前 kernel 的 IR/生成源码，无法证明它覆盖本处全部跨阶段标量依赖。 |

自信值 = clamp(Σ正向 + Σ负向, 0, 100) = 10%；80% 为 FAIL 阈值。

- **修复建议**：先检查该 kernel 的 0.1.15 生成 CCE/IR，确认普通标量语句和 reduce 的实际 lane 语义及阶段同步。若所有 lane 都会执行这些语句，应将 m_state/alpha/l_state/tile_max/tile_sum 的更新以及相关标量读取放到明确的单 lane 控制路径，并在 Parallel 向量阶段前后加入与依赖匹配的线程同步/广播；或改用编译器明确支持的 uniform scalar、warp/block reduce 语义。不要用 atomic 累加替代 online-softmax 的有序状态更新。

### [tilelang-perf/TIL-1] 多核负载均衡

- **状态**：SUSPICIOUS | **置信度**：LOW
- **问题描述**：attention 以 rows*heads 个一次性 program 做二维展开，小 batch/head 形状下 task 数可能少于 设备核数，且每个 task 串行处理全部 ORI/CMP token；当前没有同口径 profiling 证明这种并行度 不会限制小 shape 性能。pid 的整除/取余映射本身未发现遗漏或重复。
- **文件**：/home/s00910136/tilelang_adapt/cannbot_gen_workdir/mixed_quant_sparse_flash_mla/mixed_quant_sparse_flash_mla.py
- **行号**：287-304
- **问题片段**：

```python
programs = rows * heads
total_width = ori_width + (cmp_width if has_cmp else 0)
ori_tiles = (ori_width + TILE_N - 1) // TILE_N
cmp_tiles = (cmp_width + TILE_N - 1) // TILE_N if has_cmp else 0

@T.prim_func
def row_head_attention(
    q: T.Tensor((rows, heads, HEAD_DIM), "bfloat16"),
    kv: T.Tensor((rows, total_width, HEAD_DIM), "bfloat16"),
    ori_lengths: T.Tensor((rows, 1), "int32"),
    cmp_lengths: T.Tensor((rows, 1), "int32"),
    sinks: T.Tensor((heads,), "float32"),
    out: T.Tensor((rows, heads, HEAD_DIM), "bfloat16"),
    lse: T.Tensor((1, rows, heads), "float32"),
):
    with T.Kernel(programs) as pid:
        row = pid // heads
        head = pid % heads
```

- **假设检验证据**：

**正向证据**

| 证据类型 | 分值 | 证据描述 |
|---|---:|---|
| 可达数据流 | 20 | 公开入口在 L495 从 q.shape 取得 rows、heads，并在 L571-L578 原样进入 attention grid；没有按核心数拆分 KV 或 persistent 调度。关联测试 test_mixed_quant_sparse_flash_mla.py L250-L259 的 C1 为 seqlen_q=2、n1=8， 因而只有 2*8=16 个 attention program；设计文档 L141 记录设备有 56 个 vector core。 该事实只说明小 shape 存在核数未占满的可能，尚不足以证明性能退化。 |

自信值 = clamp(Σ正向 + Σ负向, 0, 100) = 20%；80% 为 FAIL 阈值。

- **修复建议**：对 C1 等小 task 数代表 case 采集核利用率和耗时，再决定是否将 KV tile 拆分到更多 task 并增加必要的跨 task 归约；若 profiling 表明当前耗时可接受，则保留现有简单映射。

### [tilelang-red-line/3] 确保有符号整数运算不溢出

- **状态**：SUSPICIOUS | **置信度**：LOW
- **问题描述**：无法在已核实的公开输入范围内排除 IR 有符号整数中间值溢出。rows、heads、index_width、 padded_width、batch、table_width 和 page_size 来自未设公开上界的 tensor shape， 分别参与 programs=rows*padded_width、programs=rows*heads、pid 拆分、tile start 及 workspace/KV 地址计算。当前材料没有给出 T、K_o/K_c、B、W、pages 的最大 shape， 也没有核实这些表达式 lowering 后的 operand dtype，因此不能确认乘法/加法在溢出前已扩宽； 需补充公开最大 shape 与 IR dtype 证据。
- **文件**：/home/s00910136/tilelang_adapt/cannbot_gen_workdir/mixed_quant_sparse_flash_mla/mixed_quant_sparse_flash_mla.py
- **行号**：287-304
- **问题片段**：

```python
programs = rows * heads
total_width = ori_width + (cmp_width if has_cmp else 0)
ori_tiles = (ori_width + TILE_N - 1) // TILE_N
cmp_tiles = (cmp_width + TILE_N - 1) // TILE_N if has_cmp else 0

@T.prim_func
def row_head_attention(
    q: T.Tensor((rows, heads, HEAD_DIM), "bfloat16"),
    kv: T.Tensor((rows, total_width, HEAD_DIM), "bfloat16"),
    ori_lengths: T.Tensor((rows, 1), "int32"),
    cmp_lengths: T.Tensor((rows, 1), "int32"),
    sinks: T.Tensor((heads,), "float32"),
    out: T.Tensor((rows, heads, HEAD_DIM), "bfloat16"),
    lse: T.Tensor((1, rows, heads), "float32"),
):
    with T.Kernel(programs) as pid:
        row = pid // heads
        head = pid % heads
```

- **假设检验证据**：

**正向证据**

| 证据类型 | 分值 | 证据描述 |
|---|---:|---|
| 上下文防御缺失 | 20 | 公开入口 L495-L505 直接从 q/indices 取得 rows、heads、ori_width、cmp_width， L535-L543 计算 padded/total width，但未给出或校验 T/K 的最大边界； _run_side_gather L402-L425 同样未限制 batch、table_width、page_size、pages。 正式设计 L41-L55 只列出 shape 语义而无这些轴的公开最大值，原 DS41 编译声明 L3656-L3663 对 T1/K1/K2/ORI_BT/CMP_BT 也只有 min=1。故条例要求的最大绝对值 推导无法完成。 |
| 可达数据流 | 20 | 上述 shape 在 L414-L440 和 L571-L579 进入编译参数；gather L81、L92-L94 与 attention L287-L304 用其计算 grid、row、col/head。attention L215-L216、 L222、L267 还计算 start、base+start+t 并索引 kv；gather L181 用 row、col_offset+col 索引 workspace。若任一中间表达式在 lowering 后为窄有符号 类型并溢出，会影响任务映射或访存；但当前未取得 IR dtype 和最大 shape，尚不能 证明合法输入下实际溢出。 |

自信值 = clamp(Σ正向 + Σ负向, 0, 100) = 40%；80% 为 FAIL 阈值。

- **修复建议**：补充并核验公开接口的 T、K_o/K_c、B、W_o/W_c、P_o/P_c、page_size 最大值及对应字节/ flatten offset 上界；检查 pid、start、base+start+t、row*width+col 等表达式 lowering 后的 dtype。对可能覆盖完整范围的地址和循环偏移，在乘法/加法前显式扩宽，并在 Host 拒绝超出已验证范围的 shape。

### [tilelang-moe-quant/MQ-06] Scale 计算、rounding、饱和与尾块精度正确

- **状态**：SUSPICIOUS | **置信度**：LOW
- **问题描述**：正式测试的量化 KV 仅来自固定 seed 的正态随机输入，未覆盖 MQ-06 证据要求中的全零 block、极值、溢出或下溢及异常码点，也缺少独立的 group32/group16 往返反量化对拍。最终 attention 输出的 99.5% 合格率不能证明这些量化边界的 scale、rounding、饱和和 packed lane 行为正确。
- **文件**：/home/s00910136/tilelang_adapt/cannbot_gen_workdir/mixed_quant_sparse_flash_mla/test_mixed_quant_sparse_flash_mla.py
- **行号**：67-72
- **问题片段**：

```python
def _run_case(case, make_ref):
    inputs, ref = make_ref()
    packed = golden.pack_pa_layout(ref, block_size=64)
    expected_out, expected_lse = golden.mqsmla_cpu_benchmark(
        ref, return_softmax_lse=True
    )
```

- **假设检验证据**：

**正向证据**

| 证据类型 | 分值 | 证据描述 |
|---|---:|---|
| 规范直接违反 | 40 | 正式文件中的 C1、C2、C3、C4、C5 和 WIDTH130 均调用 golden.make_inputs 生成普通随机 KV；全文没有零 scale block、FP8/FP4 极值、饱和、下溢、NaN 或异常 packed nibble 的定向构造，不满足本条例证据要求列出的边界覆盖。 |
| 可达数据流 | 20 | 关联 golden 的 make_inputs 仅接受 dist=norm（mqsmla_golden.py L369-L374），并在 L406-L411 通过 randn 乘 0.5 后执行 quantize_group；正式测试没有改写这些 KV data/scale，因此上述普通随机路径是所有精度用例的实际输入来源，零块和极值值域未进入被测 kernel。 |

**负向证据**

| 证据类型 | 分值 | 证据描述 |
|---|---:|---|
| 防御存在 | -20 | C2/C4（正式测试 L269-L305、L323-L338）同时覆盖 ORI E4M3 group32 与 CMP E2M1 group16，随机数据包含正负值，并通过 CPU reference 比较最终 out/LSE；C4 的 ORI length=17、CMP length=37 及 WIDTH130 覆盖部分 index tile。这些检查只覆盖普通值域和部分前缀，不能排除零块及极值问题。D=512 可被 32 和 16 整除，因此不存在量化 group 维度的非整尾块。 |

自信值 = clamp(Σ正向 + Σ负向, 0, 100) = 40%；80% 为 FAIL 阈值。

- **修复建议**：增加直接针对 record 解码和反量化的 fp32 reference 用例，显式构造全零 block、正负最大值、会触发饱和或下溢的值、FP8 特殊码点以及全部 E2M1 nibble，并逐 group 比较 scale、码值和 BF16 反量化结果；保留现有随机端到端及部分 tile 用例。

### [python-secure/2.1] 禁止通过异常泄露敏感数据

- **状态**：SUSPICIOUS | **置信度**：LOW
- **问题描述**：main 将来自 MQSMLA_TEST_CASES 环境变量的原始 name 直接放入 ValueError。 该外部字符串的内容和长度没有限制，无法确认其中是否含敏感信息，无效配置可经默认异常路径进入 CI 或共享日志。
- **文件**：/home/s00910136/tilelang_adapt/cannbot_gen_workdir/mixed_quant_sparse_flash_mla/test_mixed_quant_sparse_flash_mla.py
- **行号**：633-638
- **问题片段**：

```python
results = []
for name in selected:
    name = name.strip()
    if name not in runners:
        raise ValueError(name)
    results.append(runners[name]())
```

- **假设检验证据**：

**正向证据**

| 证据类型 | 分值 | 证据描述 |
|---|---:|---|
| 可达数据流 | 20 | 第 622-624 行通过 os.environ.get 读取 MQSMLA_TEST_CASES 并 split 为 selected； 第 635 行将元素 strip 后赋给 name，第 636-637 行在无效分支未经脱敏或长度限制即执行 raise ValueError(name)。 |

自信值 = clamp(Σ正向 + Σ负向, 0, 100) = 20%；80% 为 FAIL 阈值。

- **修复建议**：不在异常中回显环境变量原文，改为固定错误说明并列出受支持的测试用例名； 如确需定位输入，仅输出经过长度限制和脱敏的标识。

## 10. 问题统计摘要

### Lint问题（按错误代码）

| 代码 | 出现次数 |
|---|---:|
| C408 | 2 |
| I001 | 1 |
| RUF059 | 2 |
| RUF100 | 3 |
| SIM117 | 1 |

### 格式问题

| 语言 | 问题数 |
|---|---:|
| Python / TileLang | 2 |
| C/C++ | 0 |

### 必要Review问题（按条例身份）

| Canonical条例身份 | FAIL | SUSPICIOUS |
|---|---:|---:|
| doc-style/D3 | 0 | 1 |
| doc-style/D4 | 0 | 1 |
| python-secure/1.1 | 1 | 0 |
| python-secure/2.1 | 0 | 1 |
| tilelang-moe-quant/MQ-03 | 1 | 0 |
| tilelang-moe-quant/MQ-06 | 0 | 1 |
| tilelang-perf/PERF-4 | 0 | 1 |
| tilelang-perf/PERF-5 | 0 | 1 |
| tilelang-perf/PREC-2 | 1 | 0 |
| tilelang-perf/PREC-4 | 0 | 1 |
| tilelang-perf/TIL-1 | 0 | 1 |
| tilelang-perf/TIL-2 | 0 | 1 |
| tilelang-red-line/1 | 2 | 0 |
| tilelang-red-line/2 | 2 | 0 |
| tilelang-red-line/3 | 0 | 2 |
| tilelang-red-line/6 | 0 | 1 |
| tilelang-red-line/8 | 0 | 1 |

## 11. 下一步操作

```bash
# 重新查看格式问题
ruff check <file>
ruff format --diff <file>
clang-format --style=file <file> | diff -u <file> -
```

- 格式问题只能在全部检查完成并获得用户明确同意后自动修复。
- references检视发现属于语义问题，只提供证据和建议，不自动修改。
