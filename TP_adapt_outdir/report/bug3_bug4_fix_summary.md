# Bug 3 & Bug 4 修复总结 — `mixed_quant_sparse_flash_mla` TP8 适配

> 背景：将 main-line arch35 DSL 的小 head / `head_bucket=32` 能力回移植到已部署的 DS41
> 包，使 TP8 下每 rank 只算 8 个本地 Q head（G=64, P=8, H=8）被接受且结果正确。
> 在 NPU 实测验证阶段，移植版本先后暴露两个缺陷，均通过与 main-line arch35 参考实现
> 逐行 diff 定位并修复。参考实现（只读、未改动）：
> `ops-transformer/attention/mixed_quant_sparse_flash_mla/op_dsl/arch35/mixed_quant_sparse_flash_mla.py`。
> 修复后文件：`TP_adapt_outdir/patched/ops_pkg/mixed_quant_sparse_flash_mla.py`。

---

## 0. 关键背景（理解两个 bug 的前提）

- 部署版 cannbot_dsl 为 **0.8.2**，它对 `tile_slice` 生成的 `cannir.tile` 叶子节点
  有严格对齐校验：叶子形状必须是编译期正整数常量，或携带 `TileType` 对齐声明。
- DS41 把 64 个 head 映射到两个 AIV 半区，`tile_vec_m = 16`，每半区固定覆盖 16 个 lane。
  - **64-head**：每半区 32 head / 16 lane = 2 head/lane，16 个 lane **全部有效**。
  - **8-head（TP8）**：每半区 4 head / 16 lane = 0.25 head/lane，即每半区只有前
    **4 个 lane 有效**，lane 4..15 不对应任何真实 head。
- 模块常量 `N1 = 64` 保持不变，FD 工作区步长（`FD_O_ELEMS = N1*D`、
  `FD_MS_ELEMS = 2*N1`）**永不压缩到 8**；但输出/LSE 按实际 `num_heads=8` 寻址。
- `full_heads` 是一个会折叠为真实 Python `bool` 常量的表达式，64-head 为 `True`，
  8-head 为 `False`，控制大小 head 两条代码路径。

---

## Bug 3 — `tile_slice` 运行期维度导致 MLIR 验证失败（连带回归 64-head）

### 3.1 问题描述

移植后的小 head 代码在 NPU 上 **JIT 编译即失败**，不仅 8-head 失败，连原本正常的
**64-head 也一并回归失败**。错误来自 CANN 算子 tiling 校验器：

```
[CANN][VECTOR][TilingVerify][VerifyTiling] Invalid arg: for op tile,
cannir.tile_slice op tile leaf 0 must be a positive compile-time constant or
carry a TileType alignment declaration
```

（原始错误文本见 `patched/CHANGELOG.md` 第 213-214 行。）

### 3.2 根因分析

移植版本在若干写回路径里使用了 **显式运行期计数的 `tile_slice` / `make_layout`**：

```python
tile_slice(tensor, (count, dim), (offset, 0))        # count 是运行期值
make_layout((count, ...))                            # count 是运行期值
```

cannbot_dsl 0.8.2 在遇到这种「形状里含运行期符号、且未携带对齐声明」的 slice 时，
会把它降级为一个 **动态 `cannir.tile` 叶子节点**，该叶子没有 `TileType` 对齐信息，
于是被 `VerifyTiling` 拒绝。

**为什么 64-head 也被回归（最关键的一点）：** 出问题的两个调用点位于
`Vector.fd_reduce`（FD 归约路径），它们**没有被 `full_heads` 门控**——即无论
64-head 还是 8-head，只要走 FD 路径就会执行这段动态 slice 代码。因此 64-head 的
FD 形状同样生成非法 IR，编译失败。换句话说，这个 bug 的影响范围是「所有走 FD 的
形状」，而 8-head 只是最先被触发的那个。

> 反证（去风险）：main-line arch35 的 `_compile_mqsmla(head_bucket=32)` 在同一
> cannbot_dsl 0.8.2 下能正常编译，说明**动态 N1 本身是受支持的**，失败纯粹是移植
> 版本的写法与 main-line 不一致所致——必须让移植代码在形状/对齐表达上对齐 main-line。

### 3.3 修复方案

核心原则：**所有小 head 路径上的切片改用 Python 切片下标 `tensor[a:b, ...]`**
（cannbot_dsl 会为这种写法自动携带对齐声明，不会降级为裸动态 tile 叶子），并将
main-line 中用寄存器 gather 的写法一并移植过来。具体改动点：

1. **`_finalize_tail_o`**（L902-910）：输出写回改用切片下标：
   ```python
   o_tile_gm[h0 : h0 + count, half * 256 : (half + 1) * 256]   # GM 侧
   self.out_halves[half][0:count, 0:256]                        # UB 侧
   ```

2. **`_store_lse`**（L912-927）：小 head 分支用 `lse_gm[lse_base:lse_base+count,]`，
   源侧用 `from_tensor(src_ub, layout=make_layout((self.tile_vec_m,)))[0:count,]`
   （先按固定 16 对齐布局取，再用 `[0:count,]` 截出有效 head）。

3. **`load_sinks`**（L929-944）：小 head 分支用
   `self.sinks_ub[0:1, 0:count] ← sinks_gm[0:1, h0:h0+count]`。

4. **`finalize_empty`**（L963-992）：小 head 分支先取
   `half = o_tile_gm[out_h0:out_h0+count, 0:self.tile_d]`，再逐行清零，避免越界写到
   运行期 stride 之后的 `N1` 之外区域。

5. **`fd_reduce`**（L1057-1121）— 修复 64-head 回归的关键：
   - LSE 写回（L1087-1092）：`lse_gm[lse_base:lse_base+count,]` + 源侧 `[0:count,]`。
   - 输出写回（L1117-1121）：`out_gm[output_start:output_start+count, 0:self.tile_d]`。
   - `ms_source`（L1073）：`.view(k, FD_MS_ELEMS)` 后用 `tile_slice(... (0,0))`
     取固定形状，保持编译期常量。

6. **`_fd_lse_to_ub`**（L1225-1238）：原来用动态 `tile_slice` 从 16 行里 gather 出
   `[local_start, local_start+count)` 段。改为 main-line 的寄存器 gather 写法：
   ```python
   selected = rr.vgather_reg(lse, rr.varange(local_start, dtypes.uint32))
   output_mask, _ = rr.update_mask(count, elem_bits=32)
   rr.vstore(lse_buf, 0, selected, output_mask)
   ```
   这是 MTE3 对齐要求（即使只有 1 个非对齐 head，源 UB 也必须对齐），gather 到
   buffer 原点后按 `count` mask 写出，彻底避开动态 tile 叶子。

7. **`head_count` / `head_start` 改为 `@jit` 纯算术**，`output_view`（L2815-2822）
   增加 `.view(self.num_heads(), self.tile_d)` 折叠，使输出 view 的形状携带对齐
   声明，供 `fd_reduce` 的 `self.out_view[local_start:local_start+count, ...]` 正确寻址。

> 一句话：把「运行期计数 + 裸 tile_slice/make_layout」全部替换为「固定对齐布局 +
> Python 切片下标 / 寄存器 gather」，让 cannbot_dsl 0.8.2 的 lowering 能保留对齐元信息。

### 3.4 验证

- 修复后 `_compile_mqsmla(head_bucket=64)` 与 `(head_bucket=32)` 均编译通过
  （`logs/bug3_fix_64head.log`、`logs/bug3_fix_8head.log`）。
- 全量套件回归通过：64-head 无回归、8-head SWA/CSA/FD 全部等价
  （`logs/run_verify_FINAL.log`）。

### 3.5 影响范围

- 修复前：**所有走 FD 的形状**（64-head 与 8-head 均）编译失败；非 FD 小 head 路径
  也有部分 slice 点会失败。
- 修复后：64-head 与 8-head 的 FD / 非 FD 路径均编译通过，且 64-head 数值无回归
  （BF16 100%，max_abs 2.4e-4）。

---

## Bug 4 — 8-head FD 归约输出 `nan`（正确性 bug）

### 4.1 问题描述

Bug 3 修复后编译通过，但在激活 FD 的形状上（`fdUsedVecNum=44`，即 S1=32/S2=4096/
S2C=1024/K1=128/K2=512 经验触发），**8-head 的输出出现 `nan`**，而 64-head 正常。

复现实测（`logs/fd_nan_repro.log`，同一确定性输入）：

| 配置 | fdUsed | 结果 |
|---|---|---|
| n1=64（整图） | 44 | `nan=False`，`pass=100.0000%`，max_abs=0.000488 |
| n1=8 shard=0 | 44 | **`nan=True`**，`pass=71.4516%`，max_abs=nan |

修复后（`logs/fd_nan_fix_diag.log`）：

| 配置 | fdUsed | 结果 |
|---|---|---|
| n1=64 | 44 | `nan=False`，`pass=100.0000%` |
| n1=8 shard=0 | 44 | **`nan=False`**，`pass=100.0000%`，max_abs=0.000488 |

### 4.2 根因分析

问题出在 `Vector.softmax_rest_full`（L613 起）。移植版本缺少 main-line 的两个关键
元素，导致**只有 8-head 的 FD 路径**被污染：

**缺失元素 1：`head_rows` 行界。**
移植版本的两个 score 扫描循环（求 row max、求 row sum）直接遍历
`self.tile_vec_m`（=16）行。但 8-head 时每 AIV 半区只有 `head_count()=4` 个真实 head，
行 4..15 在 `buf_score` 里是**未初始化的垃圾数据**。

**缺失元素 2：`state_mask` 加宽。**
在线 softmax 状态（`sm_max` / `sm_sum`）的 staging store 使用了普通 `mask`（16 lane），
而不是 main-line 的 `state_mask = update_mask(2 * tile_vec_m)`（覆盖交错布局需要的
32 lane）。未初始化行的垃圾值通过这两处被写入 softmax 状态。

**为什么只污染 FD、且只污染 8-head：**

- **只污染 FD**：非 FD 路径只读取有效 `count` 个 head 对应的 lane（受 `count` 截断），
  不会消费 lane 4..15 的垃圾；而 FD 归约（`fd_reduce`）要对 `sm_max`/`sm_sum` 做
  **跨 16 lane 的无掩码 max/sum 归约**，未初始化行一旦被写入就会参与归约，垃圾值
  （含未初始化内存，可能含 nan/inf）直接污染最终 max → 整条输出变 nan。
- **只污染 8-head**：64-head 时 16 个 lane 全部对应真实 head（`head_count()=32` 跨
  两半区，每半区 16 有效），循环遍历到的每行都有合法 score，没有未初始化行，故不受影响。

即：`head_rows` 缺失 → 垃圾行被计算；`state_mask` 缺失 → 垃圾行被写入在线状态；
FD 的无掩码归约 → 垃圾行污染全局 → nan。三者缺一不可，所以恰好表现为「8-head + FD」。

### 4.3 修复方案

将 `softmax_rest_full` 对齐到 main-line，补上 `head_rows` 行界与 `state_mask`：

```python
# L628-630：行界 = 有效 head 数（64-head 时仍为 tile_vec_m=16）
head_rows = self.tile_vec_m
if const_expr(not self.full_heads):
    head_rows = max(self.head_count(), 1)

# L634-636：状态写回 mask 加宽到 2*tile_vec_m，覆盖交错在线状态布局
mask = rr.full_mask(elem_bits=32)
state_mask = mask
if const_expr(self.tile_vec_m < 32):
    state_mask, _ = rr.update_mask(2 * self.tile_vec_m, elem_bits=32)
```

然后：

1. **两个 score 循环上界改为 `head_rows`**（L696-701 求 row max 循环、L749-754 求
   row sum 循环均用 `dtypes.int32(head_rows)`），只计算真实 head 行，杜绝读取
   `buf_score` 的未初始化行。

2. **所有 `sm_max` / `sm_sum` 的 staging store 改用 `state_mask`**（L667、L673、
   L746、L824 等），与 main-line 一致，保证交错布局下状态写入完整。

> 修复是最小化且与 main-line 逐行对齐的：没有改动 FD 归约本身的数值逻辑，只修正了
> 「哪些行参与 softmax 状态计算」和「状态写回的 mask 宽度」这两个边界条件。

### 4.4 验证

- 修复前后对比见上表：8-head FD 从 `nan=True / pass=71.45%` 变为
  `nan=False / pass=100.0000%`，且与 64-head 整图的 max_abs 完全一致（0.000488），
  说明 FD 路径数值正确且无精度损失。
- 全量套件中 `ORI_CMP_SPARSE FD (fdUsed=44)` 用例 PASS：`shard_eq 100%`、`eq_max 0`、
  `empty_zero True`、`lse_max 0`（`logs/p1_8head_equivalence.log`）。

### 4.5 影响范围

- 修复前：**8-head + 激活 FD** 的所有形状输出 nan；8-head 非 FD（fdUsed=0）与
  64-head 全部正常。
- 修复后：8-head 在 FD 与非 FD 形状下均正确；64-head 行为不变（`head_rows` 仍为
  16，`state_mask` 分支条件 `tile_vec_m < 32` 对 16 恒成立，与原 64-head 语义等价）。

---

## 5. 两个 bug 的共性与经验

1. **「移植对齐 main-line」是最高效的定位手段。** 两个 bug 的根因都是移植代码与
   main-line arch35 存在写法差异；cannbot_dsl 0.8.2 的 lowering 对写法敏感（对齐
   声明、mask 宽度、循环上界），靠「想当然」写小 head 分支极易踩坑。每处改动都以
   main-line 对应行为基准核对，避免臆造。

2. **先做去风险证明再修。** 修复前先证明 main-line 的 `head_bucket=32` 在同环境可
   编译，确认「动态 N1 可行」，把问题收敛到「移植差异」而非「工具链不支持」，避免
   走偏到错误的解决方向。

3. **必须用真实 NPU 测量判定，不能以「编译通过」当 PASS。** Bug 4 是在 Bug 3 修复
   后「编译通过」的状态下才暴露的数值正确性问题；只有跑 FD 形状并比对 64-head 整图
   才能发现。每个 PASS 都对应 `logs/` 里一条真实测量记录。

4. **关注「边界 lane」与「无掩码归约」的组合。** 8-head 的每半区只有 4/16 lane 有效，
   任何「固定按 16 lane 写、再无掩码归约」的路径都会被未初始化 lane 污染。修复思路
   是「用 `head_rows` 截断写入范围」+「用正确宽度的 mask 保护状态」，而不是去改归约。

---

## 6. 验证汇总（均为真实 NPU 测量，Ascend 950 card 0，JIT/default 模式）

| 检查项 | 结果 | 日志 |
|---|---|---|
| Bug 3 修复后 64-head 编译 | 编译通过 | `logs/bug3_fix_64head.log` |
| Bug 3 修复后 8-head 编译 | 编译通过 | `logs/bug3_fix_8head.log` |
| 64-head 回归（无 Bug 3 回归） | PASS，BF16 100%，max_abs 2.4e-4 | `logs/p1_64head_regression.log` |
| 8-head 非 FD 等价（SWA/CSA） | PASS，shard_eq 100%，eq_max 0 | `logs/p1_8head_equivalence.log` |
| 8-head FD 等价（fdUsed=44，Bug 4 修复点） | PASS，shard_eq 100%，eq_max 0，lse_max 0 | `logs/p1_8head_equivalence.log` |
| 8-head FD nan 修复前后对比 | nan True→False，pass 71.45%→100% | `logs/fd_nan_repro.log` / `logs/fd_nan_fix_diag.log` |
| 8-head ACL graph 捕获/回放（含 FD） | 全部 bit-exact，max_abs 0.0 | `logs/p3_graph_8head.log` |
| 全量套件 | 64-head 回归 / 8-head 等价 / 8-head graph 三项全 PASS | `logs/run_verify_FINAL.log` |

---

## 7. 相关文件

- 修复后源码：[mixed_quant_sparse_flash_mla.py](file:///home/s00910136/tilelang_adapt/TP_adapt_outdir/patched/ops_pkg/mixed_quant_sparse_flash_mla.py)
  - Bug 3 关键方法：`_finalize_tail_o` L902、`_store_lse` L912、`load_sinks` L929、
    `finalize_empty` L963、`fd_reduce` L1057、`_fd_lse_to_ub` L1225、`output_view` L2815
  - Bug 4 关键方法：`softmax_rest_full` L613（`head_rows` L628、`state_mask` L634）
- 变更记录（含 §6 bug 详述、§7 实测结果）：[patched/CHANGELOG.md](file:///home/s00910136/tilelang_adapt/TP_adapt_outdir/patched/CHANGELOG.md)
- 完整 diff：`diffs/ds41_compute.patch`
- 主报告：[report/TP8_adaptation_report.md](file:///home/s00910136/tilelang_adapt/TP_adapt_outdir/report/TP8_adaptation_report.md)
