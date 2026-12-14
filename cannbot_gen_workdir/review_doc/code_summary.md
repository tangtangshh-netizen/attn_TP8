# 文件检视概要

## 检视范围

| 文件 | 文件类型 | 代码侧别 | 角色 | 范围 |
|---|---|---|---|---|
| `/home/s00910136/tilelang_adapt/cannbot_gen_workdir/mixed_quant_sparse_flash_mla/mixed_quant_sparse_flash_mla.py` | 混合 Python（含 TileLang Kernel 与 Host） | 混合 | 两个 JIT kernel、attention 辅助发射函数、参数检查、缓存、workspace 与公开包装 | 正式检视 |
| `/home/s00910136/tilelang_adapt/cannbot_gen_workdir/mixed_quant_sparse_flash_mla/test_mixed_quant_sparse_flash_mla.py` | Python Host | Host | NPU 精度、边界、TP8 分片、公开输出契约测试及 CLI | 正式检视 |
| `/home/s00910136/tilelang_adapt/cannbot_gen_workdir/mixed_quant_sparse_flash_mla/design.md` | Markdown | N/A | Ascend950 设计、接口、算法、资源与验证计划 | 正式检视 |
| `/home/s00910136/tilelang_adapt/TP_adapt_outdir/patched/vllm_ascend/mixed_quant_attention.py` | Python Host | Host | 真实 vLLM A5 packed-cache `qsmla` 调用上下文 | 仅上下文 |
| `/home/s00910136/tilelang_adapt/TP_adapt_outdir/patched/vllm_ascend/dsa_v41.py` | Python Host | Host | `_forward_attention` 到 `backend.qsmla` 的上游调用与 metadata 结构 | 仅上下文 |
| `/home/s00910136/tilelang_adapt/TP_adapt_outdir/baseline/vllm_ascend/packaged_attention.py` | Python Host | Host | DS41 自定义 op schema、输出分配及显式 `out/lse` 传递上下文 | 仅上下文 |
| `/home/s00910136/tilelang_adapt/TP_adapt_outdir/patched/ops_pkg/mixed_quant_sparse_flash_mla.py` | Python Host（含原 DSL 实现，未完整纳入检视） | Host（仅本次读取的公开 wrapper/校验段落） | 原 DS41 公开 schema、显式输出 ABI、metadata/workspace 对照 | 仅上下文 |
| `/home/s00910136/tilelang_adapt/ops-transformer/experimental/attention/mixed_quant_sparse_flash_mla_dsl/tests/mqsmla_golden.py` | Python Host | Host | 测试直接导入的 CPU golden、输入生成和 PA 打包 | 仅上下文 |
| `/home/s00910136/tilelang_adapt/ops-transformer/experimental/attention/mixed_quant_sparse_flash_mla_dsl/tests/test_constants.py` | Python Host | Host | 测试常量 `D=512`、544/320-byte record、metadata=1024 | 仅上下文 |

整体文件类型: 混合（Python/TileLang + Markdown）
整体代码侧别: 混合（Kernel + Host；Markdown 为 N/A）
算子或文档名称: `mixed_quant_sparse_flash_mla_tilelang` / `mixed_quant_sparse_flash_mla`
功能概述: 面向 DS41 `quant_mode=1`、TND Q 与 PA_BBND paged KV，用 gather/dequant 和 row/head online-softmax 两个 TileLang 阶段计算 ORI 与可选 CMP 显式稀疏 MLA，返回 BF16 O 和可选 FP32 LSE；不含 TP 通信。

## 代码脉络

入口与调用链:

- 公开入口为 [mixed_quant_sparse_flash_mla_tilelang](file:///home/s00910136/tilelang_adapt/cannbot_gen_workdir/mixed_quant_sparse_flash_mla/mixed_quant_sparse_flash_mla.py#L445-L618)，由同目录测试直接导入和调用；`__all__` 仅导出该函数（L621）。
- Host 校验/长度补全/scale 解析（L479-L533）→ 按 128 对齐两侧宽度并 `torch.empty` 行级 workspace（L535-L544）→ [`_run_side_gather`](file:///home/s00910136/tilelang_adapt/cannbot_gen_workdir/mixed_quant_sparse_flash_mla/mixed_quant_sparse_flash_mla.py#L389-L442) 分别调用 ORI/CMP `_build_gather` 编译产物 → [`_build_attention`](file:///home/s00910136/tilelang_adapt/cannbot_gen_workdir/mixed_quant_sparse_flash_mla/mixed_quant_sparse_flash_mla.py#L278-L366) 编译产物读取 workspace、lengths 和 sinks，生成 `actual_out/actual_lse` → 按 `out/lse/return_softmax_lse` 复制或直接返回（L581-L618）。
- `_build_gather` 内的 `gather_dequant` 是第一个 `@T.prim_func`（L83-L183）；`_build_attention` 内的 `row_head_attention` 是第二个（L292-L366）。[`_emit_attention_side`](file:///home/s00910136/tilelang_adapt/cannbot_gen_workdir/mixed_quant_sparse_flash_mla/mixed_quant_sparse_flash_mla.py#L186-L275) 不是独立 kernel，而是在 attention builder 中展开 ORI/CMP 计算骨架的 Python 辅助函数。
- 编译缓存为进程内 `_GATHER_KERNELS`、`_ATTENTION_KERNELS` 字典和 `threading.Lock`（L28-L30、L414-L441、L571-L580）。未确认存在跨进程/持久磁盘缓存或图捕获专用缓存路径。
- 真实 vLLM 上下文：`DeepseekV41` 的 `_forward_attention` 在存在 packed backend 时调用 `backend.qsmla`（`dsa_v41.py:732-751`）；[`qsmla`](file:///home/s00910136/tilelang_adapt/TP_adapt_outdir/patched/vllm_ascend/mixed_quant_attention.py#L246-L314) 解析 ORI indices/lengths、构造 CMP indices/lengths、检查 head/plan，再调用 `ops.mixed_quant_sparse_flash_mla(..., return_softmax_lse=False)`（L293-L313）。
- 当前检索只发现正式测试调用 `mixed_quant_sparse_flash_mla_tilelang`，未发现 patched vLLM 生产代码导入或绑定该符号；`ops` 来自 `vllm_ascend.ops.packaged_attention`（`mixed_quant_attention.py:9`），patched 树中对应模块实体及最终 `_get_dsl_ops` 指向未在本次确认。因此“真实 qsmla 已调用本 TileLang 包装”未确认。

数据流:

1. Host 接收 `q[T,H,512] BF16`、ORI/CMP paged uint8 records、`indices[T,1,K] int32`、`lengths[T,1] int32`、`block_table[B,W] int32`、`cu_seqlens_q[B+1] int32`、`sinks[H] FP32` 和 `metadata[1024] int32`。
2. `rows=T`、`heads=H`；ORI 宽度取 `ori_sparse_indices.shape[2]`，CMP 仅在 `cmp_kv is not None` 时启用。None length 在 Host 用 `torch.full` 补成全宽；无 CMP 时构造零 CMP lengths（L495-L525）。`seqused_q/seqused_ori_kv/seqused_cmp_kv` 直接 `del`，不参与计算（L472-L479）。
3. `K_o/K_c` 分别向上对齐到 128 得 `ori_padded/cmp_padded`；`total_width=ori_padded+cmp_padded`。workspace 为 `[T,total_width,512] BF16`，设备与 q 相同，使用 `torch.empty`，每次公开调用重新分配（L535-L544）。没有独立 FD partial-output workspace 或 address table 分配。
4. gather grid=`rows*padded_width`，`row=pid//padded_width`、`col=pid%padded_width`（L81、L92-L94）。每个 program 复制整份 `cu_seqlens_q` 到 UB，按 `row >= cu[b+1]` 顺序扫描确定 batch；仅当 `col < min(index_width,length[row])` 时读取 index、逻辑 page、block table 和一条 544/320-byte record，否则保持输出为零（L103-L123）。随后解码并写 `workspace[row,col_offset+col,:]`；越界 index 宽度的补齐列也由同一 grid 覆盖并写零（L179-L181）。
5. attention grid=`rows*heads`，`row=pid//heads`、`head=pid%heads`（L287、L302-L304）。读取 q row/head 和 sink，初始化 `m=sink,l=1,acc=0`，依次处理 ORI（base=0）和可选 CMP（base=ori_padded）。每个 128-token tile 对每 token 读取同一 workspace row，计算 512 维 QK 点积，再做 tile max/rescale/概率和/PV；最终写 `out[row,head,:]` 和 `lse[0,row,head]`（L321-L364）。
6. JIT attention 声明 `out_idx=[-2,-1]`，返回新分配的 `(out,lse)`；gather 声明 `out_idx=[]`，直接写传入 workspace。公开包装在调用后处理外部输出：`out=None` 返回 JIT tensor，否则校验后 `copy_`；`return_softmax_lse=False` 时返回新的空 `[0] FP32`，且非空 lse 会报错；为 True 时 `lse=None` 返回 JIT LSE，否则要求 `[1,T,H] FP32` 后复制（L581-L618）。

主要计算:

- ORI：`raw[d]` 按 `float8_e4m3fn` 解释，scale 为 record 偏移 512 起的 BF16，每 32 个 D 分量一组；码值和 scale 转 FP32 相乘后舍入 BF16（L125-L139、L174-L177）。
- CMP：前 256 字节每字节含两个 E2M1 nibble，偶 D 用低 nibble、奇 D 用高 nibble；代码显式映射 magnitude `0,1,2,3,4,5,6,7 → 0,.5,1,1.5,2,3,4,6`，`code>=8` 取负；scale 从偏移 256 起按每 16 个 D 一组的 BF16 读取（L140-L177）。
- QK：`dot=sum_{d=0}^{511} FP32(q_bf16[d]*k_bf16[d])`，有效 token 的 `scores[t]=dot*softmax_scale`，无效 lane 为 `-inf`（L221-L240）。
- Online softmax：`tile_max=max(max_tile scores,0)`；`new_m=max(old_m,tile_max)`（`count==0` 时保持 old_m）；`alpha=exp(old_m-new_m)`，且 `old_m==new_m` 时强制 alpha=1；`p[t]=exp(scores[t]-new_m)`（仅 `t<count`，其余 0）；`l=alpha*l+sum(p)`；`acc=alpha*acc+sum_t BF16(p[t])*k[t]`（L242-L275）。
- 输出：`out=BF16(acc/l)`，`lse=m+log(l)`（L359-L364）。空有效行保持 `acc=0,l=1,m=sink`；`-inf` sink 的相等分支避免 `exp(-inf - -inf)` 产生 NaN 的代码路径（L244-L250、设计 L33）。

### 关键分支与边界

| 条件 | 位置 | 触发场景 | 处理逻辑 |
|---|---|---|---|
| `col < min(index_width,length)` | 主文件 L108-L123 | 实际 index 外、length 外或 padding 列 | 不读 index/KV；此前 out 清零，最终仍写 workspace |
| `has_cmp = cmp_kv is not None` | L499-L509、L557-L569、L351-L357 | CMP 存在/缺失或仅给部分 CMP 参数 | 缺失时拒绝零散 CMP index/table；存在时单独 gather 并追加 attention side |
| `t < count` | L216、L232-L239、L255-L257 | tile 内有效前缀与尾块 | 无效 t 的 score 保持/写入 `-inf`，概率为 0；QK 循环仍固定执行 `TILE_N` 次 |
| `count > 0` | L245-L246 | length 已耗尽形成的空 tile | 不更新 `m_state`；仍执行该 tile 的归约、rescale 与 PV 循环 |
| `old_m == new_m` | L247-L250 | 最大值不变，含 `-inf == -inf` | alpha 强制为 1 |
| `if has_cmp`（kernel 编译期） | L288-L290、L351-L357 | 按编译参数裁剪 CMP | 无 CMP 时 `cmp_tiles=0`，不发射 CMP side |
| `out/lse is None`、`return_softmax_lse` | L589-L618 | 外部输出是否提供、是否请求 LSE | 直接返回 JIT tensor 或复制到外部 tensor；false 时返回空 `[0]`，并拒绝非空 lse |
| `quant_mode/layout` 与输入检查 | L481-L493、L369-L386、L402-L412 | 不支持模式/layout、错误 q/sinks/metadata/PA 参数 | 抛出 TypeError/ValueError；完整校验范围见下表 |
| 测试 C4 `-inf` sink | 测试 L310-L320 | ORI/CMP 均为空且 sink 为 `-inf` | 要求空行输出全零、LSE 与 sink 精确相等 |

补充结构事实：`_emit_attention_side` 的外层 `tile_count=ceil(width/128)` 来自 **index tensor 宽度/对齐宽度**，不是运行时 `length`；每个 tile 内 `for t in T.serial(TILE_N)` 固定 128 次，且每次都执行 `T.copy(kv[row,base+start+t,:],...)`，包括 `t>=count` 的位置（L214-L222、L266-L267）。因此代码事实与设计 L158“`t>=count` 不读取 index/KV”的表述不一致；本阶段只记录，不作条例判定。对 length=0，Host 仍按全宽编译并启动这些 tile；是否越界取决于 workspace 已按 padded width 分配，而非真实 KV 读取。

### 参数来源与防御

| 参数 | 定义/来源 | 校验位置 | 使用位置 | 已确认约束 |
|---|---|---|---|---|
| `q` | 公开参数；shape 取 `rows,heads,dim` | L369-L373；L495 解包 | gather 不用；attention L294、L321 | 必须 torch.Tensor、BF16、3D、末维 512；未找到 contiguous、device、`rows>0`、H∈{8,64} 或 stride 检查 |
| `ori_kv/cmp_kv` | 公开参数；shape 为 `[pages,page_size,1,row_bytes]` | `_validate_common` L374-L375；`_run_side_gather` L403-L406 | L85、L120-L123 | ORI 必需；两侧均要求 uint8 和对应末维 544/320；未找到 dim=4、shape[2]=1、page_size、stride、device、index 上界或 page 范围检查 |
| `ori/cmp_sparse_indices` | 公开参数；`index_width=shape[2]` | L374-L375；L402、L407-L408；ORI/CMP 正数宽度 L496-L505 | L86、L114-L118 | int32 且 `shape[1]==1`；ORI 必需、宽度>0；未找到 dim 完整秩、`shape[0]==rows`、device、负值/越界 index 检查 |
| `ori/cmp_topk_length` | 外部参数；None 时 Host 按 index 宽度补满；无 CMP 时补零 | L409-L410（仅实际传入 gather 的 tensor）；L511-L525 | L87、L104、L108；attention L296-L297、L213、L216 | int32 且 shape 严格为 `[rows,1]`；未找到 0≤length≤index_width、device 或负值检查；None 分支由 Host 生成全宽 |
| `ori/cmp_block_table` | 公开参数；`table.shape[0/1]` 进入 gather key 和 builder | L374-L375、L411-L412、L420-L422 | L89、L118 | int32、2D；未找到 shape[0]==batch、stride、device 或 physical page 范围检查 |
| `cu_seqlens_q` | 公开参数；`batch=table.shape[0]`，不是直接由 cu 长度减一取得 | L376-L377 | L88、L103、L110-L112 | int32 一维；未找到长度等于 `batch+1`、首项 0、末项 T、单调、device 或内容检查 |
| `sinks` | 公开参数 | L378-L379 | L298、L322 | FP32 且 shape 严格为 `[H]`；未找到 finite/device/contiguous 检查 |
| `metadata` | 公开参数；设计为 DS41 FD/task metadata | L380-L386 | 仅校验，不传入 kernel | 必须 int32 一维且 numel=1024；代码错误信息明确“FD fields are not consumed”；未检查 Tensor 类型本身（先访问 dtype，非 Tensor 会抛属性错误而非定制异常） |
| `softmax_scale` | 参数或 `1/sqrt(512)`，转 Python float | L527-L533；进入 attention cache key L571-L578 | L236、builder 编译期常量 | 必须有限且 >0；作为 `_build_attention` 编译期参数；未找到 torch scalar/tensor 专门处理 |
| `quant_mode/layout_q/layout_kv` | 公开参数 | L481-L484 | 仅 Host 分派 | 仅接受数值转换后 1、字符串大写后 TND/PA_BBND |
| `seqused_q/seqused_ori_kv/seqused_cmp_kv` | 公开兼容参数 | 本实现未校验，L479 删除 | 不传入 kernel | 接受并忽略；与原 DS41 wrapper 的 shape 校验不同（上下文 `ops_pkg` L3154-L3185） |
| `out` | 可选外部输出 | L589-L597 | `copy_` 到调用方 tensor | 非 None 时须 Tensor、shape=q.shape、BF16；未找到 device/contiguous 检查 |
| `lse` / `return_softmax_lse` | 可选外部 LSE / bool | L601-L615 | `copy_`；false 时返回空 tensor | false 时 lse 必须 `numel()==0`（未要求空 tensor 为 FP32）；true 且非 None 时须 Tensor、shape `[1,T,H]`、FP32；未找到 contiguous/device 检查 |
| `rows/heads/ori_width/cmp_width/has_cmp/scale` | q/index shape、CMP 存在性和 scale | 如上 | `_attention_key` L571-L573；builder L279-L290 | 全部进入 attention 编译缓存键；`ori_width/cmp_width` 实际传 padded 值 |
| `index_width/padded_width/total_width/col_offset/batch/table_width/page_size/pages/side` | index/kv/table shape 与 Host 对齐计算 | `_run_side_gather` L402-L425 | `_build_gather` L64-L81、L92-L94、L108、L181 | 全部进入 gather key；`total_width` 仅作为编译参数出现在 workspace shape；未找到对这些值的范围/一致性交叉验证 |
| `TILE_N=128`、`HEAD_DIM=512`、record bytes | 模块常量 L20-L26 | q 末维和 KV 末维检查 | 全流程 | 固定值；`METADATA_SIZE=1024` 单独校验 |

### 函数与调用索引

| 函数 | 位置 | 角色 | 直接调用者 |
|---|---|---|---|
| `_gather_key` | 主文件 L33-L56 | gather cache key 元组 | `_run_side_gather` L414 |
| `_attention_key` | L59-L60 | attention cache key 元组 | 公开入口 L571 |
| `_build_gather` / `gather_dequant` | L63-L183 | JIT builder / TileLang kernel | `_run_side_gather` L429；编译产物 L442 调用 |
| `_emit_attention_side` | L186-L275 | 在 prim_func 中展开一个 ORI/CMP side | `row_head_attention` L345、L352 |
| `_build_attention` / `row_head_attention` | L278-L366 | JIT builder / TileLang kernel | 公开入口 L577；编译产物 L581 调用 |
| `_validate_common` | L369-L386 | q/ORI/cu/sinks/metadata 基础校验 | 公开入口 L485 |
| `_run_side_gather` | L389-L442 | 单侧 PA 参数校验、缓存和 gather 启动 | 公开入口 L545、L558 |
| `mixed_quant_sparse_flash_mla_tilelang` | L445-L618 | 公开 Host 入口 | 测试 L115、L202、L220、L407、L572、L577、L589；生产绑定未确认 |
| `_to_npu` | 测试 L30-L37 | 递归 contiguous 并复制 NPU | 各 case/输入构造 |
| `_compare_output` | L40-L64 | BF16 finite/shape/pass-rate/max-abs/max-relative | `_run_case` L141、C5 L430/L451、状态测试 L616 |
| `_run_case` | L67-L247 | 通用 golden、PA 打包、调用、LSE/空行/输出契约检查 | C1/C2/C4/C3/width case 的 make 流程 |
| `run_c1` / `run_c2` / `run_c4` / `run_c3` / `run_c5` / `run_nondivisible_width` | L250-L487 | 指定场景与 TP8 分片实现 | pytest 包装 L490-L511；`main` L625-L638 |
| `test_invalid_input_rejected_before_launch` | L546-L577 | 5 类坏输入和额外 keyword 拒绝 | pytest |
| `test_out_lse_write_and_inputs_unchanged` | L580-L618 | 外部 out/lse、输入不变、数值对照 | pytest |
| `main` | L621-L643 | `MQSMLA_TEST_CASES` 选择并打印 SUMMARY | 脚本直接执行 |

### TileLang API 索引

| API | 位置 | 调用上下文 |
|---|---|---|
| `@tilelang.jit(out_idx=[])` | 主文件 L63 | gather 无 JIT 返回输出，workspace 为传入参数 |
| `@tilelang.jit(out_idx=[-2,-1])` | L278 | attention 最后两个 Tensor 参数 out/lse 作为分配输出 |
| `@T.prim_func` | L83、L292 | 定义 `gather_dequant`、`row_head_attention` |
| `T.Kernel(programs)` | L92、L302 | 1-D grid；分别为 `rows*padded_width`、`rows*heads` |
| `T.alloc_shared` | L95-L101、L306-L319 | 声明 raw/out/cu/index/state 及 q/k/product/acc/scores 等 UB buffer |
| `T.copy` | L103-L104、L114、L118、L120-L123、L181、L222、L267、L321-L322、L363-L364 | GM↔UB 标量、record、q/k、workspace 和最终 O/LSE 搬运；部分调用包在 `T.evaluate` 中 |
| `T.SimtVF(threads=128)` | L105、L125、L217、L223、L242、L268、L323、L359 | 解码、清零、QK、softmax、PV、初始化和输出阶段 |
| `T.Parallel(HEAD_DIM/TILE_N)` | L106、L126、L224、L252、L254、L270、L325、L361 | 512 维或 128 lane 并行循环；gather 清零使用普通 `for` 包 Parallel |
| `T.serial` | L214、L221、L266 | tile 循环及固定 128 次 QK/PV token 循环 |
| `T.buffer_store` | L107-L112、L129-L133、L177、L213、L219、L225-L239、L250-L262、L271-L274 | 标量/向量 UB 写入 |
| `T.reduce_sum` | L231、L259 | QK 512→1、概率 128→1，`dim=0,clear=True` |
| `T.reduce_max` | L243 | scores 128→tile_max，`dim=0,clear=True` |
| `T.exp` / `T.log` | L247、L256、L360 | rescale、概率和最终 LSE |
| `T.infinity` | L219、L237 | FP32 `-inf` scores |
| `T.Cast` / `T.cast` / `T.reinterpret` | L107、L128-L141、L172-L177、L227-L228、L269、L362 | 整数位构造、BF16/FP32 转换、E4M3/BF16 bit reinterpret |
| `T.if_then_else` / `T.min` / `T.max` | L108、L142-L170、L216、L234-L238、L245-L249、L255-L257 | E2M1 解码、有效前缀、score mask、online max/alpha |
| `T.evaluate` | L222、L267 | 将 copy 表达式放入串行 token 循环 |
| 未出现的 API/机制 | 正式主文件全文 | 未发现 `T.Pipelined`、`T.macro`、`T.call_extern`、显式 barrier/原子操作、`S.*`、Cube GEMM 或 persistent 循环 |

### Buffer、切分与流水

| 对象/机制 | 位置 | shape/dtype/层级或配置 | 用途与依赖 |
|---|---|---|---|
| gather `raw` | L95 | `[row_bytes] uint8` shared；ORI 544B/CMP 320B | 单条 paged record，含 data+scale |
| gather `out` | L96 | `[512] bfloat16` shared，1024B | 单 token 解码结果；先清零再按 D 写 |
| gather `cu/length/index/physical/batch_id` | L97-L101 | `[B+1]`/`[1] int32` shared | row→batch、有效前缀、逻辑到物理地址；每个 gather program 持有一份 cu |
| Host workspace | L542-L544；kernel L90、L295 | `[T,ori_padded+cmp_padded,512] bfloat16` GM | gather→attention 的唯一 KV 中转；每次调用 `torch.empty`，所有列由 gather 写；非 DS41 FD partial workspace |
| `q_ub/k_ub/out_ub` | L306-L307、L310 | 各 `[512] bf16` shared，各 1024B | Q 常驻、K 每 token 复用、输出临时 |
| `product/acc` | L308-L309 | 各 `[512] float32` shared，各 2048B | QK 乘积与跨 token/tile 累加器 |
| `scores` | L311 | `[128] float32` shared，512B | score 后原地转为 probability |
| `dot/tile_max/tile_sum/m_state/l_state/alpha/length/lse_ub` | L312-L319 | 各 `[1]` FP32/INT32 shared | QK 与 online-softmax 状态 |
| gather 任务切分 | L81、L92-L94 | `T*padded_width` 个 program；一 program 负责 `(row,col)` | 不同列写不同 workspace 位置；每 program 处理一个 512-D token |
| attention 任务切分 | L287、L302-L304 | `T*H` 个 program；一 program 负责 `(row,head)` | ORI/CMP 顺序处理；不同 head 共享只读 workspace KV，输出无重叠、无原子归约 |
| tile 切分 | L214-L216、L289-L290 | 每 tile 128；ORI/CMP tile 数为 padded width/128 | 每 token 全 512-D；QK 与 PV 各读一次 K；尾块 mask 但循环固定 128 次 |
| 流水/版本 | 主文件无 Pipelined；设计 L115-L154 | 设计称无手动流水、单版本 UB、约 8KB 显式数组/task；实际编译器分配未由本概要验证 | 不据此推断实际 UB 峰值、同步正确性或性能 |
| 缓存 | L28-L60、L414-L441、L571-L580 | gather key 含 shape/page/batch/side 等；attention key 含 rows/heads/padded widths/has_cmp/scale | 命中后复用 JIT callable；相同 shape/scale 才复用，未确认图捕获期间 Host 分配/编译行为 |

## Markdown 索引

| 文档 | 用途 | 章节结构 | 代码/命令 | 路径、链接与引用 |
|---|---|---|---|---|
| `design.md` | 定义 Ascend950 TP8 显式稀疏 MLA 的支持范围、数学语义、两阶段架构、资源、验证和假设 | H1 L1；H2：§1 L8、§2 L73、§3 L111、§4 L183、§5 L201、§6 L226；H3：1.1 L10、1.2 L61、2.1 L75、2.2 L91、2.3 L100、3.1 L113、3.2 L121、3.3 L143、3.4 L156、4.1 L185、4.2 L197、5.1 L203、5.2 L216、6.1 L228、6.2 L236、6.3 L242 | `text` 代码围栏 L16-L31、L160-L181；未见 shell 命令围栏。L3-L5 记录环境/版本和脚本来源；L189-L195 以行内代码记录外部源码位置 | 无 Markdown 链接、相对链接或锚点；引用 `TP_adapt_outdir/patched/ops_pkg/mixed_quant_sparse_flash_mla.py` L37、golden L38、`TP_adapt_outdir/HANDOFF.md` L39、外部 TileLang/示例路径 L189-L195、TP8 规格 §18.1/§4.1/§7.3 L220-L224。未引用 `SKILL.md`、`workflows/`、`steps/`、`references/` 或检视脚本 |

文档强制级别术语定位（仅供后续条例检索，不作判定）：

- “必须/不能/不得”：L33（max-clamp0 不可改）、L55（scale 正且有限）、L199（不得宣称性能对齐）、L213（分片须同步替换 q/sinks/n1）、L222（不得静默放宽 LSE）、L224（H=8 不得分配 64-head 输出）、L238（必须保持真实 H、连续分片、record 布局等）。
- “需/建议/应/可以”：L43（允许其他正 H 的描述）、L89（FD 非必须复制）、L154（同步原语要求）、L214（验证流程）、L220（合格率阈值）、L232（接入 vLLM 前需真实 metadata 对照）、L240（可调参数与重跑要求）。
- 文档描述与代码存在需后续核实的差异：设计 L119/L158 称外层循环直到 `length` 且无效 token 不读取 index/KV；代码按 padded index width 启动 tile，并在每个 tile 固定执行 128 次 workspace K copy。设计 L109 称 padding 由 gather 写零，与代码一致。设计 L71 称首次 JIT 后可供 ACL Graph 同形重放，但文档/正式测试未包含 capture/replay 证据。

## 跨文件关系

| 源文件 | 目标文件 | 关系 | 位置 | 是否属于正式检视范围 |
|---|---|---|---|---|
| 测试 `test_mixed_quant_sparse_flash_mla.py` | 主实现 `mixed_quant_sparse_flash_mla.py` | 同目录直接 import 公开入口并调用 | 测试 L21、L25-L27、L115 等 | 是→是 |
| 测试 | `mqsmla_golden.py` / `test_constants.py` | 插入 DS41 tests 路径后 import golden 与常量 | L14-L24；golden 定义 L127/L178/L315/L496 | 否（上下文） |
| 测试 | DS41 PA 物理布局与 CPU golden | `pack_pa_layout`、`make_inputs`、`mqsmla_cpu_benchmark` 生成输入/期望；测试再 reshape 为 `[P,BS,1,row_bytes]` | 测试 L67-L134、L353-L425、L476-L487、L514-L543 | 否 |
| 主实现 | `torch`、`tilelang`、`tilelang.ascend.language as T` | Host tensor/device 分配与 TileLang DSL | 主文件 L16-L18 | 否（依赖） |
| `design.md` | 主实现/测试 | 描述两阶段架构、接口、case、阈值和修订；非可执行 import | 设计 L73-L109、L201-L224、L242-L244 | 是（文档）→是 |
| `dsa_v41.py` | `mixed_quant_attention.py::qsmla` | packed backend 存在时把 q/cache/metadata/indices/sinks/scale 传入 qsmla | `dsa_v41.py:732-751` | 否→否 |
| `mixed_quant_attention.py::qsmla` | `ops.mixed_quant_sparse_flash_mla` | 真实 vLLM 调用 ORI/CMP indices、block tables、cu、lengths、sinks、metadata，固定 `return_softmax_lse=False` | `mixed_quant_attention.py:246-314`，调用 L293-L313 | 否→生产 ops 上下文 |
| `baseline/vllm_ascend/packaged_attention.py` | 原 DS41 DSL `mixed_quant_sparse_flash_mla` | custom op wrapper 分配 `attn_out/softmax_lse`，并显式传 `out=attn_out,lse=softmax_lse`；schema 本身未声明 out/lse | L445-L452、L566-L626 | 否→否 |
| 原 `ops_pkg/mixed_quant_sparse_flash_mla.py` | 原 DS41 metadata/workspace/编译实现 | 公开函数要求 keyword-only `out/lse`，校验 contiguous 与精确 shape，并构造 FD/address workspace | L3709-L3844；输出检查 L3754-L3771；workspace L3774-L3799 | 否 |
| 原 `ops_pkg/mixed_quant_sparse_flash_mla.py` | `mixed_quant_sparse_flash_mla_metadata.py` | 设计中的两阶段 metadata ABI；本 TileLang 只校验 1024-int32，不消费 FD 字段 | 设计 L37、L54；主文件 L380-L386；原 ops L3227-L3244 | 否 |
| 正式主实现 | patched vLLM 生产绑定 | 本次检索未发现 import/符号绑定；是否替换 `ops` 或 packaged wrapper 未确认 | 全仓符号检索仅命中生成目录测试/文档 | 未确认 |

TP8/图相关跨文件事实：

- C5 将固定 64-head q/sinks 连续切成 8 个 head shard，每片 `H=8`，分别调用同一入口并与对应 CPU golden slice 比较，最后在 CPU 上拼接 O/LSE（测试 L341-L471）；测试进程内循环 `shard=0..7`，未模拟 8 个独立 rank、HCCL 或真实并行。
- 真实 `qsmla` 只请求 O、不请求 LSE（`mixed_quant_attention.py:312`）；原 DS41 compute 仍要求调用方传入已分配的 `out/lse`，而 TileLang 公开函数允许二者省略并可自行分配。FULL ACL Graph 目标所需的稳定输出/workspace/缓存所有权和捕获期行为，本阶段仅建立代码索引，未作验证。

## 未确认信息

- patched vLLM 运行时 `vllm_ascend.ops.packaged_attention` 的实际实现及 `_get_dsl_ops` 最终模块路径未确认；没有证据表明当前真实 `qsmla` 已绑定本 TileLang 函数。
- 所有 NPU 编译/执行、精度、性能、ACL Graph capture/replay、真实 vLLM 端到端 TP8 结果均未在本概要阶段执行或认定；仓库中的既有 JSON/日志未纳入本次正式范围，也未据此推断当前源码验证状态。
- q/index/table/cu 的 device、contiguous、stride、batch/shape 一致性和运行期数值边界大多未在本实现校验；调用方是否始终满足这些约束需结合真实 metadata 构建和上层契约进一步确认。
- `metadata` 在真实 `qsmla` 中为 `plans[ratio]`（`mixed_quant_attention.py:288-291`）；本 TileLang 仅接受 1024 元素 int32。该 plan 的实际类型/设备/内容与是否恒为 1024 元素未在本次展开确认。
- 真实 vLLM 的 ORI/CMP index 宽度、length dtype/shape、cu 与 block table 切片是否始终符合本入口，以及 FULL ACL Graph 下 `torch.full`/`torch.empty`/首次 JIT 缓存路径是否安全，未确认。
- TileLang 编译器对动态 page/offset copy、SIMT reduction、标量状态同步和 UB 生命周期的实际 lowering/资源占用未在本阶段调查。
