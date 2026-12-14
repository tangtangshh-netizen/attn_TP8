# mixed_quant_sparse_flash_mla TP8 适配软件规格书

> 状态：设计待评审，v1.1
>
> 日期：2026-12-11
>
> 目标平台：Ascend 950，arch35
>
> 目标部署：DeepSeek-V4.1-Flash，vllm-ascend 原生 A5 packed-cache 路径，TP8

## 1. 结论

TP 适配采用 rank 本地 Q head 计算。每个 rank 读取相同的逻辑 KV、block table 和 sparse indices，只计算自己的 Q heads，并只写本地输出。`mixed_quant_sparse_flash_mla` 不增加 `tp_size`、`tp_rank`、`head_offset` 参数，也不执行 HCCL 集合通信。

主线 arch35 DSL 已支持 1 到 64 个 Q heads，TP8 的 8 heads 可进入现有 `head_bucket=32` 变体。DS41 文档所述发布基线固定 `N1=64`、`quant_mode=1`，默认 AOT 也只含 64-head 配置。实际安装包和 native 产物尚未在当前环境取得，必须在 P0 核实。

因此，适配必须同时修改两处。DS41 包需要回移主线的小 head 能力并重新发布 AOT，vllm-ascend metadata builder 需要把固定的 `num_heads_q=64` 改为本地 head 数。只改调用参数不能接通 TP8。

本规格书不重写 attention 数学。实施以主线已有小 head 实现为参考，回移动态 Q/O、FD 和 AOT 支持，并保持 DS41 的 `quant_mode=1` 对外契约。

## 2. 范围

### 2.1 目标范围

- 覆盖主线 `op_dsl/arch35/mixed_quant_sparse_flash_mla.py`、实际部署的 `cannbot-arena-ds41/net/ops/` DS41 包及其直接使用的 metadata scheduler。
- 只覆盖 TND query 和 PA_BBND KV。
- 覆盖 SWA、CSA 和 ORI_CMP_SPARSE 所需的显式 sparse indices。
- 覆盖 eager、AOT、ACL Graph capture 和 replay。
- 覆盖 TP8 端到端接入所需的 vllm-ascend 修改。
- 保持 DS41 单卡原有 64-head 路径的正确性。首版只对 DS41 承诺新增 8-head 支持，其他 head 数不作为公开验收范围。

### 2.2 非目标

- 不修改 arch22、arch92 或其他 attention 算子。
- 不把 C++ `op_host/arch35`、`op_kernel/arch35` 的 `quant_mode=1/2` 路径与本次 mixed FP8/FP4 DSL 混为同一实现。
- 不在 MLA kernel 内做 all-reduce、all-gather 或跨 rank KV 访存。
- 不实现 TP 索引器行分片。当前 vllm-ascend 使用复制索引器，已经产生一致的 sparse indices。
- 不通过把 8 个本地 heads 补成 64 heads 来声明 TP8 完成。
- 不在首版压缩 FD workspace，也不新增 8-head 或 16-head 编译变体。TP8 复用主线已有的 32 bucket，是否增加更小 bucket 由性能数据决定。
- 不移植上游 NVIDIA 的 TP4 限制、TRTLLM head padding 或 CuTe 的固定 16-head 实现。

## 3. 代码基线

| 组件 | 基线 |
| --- | --- |
| ops-transformer | `1d8ce956092e55ae4fd0486a6fedf422669f0903` |
| vllm-ascend | `00e8ae870d83364c464ec18fcf588a8a510d5216` |
| vLLM 参考实现 | `5cff9138becafbcb3435f7564c321d082dfc37bf` |
| FlashInfer 参考实现 | `7bd5109ae4724bcec72dec9a2dc43ee2e7061c5f` |

本规格书来自静态代码审查。当前环境未执行 NPU 数值测试和 TP8 分布式测试。第 10 节的测试设计和第 12 节的验收标准是实施退出条件，不是已完成结论。

## 4. TP 数据契约

### 4.1 名称和形状

令 `G = config.num_attention_heads`，`P = tensor_parallel_size`，`r = tp_rank`。目标配置为 `G=64`、`P=8`。

每个 rank 使用以下数据。

| 数据 | 形状 | TP 契约 |
| --- | --- | --- |
| 本地 head 数 `H` | 标量 | `H=G/P=8`，`G` 必须能被 `P` 整除 |
| 全局 head 区间 | `[rH, (r+1)H)` | 由 `wq_b` 的 column parallel 分片和权重加载决定 |
| `q` | `[T,H,512]` BF16 | 只含当前 rank 的 heads |
| `sinks` | `[H]` FP32 | 与 `q` 使用相同的本地 head 顺序 |
| `attn_out` | `[T,H,512]` BF16 | 只写当前 rank 的 heads |
| `softmax_lse` | `[1,T,H]` FP32 | 仅在启用时返回本地 heads |
| `ori_kv` | `[pages_ori,block_ori,1,544]` UINT8 | 每个 rank 持有相同逻辑内容，物理地址可不同 |
| `cmp_kv` | `[pages_cmp,block_cmp,1,320]` UINT8 | 每个 rank 持有相同逻辑内容，物理地址可不同 |
| `ori_sparse_indices` | `[T,1,K1]` INT32 | 各 rank 的逻辑值一致 |
| `cmp_sparse_indices` | `[T,1,K2]` INT32 | 各 rank 的逻辑值一致 |
| `ori_topk_length` | `[T,1]` INT32 | 各 rank 的逻辑值一致 |
| `cmp_topk_length` | `[T,1]` INT32 | 各 rank 的逻辑值一致 |
| `ori_block_table` | `[B,W1]` INT32 | 指向本 rank 的物理 pages，逻辑映射一致 |
| `cmp_block_table` | `[B,W2]` INT32 | 指向本 rank 的物理 pages，逻辑映射一致 |
| `cu_seqlens_q` | `[B+1]` INT32 | 描述本 rank 的 TND query rows，与 TP 无关 |

`T` 是本 rank 的物理 query row 数。`B` 是请求数。KV head 数固定为 1，不随 TP 分片。

### 4.2 rank 本地计算

对 rank `r` 和本地 head `h`，全局 head 为 `g=rH+h`。

```text
attn_out_r[t,h,:] = MLA(q_global[t,rH+h,:], KV, indices, sinks_global[rH+h])
```

各 rank 不交换 partial output。attention 输出进入本地 `wo_a` 和 `wo_b`。`wo_b` 产生 TP partial hidden states，后续 RowParallel 或 specialized decode boundary 执行 all-reduce。

### 4.3 部署准入条件

- `num_attention_heads % 8 == 0`。
- 目标 TP8 配置为每 rank 8 heads。DS41 首版只开放 8 和原有 64 heads，其他 head 数须单独评审和验证。
- `o_groups % 8 == 0` 且每 rank 至少一个本地 output group。该条件属于模型端到端准入，不属于 MLA kernel。
- Q、output、sinks、KV 和 metadata 在同一 NPU 上。
- 所有 rank 使用相同的序列、稀疏索引、mask 和压缩配置。
- 不在 MLA 调用内改变 TP group、rank 或 head 分片方式。

## 5. 现状和阻塞点

### 5.1 已具备的框架能力

vllm-ascend 已按 TP 计算本地 head 数，并创建本地 sinks。

- [model.py](file:///home/s00910136/ds_opti_issue/vllm-ascend/vllm_ascend/models/deepseek_v41/model.py#L454-L471) 使用 `config.num_attention_heads // tp_size` 设置 `n_local_heads`，并创建 `[n_local_heads]` 的 `attn_sink`。
- [model.py](file:///home/s00910136/ds_opti_issue/vllm-ascend/vllm_ascend/models/deepseek_v41/model.py#L482-L489) 的 `wq_b` 是 ColumnParallelLinear。
- [dsa_v41.py](file:///home/s00910136/ds_opti_issue/vllm-ascend/vllm_ascend/attention/dsa_v41.py#L625-L645) 将 `wq_b` 输出展开为本地 heads。
- [indexer.py](file:///home/s00910136/ds_opti_issue/vllm-ascend/vllm_ascend/models/deepseek_v41/indexer.py#L43-L48) 明确说明索引器在各 TP rank 复制，从而无需通信即可生成相同 sparse indices。
- [cache_config.py](file:///home/s00910136/ds_opti_issue/vllm-ascend/vllm_ascend/models/deepseek_v41/cache_config.py#L51-L69) 和 [cache_config.py](file:///home/s00910136/ds_opti_issue/vllm-ascend/vllm_ascend/models/deepseek_v41/cache_config.py#L72-L91) 将 MLA KV head 数固定为 1。

### 5.2 确定的集成阻塞

[dsa_v41.py](file:///home/s00910136/ds_opti_issue/vllm-ascend/vllm_ascend/attention/dsa_v41.py#L1581-L1595) 已计算 `n_local_heads`，但 [dsa_v41.py](file:///home/s00910136/ds_opti_issue/vllm-ascend/vllm_ascend/attention/dsa_v41.py#L1693-L1705) 调用 A5 metadata 时传入 `num_heads_q=64`。

TP8 下实际 Q 和 sinks 分别为 `[T,8,512]` 和 `[8]`。对 README 所述 DS41 metadata，`num_heads_q=8` 会先触发固定 64 校验。若实际产物使用主线 FA/FD scheduler，错误参数还会按 64 heads 规划 M 轴任务。两种 ABI 都必须修正该参数，但阻塞机理不能混为一谈。

### 5.3 当前 DSL 已具备的小 head 路径

- [mixed_quant_sparse_flash_mla.py](file:///home/s00910136/tilelang_adapt/ops-transformer/attention/mixed_quant_sparse_flash_mla/op_dsl/arch35/mixed_quant_sparse_flash_mla.py#L250-L254) 将 64 定义为最大 Q head 数，并声明支持 1 到 64。
- [mixed_quant_sparse_flash_mla.py](file:///home/s00910136/tilelang_adapt/ops-transformer/attention/mixed_quant_sparse_flash_mla/op_dsl/arch35/mixed_quant_sparse_flash_mla.py#L3861-L3870) 校验实际 `N1` 在 1 到 64 内。
- [mixed_quant_sparse_flash_mla.py](file:///home/s00910136/tilelang_adapt/ops-transformer/attention/mixed_quant_sparse_flash_mla/op_dsl/arch35/mixed_quant_sparse_flash_mla.py#L4008-L4015) 要求 sinks 的形状与实际 `N1` 相同。
- [mixed_quant_sparse_flash_mla.py](file:///home/s00910136/tilelang_adapt/ops-transformer/attention/mixed_quant_sparse_flash_mla/op_dsl/arch35/mixed_quant_sparse_flash_mla.py#L4463-L4466) 将 `N1<=32` 映射到 `head_bucket=32`。
- [mixed_quant_sparse_flash_mla.py](file:///home/s00910136/tilelang_adapt/ops-transformer/attention/mixed_quant_sparse_flash_mla/op_dsl/arch35/mixed_quant_sparse_flash_mla.py#L4270-L4279) 为该 bucket 选择 `tile_cube_m=32`、`tile_vec_m=16` 和非满 head kernel。
- [mixed_quant_sparse_flash_mla.py](file:///home/s00910136/tilelang_adapt/ops-transformer/attention/mixed_quant_sparse_flash_mla/op_dsl/arch35/mixed_quant_sparse_flash_mla.py#L4533-L4539) 为 32 bucket 声明动态 `N1=1..32`。
- [mixed_quant_sparse_flash_mla.py](file:///home/s00910136/tilelang_adapt/ops-transformer/attention/mixed_quant_sparse_flash_mla/op_dsl/arch35/mixed_quant_sparse_flash_mla.py#L4966-L4986) 已在 AOT 导出中包含 32 bucket。

因此，TP8 不需要新设计 8-head kernel。现有 32 bucket 是回移和验证的参考实现，实际 DS41 包必须承接该能力。

### 5.4 主线 scheduler 不是 DS41 metadata 的直接证明

主线 AICPU scheduler 使用 `groupSize_=numHeadsQ_/numHeadsKv_` 和 `mBaseSize_=groupSize_` 规划任务，见 [mixed_quant_sparse_flash_mla_metadata_aicpu.cpp](file:///home/s00910136/tilelang_adapt/ops-transformer/attention/mixed_quant_sparse_flash_mla_metadata/op_kernel_aicpu/mixed_quant_sparse_flash_mla_metadata_aicpu.cpp#L438-L467)。它能作为回移参考，但 vllm 通过外部 `ops` 包调用 DS41 metadata，不能直接证明 DS41 使用同一实现。

DS41 README 还描述了另一种 row-only ABI。该 ABI 只校验 `num_heads_q=64`，按 query row 和固定负载分核，返回 `(2*blocks,)`，见 [README.md](file:///home/s00910136/tilelang_adapt/ops-transformer/experimental/attention/mixed_quant_sparse_flash_mla_dsl/README.md#L154-L180)。较新的测试资产则包含 FA/FD metadata 和 Python 参考 planner。

P0 必须识别实际 metadata ABI。row-only 变体只需在确认分核与 head 无关后放宽 head 校验。FA/FD 变体还需同步 FD head range。不得擅自替换 metadata ABI，也不得把主线 scheduler 直接接入 DS41。

### 5.5 DS41 文档所述发布基线固定 64 heads

vllm-ascend 在 [packaged_attention.py](file:///home/s00910136/ds_opti_issue/vllm-ascend/vllm_ascend/ops/packaged_attention.py#L22-L28) 懒加载外部 `ops` 包，而不是直接导入本仓主线 Python 文件。DS41 文档描述了该发布基线的限制，实际安装包仍需在 P0 复核：

- [README.md](file:///home/s00910136/tilelang_adapt/ops-transformer/experimental/attention/mixed_quant_sparse_flash_mla_dsl/README.md#L203-L220) 只接受 `quant_mode=1`，并将 `N1` 和 sinks 固定为 64。
- [README.md](file:///home/s00910136/tilelang_adapt/ops-transformer/experimental/attention/mixed_quant_sparse_flash_mla_dsl/README.md#L360-L371) 说明实际 DSL 位于 `cannbot-arena-ds41/net/ops/`，需要发布 native wheel。
- [README.md](file:///home/s00910136/tilelang_adapt/ops-transformer/experimental/attention/mixed_quant_sparse_flash_mla_dsl/README.md#L373-L400) 说明动态 native 仍固定 `N1=64`，默认 wheel 不包含小 head AOT。

主线 DSL 则使用 `quant_mode=4`，见 [mixed_quant_sparse_flash_mla.py](file:///home/s00910136/tilelang_adapt/ops-transformer/attention/mixed_quant_sparse_flash_mla/op_dsl/arch35/mixed_quant_sparse_flash_mla.py#L3854-L3857)。主线测试使用“compute mode 4，metadata mode 1 scheduler”的组合，见 [mixed_quant_sparse_flash_mla_process.py](file:///home/s00910136/tilelang_adapt/ops-transformer/attention/mixed_quant_sparse_flash_mla/tests/pytest/batch/mixed_quant_sparse_flash_mla_process.py#L168-L176)。

两条发布线的 mode 编号不同，但 KV 布局相同。目标 DS41 包继续保持 compute 和 metadata 均为 mode 1，与 vllm-ascend 当前调用一致。不得把 DS41 compute 改成 mode 4，也不得用放宽 mode 校验代替小 head 实现。P0 必须核对实际安装包源码和 native 产物。若包仍固定 64 heads，先完成后端回移和发布，再执行 vllm-ascend TP8 验证。

## 6. FlashInfer 和原始 PR 的参考设计

### 6.1 可复用契约

| 设计 | 参考证据 | 本方案采用方式 |
| --- | --- | --- |
| Q 只包含本地 heads | 上游 [step.py](file:///home/s00910136/ds_opti_issue/vllm/vllm/models/deepseek_v41/nvidia/specialized_decode/attention/step.py#L311-L319) 使用 `attn.n_local_heads` | 保持 vllm-ascend 的本地 Q，不做 head all-gather |
| TP 通信在 MLA 外 | 上游 [step.py](file:///home/s00910136/ds_opti_issue/vllm/vllm/models/deepseek_v41/nvidia/specialized_decode/attention/step.py#L129-L170) 在 MLA 后执行 output projection，并返回 TP partial output | MLA 内无通信，归约留在 `wo_b` 后 |
| 小 head kernel 是正式路径 | FlashInfer [cake_dsv4.py](file:///home/s00910136/tilelang_adapt/flashinfer/flashinfer/mla/cake_dsv4.py#L1753-L1754) 接受 8、16、32、64 heads | TP8 使用原生 8-head 输入，不 padding 到 64 |
| indices 在各 rank 一致 | 上游 [indexer.py](file:///home/s00910136/ds_opti_issue/vllm/vllm/models/deepseek_v41/nvidia/specialized_decode/attention/indexer.py#L3-L15) 使用复制索引器和可选行分片加 all-gather | 首版保留 vllm-ascend 复制索引器 |
| output 与 Q 同形 | FlashInfer [cake_dsv41_mixed.py](file:///home/s00910136/tilelang_adapt/flashinfer/flashinfer/mla/_sparse_mla_sm120/cake_dsv41_mixed.py#L1171-L1187) 要求 output 与 Q 同形 | 输出只包含本地 heads |
| split-KV 与 TP 独立 | FlashInfer [cake_dsv41_mixed.py](file:///home/s00910136/tilelang_adapt/flashinfer/flashinfer/mla/_sparse_mla_sm120/cake_dsv41_mixed.py#L39-L58) 描述单设备 split partial 和 merge | arch35 FD 继续做设备内归约，不跨 rank |
| workspace 按本地形状规划 | FlashInfer [cake_dsv41_mixed.py](file:///home/s00910136/tilelang_adapt/flashinfer/flashinfer/mla/_sparse_mla_sm120/cake_dsv41_mixed.py#L1189-L1215) 使用本地 `num_heads` 校验 split scratch | 不把 world size 传入 workspace 或 plan |

### 6.2 不直接复制的实现

上游 specialized decode 的 CuTe kernel 在 [sparse_mla_cute.py](file:///home/s00910136/ds_opti_issue/vllm/vllm/models/deepseek_v41/nvidia/specialized_decode/attention/sparse_mla_cute.py#L862-L915) 固定接受 16 heads。它对应上游 TP4 部署，不是通用 TP 接口。TP8 的参考重点是本地 head 契约，不是复制该常量。

上游 TRTLLM 路径在 [sparse_mla.py](file:///home/s00910136/ds_opti_issue/vllm/vllm/models/deepseek_v41/nvidia/specialized_decode/attention/sparse_mla.py#L383-L390) 通过 padding 满足特定 head 数。arch35 已有小 head 变体，不采用该方案。

## 7. 目标设计

### 7.1 metadata builder 使用本地 head 数

修改 `AscendDSAV41MetadataBuilder._build_smla_metadata`。

1. 保留现有 `n_local_heads` 计算。
2. 将 A5 metadata 的 `num_heads_q` 从 64 改为 `n_local_heads`。
3. 将 `n_local_heads` 加入共享的 `common_v41_smla_metadata` 所用 `plan_key`，防止不同 builder 的 head 配置复用同一 metadata。
4. 在 builder 首次构建 A5 plan 时记录 `_a5_num_heads`，后续 build 必须保持不变。builder 生命周期内不支持交替 head 数，避免 `_a5_smla_plans` 和 `_a5_smla_plan_lengths` 的 ratio 键复用底层 buffer。
5. 在 `AscendDSAV41Metadata` 增加 `a5_smla_num_heads` sidecar，runtime 据此校验 plan 与 Q 的 head 数一致。裸 metadata Tensor 不承载可反推的 head 信息。
6. 在 builder 入口只接受目标 `n_local_heads=8` 和回归值 64，其他值暂不开放。
7. 保持 `num_heads_kv=1`、`head_dim=512` 和现有 layout 不变。
8. metadata compute 继续使用与 mixed FP8/FP4 DSL 匹配的 mode 1 scheduler。

目标调用形式如下。

```python
value = self._device_backend.mixed_quant_sparse_flash_mla_metadata(
    ori,
    cmp,
    cu_seqlens_q=common.query_start_loc[: req.num_reqs + 1].int().contiguous(),
    num_heads_q=n_local_heads,
    num_heads_kv=1,
    head_dim=512,
    quant_mode=1,
    layout_q="TND",
    layout_kv="PA_BBND",
    has_ori_kv=True,
    has_cmp_kv=bool(plan_ratio),
)
```

### 7.2 runtime 保持真实 Q 形状

`MixedQuantPackedCacheOps.qsmla` 继续直接传递 Q 和本地 sinks。不得增加 head padding、head 复制或 all-gather。

在调用边界增加以下检查：

- `q.dim() == 3`。
- `q.shape[1] == sinks.numel()`。
- `q.shape[2] == 512`。
- `1 <= q.shape[1] <= 64`。
- `metadata.swa.a5_smla_num_heads == q.shape[1]`。

DS41 compute 和 metadata 均保持 `quant_mode=1`。主线 `quant_mode=4` 只用于回移参考和主线自身测试，不进入 vllm-ascend 的 DS41 调用。

### 7.3 DS41 回移主线的 32 bucket

将主线动态 head 实现回移到实际 DS41 native 包，保持 DS41 的 mode 1 ABI。回移范围包括动态 Q/O 形状、非满 head 的 AIV head 范围、sinks 读取、正常输出、空行输出、FD reduction 和编译签名。不得只放宽 host 校验而保留固定 64-head 设备地址。

TP8 的目标执行映射如下。

| 项目 | 目标值 |
| --- | --- |
| 实际 `N1` | 8 |
| `head_bucket` | 32 |
| `full_heads` | `False` |
| `tile_cube_m` | 32 |
| `tile_vec_m` | 16 |
| AIV0 本地 heads | 0 到 3 |
| AIV1 本地 heads | 4 到 7 |
| Q/O flatten | `[T*8,512]` |
| sinks flatten | `[1,8]` |

非满 head 路径已按运行时 `num_heads` 计算每个 AIV 的 head 范围，见 [mixed_quant_sparse_flash_mla.py](file:///home/s00910136/tilelang_adapt/ops-transformer/attention/mixed_quant_sparse_flash_mla/op_dsl/arch35/mixed_quant_sparse_flash_mla.py#L1091-L1119)。output 使用实际 `num_heads` 计算地址，见 [mixed_quant_sparse_flash_mla.py](file:///home/s00910136/tilelang_adapt/ops-transformer/attention/mixed_quant_sparse_flash_mla/op_dsl/arch35/mixed_quant_sparse_flash_mla.py#L1280-L1288)。

首版复用这些地址计算，不另写一套 TP 地址公式。测试必须覆盖正常输出、空行输出和 FD 输出，因为三者使用不同的写出路径。

### 7.4 按实际 metadata ABI 适配

每个 rank 独立生成 metadata。输入属性一致时，各 rank 的逻辑任务表一致，但未定义 tail padding 不参与比较。

P0 按实际源码选择以下一种现有 ABI，不能在实施中换轨：

- **row-only ABI**：保持 `(2*blocks,)` 和 query row 分核规则。确认任务与 Q head 数无关后，仅把 `num_heads_q` 校验从固定 64 改为允许 8 和 64。topk length 数值当前不参与分核，不新增 M 轴规划。vllm 在 builder 初始化时按实际 blocks 分配精确的 `2*blocks` 持久 plan buffer，各 ratio 使用相同形状的独立 allocation，不能沿用 1024-word buffer 后依赖 `copy_` 隐式广播。`group_id=id(plan_buffer)` 和 graph 地址在生命周期内保持不变，fake/meta 使用同一 blocks 来源推导形状。row-only 没有 FD 任务描述，只能完成基础 8-head 路径；完整验收仍需 FA/FD-capable 基线，或另行明确缩减范围。
- **FA/FD ABI**：保持现有 buffer 布局。`num_heads_q=8`、`num_heads_kv=1` 时，主线参考 scheduler 对应 `groupSize_=8`、`mBaseSize_=8`。FD head range 必须同步改为本地 head 区间，不能只修改 compute。

不得在 metadata 中记录 rank。metadata 只描述本设备的任务，不包含全局 head offset。

### 7.5 保留 FD workspace 布局

主线 FD 以 64 heads 为固定 slot stride，见 [mixed_quant_sparse_flash_mla.py](file:///home/s00910136/tilelang_adapt/ops-transformer/attention/mixed_quant_sparse_flash_mla/op_dsl/arch35/mixed_quant_sparse_flash_mla.py#L270-L277)。32 bucket 复用该 stride。DS41 回移时保留布局，不趁 TP 修改重排 workspace。

`tile_vec_m=16` 时，`stage_partial` 会按完整 16-lane tile staging，并非只 DMA 8 个有效 heads，见 [mixed_quant_sparse_flash_mla.py](file:///home/s00910136/tilelang_adapt/ops-transformer/attention/mixed_quant_sparse_flash_mla/op_dsl/arch35/mixed_quant_sparse_flash_mla.py#L1187-L1223)。最终 reduction 和 output 只消费有效 head range。实现必须初始化或隔离未使用 lane，并证明它们不影响有效输出。

对于 `N1=8`，DS41 固定的 two-AIV-per-FD planner 应生成 `[0,4)` 和 `[4,8)`。通用规则为左半 `(N1+1)//2`、右半 `N1//2`。支持更细粒度切分的 scheduler 可以返回更多、更小的 range。通用验收只要求所有 range 无缝、无重叠地覆盖 `[0,N1)`，并落在正确的 AIV half 内，不强制恰好两个 range。不得仍返回固定 `[0,32)` 和 `[32,64)`。

首版保留该布局，原因如下：

- 避免同时修改 workspace 地址、FD reduction 和 AOT signature。
- 固定 stride 不妨碍 8-head 输出使用动态 `num_heads` 寻址。
- TP8 的内存优化不是正确性的前置条件。

测试必须强制产生跨核 FD reduction，并断言 FD enable 或 `fdUsedVecNum` 非零、split 数大于 1，避免“长序列用例”实际未走 FD。对 FA/FD ABI，还要检查 selective FD、async 和 readiness 字段是否按实际源码保留并适配动态 heads。只有 profiling 证明 workspace 容量或 FD 带宽影响目标延迟后，才单独设计紧凑布局。

### 7.6 KV 和 sparse indices 不按 TP 分片

每个 rank 通过 replicated `wkv` 和 compressor 写入自己的 KV cache。逻辑 KV 内容相同，物理 page id 和底层地址由本 rank 管理。

`indices` 表示 query row 对应的逻辑 KV token 或压缩项，不表示 Q head。8-head MLA 与 64-head MLA 使用相同的 `[T,1,K]` indices 和 `[T,1]` lengths。不得按 8 复制 indices，也不得将其改为 `[T,8,K]`。

当前复制索引器满足该契约。若以后引入索引器行分片，必须先 all-gather 完整 indices，再调用 MLA。该优化不在本次范围内。

### 7.7 通信边界保持不变

MLA 只返回本地 `[T,8,512]` output。后续 `wo_a` 和 `wo_b` 使用对应的本地权重分片。`wo_b` 后的 all-reduce 负责合并各 rank 的 hidden-state partials。

本方案不增加以下操作：

- Q head all-gather。
- KV all-gather。
- attention output all-reduce。
- MLA metadata 集合通信。
- MLA 内部 HCCL 初始化或 stream 管理。

### 7.8 AOT 和 ACL Graph

每个 rank 在 graph capture 前完成以下准备：

1. 用 `N1=8` 预热 metadata producer，并固定 plan buffer 地址和任务 frontier。
2. 编译并缓存 `head_bucket=32` 的实际可选输入组合。
3. 分配形状稳定的 Q、output、sinks 和 workspace。
4. 预热 SWA、CSA 和需要支持的 FD 变体。
5. replay 只刷新 persistent inputs，并执行 graph 中已捕获的 metadata producer，不重跑 Python builder，不改变 `N1` 或 kernel variant。

主线 32 bucket 已在 AOT 列表中，但 DS41 默认 wheel 仍固定 64 heads。必须为 DS41 增加 32 bucket 导出 profile，发布包含 SWA、CSA 和所需 length 结构的 native wheel，并用 require 模式验证命中已安装二进制。不得在 capture 中临时编译或回退到后端 JIT。

发布检查必须同时覆盖 Python host 包和 native wheel。旧 native wheel 与新 host 包混用不属于支持配置。FULL replay 的 metadata producer 和 wait 都是 graph 节点，见 [device_metadata.py](file:///home/s00910136/ds_opti_issue/vllm-ascend/vllm_ascend/worker/device_metadata.py#L191-L200) 和 [device_metadata.py](file:///home/s00910136/ds_opti_issue/vllm-ascend/vllm_ascend/worker/device_metadata.py#L255-L269)。

## 8. 接口约束和错误处理

### 8.1 不改变的公开接口

`mixed_quant_sparse_flash_mla` 和 `mixed_quant_sparse_flash_mla_metadata` 的 schema 保持不变。调用方通过 Q 的 N 轴和 metadata 的 `num_heads_q` 表达本地 head 数。

### 8.2 必须拒绝的配置

- `num_heads_q != q.shape[1]`。
- `sinks.numel() != q.shape[1]`。
- TP8 下 `num_attention_heads % 8 != 0`。
- DS41 首版的 `num_heads_q` 不是 8 或 64。主线其他 head 数不能视为 DS41 已开放能力。
- metadata 与 compute 的 head 数、KV 可选性、layout 或 mode scheduler 不一致。
- 在 AOT 或 graph capture 中动态改变 head bucket。
- 将其他 rank 的 Q heads 拼接到本地 Q，但仍使用本地 sinks。

### 8.3 不在 kernel 内做的校验

kernel 不查询分布式环境，不校验全局 head offset，也不判断各 rank 的 KV 和 indices 是否一致。这些条件由框架的模型初始化和索引器契约保证。

## 9. 文件级实施计划

### 9.1 必需修改

| 文件 | 修改 |
| --- | --- |
| `vllm_ascend/attention/dsa_v41.py` | A5 metadata 使用 `n_local_heads`，共享 plan key 加入 head 数，builder 固定 `_a5_num_heads`，metadata 增加 `a5_smla_num_heads` sidecar |
| 实际 DS41 源码中的 compute 实现，文档参考目录为 `cannbot-arena-ds41/net/ops/` | 回移主线小 head、32 bucket、Q/O、sinks 和 FD 支持，保持 mode 1 ABI |
| 实际 DS41 metadata 实现 | 按 row-only 或 FA/FD ABI 修改 head 校验和 FD range，不属于可选项 |
| DS41 native 导出 profile 和发布配置 | 增加 32 bucket 及目标可选输入组合，发布匹配的 host 包和 native wheel |
| `vllm_ascend/models/deepseek_v41/mixed_quant_attention.py` | 保持真实本地 Q 和 sinks，增加形状契约检查，compute 保持 mode 1 |
| `tests/ut/models/test_a5_async_plans.py` | 覆盖 8 和 64 heads，检查 metadata 参数和 plan 隔离 |
| `tests/ut/ops/test_packaged_attention.py` | 覆盖 `[T,8,512]` output 和 LSE fake 形状，增加经 dispatcher 的 8-head 冒烟测试 |
| `experimental/attention/mixed_quant_sparse_flash_mla_dsl/tests/` | 增加 DS41 的 8-head SWA、CSA、FD、AOT 和 graph 用例，更新测试侧固定 head 假设 |
| `ops-transformer/.../tests/pytest/` 主线测试驱动 | 增加“全局 64 heads 与 8 个本地分片”的可重复比较，作为回移参考 oracle |

### 9.2 条件修改

| 文件 | 触发条件 |
| --- | --- |
| 主线 `op_dsl/arch35/mixed_quant_sparse_flash_mla.py` | 只有回移参考自身的小 head 测试发现缺陷时修改 |
| 主线 `mixed_quant_sparse_flash_mla_metadata` 的 AICPU scheduler | 只有主线自身的 `N1=8` 测试证明任务划分错误时修改，不能替代 DS41 metadata 适配 |
| DS41 独立小 head bucket | 只有性能评审批准新增 8 或 16 bucket 时修改，TP8 所需的 32 bucket 不属于条件项 |
| DS41 的 33 到 63 bucket 和其他 head 数 | 只有产品决定扩大公开范围时回移和验证，不属于 TP8 首版 |
| vllm-ascend 模型门控 | 端到端测试证明其他 head 数不应开放时，限制为 `G=64,P=8,H=8` |

不得在测试失败前先重写 C++ `op_kernel/arch35`。该实现不是本次 mixed FP8/FP4 DSL 的目标路径。

## 10. 验证设计

### 10.1 单算子全局分片等价测试

该测试直接验证 TP 数学，不需要先启动 8 张 NPU。

1. 构造固定的 64-head Q 和 sinks。
2. 构造固定的 KV、block tables、indices 和 lengths。
3. 使用修改后的 DS41 mode 1 运行 64-head baseline，并独立保留 CPU golden。
4. 对 `r=0..7`，切片得到 `q_r=q[:,8*r:8*(r+1),:]` 和 `sinks_r=sinks[8*r:8*(r+1)]`。
5. 每个分片使用 `num_heads_q=8` 重新生成 metadata，并以 DS41 mode 1 运行。
6. 将 `out_r` 与 DS41 64-head baseline 的对应 head 切片比较，同时与 CPU golden 的对应切片比较。
7. 若构建配置支持 LSE，则对 LSE 执行相同比较；vllm 验收只要求 `return_softmax_lse=False`。

主线 mode 4 不作为 DS41 mode 1 的数值 baseline。不同 metadata 可改变设备内 FD 归约顺序，不要求跨 head 配置 bitwise 相同。输入 indices 和分片顺序必须完全一致。BF16 和 LSE 的公差见第 18 节。

### 10.2 算子覆盖矩阵

| 维度 | 必测值 |
| --- | --- |
| head 数 | TP8 的 8，回归的 16、32、64，动态边界的 1、31、33、63 |
| cache 模式 | SWA only、ORI 加 CMP、显式 ORI sparse |
| query | 单请求、多请求、变长、TND padding、空有效行 |
| KV | 短序列、跨 page、长序列、无效 index `-1`、不同 K 宽度 |
| sinks | 全有限值、含 `-inf`、每个本地分片不同值 |
| reduction | 无 FD、跨核 FD、batch consistency |
| 执行方式 | eager、AOT、ACL Graph capture 和 replay |
| 输出 | attention output，可选 LSE |

TP8 的 8-head 用例必须覆盖目标 cache、FD、AOT 和 graph 组合。64-head 用例覆盖相同组合的回归。1、16、31、32、33、63 heads 只用于主线参考实现的诊断，不属于 DS41 首版验收。DS41 其他 head 数未经验证时必须拒绝。vllm 不启用 LSE，LSE 仅在对应 profile 明确发布时测试。

### 10.3 metadata 测试

按 ABI 分组验收：

- row-only 检查 row 区间无缝、无重叠并完整覆盖 `[0,T)`，不检查 M 轴或 FD。重复生成和跨 rank 比较覆盖完整 `2*blocks`。
- FA/FD 在 `N1=8,N2=1` 时检查 M 轴任务、FD range 和 split。通用 scheduler 的 range 覆盖 `[0,N1)` 即可，DS41 固定 two-AIV planner 额外检查 0/4 和 4/4。
- 相同输入重复生成时，row-only 全量 bitwise 相同；FA/FD 只比较有定义字段，或先显式初始化整个 buffer 再比较。
- 8-head 与 64-head metadata 不得共用 plan buffer。
- 覆盖空 KV、变长 query 和跨核 FD。builder 对零 token 直接清零 plan，底层 DS41 metadata 的空 Tensor 输入仍按现有契约拒绝，不要求新增空 batch 支持。
- metadata size 由实际 ABI 和可用核数决定，不随 TP world size 改变。

### 10.4 vllm-ascend 单元测试

- builder 在 `tensor_parallel_size=8`、`num_attention_heads=64` 时传 `num_heads_q=8`。
- TP1 回归仍传 64。
- 共享 plan cache 在不同 head 数下不能返回同一 metadata 或底层 plan buffer。
- 同一 builder 交替传入不同 `num_query_heads` 时必须在新异步任务产生前报错。
- `a5_smla_num_heads` 与 Q 不一致时，`qsmla` 必须拒绝。
- `qsmla` 接收 `[T,8,512]` Q 和 `[8]` sinks，不改变形状。
- fake kernel 返回 `[T,8,512]` output 和 `[1,T,8]` LSE。
- 不匹配的 Q 和 sinks 在调用外部算子前失败。

### 10.5 TP8 分布式测试

新增 `tests/e2e/pull_request/eight_card/test_dsv41_mqsmla_tp8.py`，在 8 张 Ascend 950 上运行五层随机权重模型。测试入口复用上游 `test_layers.py` 的层拓扑和探针思想，但使用 vllm-ascend 原生 A5 packed-cache 路径。启动方式如下：

```bash
cd /home/s00910136/ds_opti_issue/vllm-ascend
python3 -m pytest -q -s \
  tests/e2e/pull_request/eight_card/test_dsv41_mqsmla_tp8.py
```

模型和参考配置固定如下：

- `num_attention_heads=64`、`tensor_parallel_size=8`、`head_dim=512`。
- 五层拓扑采用 SWA、ratio-2 source、ratio-2 consumer、candidate source、ratio-1 consumer。
- DSpark 使用 5 个 draft tokens，每请求每步 6 个 query rows。
- 固定 seed 和输入，权重先按全局 64 heads 生成，再按 rank 连续切分 Q 和 sinks。
- 参考路径使用独立 CPU golden 和同一 DS41 的 64-head 单算子结果，不使用“修改前 TP8”作为参考。

测试分两层比较：

1. 每个 rank 的本地 MLA output 与全局 64-head 参考的对应切片比较。
2. `wo_b` 和 all-reduce 后的 hidden 或 logits 与相同权重的 TP1 原生路径比较。TP1 使用 64-head DS41，不使用未适配的 TP8 作为参考。indices 和 lengths 必须跨 rank 精确一致。FA/FD metadata 只比较有定义的字段，排除未定义 tail padding。

覆盖 1、2、8、16、32、64 请求，以及每请求 1 和 6 个 query rows。candidate source 覆盖 ratio 1 和 2，DSpark 分别检查 target 和 draft 的 mask、ratio 和 graph 模式。

ACL Graph 连续 replay 1000 次。每轮使用确定性的输入序列改变 lengths、indices 和 positions，并用 `0xA5` 或 NaN 毒化 padding 和未使用输出区域。每 16 轮改变一次有效 KV 长度，同时保留无 FD 和强制 FD 的场景。不得只重复同一输入。

模型级数值使用上游五层测试的相对范数分位数作为起点：residual 中位数小于 1%、P99 小于 5%，output 中位数小于 2%、P99 小于 8%，单点最大误差小于 15%，见 [test_layers.py](file:///home/s00910136/ds_opti_issue/vllm/tests/models/deepseek_v41/nvidia/specialized_decode/test_layers.py#L447-L490)。同时运行 stock 对照组，若 Ascend stock 自身波动更大，先记录并评审基线，不能用单算子 BF16 百分比比较器替代模型级判断。

数值失败不重试。基础设施失败最多重试一次，并保留首次日志。HCCL timeout 和测试总 timeout 在测试文件中显式设置。失败时收集所有 rank 的日志、native key、metadata、Q/sinks 形状、indices 摘要、HCCL 状态和 replay 序号。

### 10.6 性能测量

先记录，不在没有基线时承诺加速比。

- 分别测量 metadata、地址预处理、FA、FD 和总 MLA 时间。
- 对比同一输入的 8-head 32 bucket 与 64-head baseline，只用于分析设备利用率。
- 记录各 rank 的 kernel 时间，使用最大值评价 TP 步延迟。
- 将 HCCL 和 output projection 时间排除在 MLA kernel 时间之外。
- 若提出 8 或 16 bucket，必须在相同输入、相同地址模式和相同 FD 配置下与 32 bucket 比较。

## 11. 分阶段实施和检查点

### P0：固定部署契约

- 获取实际 DS41 host 包、native 源码和 wheel 版本，核实文档所述固定 64-head 基线是否与安装产物一致。
- 确认 DS41 compute 和 metadata 均使用 mode 1，主线 mode 4 仅作参考。
- 确认目标配置 `G=64,P=8,H=8`。
- 经 vllm dispatcher 增加会失败的 8-head eager 和 AOT 冒烟测试。

检查点：测试同时复现 DS41 的固定 64-head 拒绝和 vllm metadata 的固定 64 参数，明确不能只改调用方。

### P1：回移并接通本地 heads

- 将主线 32 bucket 和动态 Q/O、FD 支持回移到 DS41。
- 按实际 row-only 或 FA/FD ABI 修改 DS41 metadata。
- 增加 DS41 32 bucket AOT profile，发布匹配的 host 包和 native wheel。
- 修改 vllm metadata builder、共享 plan key、builder head 不变量和 runtime sidecar，compute 保持 mode 1。

检查点：经实际 vllm dispatcher 的 8-head SWA 和 CSA eager 测试通过，TP1 64-head 回归通过。

### P2：验证所有设备内路径

- 执行全局分片等价测试。
- 覆盖 FD、空行、padding 和 batch consistency。只有发布 LSE profile 时才覆盖 LSE，未发布时验证 host 明确拒绝。
- 只在失败证据指向 kernel 时修改 DSL。

检查点：第 10.2 节目标矩阵通过，无 64-head padding 回退。

### P3：验证 AOT 和 TP8

- 验证 32 bucket AOT 产物和 ACL Graph。
- 执行 8 卡分布式数值和 replay 测试。

检查点：TP8 端到端输出满足现有公差，1000 次 replay 无错误。

### P4：评估小 head 优化

- 分析 32 bucket 的 Cube 和 Vector 利用率。
- 评估紧凑 FD workspace 和独立小 head bucket。

检查点：只有测量证明收益时才新增优化。优化作为独立变更重新执行 P2 和 P3。

## 12. 验收标准

全部条件满足后才可声明 TP8 适配完成。

- vllm-ascend 不再为 TP8 生成 64-head metadata。
- DS41 metadata 按实际 ABI 接受 8 heads。FA/FD range 无缝、无重叠地覆盖 `[0,8)`，固定 two-AIV planner 额外满足 `[0,4)` 和 `[4,8)`。
- row-only 只作为基础打通路径，不作为完整 FD 验收的替代。
- 同一 builder 不允许交替 head 数，不同 head 配置的共享 plan 和底层 buffer 完全隔离。
- 每个 rank 以 `[T,8,512]` Q 和 `[8]` sinks 运行。
- MLA 输出为 `[T,8,512]`，无 head padding、复制或 all-gather。
- DS41 以 mode 1 接受 8 heads，实际 native wheel 在 require 模式命中 32 bucket AOT。
- 经 vllm dispatcher 的 SWA、CSA、FD、AOT 和 ACL Graph 目标测试全部通过，且均为 `return_softmax_lse=False`。若发布 LSE profile，还需通过对应 LSE 测试；未发布时必须明确拒绝。
- 8 个本地分片与 64-head 全局参考的对应切片满足现有数值公差。
- TP8 五层模型和 DSpark 端到端测试通过。
- 连续 1000 次 graph replay 无 hang、非法访存和结果污染。
- TP1 64-head 和已有小 head 回归不劣化。
- MLA 内没有新增分布式依赖。
- 所有实际修改均有测试覆盖。未修改的现有 kernel 路径也有 TP8 测试证据。

## 13. 风险和决策

| 风险 | 影响 | 处理 |
| --- | --- | --- |
| 安装产物与主线能力不一致 | 只改 vllm 参数会在 host 校验或 native 匹配失败 | P0 核实实际产物，回移小 head 实现并同步发布 host 包和 32 bucket native wheel |
| 主线与 DS41 的 `quant_mode` 不同 | 误改 mode 会阻断现有调用 | DS41 保持 mode 1，主线 mode 4 只作回移参考，不统一编号 |
| 32 bucket 计算资源利用率低 | TP8 kernel 延迟可能偏高 | 先测量，再评估 8 或 16 bucket，不把性能推测变成首版重写 |
| FD 固定 64-head stride 存在隐藏假设 | 跨核归约可能读写错误 | 强制 FD 测试覆盖正常和空行；只有发布 LSE profile 时才覆盖 LSE 写出 |
| plan cache 和 ratio buffer 缺少 head 隔离 | 不同配置复用或覆盖错误 metadata | 共享 plan key 加入 head 数，builder 固定 head 数，runtime 校验 sidecar |
| 各 rank indices 不一致 | 各 head 使用错误 KV | 首版保留复制索引器，分布式测试比较 indices |
| 只测 eager | AOT 或 graph 仍可能失败 | AOT 和 replay 是独立验收项 |
| 其他 head 配置被意外开放 | 非目标形状可能失败 | 首版门控只承诺 `G=64,P=8,H=8`，其余形状另测后开放 |

## 14. 最终设计边界

本次 TP 适配需要同时修正发布包和调用方。主线 arch35 DSL 提供小 head 参考实现，实际 DS41 包负责承接该能力并发布 32 bucket native 产物，vllm-ascend 负责把本地 head 数贯穿 `wq_b`、metadata、MLA、sinks 和 output projection。

TP8 不需要把分布式概念注入 MLA kernel。保持算子单设备化，才能复用现有调度、测试和 graph 机制，并避免把 TP 与设备内 split-KV 或 FD 归约混淆。

## 15. DS41 源码和发布链定位

### 15.1 当前环境的已知状态

截至 2026-12-11，本地检查得到以下结果：

- `/home/s00910136/tilelang_adapt/cannbot-arena-ds41` 不存在。
- `/home/s00910136/ds_opti_issue/cannbot-arena-ds41` 不存在。
- `/home/s00910136/tilelang_adapt/cannbot/net/native_package/run-build.sh` 不存在。
- 当前 Python 环境找不到 `ops`、`cann_ops_transformer`、`cannbotdsl` 和 `vllm_ascend`。

因此，当前环境只能完成静态设计，不能构建 DS41 wheel，也不能运行 NPU 或 vllm 测试。下一实施环境必须先定位实际源码和包，不能直接执行本文的构建命令。

### 15.2 安装包定位探针

在能够运行 vllm-ascend 原生 A5 路径的环境中执行以下只读探针。不要在探针阶段触发 kernel 编译。

```bash
python3 - <<'PY'
import importlib.util
from importlib import metadata

for name in (
    "ops",
    "ops.mixed_quant_sparse_flash_mla",
    "ops.mixed_quant_sparse_flash_mla_metadata",
    "cann_ops_transformer",
    "cannbotdsl",
    "vllm_ascend",
):
    try:
        spec = importlib.util.find_spec(name)
        print(f"{name}: {spec.origin if spec else 'NOT_FOUND'}")
    except Exception as exc:
        print(f"{name}: ERROR {exc!r}")

for dist in metadata.distributions():
    name = dist.metadata.get("Name", "")
    if any(key in name.lower() for key in ("cann", "opkit", "ds41")):
        print(f"distribution: {name}=={dist.version} at {dist.locate_file('')}")
PY
```

记录以下信息后再修改代码：

- `ops` 包和 metadata 模块的实际绝对路径。
- native wheel 和 torch wheel 的名称、版本和安装路径。
- 与安装包一致的 DS41 源码仓库和 commit。
- `net/native_package/run-build.sh` 的实际位置。
- 当前 DS41 profile JSON 和默认 native binary key。
- CANN、CANNBotDSL、torch、torch_npu 和 Python 版本。

如果只能找到 wheel 而找不到对应源码，先取得源码，不要反编译或猜测实现。主线文件只能作为参考，不能代替 DS41 实际源码做差异分析。

### 15.3 构建链

DS41 文档给出的 native 构建入口是 `net/native_package/run-build.sh --group ds41`，见 [README.md](file:///home/s00910136/tilelang_adapt/ops-transformer/experimental/attention/mixed_quant_sparse_flash_mla_dsl/README.md#L360-L371)。定位实际源码后，构建形式如下：

```bash
cd <DS41_REPO>/net/native_package
CANNBOTDSL_DS41_PROFILES=<ABSOLUTE_TP8_PROFILE_JSON> ./run-build.sh --group ds41
```

随后重新构建并安装 ops-transformer 的 torch wheel：

```bash
cd /home/s00910136/tilelang_adapt/ops-transformer
bash build.sh --torch_extension
python3 -m pip install --no-deps --force-reinstall build_out/*.whl
```

native wheel 和 torch wheel 必须来自同一源码和 profile 组合。记录两个 wheel 的 SHA256。禁止混用旧 native wheel 和新 torch wheel。

当前工作区没有实际 DS41 profile schema。实施时从 DS41 源码的现有默认 profile 复制结构，再增加 head 维度。不得凭空创造 JSON 字段。`build_cannbotdsl.py` 会把 profile 文件和相关环境写入输入记录，见 [build_cannbotdsl.py](file:///home/s00910136/tilelang_adapt/ops-transformer/cmake/scripts/build_cannbotdsl.py#L109-L137)。

## 16. DS41 回移的逐符号清单

以下清单以主线实现为参考。实施时先对 DS41 实际源码建立同名或同职责符号映射，再做最小差异回移。

| 职责 | 主线参考 | DS41 必做动作 | 验收点 |
| --- | --- | --- | --- |
| 最大 head 常量 | [DSL L250-L254](file:///home/s00910136/tilelang_adapt/ops-transformer/attention/mixed_quant_sparse_flash_mla/op_dsl/arch35/mixed_quant_sparse_flash_mla.py#L250-L254) | 保持最大 64 和固定 FD stride，不改成固定 8 | 64-head 回归不变 |
| 输入校验 | [DSL L3861-L3870](file:///home/s00910136/tilelang_adapt/ops-transformer/attention/mixed_quant_sparse_flash_mla/op_dsl/arch35/mixed_quant_sparse_flash_mla.py#L3861-L3870) | 首版允许 8 和 64，mode 1 保持不变；内部动态签名可保留 1 到 32 | 8 和 64 接受，未开放值拒绝 |
| sinks 校验 | [DSL L4008-L4015](file:///home/s00910136/tilelang_adapt/ops-transformer/attention/mixed_quant_sparse_flash_mla/op_dsl/arch35/mixed_quant_sparse_flash_mla.py#L4008-L4015) | 从固定 `(64,)` 改为 `(N1,)`，继续强制 FP32 连续 | `[8]` 通过，其他长度拒绝 |
| output 和 LSE 形状 | [DSL L4716-L4742](file:///home/s00910136/tilelang_adapt/ops-transformer/attention/mixed_quant_sparse_flash_mla/op_dsl/arch35/mixed_quant_sparse_flash_mla.py#L4716-L4742) | output 跟随 Q，LSE 仅在发布时跟随 `N1` | `[T,8,512]` 正确 |
| bucket 选择 | [DSL L4463-L4466](file:///home/s00910136/tilelang_adapt/ops-transformer/attention/mixed_quant_sparse_flash_mla/op_dsl/arch35/mixed_quant_sparse_flash_mla.py#L4463-L4466) | TP8 回移 32 bucket，保留 64 静态路径；63 bucket 不在首版公开范围 | `N1=8` 映射 32 |
| launch flatten | [DSL L4234-L4259](file:///home/s00910136/tilelang_adapt/ops-transformer/attention/mixed_quant_sparse_flash_mla/op_dsl/arch35/mixed_quant_sparse_flash_mla.py#L4234-L4259) | Q/O 按实际 `T*N1` flatten，sinks 按 `N1` flatten | 不读取第 9 个 head |
| kernel tile | [DSL L4270-L4279](file:///home/s00910136/tilelang_adapt/ops-transformer/attention/mixed_quant_sparse_flash_mla/op_dsl/arch35/mixed_quant_sparse_flash_mla.py#L4270-L4279) | 32 bucket 使用 cube 32、vector 16、`full_heads=False` | eager 和 AOT 一致 |
| Q/O 视图 | [DSL L3540-L3558](file:///home/s00910136/tilelang_adapt/ops-transformer/attention/mixed_quant_sparse_flash_mla/op_dsl/arch35/mixed_quant_sparse_flash_mla.py#L3540-L3558) | 非满 head 使用运行时 `num_heads` 和 `_query_rows` | Q/O 地址不越界 |
| AIV head 分配 | [DSL L1091-L1119](file:///home/s00910136/tilelang_adapt/ops-transformer/attention/mixed_quant_sparse_flash_mla/op_dsl/arch35/mixed_quant_sparse_flash_mla.py#L1091-L1119) | 回移 `head_count`、`head_start`、tail output 和 sinks 读取 | 两个 AIV 各处理 4 heads |
| 空行写出 | [DSL L1140-L1175](file:///home/s00910136/tilelang_adapt/ops-transformer/attention/mixed_quant_sparse_flash_mla/op_dsl/arch35/mixed_quant_sparse_flash_mla.py#L1140-L1175) | 按实际 head 范围写零和可选 LSE | 空行 output 精确为 0 |
| FD 元数据消费 | [DSL L1811-L1855](file:///home/s00910136/tilelang_adapt/ops-transformer/attention/mixed_quant_sparse_flash_mla/op_dsl/arch35/mixed_quant_sparse_flash_mla.py#L1811-L1855) | 支持任意 FD head range 跨两个 AIV half | FD range 不固定为 32 加 32 |
| FD reduction 地址 | [DSL L1226-L1288](file:///home/s00910136/tilelang_adapt/ops-transformer/attention/mixed_quant_sparse_flash_mla/op_dsl/arch35/mixed_quant_sparse_flash_mla.py#L1226-L1288) | workspace 保持 64 stride，output 使用实际 `num_heads` | 固定 stride 与 8-head output 共存 |
| 地址模式选择 | [DSL L4357-L4418](file:///home/s00910136/tilelang_adapt/ops-transformer/attention/mixed_quant_sparse_flash_mla/op_dsl/arch35/mixed_quant_sparse_flash_mla.py#L4357-L4418) | 保留 64-only local 和 pipe 优化门槛，小 head 走通用路径 | 不错误选择 64-only kernel |
| 动态编译签名 | [DSL L4533-L4539](file:///home/s00910136/tilelang_adapt/ops-transformer/attention/mixed_quant_sparse_flash_mla/op_dsl/arch35/mixed_quant_sparse_flash_mla.py#L4533-L4539) | 32 bucket 声明动态 `N1=1..32` | native key 含 head bucket |
| AOT cache key | [DSL L4505-L4519](file:///home/s00910136/tilelang_adapt/ops-transformer/attention/mixed_quant_sparse_flash_mla/op_dsl/arch35/mixed_quant_sparse_flash_mla.py#L4505-L4519) | key 包含 head bucket 和所有可选输入结构 | 8 与 64 不共用二进制 |
| AOT 导出 | [DSL L4966-L4986](file:///home/s00910136/tilelang_adapt/ops-transformer/attention/mixed_quant_sparse_flash_mla/op_dsl/arch35/mixed_quant_sparse_flash_mla.py#L4966-L4986) | DS41 增加 32 bucket，不照抄无关 arch35 配置 | require 命中新二进制 |
| Python 测试 metadata | [metadata_python.py L405-L445](file:///home/s00910136/tilelang_adapt/ops-transformer/experimental/attention/mixed_quant_sparse_flash_mla_dsl/tests/metadata_python.py#L405-L445) | 给 planner 显式传入 `N1`，FD head start 和 count 按左右 half 计算；普通 FD 与 selective FD 都移除固定 32 加 32 | `N1=8` 为 0/4 和 4/4，Python 与 AICPU 一致 |
| 测试固定常量 | [test_constants.py L11-L20](file:///home/s00910136/tilelang_adapt/ops-transformer/experimental/attention/mixed_quant_sparse_flash_mla_dsl/tests/test_constants.py#L11-L20) | 保留默认值 64，但用例形状和断言改用实际 `N1` | 8-head golden 和 output reshape 正确 |

主线 AICPU metadata scheduler 已根据 `numHeadsQ_` 计算 group size，首版不修改。实际 DS41 生产 scheduler 按第 5.4 和第 7.4 节处理，若存在独立的固定 32 加 32 planner 则必须修改。DS41 Python 测试 planner 不是生产 scheduler，但也必须同步，否则 `--verify-metadata-backends` 会失去意义。

## 17. 地址模式和 AOT 发布矩阵

### 17.1 小 head 的地址模式

主线对 local 和 pipe 保留了 `num_heads == 64` 限制。TP8 回移后不得直接打开这些路径。首版接受通用地址模式的性能，后续优化单独评审。

实施时为每个目标用例记录以下值：

- `_head_bucket(num_heads)`。
- `_select_addr_mode(...)` 的返回值。
- `_pa_fast_eligible(...)` 的返回值。
- native binary key。

必测通用模式包括目标输入实际选择的 `pre`、`arena`、`v0`、`v0_wide` 或 `off`。不要求为所有模式做全组合，但不能只测试一个最容易命中的模式。若 DS41 当前只发布其中一部分，先确保目标 vllm 形状命中的模式完整，再决定其余模式是否公开。

### 17.2 vllm 必需的 AOT 组合

TP8 验收只要求 `return_softmax_lse=False`。AOT 至少覆盖以下组合：

| 配置 | 必需组合 |
| --- | --- |
| head bucket | 32，动态 `N1=1..32` |
| cache | `has_ori=True`，无 CMP 或有 CMP，对应 `has_cmp=False/True` |
| 无 CMP 的 length 结构 | `ori_topk_length` 为 Tensor 或 None |
| 有 CMP 的 length 结构 | ori 和 cmp length 各自为 Tensor 或 None，共四种 |
| LSE | `return_softmax_lse=False`，LSE placeholder 为空 |
| K 宽度 | 当前 vllm 使用的 ORI window 和 CMP top-k，默认参考值为 128 和 512 |
| layout | TND query，PA_BBND KV |
| quant mode | compute 和 metadata 均为 1 |
| head 数 | 验收运行固定为 8，回归运行包含 64 |

这里保留六种 length 结构是为了兼容 DS41 当前发布契约，见 [README.md](file:///home/s00910136/tilelang_adapt/ops-transformer/experimental/attention/mixed_quant_sparse_flash_mla_dsl/README.md#L384-L412)。vllm 实际调用可以只使用其中子集，但公开包不能在已有组合上回退。

完整 native key 至少包括 `has_cmp`、`has_lse`、`addr_mode`、`layout_kv`、`pa_fast`、`head_bucket` 和 `has_ori`，与主线 [编译 key](file:///home/s00910136/tilelang_adapt/ops-transformer/attention/mixed_quant_sparse_flash_mla/op_dsl/arch35/mixed_quant_sparse_flash_mla.py#L4505-L4513) 对齐。DS41 若另有 length 结构或 ABI 字段，也必须进入 key。

FD 由运行时 metadata 决定，不应通过复制 AOT 组合来伪造覆盖。测试必须分别生成无 FD 和跨核 FD metadata。

LSE 不是本次 vllm TP8 的必需 AOT 项。若 DS41 发布 LSE，则单独增加对应 profile 和测试。未发布时，`return_softmax_lse=True` 必须在 host 侧明确报错。

### 17.3 native 发布检查

在测试环境使用以下变量运行目标用例：

```bash
export CANNBOTDSL_NATIVE_BINARY_MODE=require
export CANNBOTDSL_NATIVE_BINARY_REPORT=1
```

每次测试检查报告中存在 `installed_hit`，且不存在 `backend_pipeline`。任何未命中、后端重编译或 64-head fallback 都视为失败。测试结束后保存 profile、native key 和报告，不要只保留 pytest 的 Pass 结果。

## 18. 数值规则、测试命令和故障诊断

### 18.1 固定数值规则

BF16 output 使用现有 DS41 comparator：

- `rtol=0.0078125`，`atol=0.0001`。
- 合格率至少为 99.5%。
- 最大相对误差必须小于 10。
- NaN 按现有 `equal_nan=True` 规则处理。

证据见 [result_compare_method.py](file:///home/s00910136/tilelang_adapt/ops-transformer/experimental/attention/mixed_quant_sparse_flash_mla_dsl/tests/result_compare_method.py#L179-L217) 和 [result_compare_method.py](file:///home/s00910136/tilelang_adapt/ops-transformer/experimental/attention/mixed_quant_sparse_flash_mla_dsl/tests/result_compare_method.py#L269-L278)。

额外规则如下：

- 空有效行 output 必须精确为 0。
- 若启用 LSE，使用 `rtol=1e-5`、`atol=1e-5`，空行 LSE 必须精确等于对应 sinks，见 [test_case.py](file:///home/s00910136/tilelang_adapt/ops-transformer/experimental/attention/mixed_quant_sparse_flash_mla_dsl/tests/test_case.py#L221-L240)。
- sinks 含 `-inf` 时，空行 LSE 也应为 `-inf`。现有“全部 finite”断言只能作用于预期有限的行。TND padding 的 LSE 按实现契约写 0，不能沿用有效空行的 sink 规则。
- metadata 的 Python 和 AICPU 结果按现有协议逐字比较，不用浮点公差。
- Q、sinks、indices、lengths 和 output head 区间在分布式测试中使用精确比较。
- 不把 64-head baseline 与 8-head 分片的调度差异当作放宽 output shape 或允许读越界的理由。

### 18.2 DS41 测试命令

源码和 wheel 准备完成后，在 DS41 环境执行：

```bash
cd /home/s00910136/tilelang_adapt/ops-transformer
python3 -m pytest -q -s \
  experimental/attention/mixed_quant_sparse_flash_mla_dsl/tests/test_mqsmla.py \
  --metadata-backend aicpu \
  --verify-metadata-backends \
  --device-id 0
```

TP8 用例加入参数集后，用 `-k` 先运行最小集合：

```bash
python3 -m pytest -q -s \
  experimental/attention/mixed_quant_sparse_flash_mla_dsl/tests/test_mqsmla.py \
  --metadata-backend aicpu \
  --verify-metadata-backends \
  --device-id 0 \
  -k "tp8 or head_bucket"
```

测试参数集和保存文件必须记录实际 `N1`。旧的 `.pt` 保存数据固定 64 heads，不能冒充 TP8 输入。保存格式若包含 head 数，加载时必须校验；旧格式不兼容时重新 `batch_save`，见 [README.md](file:///home/s00910136/tilelang_adapt/ops-transformer/experimental/attention/mixed_quant_sparse_flash_mla_dsl/README.md#L351-L357)。

### 18.3 vllm-ascend 单元测试命令

在 vllm-ascend 环境执行：

```bash
cd /home/s00910136/ds_opti_issue/vllm-ascend
python3 -m pytest -q \
  tests/ut/attention/test_dsa_v41_cp.py \
  -k "a5"
python3 -m pytest -q \
  tests/ut/models/test_a5_async_plans.py \
  tests/ut/ops/test_packaged_attention.py
```

在 `test_a5_async_plans_use_real_lengths_and_first_consumption_order` 中断言每个 `kw["num_heads_q"]` 等于 builder 的 `n_local_heads`。新增 TP8 配置时使用 `num_attention_heads=64`、`tensor_parallel_size=8`，预期为 8；现有测试 fixture 的小模型配置保留原值，不得统一改成 8。

plan cache 测试放在 `test_replay_visibility_sharing.py` 或同职责测试文件，覆盖三组行为：

1. 两个 builder 使用相同 visibility 和 ratio、不同 head 数时，共享 plan key、metadata 和底层 plan buffer 都必须隔离，异步任务不能相互覆盖。
2. 同一 builder 交替传入 8 和 64 时必须在产生新异步任务前报错，不能复用 ratio 对应的旧 buffer。
3. 不同 builder 使用相同 head 数和 visibility 时仍应复用 plan。runtime 还需用不匹配的 `a5_smla_num_heads` 验证 `qsmla` 拒绝执行。

### 18.4 故障分类

| 现象 | 优先检查 | 处理边界 |
| --- | --- | --- |
| host 拒绝 `N1=8` | DS41 输入校验 | 修 host 校验后继续检查设备实现，不能直接收尾 |
| `Native binary required but not found` | profile、native key、wheel 版本 | 补齐 AOT 并重新发布，不打开 JIT fallback |
| 8-head 输出在第 9 个 head 后越界 | Q/O flatten 和 output view | 修设备地址，不扩大 output buffer 掩盖问题 |
| 普通 FA 正确但 FD 错误 | FD head range、workspace stride、Python planner | 分别定位生产 FD 和测试 planner |
| eager 正确但 AOT 错误 | 动态签名、cache key、可选 length 结构 | 修 AOT，不改为 eager-only 验收 |
| 单卡正确但 TP8 错误 | metadata head 数、plan cache、rank Q/sinks 分片、indices 一致性 | 不在 MLA 内添加通信 |
| prefill 正确但 decode graph 错误 | head bucket warmup、静态 buffer、native require | 在 capture 前发布并预热正确变体 |

## 19. 非目标旧原型和实施产物

### 19.1 不复用 project_start 作为目标实现

`project_start/mqsmla_tilelang` 是另一套旧兼容原型，不适合作为本次 DS41 回移基础：

- [dispatch.py](file:///home/s00910136/tilelang_adapt/project_start/mqsmla_tilelang/dispatch.py#L12-L25) 只接受 64 或 128 heads，不能解决 TP8。
- [preprocess.py](file:///home/s00910136/tilelang_adapt/project_start/mqsmla_tilelang/preprocess.py#L44-L51) 解码的是 608-byte record，不是本任务的 544-byte ORI 和 320-byte CMP 布局。
- [attention.py](file:///home/s00910136/tilelang_adapt/project_start/mqsmla_tilelang/attention.py#L1-L6) 是 correctness-first 的逐 row、逐 head kernel，不是 DS41 的 Cube 和 FD 路径。

该目录可用于理解历史测试方式，不得把其中的 dispatcher 或预处理直接合入 DS41。

### 19.2 实施必须保留的产物

- DS41 和 vllm-ascend 的源码 diff 及 commit。
- TP8 profile JSON 和 native binary key 清单。
- native wheel、torch wheel 及其 SHA256。
- DS41 参数集、TP8 全局分片等价测试和 metadata backend 比较结果。
- vllm-ascend 单元测试、8 卡分布式测试和 ACL Graph replay 日志。
- native require 报告，证明 `installed_hit` 且没有 `backend_pipeline`。
- 性能原始数据，包括每个 rank 的 FA、FD、metadata 和总 MLA 时间。
- 未解决项及其复现命令，不以文字说明替代失败日志。
