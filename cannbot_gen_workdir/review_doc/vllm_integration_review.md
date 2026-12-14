# TP8 TileLang MQSMLA：vLLM-Ascend 接入专项 Review

- 日期：2026-12-14
- 被检视版本：`cannbot_gen_workdir/mixed_quant_sparse_flash_mla/`，算子 SHA256 `0744b885fede7b657a38af4ccea1a80765b4c0df842cd50eec5f03af9cd0fe40`，测试 SHA256 `6478965ab515a88c2eeda4eb61c878f0d03c2ee16be731d7fce19b96fd43974b`
- 目标：vLLM-Ascend DeepSeek-V4.1 Flash，TP8，每 rank 8 个本地 Q heads
- 参考：`TP_adapt_outdir/HANDOFF.md`、`TP_adapt_outdir/patched/vllm_ascend/`、`ds_opti_issue/vllm-ascend` 当前源码、`ops-transformer/.../mqsmla_golden.py`
- 设备/运行时：Ascend950PR_957c，NpuArch 3510，NPU0，TileLang 0.1.15，CANN 9.3.0.P253，`TILELANG_DEFAULT_TARGET=ascend`

## 1. 总体结论

**当前版本不能直接判定为“可接入 vLLM 并完成端到端 TP8 测试”。单算子数值和单设备函数级接入原型通过，但生产接线、图桶 warmup、真实模型形状/异步 metadata、8 rank 与 ACL Graph 全链路尚未完成。**

可以确认：

1. TP8 数学分片正确。C5 使用同一全局 64-head Q/sinks 连续切为 8 份，逐 shard 对 CPU golden 为 100%，拼接后 64-head 输出为 100%，LSE 最大误差 `4.77e-7`。
2. ORI E4M3 group32、CMP E2M1 group16、PA_BBND、显式 indices/topk lengths、sinks、空行和 LSE 的主要路径与 DS41 CPU golden 一致。
3. 在替换 `packaged_attention._get_dsl_ops` 指向 TileLang 后，vLLM torch dispatcher 和补丁后的 `qsmla` 函数级原型均真实通过，输出与 CPU golden 逐值相同。
4. 静态 shape、手动 warmup 后的单次 ACL Graph capture/replay 通过；T=1→2 动态 specialization 和 graph-style padding 行原型通过。

不能据此宣称：

- 已在真实 vLLM 模型中调用该 TileLang 算子；
- 已覆盖 vLLM 全部图桶、DSpark draft/target、candidate/ratio 1/2 和异步 metadata；
- 已通过 8 卡 TP8、五层模型、同权重 TP1/TP8 数值等价或 1000 次 replay；
- 已达到 DS41 原生性能或适合直接替换生产 kernel。

## 2. 实测证据

| 验证 | 结果 | 证据位置 |
|---|---|---|
| 交付 pytest C1–C5、WIDTH130、INVALID、STATE | 8 passed；此前完整执行 21.89 s | `cannbot_gen_workdir/mixed_quant_sparse_flash_mla/pytest-evidence.json` |
| ST 规格校验 | 8 个可信用例、10 维覆盖、0 error / 0 warning | `cannbot_gen_workdir/mixed_quant_sparse_flash_mla/st_spec.json` |
| 原生 C2 A/B，`fdUsedVecNum=0` | TileLang vs CPU 100%；vs DS41 最大差 0，bit-equal | `supplemental-results.json` |
| 原生 C3 A/B，`fdUsedVecNum=44` | TileLang vs CPU 100%；vs 原生 pass 99.9565%，最大差 `4.88e-4` | 同上；不是 bit-equal，符合 FD 归约顺序差异 |
| C6：K=160、page size 128 | 100%，最大绝对差 0，LSE `4.77e-7` | 同上；临时补充脚本未作为长期 pytest |
| TileLang H=64 | 100%，最大绝对差 `2.44e-4` | 同上；仅 kernel 数学回归，不是完整 TP1 模型验证 |
| vLLM torch dispatcher | `[1,8,512]` + 空 LSE，100%，max_abs 0 | `review_probes/vllm_dispatch_probe.py`、`vllm_dispatch_probe.log` |
| 补丁后 `qsmla` 函数级原型 | 通过 head/plan 检查、ORI 参数解析和 torch op，100%，max_abs 0 | `review_probes/qsmla_probe.py`、`qsmla_probe.log` |
| ACL Graph 原型 | capture vs eager max 0；replay vs capture max 0 | `graph_probe.log` |
| 动态 T=1→2 | 两者均 100%；会分别编译 specialization | `dynamic_shape_probe.log` |
| graph-style padding 行 | 有效行 100%，padding 输出全零，LSE=sinks | `padding_probe.log` |
| 单次 NPU event，T=1、ORI K=128、H=8 | 0.284 ms，含 gather + attention；不是稳定性能结论 | `graph_probe.log` |

原型边界：`qsmla_probe` 将 `wait_for_device_metadata` 替换为立即返回，并使用简化的 `SimpleNamespace` metadata/cache 对象；没有执行真实 DeviceMetadataExecutor。所有原型只在 NPU0 顺序运行。

## 3. 必须在端到端接入前处理的问题

按“是否阻塞模型启动/正确性”排序。

### P0-1：必须确认新容器实际导入的 vLLM 源码树已应用 TP8 适配

**2026-12-15 路径勘误**

本报告最初检查的是宿主机 `/home/s00910136/ds_opti_issue/vllm-ascend`，该树 commit `00e8ae87` 仍为 `num_heads_q=64`，且没有 `a5_smla_num_heads`。随后核查旧容器实际导入的 `/vllm-workspace/vllm-ascend`：commit `dddc866d406c9a8114cc0fe850c7ef42046e9805`，其工作区已经修改 `dsa_v41.py` 和 `mixed_quant_attention.py`，`dsa_v41.py:1693` 为 `num_heads_q=n_local_heads`，并与 `TP_adapt_outdir/patched/vllm_ascend/dsa_v41.py` 逐字节一致。

因此，“旧容器生产导入树未打 TP8 补丁”不成立。未打补丁的是另一棵宿主机源码树。新容器必须以 `vllm_ascend.__file__`、运行中 worker 的 `/proc/<pid>/maps` 或实际 PYTHONPATH 为准，不要修改错副本。

**影响**

若新容器实际导入未打补丁的树，TileLang 即使正确接收 8 头 Q，metadata builder 仍可能按 64 头规划，导致错误任务范围、FD head range 或 graph plan 混用。

**建议**

先检查实际导入树；若缺少补丁，使用 `tp8_diffs/vllm_*.patch` 做 `git apply --check`，跨版本时按语义手工移植。随后运行 `test_a5_tp8_head_isolation.py`。报告中的 `qsmla` 原型显式加载了 patched 副本，未直接证明 `/vllm-workspace` 的真实模型调用链已切换到 TileLang。

### P0-2：尚未实现 vLLM warmup 注册和图桶覆盖

**证据**

- 当前实现使用进程内 `_GATHER_KERNELS`、`_ATTENTION_KERNELS`，没有使用 `AscendTileLangJitKernel`。
- `vllm_ascend/ops/tilelang/ascend_jit_warmup.py` 要求图捕获前对应 specialization 已在 `_kernel_cache` 中；未预热会在 capture 时抛出 `TileLang specialization was not warmed before ACL Graph capture`。
- 动态 T=1→2 的实测日志显示新的 gather 编译。rows、index width、page size、batch/table width、H、CMP 有无和 scale 都进入 cache key 或编译签名。

**影响**

手动先跑三次可以 capture，不代表 vLLM 在每个 FULL graph 桶、每个 ratio/cache 拓扑下都已预热。图内 JIT、host 分配或未注册 specialization 会导致 capture 失败。

**建议**

为 gather 和 attention 分别接入统一 warmup wrapper，按实际 T 桶、K_o/K_c、page size、H、has_cmp、length 结构和 scale 预热。覆盖 target/draft、SWA-only、SWA+CMP、ratio 1/2、空行和 padding。不要把“首次 eager 能运行”视为 graph-ready。

### P0-3：`topk_length > index_width` 未拒绝也未统一钳制

**证据**

- gather 的合法读取条件是 `col < min(index_width, length)`；attention 的 tile count 却只依据原始 `length`。
- 当 `length > index_width` 时，后续 workspace 零列会被 attention 当成有效 token，进入 score、max 和分母。
- CPU golden 的 `_topk_lengths` 明确拒绝 `length > width`；原 DS41 Host 也有长度上界校验。当前 TileLang 包装没有该校验。

**影响**

合法 vLLM 若始终满足 `length <= K` 则不触发。异常 index/length、graph padding 错误或上游切片不一致时，可能产生错误输出/LSE，而不是明确报错。

**建议**

在 Host 校验 `0 <= length <= index_width`，或在 gather 与 attention 共用 `effective_length=min(max(length,0),index_width)`。推荐前者，与 CPU golden 和 DS41 契约一致；ORI/CMP 同时处理，并增加负长度、超长长度的负向 pytest。

### P1-1：外部 index/page/table 值缺少 launch 前或受保护的 kernel 校验

**证据**

`mixed_quant_sparse_flash_mla.py:108-123` 在有效前缀内直接执行：

```text
logical_page = logical // page_size
block_table[batch, logical_page]
kv[physical, page_offset, ...]
```

没有检查 `logical >= 0`、`logical_page < table_width`、physical page 是否在 `[0,pages)`。Host 也没有检查 `page_size > 0`。R1/R2/R8/PREC-2/Python 1.1 均指向这一根因。

**影响**

正常 vLLM indices 由有效 top-k 生成，不必然触发。损坏的 cache metadata、错误 batch 映射或非法 `-1` 进入有效前缀时，可能造成 NPU 越界访问、非法地址或 device error，而不是可诊断的输入异常。

**建议**

- Host 先校验 `page_size > 0`、`heads > 0`、必要的 rank/device/contiguity 和 `cu_seqlens_q` 基本关系。
- 若要求零 Host 同步，则在 kernel 内于任何 table/KV load 前检查 logical/page/physical 范围，并为非法项定义拒绝或跳过语义。不能先 load 再 mask。
- 若明确把这些检查留给上层，应在 vLLM 边界证明并测试同一约束，且在公开 docstring 中把当前函数标为“仅接受已验证 indices”。

### P1-2：共享 online-softmax 标量的线程语义需要 lowering 证据

**证据**

`_emit_attention_side` 在 `T.SimtVF(threads=128)` 中更新 `m_state/l_state/alpha/tile_max/tile_sum` 等 UB 标量，没有显式限定单一 lane。R6 给出 LOW/SUSPICIOUS，原因是尚未取得该版本完整 lowering 来证明这些语句被提升为 uniform 控制或插入正确同步。

**影响**

现有随机用例和 NPU 结果没有显示错误，因此不能判定为已发生的数据竞争。但若 lowering 按多 lane 执行非原子读改写，可能出现偶发 max/sum 污染，模型长序列和不同 shape 下更难排查。

**建议**

检查生成的 AscendC/IR，确认标量只由单一控制线程更新，或改成明确的单 lane 持有状态 + 阶段同步。补充多轮、多 T、多 head 和不同 sink 的压力回归。

### P1-3：极端有限负分和分母下溢尚未覆盖

**证据**

PREC-4 给出 MED/SUSPICIOUS：当所有 score 和 sink 都为极端有限负值，`new_max` 又被 clamp 到至少 0 时，`exp(score-new_max)` 可能全部下溢，`l_state` 可能为 0，最终 `acc/l_state` 产生 NaN。当前测试只覆盖普通随机值、空行和全 `-inf` sink，没有覆盖极端有限 score。

**影响**

这不是已证明的模型必现问题。真实 Q/K 经过量化后分数范围需要测量；若模型出现异常 Q/K 或 sink，可能触发。

**建议**

用实际模型采集的 Q/K/sinks 范围做极值测试，并与 DS41/golden 对拍；确认 DS41 的 `tile_max.clamp_min(0)` 在相同场景是否也有该行为。若需要偏离 golden 的保护，必须同时更新独立参考和公差，不能只在 kernel 中掩盖 NaN。

## 4. 模型接入与性能风险

### P1-4：每次调用重新分配大 workspace，且输出存在双分配/拷贝

**测量/计算**

- workspace：`T × (ceil(K_o/128)*128 + ceil(K_c/128)*128) × 512 × 2 bytes`。
- 对 `T=384、K_o=128、K_c=512`，约 **240 MiB**；T=64 时约 40 MiB。
- JIT attention 总是声明并返回 `out/lse`。当 vLLM wrapper 传入调用方 `out` 时，仍先分配 JIT 输出，再 `out.copy_(actual_out)`。
- `return_softmax_lse=False` 时仍计算完整 LSE 并分配 `[1,T,H]`，随后丢弃。

**影响**

- eager 路径增加 allocator 压力、一次完整输出 D2D copy 和临时峰值。
- graph capture 中地址可固定，但首次捕获的大 workspace 会进入图池/显存预算。
- 多 rank 每进程独立持有自己的 workspace；TP8 不改变单 rank 的 K/V 宽度。

**建议**

接入 vLLM 时使用每 device、每图桶的持久 workspace，或至少复用相同 shape 的 allocation；让 attention 直接写调用方 `out`，并在 LSE=false 的 specialization 中删除 LSE 计算/分配。测量图池和最大 T 的显存峰值。

### P1-5：当前正确性优先实现的性能结构不适合直接宣称生产可用

**证据**

- 每个 `(row,head)` 串行处理全部 token；QK/PV 对每 token 发起 512 维 copy 和归约。
- 同一 K token 在 QK/PV 各从 GM workspace 读取一次，跨 8 个 head 重复读取。
- 每个 gather program 都复制整份 `cu_seqlens_q`；batch 很大时 UB 数组随 B 增长，TIL-2 仍为 SUSPICIOUS。
- 单次 T=1 event 为 0.284 ms，但未做多轮、相邻交替、纯 kernel/profiling 或与 DS41 的同口径比较，不能据此推断模型性能。

**建议**

端到端功能打通后再做性能工作。优先验证 K tile 常驻、跨 head 共享 K/V、批量 copy、减少 launch 和持久 workspace。性能验收需使用固定输入、预热、连续循环和相邻 A/B，并与原生 TP8 8-head 在同 shape 比较。

## 5. 真实模型接入还需验证的功能矩阵

以下不是“代码已失败”，而是尚未取得可信证据：

1. **真实 qsmla + DeviceMetadataExecutor**：ORI causal/noncausal、replay visible lengths、CMP `compressed_lengths`、plan ratio 0/1/2、metadata wait/readiness。
2. **TP8 生产补丁**：`num_heads_q=n_local_heads`、plan key 含 H、builder head 固定、`a5_smla_num_heads` sidecar 和 runtime 一致性检查。
3. **图模式**：每个 T/图桶 warmup、capture/replay、动态输入长度与 indices 更新、多 request 和 padding、graph memory pool。
4. **DSpark**：target/draft、每请求多 query row、candidate source、ratio 1/2、topk lengths 与 indices 的一致性。
5. **分布式**：8 rank 各自本地 Q/sinks、相同逻辑 KV/indices、HCCL 只在 MLA 外；不需要在 kernel 内增加通信。
6. **模型数值**：同权重 TP1/TP8 五层模型、hidden/logits 对比、完整规格 §10.5 的 DSpark 与 1000 次 replay。
7. **回归**：TP1 H=64、空 cache、空有效行、不同 page size/table width、非连续 page stride、长 K 和极值输入。

## 6. 建议的接入顺序

1. 核对实际导入的 vLLM 源码树。旧容器 `/vllm-workspace/vllm-ascend` 已有 TP8 补丁；若新容器缺失，再应用/移植 `tp8_diffs/vllm_*.patch`，不要误改未被导入的宿主机副本。
2. 在 `vllm_ascend/ops/tilelang/` 增加薄绑定，保留 `packaged_attention` 的 schema；将 TileLang compute 注册为可选择后端，先不替换默认原生路径。
3. 增加 `length <= K`、page/head 正数、device/shape/contiguity 等边界检查，并为非法 index 定义明确策略。
4. 接入 `AscendTileLangJitKernel` warmup，建立图桶和 specialization 清单；使用持久 workspace。
5. 跑通真实 `qsmla` 的 ORI-only 与 ORI+CMP，再跑五层模型单层/单层多 request，最后进入 TP8 8 卡。
6. 在真实模型图捕获通过后，再进行同权重数值、1000 replay 和性能评测。

## 7. 结论分级

| 结论 | 等级 |
|---|---|
| 8 头本地 Q/O/sinks 与 TP8 分片数学正确 | **TRUSTED**，独立 CPU golden + C5 |
| ORI/CMP 主要量化 record 和显式前缀路径正确 | **TRUSTED for tested cases**，C1–C6 |
| vLLM torch schema 与补丁后 `qsmla` 基本调用兼容 | **PARTIAL**，函数级原型，简化 metadata wait |
| ACL Graph 可捕获静态 specialization | **PARTIAL**，单图原型，不是 vLLM 图桶/图池验证 |
| 可直接用于完整 vLLM TP8 模型 | **NOT_VERIFIED / 当前不建议**；旧容器 vLLM 导入树已有 TP8 补丁，但 TileLang 尚未接入该树的真实模型路径 |
| 性能达到或超过 DS41 | **UNKNOWN**，未做同口径 benchmark |
| 所有非法输入均安全 | **FAIL**，page/index/length 边界存在确定缺口 |

完整格式与逐条条例证据见 `mixed_quant_sparse_flash_mla_review_summary.md`。
