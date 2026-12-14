# MQSMLA TileLang 迁移 Review 与后续接入交接

- 交接日期：2026-12-15
- 目标：将 TP8 适配后的 `mixed_quant_sparse_flash_mla` 以 TileLang 接入 vLLM-Ascend DeepSeek-V4.1 Flash，完成功能完备的端到端 TP8 验证
- 当前阶段：**单算子正确性和函数级接入原型已验证；尚未接入真实模型，不能宣布端到端 TP8 完成**
- 本目录用途：保存 review 基线、原始条例结果、实测日志、参考 golden、TP8 补丁和后续待办。它不是新的算子开发目录

## 1. 新会话先读什么

按顺序阅读：

1. 本文件。
2. `vllm_integration_review.md`：接入结论、P0/P1 问题、实测边界。
3. `mixed_quant_sparse_flash_mla_review_summary.md`：42 个文件—条例项及 Ruff 结果。
4. `TP8_ADAPT_HANDOFF.md` 与 `TP8_NEW_ENV_QUICKSTART.md`：原 DS41/TP8 环境、AOT、8 卡和模型冒烟方法。
5. 正式设计与源码：
   - `../mixed_quant_sparse_flash_mla/design.md`
   - `../mixed_quant_sparse_flash_mla/mixed_quant_sparse_flash_mla.py`
   - `../mixed_quant_sparse_flash_mla/test_mixed_quant_sparse_flash_mla.py`

`source_snapshot/` 是本次 review 的只读基线。后续修复应修改 `../mixed_quant_sparse_flash_mla/` 下的正式文件，不要只改快照。

## 2. 归档清单

| 路径 | 内容 |
|---|---|
| `vllm_integration_review.md` | vLLM/TP8 接入专项报告，含 2026-12-15 源码树路径勘误 |
| `mixed_quant_sparse_flash_mla_review_summary.md` | 完整格式与条例报告；原始 assembler 计数含 3 份重复 YAML，去重口径见报告头部 |
| `code_summary.md` | 两阶段 kernel、host 包装、缓存和测试结构概要 |
| `clause_yaml/` | 46 份原始 YAML：42 个唯一文件—条例项 + G01 三份重复 + 1 份 format |
| `review_probes/` | vLLM dispatcher、`qsmla`、ACL Graph、动态 T、padding 原型 |
| `*.log` | 上述原型在旧容器中的真实输出 |
| `validation_evidence/` | 8 项 pytest 证据、ST 规格、补充 C6/H64/原生 A/B 结果 |
| `reference_tests/` | DS41 `mqsmla_golden.py` 与 `test_constants.py`，用于恢复 CPU oracle |
| `tp8_diffs/` | 原 TP8 适配 patch，包括 vLLM 两个文件和 DS41 包修改 |
| `tp8_patch_manifest/` | 已验证的 vLLM patched 文件及 TP8 head isolation UT 副本 |
| `TP8_ADAPT_HANDOFF.md` | 原 AscendC/DS41 TP8 适配交接 |
| `TP8_NEW_ENV_QUICKSTART.md` | 新容器恢复 DS41、AOT、HCCL、五层模型冒烟的详细指南 |
| `environment_baseline.txt` | 旧容器 Python/Torch/TileLang/vLLM/NPU 版本和实际导入路径 |
| `SHA256SUMS` | 归档完整性校验 |

## 3. 已验证事实与证据边界

### 3.1 可以直接复用的结论

- TP8 本地 Q/O 为 `[T,8,512]`、sinks 为 `[8]`，不做 64-head padding，不在算子内做 HCCL/all-gather。
- ORI record 为 544 bytes：前 512 bytes E4M3，后 32 bytes / 16 个 BF16 group32 scale。
- CMP record 为 320 bytes：前 256 bytes packed E2M1，后 64 bytes / 32 个 BF16 group16 scale；偶元素在低 nibble。
- 有效 token 是显式 sparse indices 的前 `topk_length` 项；不能套用其他 MLA 示例的 sliding-window/ratio 二次过滤。
- online softmax：sink 初始化 max、sum 初值 1、128-token tile max 与 0 比较、FP32 分母、BF16 probability 做 PV、空行输出零且 LSE=sink。
- C1–C5、WIDTH130、INVALID、STATE 共 8 项 pytest 已通过。
- C5 的同一全局 64-head Q/sinks 连续 8 分片及拼接结果均为 100%，LSE 最大误差 `4.77e-7`。
- C6（K=160、page size 128）100%，最大绝对差 0；TileLang H=64 补充用例 100%。
- 原生 DS41 C2 A/B 与 TileLang bit-equal；C3 对应 `fdUsedVecNum=44`，TileLang vs 原生 pass 99.9565%，最大差 `4.88e-4`。
- vLLM torch dispatcher 原型通过；patched `qsmla` 函数级原型通过。
- 静态 shape、手动 warmup 后单次 ACL Graph capture/replay 通过；动态 T=1→2 和 graph-style padding 行原型通过。

### 3.2 不能据此宣称的内容

- 没有在真实 DeepSeek-V4.1 Flash 模型中调用 TileLang 后端。
- 没有跑通真实 DeviceMetadataExecutor、完整 target/draft、DSpark candidate/ratio 矩阵。
- 没有做 8 rank TileLang/vLLM TP8 端到端、同权重 TP1/TP8 模型数值对比或 1000 次 replay。
- 没有覆盖 vLLM 全部图桶、图池、多 request、真实异步 metadata 和长时间稳定性。
- 没有性能 benchmark；单次 T=1 event 0.284 ms 不能作为生产时延或加速比。
- 没有验证所有非法输入安全，也没有证明大 shape 下 int32/UB 容量无风险。

### 3.3 源码树路径勘误，新容器务必先看

旧会话检查过两棵不同的 vLLM 源码树：

| 路径 | 状态 |
|---|---|
| `/home/s00910136/ds_opti_issue/vllm-ascend`，commit `00e8ae870d83364c464ec18fcf588a8a510d5216` | 2026-12-15 检查时仍为 `num_heads_q=64`，无 `a5_smla_num_heads` |
| `/vllm-workspace/vllm-ascend`，commit `dddc866d406c9a8114cc0fe850c7ef42046e9805` | 旧容器实际导入路径；工作区已有 TP8 修改，`dsa_v41.py:1693` 为 `num_heads_q=n_local_heads`，与 `tp8_patch_manifest/dsa_v41.py` 一致 |

**不要重复给旧容器的 `/vllm-workspace` 打补丁，也不要把宿主机 `ds_opti_issue` 的状态当成实际运行路径。** 新容器中先执行：

```bash
python3 - <<'PY'
import vllm_ascend, inspect
from vllm_ascend.attention import dsa_v41
from vllm_ascend.models.deepseek_v41 import mixed_quant_attention as mqa
print("vllm_ascend:", vllm_ascend.__file__)
print("dsa_v41:", dsa_v41.__file__)
print("qsmla:", mqa.__file__)
src = inspect.getsource(dsa_v41)
print("n_local_heads plan:", "num_heads_q=n_local_heads" in src)
print("head sidecar:", "a5_smla_num_heads" in src)
print("runtime head check:", "expected_heads" in inspect.getsource(mqa.qsmla))
PY
```

若实际导入树缺少这些修改，先检查 git 状态和版本，再决定 `git apply --check tp8_diffs/vllm_dsa_v41.patch tp8_diffs/vllm_mixed_quant_attention.patch`。跨 commit 时按 patch 语义手工移植，不要直接覆盖整文件。

## 4. 新容器恢复与 smoke

以下假设工作区仍挂载在 `/home/s00910136/tilelang_adapt`。若路径变化，先全局检查脚本中的硬编码路径。

### T00：确认环境与实际导入路径

- [ ] 记录容器名、镜像 ID、CANN、Python、torch/torch_npu、TileLang、vLLM/vllm-ascend 版本和 commit。
- [ ] 确认至少 1 张健康 NPU；8 卡测试需 8 卡尽量独占。
- [ ] `TILELANG_DEFAULT_TARGET=ascend` 只在测试/启动环境设置，不写回算子源码。
- [ ] 以 `vllm_ascend.__file__` 和 worker 实际导入模块为准，不只检查宿主机副本。
- [ ] 若运行原生 DS41 A/B，按 `TP8_NEW_ENV_QUICKSTART.md` 恢复 `ops` 包和 AOT；TileLang 主路径不依赖该 AOT，但 golden/原生对照依赖测试源码。

参考旧环境：Python 3.12.13、torch 2.13.0+cpu、torch_npu 2.13.0.post1、TileLang 0.1.15、vLLM 0.34.0、CANN 9.3.0.P253、Ascend950PR_957c。版本不同需重新验证，不要求机械降级。

### T01：恢复 CPU golden 路径并跑现有 8 项

现有测试中的 `GOLDEN_DIR` 指向原 `ops-transformer` 实验目录。若新容器保留该目录，直接运行：

```bash
docker exec -u root \
  -e ASCEND_RT_VISIBLE_DEVICES=0 \
  -e TILELANG_DEFAULT_TARGET=ascend \
  -e PYTHONDONTWRITEBYTECODE=1 \
  <CONTAINER> bash -lc '
    cd /home/s00910136/tilelang_adapt/cannbot_gen_workdir/mixed_quant_sparse_flash_mla
    python3 -m pytest -q -p no:cacheprovider test_mixed_quant_sparse_flash_mla.py
  '
```

若原目录不存在，使用 `review_doc/reference_tests/` 恢复 `mqsmla_golden.py` 和 `test_constants.py`，并把正式测试的 `GOLDEN_DIR` 改为可配置路径。不要修改 golden 的数学来让测试通过。

验收：8 passed、0 skipped；保存新日志和环境信息。若失败，先比较 TileLang/CANN 版本和首个错误，不要直接放宽阈值。

### T02：运行归档接入原型

原型位于 `review_doc/review_probes/`，其中部分脚本通过正式测试模块构造输入。按依赖顺序运行：

1. `vllm_dispatch_probe.py`
2. `qsmla_probe.py`
3. `graph_probe.py`
4. `dynamic_shape_probe.py`
5. `padding_probe.py`

注意：`qsmla_probe.py` 显式加载 `TP_adapt_outdir/patched/vllm_ascend/mixed_quant_attention.py`，并跳过真实 `wait_for_device_metadata`。它不是完整模型验证。新容器若没有相同 `/home/s00910136/...` 路径，先修正脚本中的 ROOT/PATCHED/vllm-ascend 路径。

验收：各脚本打印 PASS 且退出码 0；graph 只证明静态单图原型，不替代 T06。

## 5. 完整待办事项

状态标记：`[ ]` 未完成；`[x]` 仅表示本交接前已有证据的事项，新容器仍需按 T01/T02 复核环境。

### A. 功能正确性与边界，优先于模型扩展

#### A01 `topk_length > index_width` 的语义统一，P0

- [ ] 在 `mixed_quant_sparse_flash_mla_tilelang` Host 边界明确拒绝负长度和 `length > K`，或让 gather/attention 共用 `effective_length=min(max(length,0),K)`。
- [ ] 推荐与 CPU golden/DS41 对齐，采用拒绝策略；ORI/CMP 都处理。
- [ ] 增加 `length=K+1`、`length<0`、`K` 非 128 整除且 `length=K` 的负向/边界测试。
- [ ] 验证错误在任何 NPU launch 前发生，不被异步 device error 掩盖。

完成标准：非法长度有明确异常；合法非整除宽度结果不变；现有 8 项不回退。来源：G05/MQ-03 FAIL，G01/R2 相关。

#### A02 page/head 正数、index/table/physical 范围保护，P0/P1

- [ ] 校验 `page_size > 0`、`heads > 0`，消除 `logical // page_size`、`pid // heads` 的零除数路径。
- [ ] 明确 `logical index` 的合法上界：batch 内 KV token 数或 block table 可映射范围，不能只用 table width 替代真实 seq_lens，除非上层保证。
- [ ] 在 table/KV load 前验证 `0 <= logical`、`logical_page < table_width`、`0 <= physical < num_pages`。
- [ ] 选择实现位置：Host 同步校验、vLLM 边界证明，或 kernel 内受保护检查。若在 kernel 内，必须先检查再发起任何越界 load，不能 load 后 mask。
- [ ] 增加非法 `-1`、超界 logical、坏 physical page、零 page size、零 heads 的测试。
- [ ] 若选择“调用方保证”，在公开 docstring 和 vLLM adapter 中明确前置条件，并在真实 vLLM 输入生成侧证明该保证。

完成标准：非法输入返回可诊断错误或有定义的安全行为，不触发 NPU 越界；正常性能路径不引入不必要的全量 Host-to-device 同步。来源：G01/R1/R2、G11/PREC-2、G15/1.1 FAIL。

#### A03 device/dtype/shape/contiguity/cu 契约，P1

- [ ] 检查所有 tensor 在同一 NPU、支持的 dtype、必要 contiguous/stride、rank 和第一维 rows 一致。
- [ ] 明确 length 接受 `[T,1]` 还是可带额外 plan rows；与 vLLM 实际切片保持一致。
- [ ] 校验 `cu_seqlens_q` 的单调性、首项/末项和物理 T/graph padding 的关系；若允许末项小于 T，明确 padding row 的 batch 映射规则。
- [ ] 保留当前“零长度 padding row 写零”的行为并加入长期 pytest，不只放在临时原型。
- [ ] 确认 `seqused_q/ori_kv/cmp_kv` 仍只校验、不参与设备计算，与 DS41 一致。

完成标准：vLLM 真实传参无需隐式 reshape；错误 shape 在边界明确失败；graph padding 语义有测试。

#### A04 online-softmax 标量 lowering 审查/压力测试，P1

- [ ] 保存并检查当前 TileLang 生成的 AscendC/IR，确认 `m_state/l_state/alpha/tile_max/tile_sum` 由单一控制线程更新或有正确 uniform/同步语义。
- [ ] 若不能证明，改成单 lane 持有状态并显式同步，或按实际 API 重写阶段边界。
- [ ] 增加多 T、多 H、不同 sink、多轮重复、不同 lengths 的压力回归；比较重复运行的逐值稳定性。

完成标准：有生成代码证据或正确同步实现，且压力测试无竞争/NaN/漂移。不能只凭现有随机用例 PASS 关闭。来源：G02/R6 SUSPICIOUS。

#### A05 极端分值、NaN/Inf 和分母下溢，P1

- [ ] 明确 `+inf/-inf/NaN sink` 和极端有限 Q/K score 的公开语义。
- [ ] 构造极端有限负分、全 `-inf` 非空 tile、`+inf`、NaN 输入，与 DS41/golden 对拍。
- [ ] 采集真实模型 Q/K/sink 范围，评估 `l_state` 下溢为 0 的可达性。
- [ ] 若增加 denominator=0 保护或备用 max 路径，先更新独立 golden 和验收规则，不能只为通过测试改变数学。

完成标准：接口特殊值有定义，无未预期 NaN；若 DS41 本身有同样行为，记录为兼容边界而非擅自“修复”。来源：G12/PREC-4 SUSPICIOUS。

#### A06 量化极值和反量化独立对拍，P1

- [ ] 增加 ORI group32/CMP group16 的全零、极值 scale、最小/最大 finite code、异常码点、packed 奇偶 nibble 测试。
- [ ] 对 gather/dequant workspace 或独立 debug 输出逐 token 与 `dequant_group` 对拍，而不只比较最终 attention。
- [ ] 覆盖非 128 整除 K、尾 block 和 scale 舍入。

完成标准：量化转换本身有独立证据；最终 output 合格率不能替代该测试。来源：G08/MQ-06 SUSPICIOUS。

### B. vLLM 接线、图捕获和显存

#### B01 确认/修正实际 vLLM TP8 源码树，P0 前置

- [ ] 按 §3.3 检查实际导入路径。
- [ ] 若缺少 TP8 修改，应用或移植两个 vLLM patch。
- [ ] 运行 `tp8_patch_manifest/test_a5_tp8_head_isolation.py`，并验证 metadata plan key 含 H、builder 使用本地 heads、runtime sidecar 一致。
- [ ] 在真实启动日志中打印一次 `num_heads_q`、`a5_smla_num_heads`、`qsmla` 模块路径和 compute backend，随后可降级为 debug。

完成标准：TP8 下 Q/sinks/metadata/plan 全部为同一本地 H=8；TP1 H=64 不回归。

#### B02 增加正式 TileLang-vLLM adapter，P0

- [ ] 在实际 vLLM 源码树的 `vllm_ascend/ops/tilelang/` 或明确的 backend registry 中增加薄绑定。
- [ ] 保留 `packaged_attention` 的 torch schema、输出分配和返回 `(out,lse)` 顺序；先作为可选后端，不替换默认原生路径。
- [ ] 确认 `qsmla` 传入的 q、ori/cmp kv、indices、lengths、block tables、cu、sinks、metadata、scale 与 adapter 参数一一对应。
- [ ] 明确 `return_softmax_lse` 在真实模型中的需求；当前主模型路径通常传 false，但不能假设所有调用都不需要 LSE。
- [ ] 核对 eager stream/event lifetime workaround 对 TileLang 是否必要；不要删除原生 DS41 所需逻辑而影响回退。

完成标准：通过配置/环境变量选择 TileLang 与原生后端；同一输入可相邻 A/B；原生回退仍可用。

#### B03 接入 warmup 和 specialization 注册，P0

- [ ] 将 gather/attention 纳入 `AscendTileLangJitKernel` 或当前 vLLM 版本等价的 warmup registry。
- [ ] 列出 cache key：T/图桶、H、K_o/K_c、index width、padded width、page size、B/table width、has_cmp、D、quant mode、scale 及其他编译期值。
- [ ] 在每个 graph capture 前预热对应 specialization；覆盖 target/draft、SWA-only、SWA+CMP、ratio 1/2、空行和 padding。
- [ ] 禁止图内首次 JIT；检查 capture 日志中无编译、无动态加载、无意外 host allocation。
- [ ] 对 vLLM 动态 shape 机制确认哪些维度需要静态桶，避免 T=1→2 时漏预热。

完成标准：所有实际图桶 capture 成功；新 shape 未预热时给出明确错误而不是图内编译；预热清单来自模型真实配置和 trace。

#### B04 持久 workspace 和输出/LSE 分配优化，P1

- [ ] 将每次 `torch.empty` 的大 KV workspace 改为 per-device/per-graph-bucket 持久 buffer 或 vLLM 管理的 workspace。
- [ ] 让 attention 直接写调用方 `out`，消除“JIT 分配 out → copy_ 到 vLLM out”的双分配和 D2D copy。
- [ ] 在 LSE=false specialization 中移除 LSE 分配和计算，或证明保留成本可接受并记录。
- [ ] 以最大 T=384、K_o=128、K_c=512 核算约 240 MiB workspace，并测量实际峰值、对齐、图池和多 rank 每进程显存。

完成标准：eager/graph 均无每请求大 workspace 分配；输出地址稳定；数值不回退；最大 shape 显存可接受。

#### B05 大 batch 的 `cu_seqlens_q` UB 容量，P1

- [ ] 给出 B、T、K、pages、table width 的公开/模型实际上界。
- [ ] 当前 gather 将 `[B+1]` int32 `cu_seqlens_q` 整份放入 UB；核实大 B 时容量和 copy 行为。
- [ ] 若上界不足，改为按 row 二分/分块读取或只加载所需 batch 段。

完成标准：最大真实 B 编译运行通过，UB 报告无溢出；大 batch 不导致整份 cu 拷贝成为瓶颈。来源：G12/TIL-2 SUSPICIOUS。

### C. 真实 vLLM 功能与模型验证

#### C01 真实 `qsmla` 和 DeviceMetadataExecutor，P0

- [ ] 不替换 `wait_for_device_metadata`，运行真实 metadata 生产/等待。
- [ ] 覆盖 ORI causal/noncausal、replay visible lengths、CMP `compressed_lengths`、plan ratio 0/1/2。
- [ ] 校验 metadata 与当前 layer、rank、request、graph bucket 对应，不复用错误 plan。
- [ ] 对比 TileLang 与原生 DS41 的 out/LSE，并保留 require AOT 参照（若使用原生对照）。

完成标准：真实 `qsmla` 多条路径通过，无简化 metadata 替身；日志能证明执行的是 TileLang gather/attention。

#### C02 五层模型最小前向，P0

- [ ] 按 `TP8_NEW_ENV_QUICKSTART.md` 准备本地 config、dummy 权重和离线环境。
- [ ] 先跑 TP1 五层模型，再跑 TP8 五层模型；每层确认实际进入 TileLang 后端。
- [ ] 覆盖 prefill、decode、多 request、空 cache/短序列和至少一个 ORI+CMP 路径。
- [ ] 保存启动命令、模型配置、权重/seed、输入、日志、输出和退出码。

完成标准：模型完成前向且无 device error；输出形状符合模型要求；与原生后端同输入的层输出/logits 在既定容差内。仅“进程未退出”不算数值通过。

#### C03 DSpark target/draft 与候选展开，P0/P1

- [ ] 覆盖每请求多 query row、candidate source、draft/target、verify 回退和 ratio 1/2。
- [ ] 核对 ORI window indices 与 compressed lengths 在 candidate/padding 行的对应关系。
- [ ] 覆盖 topk length 小于 K、等于 K、0 和非 128 整除宽度。
- [ ] 覆盖 graph padding 后 `cu_seqlens_q` 被扩展/不被扩展的两种真实形态。

完成标准：DSpark 各模式均有明确 case 和数值对照；无 row→batch 错位、padding 行污染有效 request。

#### C04 8 卡 TP8 与同权重数值，P0

- [ ] 确认 8 卡健康、独占和 HCCL 端口可用；沿用原 TP8 harness 的排错经验。
- [ ] 每 rank 检查本地 H=8、sinks/head 分片连续且一致，KV/indices/block table 按 rank 正确分片或复制。
- [ ] 跑多 rank 算子级 TP8，再跑五层模型 TP8。
- [ ] 用同权重、同输入比较 TP1 H=64 与 TP8 拼接结果，再比较模型 hidden/logits；记录分层误差，而非只看最终文本。
- [ ] 保留 TP8 HCCL 与模型日志，区分通信失败、metadata 失败和 TileLang kernel 失败。

完成标准：8 rank 全部完成且数值满足规格/模型容差；无 rank 超时、HCCL 端口冲突或 device error。C5 的单卡分片不能替代本项。

#### C05 ACL Graph 全量/replay 稳定性，P1

- [ ] 在 vLLM 图模式下完成 capture，而非只跑独立 `torch.npu.graph` 原型。
- [ ] 覆盖所有启用图桶、内存池、输入地址更新、多 request 和 padding。
- [ ] 按规格执行 1000 次 replay，并周期性更新真实 indices/lengths（若场景需要）。
- [ ] 比较 replay 与 eager/原生输出，检查显存漂移、图池增长和偶发 device error。

完成标准：目标图桶 capture 成功，1000 次 replay 无失败/漂移/泄漏；保存计数和误差日志。

#### C06 更广泛回归，P1/P2

- [ ] TP1 H=64、H 非 8 的合法配置（若产品要求）。
- [ ] 不同 page size（至少 64/128）、table width、非连续 page stride、长 K、长 T、多 batch。
- [ ] 非连续 Q/O、不同有效 seqlen 和空 batch（若公开 schema 允许）。
- [ ] ORI-only、ORI+CMP、无有效 token、全空 row、全 `-inf` sink。
- [ ] 记录不支持的配置并在 adapter 边界拒绝，不静默退化到错误路径。

### D. 代码质量、文档和性能

#### D01 Ruff 与格式化，P2，但合入前必做

- [ ] 处理 9 个 Ruff 问题：I001、SIM117、C408、F841、RUF100 等；以新环境实际 Ruff 输出为准。
- [ ] 对 `mixed_quant_sparse_flash_mla.py` 和测试执行项目要求的 Ruff format/check。
- [ ] 格式化后重跑全部数值测试，防止自动修改改变语义。
- [ ] 测试 `MQSMLA_TEST_CASES` 的未知值异常不要回显超长/敏感外部字符串；可改为白名单和允许值列表。来源：G16/2.1。

#### D02 修正 design.md 与实现不一致，P2

- [ ] §5.1 的 B/S1/S2 等参数标成结构化 case 表，或改成可直接运行的 `make_inputs` 完整调用；当前简写不能直接执行。
- [ ] 修正“length=0 跳过所有 side/tile、无效 token 不读取 KV”的描述。实现会按 padded index width 进入固定 tile，并执行 workspace copy；数学 mask 与实际数据搬运要分开写。
- [ ] 更新 workspace、输出 copy、LSE=false 行为和后续持久 buffer 的设计。
- [ ] 若 A01/A02 改变语义，同步更新公开输入约束和测试矩阵。

#### D03 整数位宽与 GM offset 证据，P1/P2

- [ ] 给出 T/H/K/B/P/page_size/row_bytes 的公开最大值和模型实际上界。
- [ ] 检查 pid、rows*padded_width、base+start+t、physical*page_size*544 等表达式 lowering 后的 int32/int64 类型。
- [ ] 必要时在 page/byte 乘法前显式扩宽，并构造大 table/大 KV pool 的可行地址测试。

完成标准：有 IR/类型证据证明最大支持形状不溢出，或代码已修复并验证。来源：G01/R3、G03/R8 SUSPICIOUS。

#### D04 性能分析与优化，P2，功能打通后执行

- [ ] 采集真实模型 shape 的 kernel 时间、HBM/UB 流量、cube/vector 利用率和 launch 开销。
- [ ] 与原生 DS41 同 shape、同输入、同设备做预热、多轮、相邻交替 A/B；记录 FD 开关和 metadata 差异。
- [ ] 评估 K tile 在 QK/PV 间常驻、跨 8 head 共享 K/V、批量 copy、减少 128 次固定循环和 launch 数。
- [ ] 任何 tiling/UB 改动重新计算容量并重跑 C1–C6、A04/A05/A06。
- [ ] 不在没有 profiling 时宣称某个 SUSPICIOUS 性能项是确定瓶颈，也不报告无口径的加速比。

### E. 交付与最终验收

#### E01 更新验证证据

- [ ] 每次修复记录 commit/diff、源码 SHA256、环境、命令、退出码、pass rate、max abs、LSE、显存和图模式。
- [ ] 将新证据追加到 `validation_evidence/` 或新的 review 轮次目录，保留失败日志。
- [ ] 关闭每个 review 条例时链接修复行号和测试 nodeid；不要只写“已确认”。

#### E02 最终 DoD

- [ ] A/B/C 中列为 P0 的事项全部完成，P1 有明确完成或经用户批准的限制说明。
- [ ] 8 项现有测试 + 新增边界/回归测试通过，ST 覆盖规格更新且校验通过。
- [ ] 真实 vLLM `qsmla`、五层模型、DSpark 目标路径、8 卡 TP8、图 capture/replay 均有实测证据。
- [ ] 同权重 TP1/TP8 模型数值满足约定，1000 replay 完成。
- [ ] Ruff/format 干净，设计文档与实现一致。
- [ ] 明确性能结果、已知限制、未覆盖硬件/版本和回退方法。

## 6. 建议执行顺序与检查点

1. **环境恢复**：T00/T01/T02，确认新容器可复现基线。
2. **正确性补丁**：A01→A02→A03；每步跑 C1/C2/C4 和新增负向测试。
3. **稳定性核查**：A04/A05/A06，避免把未知竞争或特殊值带入模型。
4. **真实接线**：B01/B02，随后 C01 真实 metadata。
5. **图与显存**：B03/B04/B05、C02/C03/C05。
6. **分布式模型**：C04，最后同权重 TP1/TP8 和完整模型数值。
7. **清理与性能**：D01/D02/D03，功能稳定后 D04。

每个检查点单独保存结果。不要同时修改边界语义、warmup、workspace 和 tiling 后只跑一次模型；出现问题时无法定位是哪一层变化导致。

## 7. 新容器常用路径与命令占位

```bash
export CONTAINER=<NEW_CONTAINER>
export WORK=/home/s00910136/tilelang_adapt
export OP=$WORK/cannbot_gen_workdir/mixed_quant_sparse_flash_mla
export REVIEW=$WORK/cannbot_gen_workdir/review_doc

# 归档完整性（在宿主机或挂载了 WORK 的容器中）
cd "$REVIEW" && sha256sum -c SHA256SUMS

# NPU 健康与实际 vLLM 导入路径
docker exec -u root "$CONTAINER" bash -lc 'npu-smi info; python3 -c "import vllm_ascend; print(vllm_ascend.__file__)"'
```

旧容器名为 `shh_tilelang_adapt`。旧会话中非交互执行使用：

```bash
docker exec -u root -e ASCEND_RT_VISIBLE_DEVICES=0 \
  -e TILELANG_DEFAULT_TARGET=ascend "$CONTAINER" bash -lc '<command>'
```

当前工具环境下 `docker exec -it` 会因非 TTY 报 `the input device is not a TTY`。新环境若有交互终端可按用户要求进入；自动化仍建议非交互 `bash -lc`。

## 8. 不要重复踩的坑

- 不要把 `/tmp` 当作跨容器/跨重启存储；本交接已将关键 YAML、日志和脚本复制到工作区。
- 不要修改未被 Python 导入的 vLLM 源码副本；先打印实际 `__file__`。
- 不要把 TP8 数学分片通过等同于 HCCL/8 rank 验证。
- 不要把手动 warmup 后单图 capture 通过等同于 vLLM 全图桶就绪。
- 不要用 `torch.zeros` 的 host 初始化掩盖 gather padding 问题；当前实现已由 gather 写零，后续改动需保持。
- 不要在 `length > K` 时让 attention 读取未 gather 的零 workspace 列。
- 不要为了通过极值测试单独修改 kernel 数学而不更新 golden。
- 不要在模型启动失败时先改 CLI 参数；先确认 vllm/vllm-ascend 实际版本、导入路径和二进制扩展是否匹配。
- 不要清理或重建他人正在使用的 NPU 进程、构建锁或原生 AOT 产物。
- 不要在未做同口径 benchmark 时宣称 TileLang 比 DS41 快。

## 9. 仍需用户/环境提供的信息

若新容器与旧环境不同，以下信息会影响实现，不应由新会话自行猜测：

1. 实际 vLLM/vllm-ascend 版本、commit 和模型启动配置。
2. DeepSeek-V4.1 Flash 的层数、head 数、TP 配置、DSpark candidate/ratio 和真实 T/K 图桶范围。
3. 目标是先做五层 dummy 权重冒烟，还是已有真实量化权重与精度基线。
4. 8 卡是否独占、HCCL 网络/端口限制和可用模型存储路径。
5. 是否要求保留完整 DS41 dense/mask/window/ratio 能力。当前 TileLang 只实现已验证的显式 ORI/CMP sparse 路径，未知 kwargs 会拒绝。
6. 是否有明确性能目标；没有目标时先完成功能正确性和端到端验收。
