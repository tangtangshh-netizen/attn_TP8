# mixed_quant_sparse_flash_mla TP8 工作交接报告

> 日期：2026-12-11
>
> 交接状态：设计完成，尚未实施
>
> 目标：让 arch35 DS41 native 路径在 DeepSeek-V4.1-Flash TP8 下运行，每个 rank 使用 8 个本地 Q heads，并完成数值、AOT、ACL Graph 和 8 卡验收。

## 1. 先读这些材料

1. [TP8 软件规格书](file:///home/s00910136/tilelang_adapt/design_TP_doc/mixed_quant_sparse_flash_mla_TP8_软件规格书.md)。这是实施主文档，包含数据契约、逐符号回移表、AOT 矩阵、测试命令和验收标准。
2. [项目规格书](file:///home/s00910136/tilelang_adapt/项目规格书.md)。只用于理解 specialized decode 背景，不要把其中的 TP4 假设带入本任务。
3. [DS41 README](file:///home/s00910136/tilelang_adapt/ops-transformer/experimental/attention/mixed_quant_sparse_flash_mla_dsl/README.md)。用于理解实际发布包的 mode 1 ABI、固定 64-head 基线和 native 构建链。
4. [主线 arch35 DSL](file:///home/s00910136/tilelang_adapt/ops-transformer/attention/mixed_quant_sparse_flash_mla/op_dsl/arch35/mixed_quant_sparse_flash_mla.py)。这是小 head 回移参考，不是 vllm 当前直接加载的 DS41 包。

当前只新增和修改了 `design_TP_doc` 中的文档，没有修改算子或 vllm 源码，没有构建 wheel，也没有执行 NPU 测试。

## 2. 任务结论

目标模型有 64 个 Q heads。TP8 下，每个 rank 的输入输出必须是：

```text
q:       [T, 8, 512] BF16
sinks:   [8] FP32
output:  [T, 8, 512] BF16
```

每个 rank 使用相同的逻辑 KV、block table、sparse indices 和 lengths，只计算自己的连续 head 区间。MLA 内不增加 `tp_size`、`tp_rank`、`head_offset`，也不增加 HCCL。

需要完成两条修改线：

1. **DS41 包**：回移主线的小 head compute、metadata、FD 和 AOT 支持，发布匹配的 host wheel 和 native wheel。
2. **vllm-ascend**：metadata 使用 `n_local_heads`，共享 plan 按 head 数隔离，builder 内 head 数不可变，runtime 用 sidecar 校验 plan 和 Q。

只修改 vllm 参数无法完成任务。只放宽 DS41 host 校验也无法完成任务。

## 3. 已核实事实与未核实事项

### 3.1 已核实

- vllm-ascend 在 [packaged_attention.py](file:///home/s00910136/ds_opti_issue/vllm-ascend/vllm_ascend/ops/packaged_attention.py#L22-L28) 懒加载外部 `ops` 包。
- vllm 模型已经按 TP 创建本地 Q 和 sinks，见 [model.py](file:///home/s00910136/ds_opti_issue/vllm-ascend/vllm_ascend/models/deepseek_v41/model.py#L454-L489)。
- A5 metadata builder 当前硬编码 `num_heads_q=64`，见 [dsa_v41.py](file:///home/s00910136/ds_opti_issue/vllm-ascend/vllm_ascend/attention/dsa_v41.py#L1693-L1705)。
- 主线 arch35 DSL 已有 32 bucket，8 heads 使用 `tile_cube_m=32`、`tile_vec_m=16` 和非满 head 路径。
- DS41 README 所述发布基线固定 `N1=64`、`quant_mode=1`，默认 native 也固定 64 heads。
- 当前索引器在各 rank 复制，能产生一致的 sparse indices，见 [indexer.py](file:///home/s00910136/ds_opti_issue/vllm-ascend/vllm_ascend/models/deepseek_v41/indexer.py#L43-L48)。

### 3.2 尚未核实

当前环境没有实际 DS41 native 源码和安装包。以下路径均不存在：

- `/home/s00910136/tilelang_adapt/cannbot-arena-ds41`
- `/home/s00910136/ds_opti_issue/cannbot-arena-ds41`
- `/home/s00910136/tilelang_adapt/cannbot/net/native_package/run-build.sh`

当前 Python 环境也找不到 `ops`、`cann_ops_transformer`、`cannbotdsl` 和 `vllm_ascend`。

因此，不能把 README 直接等同于已安装产物。下一步必须取得以下信息：

- DS41 源码仓库、commit 和精确文件名。
- host wheel、native wheel、版本和 SHA256。
- 实际 metadata ABI 是 row-only 还是 FA/FD。
- 当前 profile JSON、native key 和构建环境。
- 安装包与源码 commit 的对应关系。

## 4. 不可改变的设计边界

- DS41 compute 和 metadata 保持 `quant_mode=1`。主线 `quant_mode=4` 只用于参考，不要统一编号。
- DS41 首版只公开新增 8-head 支持并保留 64-head 回归。不要顺带承诺 1 到 64 全支持。
- TP8 复用 32 bucket，不新设计 8 bucket，不把 8 heads padding 成 64。
- FD workspace 保留 64-head slot stride。不要同时做紧凑布局优化。
- 小 head 不直接打开主线 64-only local 和 pipe 地址优化。
- vllm 验收固定 `return_softmax_lse=False`。不要为 TP8 额外实现 LSE。
- 不修改 C++ `op_kernel/arch35`，不修改 arch22 或 arch92。
- 不复用 `project_start/mqsmla_tilelang`。该旧原型只支持 64 或 128 heads，并处理另一种 608-byte record。
- 不用 JIT fallback、eager-only 测试或扩大 output buffer 掩盖 AOT 和地址错误。

## 5. 执行顺序

### 第一步：定位实际 DS41 源码和产物

在能够运行原生 A5 路径的环境中执行规格书第 15.2 节的探针。不要先改代码。

检查点：

- 找到 compute 和 metadata 的实际源码。
- 找到匹配的 host wheel、native wheel 和 profile。
- 确认 metadata ABI 和当前固定 head 校验。
- 记录基线 commit、wheel hash、CANN 和 CANNBotDSL 版本。

如果只能找到 wheel，先取得对应源码。不要反编译，不要根据主线猜 DS41 实现。

### 第二步：建立失败基线

先增加最小测试，再修改实现：

- 经实际 vllm dispatcher 传入 `[T,8,512]` Q 和 `[8]` sinks。
- DS41 metadata 接收 `num_heads_q=8`。
- AOT require 模式请求 32 bucket。
- vllm builder 在 `G=64,P=8` 时应传 8，而当前代码传 64。

检查点：保存 host 拒绝、native miss 或 vllm 参数错误的原始日志。若实际安装包已经支持 8 heads，停止回移假设，转为验证现有能力并补齐规格书记录。

### 第三步：回移 DS41 compute 和 metadata

按规格书第 16 节逐符号建立 DS41 与主线的映射。最小范围包括：

- 输入、Q/O、sinks 形状。
- 32 bucket、launch flatten、动态编译签名和 cache key。
- AIV head 分配、正常输出、空行输出和 FD reduction。
- 通用地址模式和 AOT 导出。
- 实际 metadata ABI 的 head 校验。

如果使用 FA/FD ABI，固定的 two-AIV-per-FD planner 在 8 heads 时生成 `[0,4)` 和 `[4,8)`。通用 scheduler 可以产生更多分片，但必须无缝、无重叠地覆盖 `[0,8)`。普通和 selective FD 都要移除固定 `[0,32)` 和 `[32,64)`。`stage_partial` 会 staging 完整 16-lane tile，必须隔离未使用 lane，不能只修改最终 output。

如果使用 row-only ABI，确认分核只依赖 query row 后，保持 `(2*blocks,)` 格式，只修改 head 校验。builder 必须按实际 blocks 分配精确的 `2*blocks` 持久 plan buffer，fake/meta 使用同一 blocks 来源。不能保留 1024-word buffer 后依赖 `copy_` 隐式广播。row-only 没有 FD，只能完成基础 8-head 打通，完整任务仍需 FA/FD-capable 基线。不要换成主线 AICPU scheduler。

检查点：8-head SWA 和 CSA eager 通过独立 CPU golden，64-head 回归通过。

### 第四步：隔离 vllm plan 和 runtime 契约

修改 `dsa_v41.py` 和 `mixed_quant_attention.py`：

- A5 metadata 使用 `n_local_heads`。
- 共享 `plan_key` 加入 head 数。
- 首次 A5 build 记录 `_a5_num_heads`，后续 build 不允许改变。
- `AscendDSAV41Metadata` 增加 `a5_smla_num_heads`。
- `qsmla` 检查 sidecar、Q 和 sinks 的 head 数一致。
- compute 和 metadata 均保持 mode 1。

不要只修改 plan key。`_a5_smla_plans` 和 `_a5_smla_plan_lengths` 仍按 ratio 索引，交替 head 数会复用底层 buffer。首版通过 builder 内 head 不可变解决，而不是 redesign 所有字典。

检查点：两个 builder 使用不同 head 数时 plan buffer 隔离；同一 builder 交替 head 数时报错；相同 head 数和 visibility 仍能复用 plan。

### 第五步：发布 AOT 并验证 graph

从实际 DS41 默认 profile 复制结构，增加 32 bucket。不要虚构 profile schema。

覆盖无 CMP 的两种 length 结构、有 CMP 的四种 length 结构，以及实际 native key 中的 `has_ori`、`addr_mode`、`pa_fast` 和其他 ABI 字段。LSE 不属于本次发布要求。

发布 host wheel 和 native wheel 后，使用：

```bash
export CANNBOTDSL_NATIVE_BINARY_MODE=require
export CANNBOTDSL_NATIVE_BINARY_REPORT=1
```

检查报告存在 `installed_hit`，且没有 `backend_pipeline`。FULL replay 中 metadata producer 是 graph 节点，不要重跑 Python builder。

检查点：8-head eager、AOT、ACL Graph 均通过，且没有 64-head fallback。

### 第六步：执行 TP8 验收

按规格书第 10 节完成三层验证：

1. 独立 CPU golden。
2. 同一 DS41 的 64-head baseline 与八个 8-head 分片拼接比较。
3. TP8 模型与相同权重的 TP1 原生路径比较 hidden 或 logits。

新增 `tests/e2e/pull_request/eight_card/test_dsv41_mqsmla_tp8.py`。覆盖 SWA、压缩层、candidate source、DSpark target 和 draft。ACL Graph replay 1000 次，每轮改变 lengths、indices 和 positions，并毒化 padding，不能只重复同一输入。

## 6. 测试和数值规则

### 6.1 单算子

BF16 output 使用 DS41 现有 comparator：

- `rtol=0.0078125`，`atol=0.0001`。
- 合格率至少 99.5%。
- 最大相对误差小于 10。

空有效行 output 精确为 0。若另行发布 LSE，使用 `rtol=atol=1e-5`，空行 LSE 精确等于 sinks。`-inf` sinks 不应被“全部 finite”断言误杀，TND padding 按契约写 0。

FA/FD metadata 需要断言确实进入 FD，例如 `fdUsedVecNum` 非零且 split 数大于 1。长序列本身不能证明走了 FD。row-only 则检查 row 区间无缝、无重叠并覆盖 `[0,T)`，不要对它套用 M 轴或 FD 断言。FA/FD 重复生成和跨 rank 比较只覆盖有定义字段，row-only 可比较完整 `2*blocks`。

### 6.2 vllm 单元测试

```bash
cd /home/s00910136/ds_opti_issue/vllm-ascend
python3 -m pytest -q tests/ut/attention/test_dsa_v41_cp.py -k "a5"
python3 -m pytest -q \
  tests/ut/models/test_a5_async_plans.py \
  tests/ut/ops/test_packaged_attention.py
```

现有 fixture 使用小模型配置，不要全局把测试 head 数改成 8。新增独立 TP8 配置。

### 6.3 DS41 测试

```bash
cd /home/s00910136/tilelang_adapt/ops-transformer
python3 -m pytest -q -s \
  experimental/attention/mixed_quant_sparse_flash_mla_dsl/tests/test_mqsmla.py \
  --metadata-backend aicpu \
  --verify-metadata-backends \
  --device-id 0 \
  -k "tp8 or head_bucket"
```

Python 测试 planner 和实际 DS41 生产 planner 都必须支持动态 head range，不能只修改测试参考。旧 `.pt` 数据固定 64 heads，不能冒充 TP8 输入。

### 6.4 模型级

模型级比较使用规格书第 10.5 节的相对范数分位数，不直接套用单算子 BF16 百分比规则。数值失败不重试。基础设施失败最多重试一次，并保留首次日志。

## 7. 故障处理顺序

| 失败 | 先查 | 不要做 |
| --- | --- | --- |
| host 拒绝 8 heads | DS41 输入校验 | 不要改完校验就收尾 |
| native binary miss | profile、native key、wheel 一致性 | 不要打开 JIT fallback |
| 普通 FA 正确、FD 错误 | FD range、staging lane、Python planner | 不要只调数值公差 |
| eager 正确、AOT 错误 | 动态签名和可选 length 结构 | 不要改成 eager-only 验收 |
| 单卡正确、TP8 错误 | plan buffer、Q/sinks 分片、indices 一致性 | 不要在 MLA 内加通信 |
| capture 正确、replay 错误 | persistent buffer 和 graph producer | 不要重跑 Python builder |

## 8. 最终交付清单

完成后提交以下产物：

- DS41 compute、metadata 和测试的源码 diff。
- vllm-ascend metadata builder、runtime 和测试的源码 diff。
- TP8 profile JSON 和完整 native key 清单。
- host wheel、native wheel 及 SHA256。
- DS41 eager、AOT、FD 和 metadata backend 测试日志。
- vllm 单元测试、8 卡测试和 1000 次 replay 日志。
- native require 报告，证明 `installed_hit` 且没有 `backend_pipeline`。
- 性能原始数据，区分 metadata、FA、FD、HCCL 和 output projection。
- 未解决项及复现命令。

最终报告必须区分“已运行通过”和“静态设计”。不要用文档中的测试计划冒充实测结果。
