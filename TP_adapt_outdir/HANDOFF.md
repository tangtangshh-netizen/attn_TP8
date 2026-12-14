# TP8 `mixed_quant_sparse_flash_mla` 适配 — 交接报告

> 本文档面向接手本任务的工程师。所有结论均基于容器内真实 NPU 实测，日志可复现。
> 最后更新：2026-12-13

## 0. 当前状态摘要（先看这里）

| 验证层 | 状态 | 证据 |
|---|---|---|
| 单算子 64 头回归 + 8 头等价（含 FD）+ ACL Graph | **PASS** | `logs/p3_native_require_after_aot.log` |
| AOT 重建 72 变体 + require 模式命中 | **PASS / 阻塞已解除** | `logs/aot_build_mqsmla.log`、`logs/p3_native_require_after_aot.log` |
| 8 卡 HCCL 连通性（all_reduce/all_gather） | **PASS** | `logs/p4_hccl_8rank_retry.log` |
| 8 rank 分布式算子级 TP8（3 用例，含 FD） | **PASS 3/3** | `logs/p4_tp8_distributed_8card.log` |
| 五层 DS41 模型最小前向冒烟 TP1 / TP8 | **PASS（BF16 dummy，eager）** | `logs/model_smoke/tp1_bf16.log`、`tp8_bf16.log`、`tp8_heads.log` |
| 算子性能：官方 64 头 vs TP8 8 头 | **TP8 快约 7–11%**（稳态 op kernel；非端到端） | `profiles/perf/PERF_COMPARISON.md`、`perf_final.json` |
| 规格书 §10.5 同权重数值 e2e + DSpark + 1000 replay | **未完成**（缺 Ascend 测试实现，非硬件阻塞） | 见 §5.3 第 3 项 |

- **硬件现状（2026-12-13 实测）**：8 张 NPU 全部 `OK`，含 NPU5；早期"卡 5 损坏、8 卡不可用"的结论已作废。
- **模型冒烟的边界**：只证明 vLLM/vllm-ascend 能加载并完成前向、TP8 八 rank 均使用 8 个本地 Q 头；因 dummy 权重逐 rank 独立初始化，**不能**作为 TP1/TP8 数值等价证据。
- **仍待查**：FP8 dummy 权重在 `_wo_a_bmm` 的 `npu_transpose_quant_batchmatmul` 报 `IndexError`（详见 §5.3 第 4 项）；本次模型冒烟用 BF16 绕开。

---

## 1. 项目背景

DeepSeek-V4.1-Flash MLA（DS41）算子 `mixed_quant_sparse_flash_mla`（简称 `mqsmla`）在主线 arch35 DSL 中已支持**小头 / `head_bucket=32`**，但部署在本环境的 DS41 fork 只编译/发布了 **64 头**变体（`N1=64`）。TP8（张量并行 8 路）场景下每个 rank 只计算 **8 个本地 Q 头**（G=64, P=8, H=8），因此需要把主线的小头能力**回移**到部署版 DS41，使 8 头被接受且结果正确，同时保持 DS41 的 `quant_mode=1` ABI 与固定 64 头 FD workspace 步长不变。

规格书：`design_TP_doc/mixed_quant_sparse_flash_mla_TP8_软件规格书.md`（§7 支持头矩阵、§16 FD/AIV 布局）。

只读参考（不得修改）：
`ops-transformer/attention/mixed_quant_sparse_flash_mla/op_dsl/arch35/mixed_quant_sparse_flash_mla.py`。

---

## 2. 依赖文件与仓库

### 2.1 交付根目录
`/home/s00910136/tilelang_adapt/TP_adapt_outdir/`

| 子目录 | 内容 |
|---|---|
| `report/` | 适配报告 `TP8_adaptation_report.md`、Bug3/4 修复摘要 |
| `patched/ops_pkg/` | 打过补丁的源码（compute + metadata）+ `CHANGELOG.md` |
| `diffs/` | 每个源码变更相对 baseline 的 unified diff |
| `baseline/` | baseline 源码与发货版 `_native`（仅作对照，勿改） |
| `profiles/` | `native_keys_tp8.md`、`tp8_mqsmla_profile.proposed.json` |
| `tests/` | 部署/验证/AOT 构建脚本与测试 harness |
| `logs/` | 全部 NPU 实测日志 + 环境信息 |

### 2.2 关键文件
- 补丁源码（host 拷贝，权威源）：
  - [mixed_quant_sparse_flash_mla.py](file:///home/s00910136/tilelang_adapt/TP_adapt_outdir/patched/ops_pkg/mixed_quant_sparse_flash_mla.py)（compute）
  - [mixed_quant_sparse_flash_mla_metadata.py](file:///home/s00910136/tilelang_adapt/TP_adapt_outdir/patched/ops_pkg/mixed_quant_sparse_flash_mla_metadata.py)（metadata）
  - [patched/experimental/metadata_python.py](file:///home/s00910136/tilelang_adapt/TP_adapt_outdir/patched/experimental/metadata_python.py)（**测试/参考侧**：主线 Python 元数据构造器的 FD head-range 动态化，与部署版 metadata 对齐，使 8 头 golden 正确；详见 §5.1）
- 部署脚本：[deploy_ds41.sh](file:///home/s00910136/tilelang_adapt/TP_adapt_outdir/tests/deploy_ds41.sh)
- 验证脚本：[run_verify.sh](file:///home/s00910136/tilelang_adapt/TP_adapt_outdir/tests/run_verify.sh)
- 8 卡分布式 TP8 算子测试：[tp8_distributed_8card.py](file:///home/s00910136/tilelang_adapt/TP_adapt_outdir/tests/tp8_distributed_8card.py)（torchrun，8 rank × 1 NPU，HCCL 汇总）
- 五层模型最小前向冒烟：[model_smoke/run_llm_smoke.py](file:///home/s00910136/tilelang_adapt/TP_adapt_outdir/tests/model_smoke/run_llm_smoke.py) + `model_smoke/minimal_model_bf16/config.json`（TP1/TP8，dummy 权重，含本地头数探针）
- AOT 重建脚本：[aot_build_mqsmla.py](file:///home/s00910136/tilelang_adapt/TP_adapt_outdir/tests/aot_build_mqsmla.py)
- 适配报告：[TP8_adaptation_report.md](file:///home/s00910136/tilelang_adapt/TP_adapt_outdir/report/TP8_adaptation_report.md)
- 补丁变更日志：[CHANGELOG.md](file:///home/s00910136/tilelang_adapt/TP_adapt_outdir/patched/CHANGELOG.md)
- **换环境迁移指南**：[new_env_migration_quickstart.md](file:///home/s00910136/tilelang_adapt/TP_adapt_outdir/new_env_migration_quickstart.md)（环境基线、算子部署/AOT 编译、vLLM 替换、验证与完整模型测试路线）

### 2.3 参考附件（用户提供的 AOT 方案）
`/home/s00910136/.trae-cn/attachments/f08215eb-b92c-4608-99e0-c6eecbeae138_8e1decfc-0d09-4271-be09-082e442d6c69_attachment.md`
> 注意：附件的 `collectors=[site]` 参数是错的，应为 `collectors=site`（见 §5）。

---

## 3. 编译与运行环境

### 3.1 容器
- 所有 NPU / Python 执行都在 docker 容器 **`shh_tilelang_adapt`** 内进行：
  ```bash
  docker exec shh_tilelang_adapt bash -lc '...'
  ```
- host 路径 `/home/s00910136` 以**同路径**挂载进容器，故 host 与容器内路径一致。

### 3.2 关键路径（容器内）
- 已部署算子包（site-packages）：
  `SITE=/usr/local/python3.12.13/lib/python3.12/site-packages/ops`
- 实际 import 的 cannbot_dsl（0.8.2）：
  `/usr/local/python3.12.13/lib/python3.12/site-packages/cannbot_dsl/`
- CANN 自带 cannbot_dsl（0.8.4，仅元数据先被发现）：
  `/usr/local/Ascend/cann-9.3.0.P253/python/site-packages/cannbotdsl/`

### 3.3 环境版本
- CANN：`9.3.0.P253`
- Python：`3.12`（`/usr/local/python3.12.13`）
- `cannbot_dsl`：实际 import 版本 **0.8.2**；`importlib_metadata.distribution("cannbot-dsl")` 却返回 CANN 的 **0.8.4**（双安装，见 §5 根因）
- `opkit`：可 import

### 3.4 硬件
- **2026-12-13 实测：8 张 Ascend950PR 全部 `Health=OK`（含 NPU5）**，8 rank HCCL all_reduce/all_gather 通过，早期"卡 5 Critical/损坏"的结论已过时。
- 单卡验证仍可固定：
  ```bash
  export ASCEND_RT_VISIBLE_DEVICES=0
  DEVICE=npu:0
  ```
- 多 rank 测试使用 `ASCEND_RT_VISIBLE_DEVICES=0,...,7`。注意本机另有用户在 4–7 卡跑 HCCL benchmark；共卡可能导致端口冲突或 AICPU 初始化失败，建议独占 8 卡并设置独立 `HCCL_IF_BASE_PORT`（见 §7 第 5 条）。

---

## 4. 使用说明

> 所有命令默认在 **host** 上执行（脚本内部会 `docker exec` 进容器），除非标注「容器内」。

### 4.1 部署补丁到容器
将 host 上的补丁源码拷贝进容器 site-packages，并清理旧字节码：
```bash
cd /home/s00910136/tilelang_adapt/TP_adapt_outdir
bash tests/deploy_ds41.sh
```
部署后容器内 `$SITE/mixed_quant_sparse_flash_mla.py` 的 md5 应为 `a6d8c05379f264d24278f76ff74e0e86`。

### 4.2 跑全套验证（JIT / default 模式）
```bash
DEVICE=npu:0 bash tests/run_verify.sh
```
输出写入 `logs/p1_64head_regression.log`、`logs/p1_8head_equivalence.log`、`logs/p3_graph_8head.log`，最后打印三项 PASS/FAIL 汇总。

### 4.3 AOT 重建 mqsmla（require 模式所需）
容器内执行（会应用环境修复的 monkeypatch，见 §5）：
```bash
docker exec -e ASCEND_RT_VISIBLE_DEVICES=0 shh_tilelang_adapt \
  python3 /home/s00910136/tilelang_adapt/TP_adapt_outdir/tests/aot_build_mqsmla.py
```
- 产物：`$SITE/_native_tp8_mqsmla/`（72 变体：60 six-head + 12 bucket-32）
- 脚本会自动校验 `requests=72 / variants=72`，通过返回 exit 0。
- 构建耗时约 40 分钟（72 变体逐个 AscendC 编译）。

### 4.4 注册新 native 目录（已做，幂等）
`$SITE/__init__.py` 已追加（旧 `_native` 继续服务另外 3 个算子，重复注册惰性）：
```python
register_directory(Path(__file__).resolve().parent / "_native_tp8_mqsmla")
```

### 4.5 require 模式验证
```bash
docker exec -e ASCEND_RT_VISIBLE_DEVICES=0 -e CANNBOTDSL_NATIVE_BINARY_MODE=require \
  shh_tilelang_adapt bash -lc '
    export PYTHONPATH=/home/s00910136/tilelang_adapt/TP_adapt_outdir/tests
    export ASCEND_RT_VISIBLE_DEVICES=0
    export CANNBOTDSL_NATIVE_BINARY_MODE=require
    cd /home/s00910136/tilelang_adapt/TP_adapt_outdir/tests
    python3 tp8_harness.py --n1 64 --mode ORI_CMP_SPARSE --device npu:0
    python3 tp8_equivalence.py --device npu:0
    python3 tp8_graph.py --device npu:0
  ' 2>&1 | tee logs/p3_native_require_after_aot.log
```
判据：日志中 `NativeBinaryError` 计数为 0，且 `grep "required but not found"` 为 0。

### 4.6 回滚
容器内留有备份，可一键还原：
```bash
docker exec shh_tilelang_adapt bash -lc '
SITE=/usr/local/python3.12.13/lib/python3.12/site-packages/ops
cp $SITE/__init__.py.bak $SITE/__init__.py        # 还原 __init__.py（去掉新 register）
# 如需还原 cannbot_dsl 补丁：
cp /usr/local/python3.12.13/lib/python3.12/site-packages/cannbot_dsl/core/compiler/cache_key.py.bak_tp8 \
   /usr/local/python3.12.13/lib/python3.12/site-packages/cannbot_dsl/core/compiler/cache_key.py
rm -rf $SITE/_native_tp8_mqsmla                    # 移除重建产物
'
```
> `_native.bak` 是发货版 `_native` 的备份（未被修改，仅作保险）。

### 4.7 8 卡分布式 TP8 算子测试（torchrun）

建议在**独占 8 卡**时运行（他人共用 4–7 卡曾导致 HCCL 初始化失败）：

```bash
docker exec \
  -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  -e HCCL_CONNECT_TIMEOUT=180 -e HCCL_EXEC_TIMEOUT=600 \
  -e HCCL_IF_BASE_PORT=28866 \
  -e CANNBOTDSL_NATIVE_BINARY_MODE=require \
  shh_tilelang_adapt bash -lc '
    cd /home/s00910136/tilelang_adapt/TP_adapt_outdir/tests
    torchrun --nproc_per_node=8 --master_port=29625 tp8_distributed_8card.py
  ' 2>&1 | tee logs/p4_tp8_distributed_8card.log
```

- 每 rank 绑定一张 NPU，计算 `shard=rank` 的 8-head 分片；rank0 额外跑 64 头参考。
- 判据：每用例 `inputs_identical=True`、`shard_eq_pass≥99.5%`、`min_shard_golden_pass≥99.5%`、`eq_max<1.0`、空行 exact-zero，最后 `8-RANK SUMMARY: ALL PASS` 且 exit 0。
- 脚本只做**算子级**多 rank 验证；模型级冒烟见 §4.8/§6.4，完整 §10.5 e2e 见 §5.3 第 3 项。
- 若需单独验证 HCCL：`torchrun --nproc_per_node=8 /tmp/tp8_hccl_check.py`（该临时脚本不在交付目录，可按需重建；正式日志为 `logs/p4_hccl_8rank_retry.log`）。

### 4.8 五层模型最小前向冒烟（TP1 / TP8）

```bash
# TP1（card 0）
docker exec -e ASCEND_RT_VISIBLE_DEVICES=0 \
  -e CANNBOTDSL_NATIVE_BINARY_MODE=require \
  -e PYTHONPATH=/home/s00910136/tilelang_adapt/TP_adapt_outdir/tests \
  shh_tilelang_adapt bash -lc '
    cd /home/s00910136/tilelang_adapt/TP_adapt_outdir/tests
    python3 model_smoke/run_llm_smoke.py --tp 1 --tag tp1_bf16'

# TP8（独占 8 卡）
docker exec -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  -e HCCL_IF_BASE_PORT=29166 -e HCCL_CONNECT_TIMEOUT=180 \
  -e CANNBOTDSL_NATIVE_BINARY_MODE=require \
  -e PYTHONPATH=/home/s00910136/tilelang_adapt/TP_adapt_outdir/tests \
  shh_tilelang_adapt bash -lc '
    cd /home/s00910136/tilelang_adapt/TP_adapt_outdir/tests
    python3 model_smoke/run_llm_smoke.py --tp 8 --tag tp8_heads'
```

- 必须保留 `PYTHONPATH` 指向 `tests` 且从 `tests/` 启动，否则 spawn 出的 worker 可能 `ModuleNotFoundError: No module named 'acl'` 或无法导入 `HeadProbe`。
- 结果 JSON 写在 `tests/model_smoke/smoke_result_<tag>.json`。
- 该冒烟只证明“能加载并前向”，不证明 TP1/TP8 数值一致（见 §6.4 边界）。

---

## 5. 当前任务进展与阻塞项

### 5.1 已完成（全部经 NPU 实测）
1. **源码回移**：小头 / `head_bucket=32` 能力已回移到部署版 DS41 compute + metadata，`N1=64`、`quant_mode=1` 保持不变；bucket-32 限制 `addr_mode='off'`。
   - **测试/参考侧同步修改（此前未记入文档，本次补录）**：`ops-transformer/experimental/attention/mixed_quant_sparse_flash_mla_dsl/tests/metadata_python.py`（主线 Python 测试 golden 的元数据构造器）的 FD head-range 也从硬编码 `32` 改为按 `num_heads_q` 动态计算（`_md_selective_fd_72`、`_plan` 两处，`build_metadata` 新增 `num_heads_q=64` 参数），与部署版 metadata 补丁逻辑一致，否则 8 头测试对比会失败。该改动为 **git 工作区未提交变更**（`git status` 显示 ` M`，+10/-4，mtime Dec 11 11:27），在当前会话之前已存在；`TP_adapt_outdir/patched/experimental/metadata_python.py` 有相同内容拷贝，`TP_adapt_outdir/baseline/experimental/metadata_python.py.orig` 为修改前备份。⚠️ 注意：`ops-transformer/` 按约束应为只读参考，此工作区改动可随时 `git -C ops-transformer checkout -- .../metadata_python.py` 还原（交付以 `patched/` 拷贝为准）。
2. **Bug 修复**：NPU 验证中发现并修复 2 个非平凡 bug（详见 `report/bug3_bug4_fix_summary.md` 与 CHANGELOG §6）：
   - Bug 3：`tile_slice` 作用于运行时动态维 → 64/8 头均编译失败；改用 Python 切片索引对齐主线。
   - Bug 4：8 头 FD 归约产生 `nan`（`softmax_rest_full` 缺 `head_rows` 边界）；对齐主线修复。
3. **JIT / default 模式验证全绿**：64 头回归无回退、8 头等价（含 FD `fdUsedVecNum=44`）PASS、8 头 ACL 图捕获/回放 bit-exact。
4. **AOT require 模式阻塞已解除**（见 §5.2 与 §6）。
5. **8 卡多 rank 算子级 TP8 实测通过（2026-12-13）**：8 卡 HCCL 连通 + 3/3 分布式分片用例 PASS（含 FD），见 §6.3。
6. **五层模型最小前向冒烟 TP1/TP8 通过（2026-12-13）**：vLLM + vllm-ascend DS41 路径真实前向，TP8 八 rank 均为 8 本地头，见 §6.4。完整 §10.5 数值 e2e 仍待实现（见 §5.3 第 3 项）。

### 5.2 已解除的阻塞：AOT 原生重建 / require 模式
**原阻塞结论（错误，已推翻）**：先前报告称「无 DS41 源码仓库 / `run-build.sh`，只有已安装包，无法重建」。实际上下文中部署的 `ops/` 包本身就是可编译源码，`cannbot_dsl.aot.build()` 可在容器内直接编译。

**真正的阻塞根因（环境问题，非算子补丁导致）**：
容器存在两个 cannbot-dsl 安装且命名交叉错配：

| 位置 | 包目录 | dist-info 名 | 版本 | RECORD 中 `.so` 前缀 |
|---|---|---|---|---|
| CANN（sys.path 靠前） | `cannbotdsl`（无下划线） | `cannbot_dsl-0.8.4` | 0.8.4 | `cannbotdsl/` |
| python site-packages | `cannbot_dsl`（有下划线，实际被 import） | `cannbotdsl-0.8.2` | 0.8.2 | `cannbot_dsl/` ✓ |

- `importlib_metadata.distribution("cannbot-dsl")` 按 sys.path 顺序先返回 CANN 的 **0.8.4**。
- cannbot_dsl 0.8.2 的 `_runtime_identity()`（`core/compiler/cache_key.py`）内部硬编码前缀自相矛盾：`.so` 过滤器只收 `cannbot_dsl` / `cannbot_dsl.libs`（L333），但 Python 包检查却硬编码 `"cannbotdsl/__init__.py"`（无下划线，L369）。
- 结果：0.8.4 的 `.so` 被过滤器全部滤掉 → `"no native runtime"`；0.8.2 过了 `.so` 检查却卡在包检查 → `"no Python package"`。
- `compile_to_artifact` 吞掉该异常 → `cache_key=None` → `publication.Collection.record` 拒绝所有产物，报 `collection requires a persistent, content-addressed Provider`。
- **已用未修改的发货算子 `qli` 复现同样错误**，证明与本补丁无关，纯属环境问题。

**修复（均可逆、有备份）**：
1. 源码补丁：`cache_key.py` L369 改为同时接受 `cannbot_dsl/__init__.py`（备份 `cache_key.py.bak_tp8`）。
2. 构建时 monkeypatch：`aot_build_mqsmla.py` 选中与实际导入包自洽的 0.8.2 发行版，覆盖 `cannbot_dsl.core.compiler.cache_key._runtime_distribution` 返回它。
3. 修正附件参数 bug：`collectors=[site]`（list）→ `collectors=site`（单 Path），因为 `discover` 内部执行 `Path(collectors).resolve(strict=True)`。

### 5.3 多卡验证现状与仍存在的阻塞
1. **8 卡 HCCL 与多 rank 算子级 TP8：已解除并实测 PASS（2026-12-13）**。8 张卡 `npu-smi` 均为 `OK`（含 NPU5）；`torchrun --nproc_per_node=8` 的 all_reduce/all_gather 连通性测试 EXIT=0；新增 `tests/tp8_distributed_8card.py`，每 rank 一卡各算一个 8-head 分片并经 HCCL 汇总，3/3 用例（含 FD `fdUsed=44`）PASS，详见 §6.3。**注意：早期"卡 5 损坏 / 8 卡不可用"的结论已过时。**
2. **模型级最小前向冒烟：TP1 与 TP8 均已 PASS（2026-12-13，BF16/dummy 权重，eager）**。用本地截断的 5 层 DS41 config（保留 64×512 注意力维度与 SWA/ratio-2/candidate 拓扑）真实走完 vLLM + vllm-ascend DS41 attention；TP8 的 8 个 rank 均报告 `n_local_heads=[8]`，`NativeBinaryError=0`。详见 §6.4。
3. **完整模型级 TP8 e2e（规格书 §10.5：同权重 TP1 参考、hidden/logits 数值对比、DSpark、1000 次变输入 graph replay）：仍未完成。** 规格书要求的 `tests/e2e/pull_request/eight_card/test_dsv41_mqsmla_tp8.py` 在 host 与容器 vllm-ascend 中均不存在；上游 `test_layers.py` 是 NVIDIA 专用（`vllm.models.deepseek_v41.nvidia.*`、capability 103、CUDA graph/flashinfer），不能直接在 Ascend 运行。当前冒烟**不是**数值等价验收：dummy 权重按各 rank 本地形状独立初始化，TP1/TP8 权重不同，生成 token 不可直接比较。
4. **量化 FP8 路径的一个待查问题（非本任务补丁引入，尚未定论）**：同一份 5 层 config 保留 `quantization_config`（原生 fp8）并用 dummy 权重时，TP1 在 prefill 的 `dsa_v1._wo_a_bmm → npu_transpose_quant_batchmatmul` 报 `IndexError: Dimension out of range ... got 2`（`perm_x1=(1,0,2)` 作用于 2D）。为不阻塞 TP8 注意力冒烟，改用无量化 BF16 config。真实 w4a8/w8a8 checkpoint 是否触发需另行验证，不能据此断定是产品 bug。
5. **LSE AOT（`return_softmax_lse=True`）**：未发布，不在 TP8 范围内（vllm TP8 用 `return_softmax_lse=False`）。

---

## 6. 阻塞解除的验证说明

除 §6.3 的 8 卡测试外，其余验证均在容器内 card 0 上真实运行；所有日志持久化在 `logs/`。

### 6.1 AOT 产物完整性（`logs/aot_build_mqsmla.log`）
- `ops/_native_tp8_mqsmla/operators/mqsmla/` 下：
  - 变体目录数 = **72**
  - 非空 `provider.so` = **72**（`find -size 0` 为 0）
  - `variant.json` = **72**
- `operator.json`：`requests=72`，`variants` 字典 **72** 项。
- `manifest.json`：`binary_key_schema=1`，`files` 字典 218 项，结构与发货版 `_native/manifest.json` 完全一致。

### 6.2 require 模式命中验证（`logs/p3_native_require_after_aot.log`）
在 `CANNBOTDSL_NATIVE_BINARY_MODE=require` 下：

| 测试 | 结果 | 关键指标 |
|---|---|---|
| T1 64 头回归（ORI_CMP_SPARSE） | **PASS** | BF16 100%，max_abs 2.4e-4，comp 4896.9ms |
| T2 8 头等价（ORI_SPARSE small） | **PASS** | shard_eq 100%，eq_max 0，empty_zero，lse_max 0 |
| T2 8 头等价（ORI_CMP_SPARSE small） | **PASS** | shard_eq 100%，eq_max 0 |
| T2 8 头等价（ORI_CMP_SPARSE **FD** fdUsed=44） | **PASS** | shard_eq 100%，eq_max 0 |
| T3 8 头 ACL 图捕获/回放 | **ALL PASS** | eager==capture==replay，max_abs 0.0 |

退出码：`T1=0 T2=0 T3=0`。

**对比修复前**（`logs/p3_native_require.log`）：打过补丁的 64 头和 8 头在 require 模式下均报 `NativeBinaryError: required but not found`（key `08dd55…` / `b785c8…`）。修复后：
- `grep -c "NativeBinaryError" logs/p3_native_require_after_aot.log` = **0**
- `grep -c "required but not found" logs/p3_native_require_after_aot.log` = **0**

> 这证明：从补丁源码重建的 AOT 二进制的 `binary_key` 与运行时计算的 key 一致，require 模式成功命中，无需回退 JIT。

### 6.3 8 卡 HCCL + 多 rank 算子级 TP8（2026-12-13）

**HCCL 连通性**（`logs/p4_hccl_8rank_retry.log`）：8 rank `all_reduce` 结果均为 36（1+…+8）、`all_gather` 均为 `[0..7]`，`allreduce_ok=True / ag_ok=True`，`EXIT=0`。
> 首次运行（`logs/p4_hccl_8rank.log`）曾在 `HcclAllreduce` 的 AICPU `RunAicpuIndOpThreadInit` 失败，设备 plog 为 `[InitThreads] ptr [threadArray] is nullptr`；重试即恢复。另一次失败与他人 4 卡 benchmark 共用 4–7 卡的时间窗重合。结论：这是 HCCL 初始化/共卡瞬态，不是 NPU5 硬件损坏。

**分布式 TP8 算子测试**（`logs/p4_tp8_distributed_8card.log`，`CANNBOTDSL_NATIVE_BINARY_MODE=require`，8 rank × 1 NPU）：

| 用例 | 输入跨 rank 一致 | 分片 vs 64 头 | 各 rank golden | 空行 | 结果 |
|---|---|---|---|---|---|
| ORI_SPARSE small | True | 100%，eq_max 0 | min 100% | zero | **PASS** |
| ORI_CMP_SPARSE small | True | 100%，eq_max 0 | min 100% | zero | **PASS** |
| ORI_CMP_SPARSE FD（每 rank `fdUsed=44`） | True | 100%，eq_max 0 | min 100% | zero | **PASS** |

`===== 8-RANK SUMMARY: ALL PASS (3 cases) =====`，`EXIT=0`，`Traceback=0`，`NativeBinaryError=0`，`required but not found=0`。每 rank 均以 `[T,8,512]` Q / `[8]` sinks 运行自己的连续 head 分片，无 all-gather 头拼接进算子；HCCL 仅用于测试侧汇总输出与校验输入指纹。

**边界**：这是多 rank **算子级** TP8 验证，不等同于规格书 §10.5 的五层模型 + DSpark 端到端验收。

### 6.4 五层模型最小前向冒烟（2026-12-13）

**实现**：`tests/model_smoke/`
- `dsv41_5layer_config.json`：从真实 1017 config 截断到 5 层的模板（`compress_ratios=[0,2,2,1,1,...]`、`kv_source=[1,3]`、`index_source=[1,3,4]`、`candidate_source=3`；关闭 engram/vision/nextn）。为省显存把 `n_routed_experts 384→8`、`moe_intermediate_size 2304→256`、`num_experts_per_tok 6→2`；**注意力维度保持 `num_attention_heads=64 / head_dim=512 / q_lora=1280 / o_lora=1024 / o_groups=8` 不变**。
- `minimal_model/`：带原生 fp8 `quantization_config` 的副本（用于复现 §5.3 第 4 项）。
- `minimal_model_bf16/`：删除 `quantization_config` 的 BF16 副本（本次 PASS 使用）。
- `run_llm_smoke.py`：`LLM(load_format="dummy", skip_tokenizer_init=True, language_model_only=True, enforce_eager=True)`，固定 token ids 跑 2 个 prompt × 2 token；`HeadProbe` worker 扩展回报各 rank 本地头数。

**实测**：

| 运行 | 日志 | 结果 |
|---|---|---|
| TP1 BF16 | `logs/model_smoke/tp1_bf16.log` | **PASS**，模型加载 5.05 GiB，generate 26.5s，EXIT=0 |
| TP8 BF16 | `logs/model_smoke/tp8_bf16.log` | **PASS**，8 rank HCCL 建立，每 rank 加载 1.65 GiB，generate 22.7s，EXIT=0 |
| TP8 + 头数探针 | `logs/model_smoke/tp8_heads.log` | **PASS**，8/8 rank `n_local_heads_attr=[8]`，EXIT=0 |

`NativeBinaryError=0`、`required but not found=0`。日志中的 `Traceback` 仅来自 `skip_tokenizer_init` 下 vLLM 尝试取 tokenizer 的**已捕获警告**（随后用 `None` EOS 正常继续），不是失败。

**不能据此声称数值等价**：dummy 权重逐 rank 按本地张量形状随机初始化，TP1 与 TP8 的权重不同（TP1 生成 `[104,104]`，TP8 生成 `[2042,2042]` 属预期）；同权重分片对比需自定义按参数名/全局 head 生成的 loader（上游 `test_layers.py::_fill` 思路可参考），这是完整 §10.5 e2e 的工作之一。

### 6.5 算子性能：官方 64 头 vs TP8 8 头（2026-12-13）

详细报告：[profiles/perf/PERF_COMPARISON.md](file:///home/s00910136/tilelang_adapt/TP_adapt_outdir/profiles/perf/PERF_COMPARISON.md)；机器可读：`profiles/perf/perf_final.json`；脚本：`tests/bench_mqsmla_perf.py`、`tests/finalize_mqsmla_perf.py`。

口径：同一 `ORI_CMP_SPARSE` 输入（KV/indices/lengths 完全相同）、require AOT、预热后 `inner=30` 连续调用的 NPU Event 均值、相邻多轮交替；TP8 步延迟取 8 rank 中位数最大值；**不含 HCCL/输出投影**。

| 用例 | T | FD | 官方 64 op | TP8 单 rank | TP8×8 max | 8-rank 加速 |
|---|---:|---:|---:|---:|---:|---:|
| b1_s1 | 1 | 0 | 0.288 ms | 0.260 ms | 0.264 ms | **1.093×** |
| b8_s1 | 8 | 0 | 0.288 ms | 0.260 ms | 0.264 ms | **1.092×** |
| b16_s6 | 96 | 0 | 0.288 ms | 0.264 ms | 0.268 ms | **1.076×** |
| fd_b1_s32 | 32 | 44 | 0.288 ms | 0.260 ms | 0.265 ms | **1.089×** |

结论：TP8 8 本地头在该 shape 下稳态 op 快约 **7–11%**；补丁版 64 头与官方 64 头交替 A/B 差异 ≤1%，无可测回退。metadata 约 0.016–0.019 ms，头数间无明显差异。

**测量陷阱**：`inner=1` 会被 host 下发/同步开销主导，曾产生“8 头 T=96 慢 18%”的假象；跨时间段单次采样还观察到约 10% 的整体漂移（补丁 64 一度被测成 0.32 ms，交替 A/B 后确认与官方相同）。性能比较必须用连续循环 + 相邻交替多轮。

**边界**：固定 KV/top-k/T，只改变 Q 头数，不是整模型端到端加速比；未覆盖长序列/大 batch compute-bound 区间、LSE、HCCL、输出投影与 MoE。

---

## 7. 技术陷阱与注意事项

1. **`collectors` 是单路径不是列表**：`cannbot_dsl.aot.build(collectors=...)` 虽参数名为复数，但 `discover` 执行 `Path(collectors).resolve`，传 list 会 `TypeError`。附件写的 `collectors=[site]` 是错的。
2. **双 cannbot-dsl 安装**：`import cannbot_dsl` 解析到 0.8.2，但 `distribution("cannbot-dsl")` 返回 0.8.4。任何依赖发行版元数据的工具链都可能踩到这个坑；重建 AOT 时必须用 `aot_build_mqsmla.py`（已含 monkeypatch），不要裸调 `build()`。
3. **`cache_key.py` L369 补丁是环境级修复**：它修改的是第三方包 `cannbot_dsl`，不是本项目代码。已备份到 `cache_key.py.bak_tp8`，可随时回滚。若容器重建/升级 cannbot_dsl，该补丁会丢失，需重新应用或确认新版本已修复。
4. **host 侧 `py_compile` 写 `__pycache__` 可能 Permission denied**：host 上的 `tests/__pycache__` 可能属 root。这不影响容器内运行；语法检查用 `python3 -c "import ast; ast.parse(open(...).read())"` 更稳。
5. **长任务监控**：AOT 构建约 40 分钟、NPU 验证数分钟。用「写标记文件 + 后台 watcher 轮询标记」而非依赖命令输出（输出可能被清空）；结论必须基于磁盘上的真实日志/产物，不能凭「进程还在」就宣称成功。
6. **不要修改主线参考**：`ops-transformer/...` 是只读对照基线。
7. **`CMP_SPARSE`（cmp-only）是 SKIPPED 不是 FAIL**：部署版 DS41 硬要求 `ori_kv`（`if ori_kv is None: raise`），该检查在 baseline 与补丁中字节一致，属于既有部署限制，不在本任务范围。

---

## 8. 下一步建议

1. **容器重建后**：重新应用 `cache_key.py` L369 补丁（或确认上游 cannbot_dsl 已修复），再用 `aot_build_mqsmla.py` 重建 AOT。
2. **若上游发布含小头的正式 DS41 wheel**：可直接替换，移除 `_native_tp8_mqsmla` 与 `__init__.py` 中的增量注册，回退到单一 `_native`。
3. **完整模型级 8 卡 e2e（规格书 §10.5）**：最小前向已通，下一步是同权重数值对比——需实现按参数名/全局 64 头确定性生成并切分的 loader（参考上游 `test_layers.py::_fill`），再采集 TP1 64 头 hidden/output 作参考，与 TP8 本地分片/all-reduce 后结果比较；之后补 DSpark target/draft 与 1000 次变输入 graph replay。`tests/model_smoke/` 与 `tp8_distributed_8card.py` 可分别作为模型启动和多 rank 校验骨架。
4. **性能后续**：当前仅覆盖固定 KV/top-k、T≤96 的低负载 decode-like 区间。若要评估真实收益，需补长 KV、大 batch/大 T、不同 FD 配置，并在五层模型里拆分 MLA kernel / HCCL / `wo_a+wo_b` / indexer / MoE 时间；不要把 §6.5 的 ~10% 直接当作端到端加速。
5. **回归守护**：每次变更后跑 `bash tests/run_verify.sh`（JIT）+ require 模式三测 + 8 卡分布式算子测试（§4.7），确认 `NativeBinaryError` 仍为 0。
6. **共享卡注意**：本机另有用户频繁在 4–7 卡跑 HCCL benchmark。共卡时可能出现 `16666 already bound` 或 AICPU `threadArray nullptr` 导致 HCCL 初始化失败；用独立 `HCCL_IF_BASE_PORT` 只能解决端口冲突，不能消除共卡干扰，建议独占 8 卡时跑多 rank 测试。
