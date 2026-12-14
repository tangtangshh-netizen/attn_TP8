# TP8 mqsmla 新环境迁移与测试快速指南

> 目标：在新的 Ascend 容器中快速恢复 DS41 `mixed_quant_sparse_flash_mla` 的 TP8 测试环境，并继续完整模型级验证。
> 适用版本基线：2026-12-13 的 `shh_tilelang_adapt` / vLLM 0.34.0 / vllm-ascend 工作区 / CANN 9.3.0.P253。
> 最后更新：2026-12-14

---

## 0. 先明确：迁移要恢复的是哪几层

TP8 适配不是单个文件，新环境必须同时恢复以下 **4 层**，缺一层都会出现“算子单独能跑、模型里仍按 64 头或找不到 AOT”的情况：

| 层 | 必须恢复的内容 | 新环境检查 |
|---|---|---|
| ① 算子 Python 包 | `ops/mixed_quant_sparse_flash_mla.py`、`..._metadata.py` | `num_heads_q=8` 被接受，模块 `N1` 仍为 64 |
| ② AOT 原生二进制 | `ops/_native_tp8_mqsmla/`（72 变体）+ `ops/__init__.py` 注册 | `CANNBOTDSL_NATIVE_BINARY_MODE=require` 下 8 头无 `NativeBinaryError` |
| ③ cannbot-dsl 构建环境 | 双安装命名修复（仅特定环境需要） | 能成功执行 `aot.build()`，不报 Provider/cache key 错误 |
| ④ vLLM / vllm-ascend 调用链 | `dsa_v41.py`、`mixed_quant_attention.py`、TP8 UT | TP8 时 builder 传 `num_heads_q=8`，QSMLA 头数不匹配会拒绝 |

另外，正确性 harness 还依赖主线实验目录中的 `mqsmla_golden.py`、`test_constants.py` 等（见 §3.3）。

> **不要把“模型能启动”当成全部恢复**。必须至少完成 §7 的算子级验证和 §8 的模型冒烟；完整 §10.5 数值 e2e 还需按 §9 补齐测试实现。

---

## 1. 环境基线与资源要求

### 1.1 已验证的软件版本

| 组件 | 版本 / 路径 |
|---|---|
| 镜像 | `swr.cn-north-12.myhuaweicloud.com/base_image/ascend-ci/vllm-ascend:nightly-ci-main-a5-cann9.3.0_20261203200000-20261207-r246`（原容器 image ID `f4fbd5deee35`） |
| CANN | `9.3.0.P253`，`/usr/local/Ascend/cann-9.3.0.P253` |
| Python | `3.12.13`，`/usr/local/python3.12.13` |
| torch / torch_npu | `2.13.0+cpu` / `2.13.0.post1`（`+cpu` 是 torch 包版本，NPU 由 torch_npu 提供） |
| vLLM | `0.34.0`，`/vllm-workspace/vllm` |
| vllm-ascend | `/vllm-workspace/vllm-ascend`（基线 commit `dddc866d4`，补丁为工作区修改） |
| 实际导入的 cannbot_dsl | `0.8.2`，`/usr/local/python3.12.13/lib/python3.12/site-packages/cannbot_dsl` |
| 编译目标 | `dav-3510`（Ascend 950PR / NpuArch 3510） |

> 版本不同不代表一定不能用，但 **vllm-ascend 两个补丁必须与目标文件上下文匹配**。若新环境 commit 不同，优先用 §6.2 的“按补丁语义手工移植”，不要盲目 `git apply`。

### 1.2 硬件与权限

- 算子单卡验证：1 张可用 Ascend 950PR 即可。
- 8 rank 分布式算子 / TP8 模型：需要 8 卡，且最好**独占**。他人共用 4–7 卡时曾出现：
  - `16666 already bound`（HCCL 端口冲突）；
  - AICPU `RunAicpuIndOpThreadInit` / `threadArray nullptr`（共卡或初始化瞬态）。
- 容器需挂载 NPU 设备与驱动。参考原环境启动参数（设备 0–7、driver/firmware、`/home/s00910136`、`/tmp` 等）：
  `/home/s00910136/ds_opti_issue/docker_share.sh`。
- 若只需迁移交付物，不必复制整个 `ops-transformer`；但运行 CPU golden 的 harness 需要其中的测试目录，见 §3.3。

### 1.3 新环境第一项检查

```bash
docker exec <CONTAINER> bash -lc '
python3 - <<"PY"
import sys, torch, torch_npu, vllm, cannbot_dsl, os
print("python", sys.version.split()[0])
print("torch", torch.__version__, "torch_npu", torch_npu.__version__)
print("vllm", vllm.__version__)
print("cannbot_dsl", os.path.dirname(cannbot_dsl.__file__))
import vllm_ascend
print("vllm_ascend", os.path.dirname(vllm_ascend.__file__))
print("npu_count", torch.npu.device_count())
PY'
npu-smi info
```

要求：`torch.npu.device_count()` 与可见卡数一致，目标卡 `Health=OK`。温度 Alarm / 已有大显存 vLLM worker 的卡先不要用于性能或 8 卡测试。

---

## 2. 迁移交付目录

原交付根目录：

```bash
/home/s00910136/tilelang_adapt/TP_adapt_outdir
```

建议新环境保持**相同绝对路径**，因为部分脚本仍有硬编码（见 §11.1）。若必须换路径，先执行 §11.1 的路径替换，或统一设置 `OUT` 并改脚本。

最少需要复制：

```text
TP_adapt_outdir/
├── patched/
│   ├── ops_pkg/
│   │   ├── mixed_quant_sparse_flash_mla.py
│   │   └── mixed_quant_sparse_flash_mla_metadata.py
│   └── vllm_ascend/
│       ├── dsa_v41.py
│       ├── mixed_quant_attention.py
│       └── test_a5_tp8_head_isolation.py
├── baseline/                    # 用于差异核对/回滚，建议保留
├── diffs/                       # unified diff，移植到其他 commit 时有用
├── tests/
│   ├── deploy_ds41.sh
│   ├── tp8_harness.py
│   ├── tp8_equivalence.py
│   ├── tp8_graph.py
│   ├── tp8_distributed_8card.py
│   ├── aot_build_mqsmla.py
│   ├── bench_mqsmla_perf.py
│   └── model_smoke/
├── profiles/perf/official_site/ # 官方 64 头隔离对照包（含发货 _native，约 180MB）
└── logs/                        # 历史证据，可选
```

**强烈建议额外备份已编译产物**，新环境若与原环境 CANN/驱动一致，可直接复制，省去约 40 分钟编译：

```text
容器内：$SITE/_native_tp8_mqsmla/
宿主机对应路径（若 site-packages 未挂载）：先用 docker cp 导出
```

---

## 3. 路径与依赖准备

以下命令默认：

```bash
CONTAINER=<新容器名>
OUT=/home/s00910136/tilelang_adapt/TP_adapt_outdir
SITE=/usr/local/python3.12.13/lib/python3.12/site-packages/ops
PYSITE=/usr/local/python3.12.13/lib/python3.12/site-packages
```

若 Python 小版本不同，用下面命令重新定位 `SITE`，不要机械照搬：

```bash
docker exec $CONTAINER bash -lc '
python3 - <<"PY"
import ops, os
print(os.path.dirname(ops.__file__))
PY'
```

### 3.1 确认 CANN 环境变量

```bash
docker exec $CONTAINER bash -lc '
echo $ASCEND_HOME_PATH
echo $ASCEND_OPP_PATH
echo $ASCEND_TOOLKIT_HOME
'
```

应指向当前 CANN；若为空，先 source 对应 `set_env.sh`（路径以实际安装为准），例如：

```bash
source /usr/local/Ascend/cann-9.3.0.P253/set_env.sh
```

### 3.2 离线/网络

模型冒烟使用本地 config + dummy 权重，并设置：

```bash
HF_HUB_OFFLINE=1
TRANSFORMERS_OFFLINE=1
```

不需要下载模型。完整模型数值 e2e 若改用真实 checkpoint，需要另行准备权重与 tokenizer；当前交付中**没有**真实 DS41 权重。

### 3.3 CPU golden / 测试输入依赖

`tp8_harness.py` 会从以下目录导入 `test_constants`、`mqsmla_golden`：

```text
/home/s00910136/tilelang_adapt/ops-transformer/
  experimental/attention/mixed_quant_sparse_flash_mla_dsl/tests
```

新环境若没有 `ops-transformer` 仓库，至少复制该 `tests/` 目录到相同路径，或修改 `tp8_harness.py` 中的 `TESTS_DIR`。所需核心文件：

```text
test_constants.py
mqsmla_golden.py
pack_pa_layout 等相关实现（同目录模块）
```

注意：该目录里的 `metadata_python.py` 是测试 golden 的可选同步补丁（见 HANDOFF §5.1 / CHANGELOG §2.5）；当前 harness 直接使用部署版 AICPU metadata，不依赖它，但如果要跑主线 pytest 对比，则应使用 `patched/experimental/metadata_python.py`。

---

## 4. 部署算子补丁（调用替换）

### 4.1 自动脚本（仅适用于同名容器 + 原路径）

原脚本写死了容器名 `shh_tilelang_adapt` 和 `SITE`。若新容器仍叫这个名字且 Python 路径一致：

```bash
cd $OUT
bash tests/deploy_ds41.sh
```

### 4.2 通用手工方式（推荐迁移时使用）

先备份新环境的原始文件：

```bash
docker exec $CONTAINER bash -lc "
set -e
cp $SITE/mixed_quant_sparse_flash_mla.py{,.orig_before_tp8}
cp $SITE/mixed_quant_sparse_flash_mla_metadata.py{,.orig_before_tp8}
cp $SITE/__init__.py{,.orig_before_tp8}
"
```

复制补丁并清理字节码：

```bash
docker cp $OUT/patched/ops_pkg/mixed_quant_sparse_flash_mla.py \
  $CONTAINER:$SITE/
docker cp $OUT/patched/ops_pkg/mixed_quant_sparse_flash_mla_metadata.py \
  $CONTAINER:$SITE/
docker exec $CONTAINER bash -lc "rm -rf $SITE/__pycache__"
```

验证：

```bash
docker exec $CONTAINER bash -lc '
python3 - <<"PY"
import ops.mixed_quant_sparse_flash_mla as op
import ops.mixed_quant_sparse_flash_mla_metadata as md
print("ops imported")
print("module N1 =", getattr(op, "N1", "n/a"))
PY'
```

期望：`N1 = 64`。这是刻意保留的 **FD workspace 固定步长**，不代表只支持 64 头；实际 Q 头数由调用参数 `num_heads_q` / Q 形状决定。

原环境补丁 compute 的 md5 为：

```text
a6d8c05379f264d24278f76ff74e0e86
```

仅用于确认复制的是同一版本；若你后续又改过源码，以新的 md5 为准。

### 4.3 metadata 的特殊注意点

补丁版 metadata 还包含 **Bug 1 修复**：若预装的 metadata `.so` 比源码旧，会根据 mtime 触发 JIT 重编译并持久化。新环境第一次调用可能较慢，属预期；但如果日志显示反复重编译，需检查源码 mtime 与缓存目录写权限。

---

## 5. 恢复 AOT 原生二进制（require 模式必需）

### 方案 A：直接复制已验证产物（最快，优先）

仅当新环境的 CANN / 驱动 / Python ABI 与原环境兼容时使用。

```bash
# 若有原容器访问权限，先导出（示例）
docker cp shh_tilelang_adapt:$SITE/_native_tp8_mqsmla /tmp/_native_tp8_mqsmla

# 复制进新容器
docker cp /tmp/_native_tp8_mqsmla $CONTAINER:$SITE/
```

然后在 `$SITE/__init__.py` 的 `register_directory(.../_native)` 之后追加：

```python
register_directory(Path(__file__).resolve().parent / "_native_tp8_mqsmla")
```

清理 `__pycache__`，检查：

```bash
docker exec $CONTAINER bash -lc "
find $SITE/_native_tp8_mqsmla/operators/mqsmla/variants -maxdepth 1 -mindepth 1 -type d | wc -l
find $SITE/_native_tp8_mqsmla -name '*.so' -size 0 | wc -l
python3 - <<'PY'
import json
p='$SITE/_native_tp8_mqsmla/operators/mqsmla/operator.json'
d=json.load(open(p)); print('requests=',d['requests'],'variants=',len(d['variants']))
PY"
```

期望：**72 个变体目录、0 个空 `.so`、requests=72、variants=72**。

> 原 `_native/` 继续服务另外 3 个算子（`indexer_prologue_qw_vllm`、`qli`、`qsli`），不要删除或替换。

### 方案 B：从补丁源码重新编译（约 40 分钟）

#### 5.1 先检查是否真的需要 cannbot-dsl 修复

```bash
docker exec $CONTAINER bash -lc '
python3 - <<"PY"
import importlib.metadata as M, cannbot_dsl, os
print("imported:", cannbot_dsl.__file__)
for d in M.distributions():
    n=(d.metadata.get("Name") or "").lower()
    if "cannbot" in n:
        print("dist:", n, d.version)
PY'
```

如果只有一个自洽安装，且实际包目录就是 `cannbot_dsl/`、存在匹配的 dist RECORD，可直接运行 §5.3；若实际包目录是 `cannbotdsl/`（无下划线），说明命名体系不同，**不要套用 §5.2 的下划线补丁**，而应把 `aot_build_mqsmla.py` 的 `_select_correct_distribution()` 按实际 `__file__` 与 RECORD 前缀放宽/改写，或直接使用该环境正常的 `cannbot_dsl.aot.build()`。若出现以下任一特征，且实际导入的是 `cannbot_dsl/`，执行 §5.2：

- 实际 import 包目录为 `cannbot_dsl/`，但 `distribution("cannbot-dsl")` 返回另一个版本；
- `cannbot_dsl/core/compiler/cache_key.py` 的包检查只接受 `"cannbotdsl/__init__.py"`；
- 构建报：
  - `collection requires a persistent, content-addressed Provider`
  - `no native runtime`
  - `no Python package`
  - 且 `cache_key=None`。

#### 5.2 双安装命名修复（原环境必需，可逆）

目标文件：

```text
$PYSITE/cannbot_dsl/core/compiler/cache_key.py
```

先备份，再把：

```python
elif "cannbotdsl/__init__.py" not in contents:
    raise ValueError("cannbot-dsl RECORD has no Python package")
```

改为：

```python
elif (
    "cannbotdsl/__init__.py" not in contents
    and "cannbot_dsl/__init__.py" not in contents
):
    raise ValueError("cannbot-dsl RECORD has no Python package")
```

原环境备份名为 `cache_key.py.bak_tp8`。

此外，原环境的 `aot_build_mqsmla.py` 会在**构建进程内** monkeypatch
`cannbot_dsl.core.compiler.cache_key._runtime_distribution`，选择与实际 import 的
`cannbot_dsl/__init__.py` 匹配且 RECORD 前缀为 `cannbot_dsl` 的发行版。
在原双安装环境中，源码检查与进程内选择两者缺一不可；新环境若只有一个命名自洽的安装，
应按 §5.1 调整选择器，而不是盲目照搬。

> 这是第三方构建工具的环境修复，不是算子业务代码。升级/重装 cannbot-dsl 后需重新检查。

#### 5.3 执行编译

```bash
docker exec \
  -e ASCEND_RT_VISIBLE_DEVICES=0 \
  $CONTAINER bash -lc "
    cd $OUT/tests
    timeout 3600 python3 aot_build_mqsmla.py
  " 2>&1 | tee $OUT/logs/aot_build_mqsmla_newenv.log
```

脚本固定 `SITE=/usr/local/python3.12.13/...`；若新环境路径不同，先改脚本顶部：

```python
SITE = Path("<你的 site-packages>/ops")
```

成功标志：

```text
operator.json requests=72 variants=72 variant_dirs=72
[aot_build] PASS (expect 72 variants)
```

若构建失败，先用未修改的发货算子（如 `qli`）做最小 AOT 构建对照；若 `qli` 也报同样的 Provider/cache key 错误，优先查 cannbot-dsl 环境，不要怀疑 mqsmla 补丁。

### 5.4 注册并做 require 模式探针

确保 `$SITE/__init__.py` 含：

```python
from pathlib import Path
from cannbot_dsl.aot import register_directory

register_directory(Path(__file__).resolve().parent / "_native")
register_directory(Path(__file__).resolve().parent / "_native_tp8_mqsmla")
```

然后运行 §7.1 的 8 头验证，并检查日志：

```bash
grep -c "NativeBinaryError" <日志>          # 期望 0
grep -c "required but not found" <日志>      # 期望 0
```

---

## 6. 恢复 vLLM / vllm-ascend 调用链

### 6.1 目标文件与原环境位置

| 交付补丁 | 新环境目标 |
|---|---|
| `patched/vllm_ascend/dsa_v41.py` | `/vllm-workspace/vllm-ascend/vllm_ascend/attention/dsa_v41.py` |
| `patched/vllm_ascend/mixed_quant_attention.py` | `/vllm-workspace/vllm-ascend/vllm_ascend/models/deepseek_v41/mixed_quant_attention.py` |
| `patched/vllm_ascend/test_a5_tp8_head_isolation.py` | `/vllm-workspace/vllm-ascend/tests/ut/models/test_a5_tp8_head_isolation.py` |

### 6.2 移植策略

**若新环境就是同一 vllm-ascend commit `dddc866d4`**，可先备份再直接复制：

```bash
# VA 是容器内路径，但该变量在 host 上定义，供 docker exec / docker cp 展开
VA=/vllm-workspace/vllm-ascend
docker exec $CONTAINER bash -lc "
cp $VA/vllm_ascend/attention/dsa_v41.py{,.orig_before_tp8}
cp $VA/vllm_ascend/models/deepseek_v41/mixed_quant_attention.py{,.orig_before_tp8}
"
docker cp $OUT/patched/vllm_ascend/dsa_v41.py \
  $CONTAINER:$VA/vllm_ascend/attention/dsa_v41.py
docker cp $OUT/patched/vllm_ascend/mixed_quant_attention.py \
  $CONTAINER:$VA/vllm_ascend/models/deepseek_v41/mixed_quant_attention.py
docker cp $OUT/patched/vllm_ascend/test_a5_tp8_head_isolation.py \
  $CONTAINER:$VA/tests/ut/models/
```

**若 commit 不同**，不要整文件覆盖。按 `diffs/vllm_dsa_v41.patch`、
`diffs/vllm_mixed_quant_attention.patch` 逐段核对，核心语义是：

1. builder 首次构建时固定 `_a5_num_heads = n_local_heads`，之后不允许变化；
2. 只接受 `n_local_heads in (8, 64)`；
3. `req.a5_smla_num_heads = n_local_heads`；
4. metadata 调用传 `num_heads_q=n_local_heads`，而不是全局 64；
5. plan cache key 包含本地 head 数（`:h{n}`），不同 head 配置不得共用 plan/buffer；
6. `qsmla()` 边界校验 `a5_smla_num_heads` 与 Q/sinks 实际头数一致，不匹配时在调用外部算子前拒绝。

### 6.3 单元测试

```bash
docker exec $CONTAINER bash -lc "
cd /vllm-workspace/vllm-ascend
python3 -m pytest -q tests/ut/models/test_a5_tp8_head_isolation.py
"
```

原环境结果：**18 passed**（15 个已有 + 3 个新增；完整命令见 `logs/p2_vllm_ut.log`）。若新环境已有测试数量不同，至少保证新增的 3 个 head isolation 测试通过。

---

## 7. 算子级验证（新环境必做）

以下脚本有硬编码 `OUT` 与 golden 路径；若保持原路径可直接运行。所有命令在 host 执行，除非另注。

先创建日志目录（`tee` 不会自动创建子目录）：

```bash
mkdir -p $OUT/logs/model_smoke
```

### 7.1 JIT/default 全套

```bash
cd $OUT
DEVICE=npu:0 bash tests/run_verify.sh
```

覆盖：

- 64 头回归；
- 8 个 8-head 分片与 64 头全局结果对比；
- ORI_SPARSE / ORI_CMP_SPARSE / FD（`fdUsed=44`）；
- ACL Graph capture/replay。

### 7.2 require AOT 验证

```bash
docker exec \
  -e ASCEND_RT_VISIBLE_DEVICES=0 \
  -e CANNBOTDSL_NATIVE_BINARY_MODE=require \
  $CONTAINER bash -lc "
    cd $OUT/tests
    export PYTHONPATH=$OUT/tests
    python3 tp8_harness.py --n1 64 --mode ORI_CMP_SPARSE --device npu:0
    python3 tp8_equivalence.py --device npu:0
    python3 tp8_graph.py --device npu:0
  " 2>&1 | tee $OUT/logs/newenv_require.log
```

判据：PASS + `NativeBinaryError=0` + `required but not found=0`。

### 7.3 8 rank 分布式算子 TP8（需 8 卡）

```bash
docker exec \
  -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  -e HCCL_CONNECT_TIMEOUT=180 -e HCCL_EXEC_TIMEOUT=600 \
  -e HCCL_IF_BASE_PORT=29466 \
  -e CANNBOTDSL_NATIVE_BINARY_MODE=require \
  $CONTAINER bash -lc "
    cd $OUT/tests
    torchrun --nproc_per_node=8 --master_port=29703 \
      tp8_distributed_8card.py
  " 2>&1 | tee $OUT/logs/newenv_tp8_distributed.log
```

期望：

```text
8-RANK SUMMARY: ALL PASS (3 cases)
```

且每用例 `inputs_identical=True`、`shard_eq_pass≥99.5%`、`min_shard_golden_pass≥99.5%`、空行 zero。

> 若 HCCL 报 `HCCL_CONNECT_TIMEOUT` 非法，注意合法范围是 **[120, 7200]**，不能设 60。

---

## 8. 五层模型最小前向冒烟（先确认 vLLM 集成）

### 8.1 准备

`tests/model_smoke/` 已包含：

- `minimal_model_bf16/config.json`：**推荐使用**，无量化配置；
- `minimal_model/config.json`：带原生 FP8 配置，仅用于复现量化 O 投影问题；
- `run_llm_smoke.py`：dummy 权重、跳过 tokenizer、固定 token ids、`HeadProbe` 头数探针。

配置保留 `num_attention_heads=64 / head_dim=512 / q_lora_rank=1280 / o_lora_rank=1024 / o_groups=8`，只缩小专家数和 FFN 以省显存，因此适合验证 TP8 attention 调用链，不适合性能或数值验收。

### 8.2 TP1

```bash
docker exec \
  -e ASCEND_RT_VISIBLE_DEVICES=0 \
  -e CANNBOTDSL_NATIVE_BINARY_MODE=require \
  -e PYTHONPATH=$OUT/tests \
  $CONTAINER bash -lc "
    cd $OUT/tests
    python3 model_smoke/run_llm_smoke.py --tp 1 --tag newenv_tp1
  " 2>&1 | tee $OUT/logs/model_smoke/newenv_tp1.log
```

### 8.3 TP8（8 卡，建议独占）

```bash
docker exec \
  -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  -e HCCL_CONNECT_TIMEOUT=180 -e HCCL_IF_BASE_PORT=29166 \
  -e CANNBOTDSL_NATIVE_BINARY_MODE=require \
  -e PYTHONPATH=$OUT/tests \
  $CONTAINER bash -lc "
    cd $OUT/tests
    python3 model_smoke/run_llm_smoke.py --tp 8 --tag newenv_tp8
  " 2>&1 | tee $OUT/logs/model_smoke/newenv_tp8.log
```

期望：

- `[smoke] PASS`，进程 exit 0；
- TP8 的 8 个 rank 均为 `"n_local_heads_attr": [8]`；
- `NativeBinaryError=0`。

### 8.4 常见启动问题

| 现象 | 处理 |
|---|---|
| `Cannot re-initialize NPU in forked subprocess` | 脚本已设 `VLLM_WORKER_MULTIPROC_METHOD=spawn`；不要删掉 |
| `DeepseekV4VLMultiModalProcessor requires a tokenizer` | 已设 `language_model_only=True`；确认参数传入 |
| spawn worker 后 `ModuleNotFoundError: No module named 'acl'` | 从 `$OUT/tests` 启动并保留 `PYTHONPATH=$OUT/tests`，不要在 `model_smoke/` 目录内直接启动 |
| `HeadProbe` 无法导入 | `worker_extension_cls` 使用完整名 `model_smoke.run_llm_smoke.HeadProbe`，并确保 `PYTHONPATH` 含 `tests` |
| 模型加载 OOM | 使用 BF16 小专家配置；降低 `--gpu-mem` 无效时先确认没有其他进程占卡；不要恢复 384 experts/2304 FFN |
| `skip_tokenizer_init` 的 Traceback 警告 | 这是 vLLM 尝试取 tokenizer 的已捕获警告，后续用 `None` EOS 正常继续；只有出现 `[smoke] PASS`/exit 0 才算成功 |

---

## 9. 继续“完整模型级测试”的实施路线

当前**不存在**规格书 §10.5 的完整 Ascend e2e 文件：

```text
vllm-ascend/tests/e2e/pull_request/eight_card/test_dsv41_mqsmla_tp8.py
```

上游 NVIDIA `test_layers.py` 不能直接运行（依赖 `vllm.models.deepseek_v41.nvidia.*`、capability 103、CUDA graph/FlashInfer）。新环境若要完成正式验收，建议按以下顺序做。

### 阶段 A：同权重 TP1/TP8 数值对比（最高优先级）

1. **实现确定性全局权重 loader**
   - 参考上游 `test_layers.py::_fill`：按参数名做 CRC/seed，先生成全局权重；
   - 对 Q 相关参数、`sinks` 等按全局 64 头切给各 rank；
   - 不能继续使用 vLLM 原生 dummy loader：它按各 rank 本地形状独立随机初始化，TP1/TP8 权重不同。
2. **采集 TP1 64 头参考**
   - 固定 prompts/token ids、positions、KV 与 sparse indices；
   - 保存目标层 `residual`、attention output、`wo_b` 后 hidden、最终 logits；
   - 建议先只跑 prefill + 1 个 decode step，缩小定位范围。
3. **跑 TP8 并比较**
   - 每 rank 本地 MLA output 与全局 64 头参考的对应 head 切片比较；
   - `wo_b` + all-reduce 后的 hidden/logits 与 TP1 比较；
   - indices/lengths/block table 跨 rank 必须逐字节一致；
   - FA/FD metadata 只比较有定义字段，排除未初始化 tail padding。
4. **数值标准**
   - 起点参考上游五层测试：residual 中位数 <1%、P99 <5%；output 中位数 <2%、P99 <8%；单点最大 <15%；
   - 同时运行 stock 对照组；若 Ascend stock 自身波动更大，先记录并评审基线，不能用单算子 BF16 比较器替代模型级判断。

### 阶段 B：覆盖矩阵与 DSpark

- 请求数：1、2、8、16、32、64；
- 每请求 query rows：1（普通 decode）和 6（5 draft tokens 的 DSpark）；
- candidate source：ratio 1/2；
- DSpark target 与 draft 分别覆盖 mask、ratio、graph 模式；
- 覆盖 SWA、ratio-2 source、ratio-2 consumer、candidate source、ratio-1 consumer 五层拓扑。

### 阶段 C：1000 次 ACL Graph replay

- 连续 replay 1000 次，每轮确定性改变 lengths、indices、positions；
- 每 16 轮改变有效 KV 长度，同时保留无 FD 与强制 FD 场景；
- 用 `0xA5` 或 NaN 毒化 padding / 未使用输出区域；
- 不得每轮重复同一输入；
- 失败时收集：所有 rank 日志、native key、metadata、Q/sinks 形状、indices 摘要、HCCL 状态、replay 序号；
- 数值失败不重试；基础设施失败最多重试一次并保留首次日志。

### 完整 e2e 实现后的运行方式

只有当目标文件已按上述阶段实现并放入 vllm-ascend 后，才执行：

```bash
docker exec \
  -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  -e HCCL_CONNECT_TIMEOUT=180 -e HCCL_EXEC_TIMEOUT=1800 \
  -e CANNBOTDSL_NATIVE_BINARY_MODE=require \
  $CONTAINER bash -lc "
    cd /vllm-workspace/vllm-ascend
    python3 -m pytest -q -s \
      tests/e2e/pull_request/eight_card/test_dsv41_mqsmla_tp8.py
  " 2>&1 | tee $OUT/logs/newenv_full_model_tp8.log
```

测试文件内必须显式设置 HCCL timeout 与总测试 timeout；失败时保留各 rank 首次日志。
在该文件尚不存在时，这条命令**必然失败**，不能把它当作迁移后的第一步验证。

### 阶段 D：真实量化模型验证（建议与 A 并行提前做）

之前 FP8 dummy 权重在：

```text
dsa_v1._wo_a_bmm
  -> npu_transpose_quant_batchmatmul
IndexError: Dimension out of range ... got 2
```

尚未定性。新环境应优先：

1. 用真实 w4a8/w8a8 checkpoint 跑 TP1 单请求 prefill；
2. 若复现，保存完整 tensor shape、`wo_a` 权重/scale 形状、`support_fp8_attention`、`n_local_groups`；
3. 用合法量化权重的最小 `_wo_a_bmm` 用例判断是 dummy 权重/配置问题还是实际代码问题；
4. 在结论明确前，不要宣称真实量化模型的 TP8 已验收。

---

## 10. 性能复测（可选）

保持与历史数据相同口径，才能与 `profiles/perf/PERF_COMPARISON.md` 对比：

```bash
# 官方 64 头隔离包（若复制了 profiles/perf/official_site）
docker exec -e ASCEND_RT_VISIBLE_DEVICES=0 \
  -e CANNBOTDSL_NATIVE_BINARY_MODE=require \
  -e PYTHONPATH=$OUT/profiles/perf/official_site \
  $CONTAINER bash -lc "cd $OUT/tests && python3 bench_mqsmla_perf.py \
    --tag official64 --n1 64 --iters 30 --warmup 10"

# TP8 8 rank，稳态 inner=30
docker exec -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  -e HCCL_CONNECT_TIMEOUT=180 -e HCCL_IF_BASE_PORT=29466 \
  -e CANNBOTDSL_NATIVE_BINARY_MODE=require \
  $CONTAINER bash -lc "cd $OUT/tests && torchrun --nproc_per_node=8 \
    --master_port=29703 bench_mqsmla_perf.py \
    --tag tp8_x8_steady --n1 8 --iters 5 --warmup 3 --inner 30"
```

注意：

- 必须预热并用 `inner≥20` 连续调用；单次 event 计时会被 host 下发开销污染；
- 版本比较要在相邻时间段交替多轮，机器存在约 10% 的整体漂移；
- 历史结论仅是固定 KV/top-k、T≤96 的算子级结果（TP8 快约 7–11%），不是端到端加速。

---

## 11. 已知坑与迁移检查清单

### 11.1 脚本硬编码

当前以下路径写死在脚本中：

- `OUT=/home/s00910136/tilelang_adapt/TP_adapt_outdir`（`deploy_ds41.sh`、`run_verify.sh`）；
- `SITE=/usr/local/python3.12.13/lib/python3.12/site-packages/ops`（部署/AOT）；
- `tp8_harness.py` 的 `TESTS_DIR=.../ops-transformer/experimental/.../tests`；
- `bench_mqsmla_perf.py`、`aggregate_mqsmla_perf.py`、`finalize_mqsmla_perf.py` 的结果目录；
- 容器名 `shh_tilelang_adapt`（仅 `deploy_ds41.sh` / `run_verify.sh`）。

换路径时用 grep 定位并统一替换：

```bash
grep -rn "/home/s00910136\|/usr/local/python3.12.13\|shh_tilelang_adapt" \
  $OUT/tests --include="*.py" --include="*.sh"
```

### 11.2 附件中的 AOT 参数错误

`cannbot_dsl.aot.build()` 的 `collectors` 虽然是复数名，但实际要传**单个 Path**：

```python
build(collectors=SITE, ...)       # 正确
build(collectors=[SITE], ...)     # 错误：Path(list) -> TypeError
```

### 11.3 不要修改只读主线参考

`ops-transformer/attention/.../arch35/mixed_quant_sparse_flash_mla.py` 是回移参考，不应修改。`experimental/.../tests/metadata_python.py` 此前有未提交的测试侧改动；交付以 `patched/experimental/metadata_python.py` 为准。

### 11.4 最终 checklist

新环境交付/测试前逐项确认：

- [ ] CANN、Python、torch_npu、vLLM/vllm-ascend 版本已记录；
- [ ] 目标 NPU `Health=OK`，无他人大显存任务/温度 Alarm；
- [ ] 两个 ops 补丁已部署，`N1=64`；
- [ ] `_native_tp8_mqsmla` 有 72 个非空 `.so`，`__init__.py` 已注册；
- [ ] `cache_key.py` 与 `_runtime_distribution` 修复按需存在；
- [ ] vllm-ascend 两个补丁已按实际 commit 移植，3 个 TP8 UT 通过；
- [ ] 64 头回归、8 头等价、FD、graph 全部 PASS；
- [ ] require 模式 `NativeBinaryError=0`；
- [ ] 8 rank 分布式算子测试 ALL PASS（8 卡环境）；
- [ ] 五层模型 TP1/TP8 冒烟 PASS，TP8 八 rank 均为 8 本地头；
- [ ] 若声称“完整 TP8 验收”，已完成同权重 TP1 数值对比、DSpark 覆盖与 1000 replay；
- [ ] 若使用真实量化模型，已排除/确认 `_wo_a_bmm` 的 FP8 IndexError；
- [ ] 所有新日志保存到 `$OUT/logs/`，并记录镜像 ID、CANN、驱动和测试时间。

---

## 12. 回滚

```bash
# 此处 SITE 仍指 host shell 中定义的容器内 site-packages 路径；
# 外层双引号先展开 $SITE，容器内的 \$SITE 再用于后续命令。
docker exec $CONTAINER bash -lc "
SITE=$SITE
cp \$SITE/__init__.py.orig_before_tp8 \$SITE/__init__.py
cp \$SITE/mixed_quant_sparse_flash_mla.py.orig_before_tp8 \$SITE/mixed_quant_sparse_flash_mla.py
cp \$SITE/mixed_quant_sparse_flash_mla_metadata.py.orig_before_tp8 \$SITE/mixed_quant_sparse_flash_mla_metadata.py
rm -rf \$SITE/_native_tp8_mqsmla
rm -rf \$SITE/__pycache__
"
```

vllm-ascend 用 §6.2 备份的 `.orig_before_tp8` 恢复；`cache_key.py` 用 `.bak_tp8` 恢复。

---

## 13. 参考文档

- `TP_adapt_outdir/HANDOFF.md`：当前状态、已验证结论、阻塞项与证据日志；
- `TP_adapt_outdir/report/TP8_adaptation_report.md`：完整适配报告；
- `TP_adapt_outdir/patched/CHANGELOG.md`：逐文件修改与 Bug 1–4；
- `TP_adapt_outdir/report/bug3_bug4_fix_summary.md`：两个关键运行时 bug；
- `TP_adapt_outdir/profiles/perf/PERF_COMPARISON.md`：性能口径与结果；
- `design_TP_doc/mixed_quant_sparse_flash_mla_TP8_软件规格书.md`：§10 验证设计、§12 验收标准、§17 AOT 矩阵。
