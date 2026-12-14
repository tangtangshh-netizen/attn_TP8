# mqsmla 算子性能对比：官方 64 头 vs TP8 8 本地头

> 测量日期：2026-12-13；容器 `shh_tilelang_adapt`；Ascend 950PR；`CANNBOTDSL_NATIVE_BINARY_MODE=require`（双方均命中 AOT）。
> 原始数据：`profiles/perf/results/*.json`；汇总：`profiles/perf/perf_final.json`；日志：`profiles/perf/logs/`。

## 1. 口径（务必先读）

- **官方模式**：原始 DS41 包（baseline compute/metadata + 发货 `_native` 60 变体），`n1=64`。
  通过 `PYTHONPATH=profiles/perf/official_site` 加载隔离副本，未改动部署环境。
- **TP8 模式**：补丁版 `ops`，`n1=8`，每 rank 只取自己的连续 8 个 Q 头与 sinks；
  KV / block table / sparse indices / lengths / cu_seqlens 与官方**完全相同**。
- **补丁版 64 头**：同一份补丁源码，`n1=64`，用于隔离“补丁本身”的影响。
- 计时：NPU Event，预热后连续 `inner=30` 次调用取总时长/次数，重复 4–6 轮取中位数均值；
  metadata 与 attention op 分开，`combined = metadata + op`。**不含 HCCL、输出投影、CPU 组输入时间**。
- TP8 步延迟按规格书 §10.6 取 **8 个 rank 各自中位数的最大值**。
- 输入：`ORI_CMP_SPARSE`，`S2=4096, S2C=1024, K1=128, K2=512, seed=7`；
  `b16_s6` 为 B=16、每请求 6 query rows（T=96）；FD case 的 `fdUsedVecNum=44`。

## 2. 结论

**稳态下 TP8 的 8 本地头比官方 64 头快约 7–11%（attention kernel 段）；补丁本身对 64 头无可测回退（≤1%）。**

| 用例 | T (query rows) | FD | 官方 64 op (ms) | TP8 单 rank op (ms) | TP8×8 rank 最大 (ms) | 单 rank 加速 | 8-rank 步延迟加速 | 8-rank 耗时下降 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `b1_s1` | 1 | 0 | 0.288 | 0.260 | 0.264 | **1.110×** | **1.093×** | 8.5% |
| `b8_s1` | 8 | 0 | 0.288 | 0.260 | 0.264 | **1.110×** | **1.092×** | 8.4% |
| `b16_s6` | 96 | 0 | 0.288 | 0.264 | 0.268 | **1.093×** | **1.076×** | 7.0% |
| `fd_b1_s32` | 32 | 44 | 0.288 | 0.260 | 0.265 | **1.108×** | **1.089×** | 8.2% |

补充：
- metadata 构建约 **0.016–0.019 ms**，在 64/8 头之间基本无差异；combined 约比单 op 高 0.025–0.03 ms。
- 8 个 rank 间延迟差异很小（同一用例各 rank 中位数极差 < 0.01 ms）。
- 补丁版 64 头与官方 64 头的 6 轮交替 A/B（`inner=30`）均落在 **0.288–0.296 ms**，差异 ≤1%。

## 3. 测量过程中发现的计时陷阱

1. **单次 event 包裹一次调用**会混入明显的 host 下发/同步固定开销。早期用 `inner=1` 时，
   8 头在 T=96/128 看似比 64 头慢约 18%（0.38 vs 0.32 ms）；改为 `inner=20~30` 后该“回退”消失，
   稳态下 8 头在各 T 均更快。因此**不要用单次调用的 wall/event 时间做性能结论**。
2. **运行间存在约 10% 的整体性能漂移**。某一轮官方 64 为 0.287 ms、随后补丁 64 为 0.320 ms，
   看似 +11%；但 6 轮交替 A/B 后确认两者相同，0.32 ms 是暂时状态。跨时间段的单次采样不足以比较版本，
   必须相邻交替、多轮取配对结果。
3. 正确性 harness 里打印的 `comp=3541~5071 ms` 含首次调用/同步/可能的编译与输入准备，
   **不能**当作 kernel 延迟；本报告数据均来自预热后的稳态循环。

## 4. 适用边界（不要过度解读）

- 该测试固定了 KV 长度、sparse top-k 与 query 行数，只改变 **Q 头数（64→8）**，
  因此反映的是该算子在小头配置下的设备端收益，**不是** TP8 模型端到端加速比。
- TP8 模型还包含 HCCL、输出投影（`wo_a/wo_b`）、MoE、indexer 等；这些未计入。
- 未测长序列/大 batch/不同 KV 长度下的 compute-bound 区间；当前 shape 下算子更接近低负载、
  固定调度开销主导，头数减少带来的收益有限（~10%）。若 Q 行数或 KV 显著增大，需重新测量。
- 仅测 `return_softmax_lse=False`（TP8 实际配置）与 BF16 输入/KV；未测 LSE。
- 本报告不比较 32-bucket 与可能的 8-bucket（规格书 §10.6 明确：没有同输入/同地址模式/同 FD 配置时，
  不用 8/16 bucket 与 32 bucket 比较）。

## 5. 复现

```bash
O=/home/s00910136/tilelang_adapt/TP_adapt_outdir

# 官方 64 头（隔离包）
docker exec -e ASCEND_RT_VISIBLE_DEVICES=0 \
  -e CANNBOTDSL_NATIVE_BINARY_MODE=require \
  -e PYTHONPATH=$O/profiles/perf/official_site shh_tilelang_adapt bash -lc \
  "cd $O/tests && python3 bench_mqsmla_perf.py --tag official64 --n1 64 --iters 30 --warmup 10"

# TP8 8 头：8 rank 并发（步延迟取 max）
docker exec -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  -e HCCL_CONNECT_TIMEOUT=180 -e HCCL_IF_BASE_PORT=29466 \
  -e CANNBOTDSL_NATIVE_BINARY_MODE=require shh_tilelang_adapt bash -lc \
  "cd $O/tests && torchrun --nproc_per_node=8 --master_port=29703 \
     bench_mqsmla_perf.py --tag tp8_x8_steady --n1 8 --iters 5 --warmup 3 --inner 30"

# 汇总
python3 $O/tests/finalize_mqsmla_perf.py
```

> 正式对比建议沿用 `ab_off64_r*` / `ab_tp8_r*` 的相邻交替多轮方式（见 `logs/ab_off64_*`、`logs/ab_tp8_*`），
> 避免跨时间段漂移；`finalize_mqsmla_perf.py` 默认读取这些轮次。
