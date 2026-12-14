# mixed_quant_sparse_flash_mla：Ascend950 TileLang 算子设计

- 目标平台：Ascend 950PR_957c；NpuArch=3510，来源为 `ascendc-env-check/scripts/get_npu_arch.py --json`（asys，退出码 0）
- 目标后端：AscendC，运行时由 `TILELANG_DEFAULT_TARGET=ascend` 选择，源码不固定 target
- 源码环境：容器内实际导入 TileLang 0.1.15（`/usr/local/python3.12.13/lib/python3.12/site-packages/tilelang`）；API 以该安装包为准。参考 `tilelang-ascend/examples` 与 `ops-tilelang` 浅克隆源码；后者 commit 在验证记录中登记。GitHub TileLang 主仓浅克隆超时，未将其记为就绪
- 编译配置：TileLang JIT → Ascend codegen → AscendC/`ascend` execution；不使用 CUDA/PTO 假设

## 1. 算子定义与支持范围

### 1.1 计算语义与接口规格

本实现翻译 DS41 `quant_mode=1`、`layout_q=TND`、`layout_kv=PA_BBND` 的显式稀疏 MLA。TP8 的 Q、O、sinks 均只含本地 8 个 head；算子内没有 rank、HCCL、head all-gather 或 KV 分片通信。

对 query row `r`、本地 head `h`，令有效 ORI/CMP index 前缀依次为 `I_s[0:L_s)`。每个 index 是 batch 内逻辑 KV token，经对应 block table 映射到物理 page。KV 解码为 BF16 后计算：

```text
m_init = sinks[h]
l_init = 1
o_init[d] = 0
每 128-token tile:
    score[t] = sum_d(q[r,h,d] * k[t,d]) * softmax_scale
    tile_max = max(max_t score[t], 0)
    m_new = max(m_old, tile_max)
    alpha = exp(m_old - m_new)
    p[t] = exp(score[t] - m_new)（无效位置为 0）
    l = alpha*l_old + sum_t p[t]
    o[d] = alpha*o_old[d] + sum_t BF16(p[t]) * k[t,d]
输出:
    out[r,h,d] = BF16(o[d] / l)
    lse[0,r,h] = m_final + log(l)
```

概率的分母累加使用 FP32 `p`，PV 使用舍入到 BF16 的 `p`，与 `mqsmla_cpu_benchmark` 一致。128-token tile 的 max 先与 0 比较，不能改成逐 token max。没有任何有效 token 时，`o=0`、`l=1`，因此 output 精确为 0、LSE 为 sink。

权威参考：

- `TP_adapt_outdir/patched/ops_pkg/mixed_quant_sparse_flash_mla.py`：公开 schema、544/320-byte record 和 TP8 地址边界。
- `ops-transformer/experimental/attention/mixed_quant_sparse_flash_mla_dsl/tests/mqsmla_golden.py`：`mqsmla_cpu_benchmark`、`make_inputs`、`pack_pa_layout`、`dequant_group`、E2M1 码点表。
- `TP_adapt_outdir/HANDOFF.md`：TP8 `N1=8`、无 head padding、FD workspace 不属于公开数学接口。

| 参数 | shape / dtype / stride 或 layout | 含义与约束 |
|---|---|---|
| `q` | `[T,H,512]` BF16 contiguous | 本 rank 的 Q；首批 `H=8`，实现也允许编译期固定其他正 H |
| `sinks` | `[H]` FP32 contiguous | 与本地 head 顺序一致 |
| `ori_kv` | `[P_o,BS_o,1,544]` uint8；kernel 使用其 E4M3/BF16 byte views | 必需；前 512 字节 FP8 数据，后 32 字节为 16 个 BF16 group32 scale |
| `cmp_kv` | `[P_c,BS_c,1,320]` uint8；kernel 使用 uint8/BF16 views | 可选；前 256 字节为 packed E2M1，后 64 字节为 32 个 BF16 group16 scale；偶元素在低 nibble |
| `ori_sparse_indices` | `[T,1,K_o]` INT32 | 每行 ORI 逻辑 token index；负值只可位于有效前缀之外 |
| `cmp_sparse_indices` | `[T,1,K_c]` INT32 | 可选 CMP index |
| `ori_topk_length` | `[T,1]` INT32 或 None | 有效前缀长度；None 表示 `K_o` |
| `cmp_topk_length` | `[T,1]` INT32 或 None | 可选 CMP 有效前缀长度；None 表示 `K_c` |
| `ori_block_table` | `[B,W_o]` INT32 | batch 内逻辑 page → 物理 page |
| `cmp_block_table` | `[B,W_c]` INT32 | CMP page 映射 |
| `cu_seqlens_q` | `[B+1]` INT32，末项为 T | row → batch；本批输入无 query padding |
| `metadata` | `[1024]` INT32 | 保持 DS41 两阶段调用 ABI；校验存在性和形状。本实现自行遍历显式 index，不消费 FA/FD task range |
| `softmax_scale` | Python/FP32 scalar | 必须为正且有限；默认 `512**-0.5` |
| `return_softmax_lse` | bool | kernel 计算 LSE；false 时公开包装返回空 FP32 tensor，与原接口一致 |
| 返回 | `(out [T,H,512] BF16, lse [1,T,H] FP32)` | 输出形状跟随真实 H，不补到 64 |

`seqused_q`、`seqused_ori_kv`、`seqused_cmp_kv` 保持可接收，因为原 DS41 compute 只校验其形状、不传入设备。其他 mask/window/ratio 参数不属于本函数签名，未识别关键字直接报错，不会被静默忽略。此 DS41 显式 sparse golden 中，有效 token 完全由 index 前缀和 length 决定；不能套用另一套 `deepseek_v4/sparse_flash_mla` 示例的 sliding-window 或 ratio 二次过滤。若调用方提供额外 dense-KV/mask 语义而非上述 ABI，必须另行实现，不在本设计内。

### 1.2 指定 case

| case ID | 各输入 shape / dtype | 属性与布局 | 预期输出 shape / dtype |
|---|---|---|---|
| C1 ORI small | B=1,T=2,H=8,K_o=128,K_c=0,S2=4096；ORI BS=64，P 由打包器决定 | `ORI_SPARSE`, seed=7, 全 128 有效 index, quant_mode=1 | out `[2,8,512]` BF16；lse `[1,2,8]` FP32 |
| C2 ORI+CMP small | B=1,T=2,H=8,K_o=128,K_c=512,S2C=1024；两侧 BS=64 | `ORI_CMP_SPARSE`, seed=7, ORI/CMP 前缀均为全宽 | out/LSE 同 C1 |
| C3 原强制 FD 形状 | B=1,T=32,H=8，其余同 C2 | 与交接中 `fdUsedVecNum=44` 的输入形状一致；TileLang 不分 FD，因此只要求数学等价，不伪造 FD 计数 | out `[32,8,512]`；lse `[1,32,8]` |
| C4 前缀/空行/多 batch | B=2,T=3,H=8,K_o=128,K_c=512；显式 lengths 包含 0、短前缀和全宽 | 一个 row 两侧均为 0；至少一个 row 的 ORI/CMP tile 非整除 128；验证 page table 的 batch 映射 | out `[3,8,512]`；空 row 精确零；LSE 逐 head 对 sink |
| C5 TP8 全局分片 | 同一固定 64-head q/sinks，连续切为 8 个 `[T,8,512]`/`[8]` 分片；复用 C2 输入 | shard `r=0..7`，无 head padding、无通信 | 8 个输出拼接后 `[T,64,512]`，与 CPU/原生 64-head 对应切片比较 |

编译期固定：`D=512`、tile width 128、两侧 record width、`H`、`T`、`K_o/K_c` 和 page size。运行时标量：block table/index/length/cu 内容和 `softmax_scale`。首次 JIT 以这些形状为 cache key；ACL Graph 使用同一形状重放。

## 2. 算法与实现架构

### 2.1 算法、执行模式与 kernel 划分

采用两个 TileLang 阶段：gather/dequant 程序负责一个 `(row,index_column)`，attention 程序负责一个 `(row,head)`。gather 将 ORI/CMP 分别写入按 128 对齐的行级 BF16 workspace，并显式将实际 index 宽度之外及 `col>=length` 的补齐列写零。attention 顺序处理 ORI 与 CMP 的有效前缀，每 128 个 index 形成一个 online-softmax tile。Q 只读一次并缓存；每个有效 K token 在 QK 与 PV 阶段分别从 workspace 读取一次。

| 计算阶段 | 子公式与依赖 | kernel / 执行单元 | 中间结果 |
|---|---|---|---|
| row/batch 映射 | 扫描 `cu_seqlens_q` 找到 row 所属 batch | SIMT 标量控制流 | `b` |
| Q 加载 | 复制 `q[r,h,:]` 到 UB | MTE/Vector copy | `q_ub[512]` BF16 |
| 单 token gather/dequant | `idx → page/offset → physical`，读取 record 和 inline scale；非法/补齐列写零 | gather kernel：标量地址、MTE copy、`SimtVF` 解码 | `workspace[T,W_pad,512]` BF16 |
| QK | 从 workspace 读取 K，512 个乘积的 FP32 归约 | `SimtVF` + `Parallel(512)` + `reduce_sum` | `product_ub[512]`, `scores[128]` |
| tile softmax | tile max、clamp0、rescale、exp、概率和 | SIMT + UB reduce | `m/l/alpha`, `prob[128]` |
| PV | 概率舍入 BF16，对 512 个 D 分量累加 | `Parallel(512)`，token 串行 | `acc_ub[512]` FP32 |
| 写出 | 除以 l、转 BF16；保存 LSE | Vector copy | `out`, `lse` |

这是正确性优先结构，不宣称达到 DS41 Cube QK/PV 或 FD 性能。不同 `(row,head)` 写不同输出，不存在归约竞争或原子写。FD 只是原实现的跨核 split-KV/workspace 调度，不是新算法必须复制的数学阶段。

### 2.2 数值精度与初始化

- Q、KV 码值、scale 和最终输出使用 BF16/原存储格式；QK 乘积、指数、分母、累加器和 LSE 使用 FP32。
- ORI：E4M3 码值先转 BF16，与 BF16 group32 scale 相乘并舍入到 BF16，再进入 FP32 QK/PV。
- CMP：低/高 nibble 分别为偶/奇元素；E2M1 码点按 `[0,.5,1,1.5,2,3,4,6,-0,-.5,-1,-1.5,-2,-3,-4,-6]` 解码，再乘 group16 BF16 scale 并舍入 BF16。
- `m=sinks[h]`、`l=1`、`acc=0`。每个满/部分 128-token tile 计算有效 score 的 max，再与 0 取 max；无效 lane 初始化为 `-inf` 且不参与 QK。
- `alpha=exp(m_old-m_new)`；先 rescale `l` 和 `acc`，再累加当前 tile。概率分母使用未舍入 exp 的和；PV 前逐值转为 BF16。
- 最终除法在 FP32 中进行，输出转 BF16。LSE 为 `m+log(l)`，不在返回时额外缩放。

### 2.3 调用接口与工程集成

交付目录：`cannbot_gen_workdir/mixed_quant_sparse_flash_mla/`。

- `mixed_quant_sparse_flash_mla.py`：仅包含 kernel、builder 和 host 包装，不含测试或 golden。
- `test_mixed_quant_sparse_flash_mla.py`：复用 DS41 测试 golden 生成输入并执行精度断言。

`mixed_quant_sparse_flash_mla_tilelang(q, **kw)` 接受与测试所用 DS41 函数相同的主要关键字。None length 由 host 用已知 index 宽度生成全满前缀；缺失 CMP 时不启动 CMP gather。上述元数据准备不执行 attention 数学。若调用方提供 `out`/`lse`，将 JIT 返回值复制到这些既有 tensor 并返回原对象；否则返回新分配结果。

workspace 形状为 `[T, ceil(K_o/128)*128 + ceil(K_c/128)*128, 512]` BF16，由每次调用分配；其 padding 由 gather kernel 写零，不依赖 PyTorch `zeros`。它是 kernel 间的行级 KV 数据中转，不是 DS41 FD partial-output workspace。host 只分配存储，不执行 gather、decode 或 attention 数学。

## 3. Tiling、数据流与资源规划

### 3.1 分块与任务映射

| 适用 case ID | 初始 tile / 分派条件 | task/core 映射 | 流水级数与 buffer 版本数 |
|---|---|---|---|
| C1–C5 | D=512；score tile=128；每 token 全 D | grid=`T*H`；pid 解码 `row=pid//H`, `h=pid%H` | 无手动流水；每 task 一份 UB，单版本 |

每行/head 的输出仅由该 task 写。row→batch 通过 `cu_seqlens_q` 的 B 次顺序比较获得。`length` 决定实际 index 数；外层按 `start=0,128,...` 直到 length，内层最多 128 个 token。目标 T 为 2、3 或 32，H=8，共 16、24 或 256 个独立任务，足以提供设备级并行；不在本阶段增加跨 head 共享 KV 的协同任务。

### 3.2 Buffer 布局与容量计算

| Buffer | 物理 shape / dtype | 存储层级及所属核 | 版本数 / 生命周期 | 字节占用 |
|---|---|---|---|---|
| `q_ub` | `[512]` BF16 | 每 task UB | 1，Q 加载至最终 | 1,024 |
| `k_ub` | `[512]` BF16 | 每 task UB | 1，token 内复用 | 1,024 |
| `product_ub` | `[512]` FP32 | 每 task UB | 1，QK 临时 | 2,048 |
| `acc_ub` | `[512]` FP32 | 每 task UB | 1，跨 token/tile 存活 | 2,048 |
| `scores/prob` | `[128]` FP32 | 每 task UB | 1，score→exp 原地复用 | 512 |
| ORI/CMP scales | `[32]` BF16 上界 | 每 task UB | 1，单 token | 64 |
| 标量状态与 reduce | 若干 `[1]` FP32/INT32 | 每 task UB | 1 | <256 |
| 输出临时 | `[512]` BF16 | 每 task UB | 1，写出前 | 1,024 |

显式数组约 8 KB/task；最终以编译器 UB 规划报告和实际编译结果为准。

| 存储层级及所属核 | 峰值占用计算式与结果 | 可用容量及来源 | 可行性结论与成立条件 |
|---|---|---|---|
| UB / 每个 vector task | 约 8 KB 显式 buffer + 编译器临时与对齐余量 | `torch.npu.get_device_properties(0)`：`ubuf_size=221184` bytes（216 KiB） | 容量充足；若编译器为 512-lane reduction 分配额外临时区，以实际 lowering 为准，不使用 L1/L0 |
| L1/L0A/L0B/L0C | 0 | 纯 Vector/SIMT 方案 | 不涉及 Cube 资源预算 |

实测设备另有 `cube_core_num=28`、`vector_core_num=56`、L2=112 MiB；本方案不将其当作每 task 的私有容量。

### 3.3 数据搬运与同步

| 数据流阶段 | 源 buffer → 目标 buffer | 执行单元 / 关键 API | 数据依赖与复用条件 |
|---|---|---|---|
| Q | GM `q[row,h,:]` → `q_ub` | `T.copy` | 进入 token 循环前完成 |
| index/table | GM scalar → 地址计算 | 标量 load | 每次 gather 前计算 page/offset |
| KV data/scale | 物理 page 连续 row → gather UB；解码后 → GM workspace | `T.copy` + `SimtVF`；ORI 解释 E4M3，CMP 解 nibble | 每个 `(row,col)` 独立写 workspace；padding 也由 gather 写零 |
| workspace KV | GM `workspace[row,...]` → `k_ub` | attention 阶段 `T.copy` | QK 与 PV 各读取一次；不同 head 只读共享同一行 |
| QK/PV | UB → UB | `SimtVF`, `Parallel`, `reduce_sum` | 每个 score 完成后才做 tile max；概率完成后才 rescale/PV |
| O/LSE | UB → GM | `T.copy`/scalar store | 最终除法和类型转换后写出 |

TileLang ascent pipeline 负责 copy/vector 依赖；同一 SimtVF 内若跨 Parallel 阶段共享 scalar state，则在阶段边界使用已核实的同步原语或改写为单线程持有状态，不假设不同线程同时看到未同步标量。

### 3.4 边界处理与计算骨架

对每个 tile，`count=min(128,length-start)`；`t>=count` 不读取 index/KV，score 设 `-inf`、probability 设 0。length=0 时跳过所有 side/tile，保留 sink/初始状态。无效 index `-1` 若位于有效前缀内属于非法输入，按原契约由调用方保证；kernel 不将其静默映射到 page 0。

```text
pid → row,h; b = batch_from_cu(row)
load q; m=sinks[h]; l=1; acc=0
for side in [ori, cmp] when present:
    for start in range(0, length, 128):
        scores[0:128] = -inf
        for t < count:
            logical=indices[row,0,start+t]
            physical=table[b,logical//BS]
            decode KV[physical,logical%BS] → k_ub
            scores[t] = dot(q,k_ub)*scale
        tile_max=max(reduce_max(scores),0)
        m_new=max(m,tile_max); alpha=exp(m-m_new)
        for d: acc[d]*=alpha
        p=exp(scores-m_new), invalid=0
        l=alpha*l+sum(p)
        for t<count:
            decode same token again
            for d: acc[d]+=BF16(p[t])*k[d]
        m=m_new
out=BF16(acc/l); lse=m+log(l)
```

## 4. API 依据与性能分析

### 4.1 关键 API 与参考实现

| 设计决策 / API | 用法与限制 | 来源文件 / 函数或类 |
|---|---|---|
| Ascend JIT 不固定 target | `@tilelang.jit(out_idx=[-2,-1])`，无 `target=`；启动时读 `TILELANG_DEFAULT_TARGET` | 容器 `tilelang/jit/__init__.py:94-138` |
| 1-D grid | `with T.Kernel(T*H) as pid`；不是 CUDA threads 语义 | 容器 `tilelang/ascend/language/kernel.py:138-172` |
| SIMT 与并行循环 | `with T.SimtVF(threads=128): for d in T.Parallel(512)` | `project_start/tests/tl_smoke.py`；`tilelang/language/loop.py` |
| UB reduction | `T.reduce_sum(product, scalar, dim=0, clear=True)`；Ascend 在 SimtVF 共享 UB 路径直接降低 | 容器 `tilelang/ascend/language/reduce_op.py:43-112` |
| paged GM copy | 用动态 `physical,offset` 索引 `kv[phys,off,0,:width]` 后 `T.copy` | `tilelang-ascend/examples/flash_attention/paged_flash_attn_bhsd.py:92-97` |
| 在线 softmax 状态 | sink 初始化、exp/rescale、BF16 probability PV | `mqsmla_golden.py:178-234` |
| E2M1 解码 | 低 nibble 偶元素，码点表与 golden 完全一致 | `mqsmla_golden.py:23-42,73-95,127-146` |

### 4.2 性能考虑

未指定性能目标，不设置加速比门槛。当前设计每个 head 独立重读 KV，且 QK/PV 为标量线程上的串行 D 归约，预计不是高性能实现；不得与 DS41 的 Cube+FD kernel 直接比较后宣称翻译已完成性能对齐。性能测量需另行记录实际 kernel 时间、去除输入生成和 CPU golden。

## 5. 指定 case 的精度验证

### 5.1 验证用例与流程

| 指定 case ID | 输入生成方式 | Golden / 比较规则 |
|---|---|---|
| C1 | `make_inputs(ORI_SPARSE,B=1,S1=2,S2=4096,n1=8,ori_topk=128,seed=7)` + `pack_pa_layout(BS=64)` | G1/G2 |
| C2 | `make_inputs(ORI_CMP_SPARSE,S1=2,S2=4096,S2C=1024,ori_topk=128,cmp_topk=512,seed=7)` | G1/G2 |
| C3 | 同 C2，`S1=32` | G1/G2；记录该形状在原生 metadata 上的 FD 计数，但不要求 TileLang 产生相同计数 |
| C4 | B=2、每 request q len 合计 T=3；显式 ORI/CMP lengths 覆盖 0、非 128 整除短前缀、全宽 | G1/G2 + empty exact-zero + LSE sink |
| C5 | 固定全局 q/sinks，连续 8 分片；复用 C2 的 KV/indices | 分片 CPU golden + 可选原生 64-head 全局切片 |

- Golden：`mqsmla_cpu_benchmark(ref_slice, return_softmax_lse=True)`。在每个分片上将 `q/sinks/n1` 同步替换为该分片，不能只切 q 而保留 64 sinks。
- 验证流程：CPU 生成同一 `ref` 和物理 PA；将完全相同的 tensor 上传 NPU；调用本 TileLang 包装；同步后将 out/LSE 转回 CPU。先检查 shape/dtype，再比较数值。原生 64-head 对照使用同一 seed 和 `pack_pa_layout`，仅作为第二参考，不替换 CPU golden。

### 5.2 精度标准

| 输出 / 适用 case | 比较指标与定义 | 判定条件及具体阈值 | 标准来源 |
|---|---|---|---|
| BF16 output / C1–C5 | DS41 comparator：`diff<=atol+rtol*abs(g)` 或 `rel<10`；`rtol=0.0078125`, `atol=1e-4`；合格率需 ≥99.5%，最大绝对误差同时记录 | 每 case pass rate ≥99.5%，最大相对误差 <10，无未预期 NaN | TP8 规格 §18.1、`tp8_harness.bf16_pass` |
| 空 row output / C4 | 对所有本地 head、D 统计非零元素 | 精确 `count_nonzero==0` | TP8 规格 §18.1 |
| LSE / C1–C5 | FP32 `max_abs(lse-golden)` | 目标 `<1e-5`（规格对已发布 LSE 的要求）；若设备 exp/log 实现导致差异，必须如实记录，不得静默放宽 | TP8 规格 §18.1 |
| 空 row LSE / C4 | 每 head 与 `sinks[h]` 精确比较；有限 sink 时应有限 | `max_abs==0`；`-inf` sink 保持 `-inf` | TP8 规格 §18.1 |
| 输出形状 / C1–C5 | `tuple(out.shape)==(T,H,512)`，H=8；不得分配 64-head 输出 | 完全相等 | TP8 规格 §4.1/§7.3 |

## 6. 设计约束与实现建议

### 6.1 技术假设与依赖（按需）

| 假设或依赖 | 对方案的影响 | 核实方法或替代方案 |
|---|---|---|
| DS41 测试 golden 的 ORI/CMP 有效集合等于显式 index 的前 `topk_length` 项 | 若实际 vLLM 还依赖额外 window/causal 过滤，本实现会多读 token | 已由 `mqsmla_cpu_benchmark` 核实；接入 vLLM 前需用其真实 metadata/indices 再做端到端对照 |
| `T.copy` 支持动态 page/offset 的连续 row slice，SIMT reduction 可降低当前安装版本 | 决定 gather/QK 代码形态 | 以最小 NPU 编译运行验证；失败时沿实际 API/lowering 修正，不切换目标后端 |
| CMP scale 与 packed data 在同一 row 的固定偏移 | 决定 view 形状 | 已由 `pack_pa_layout` 和 DS41 常量核实：BF16 scale 起点 128（CMP）/256（ORI） |

### 6.2 实现建议与可调参数

必须保持：真实 H 寻址、连续 head 分片、544/320-byte 布局、BF16 probability PV、128-token tile max-clamp0、有效前缀和空行语义、无通信。

可调参数：`threads`、每线程负责的 D 分量、是否缓存整 tile KV、任务拆分和后续 Cube 化。调整后需重算 UB 预算并重新跑 C1–C5。先打通 ORI，再增加 CMP、部分长度和全部分片；每次只改变一个可验证单元。

### 6.3 修订说明（仅修订时填写）

初始设计。实现阶段将单次 row/head kernel 调整为 gather/dequant + row/head attention 两阶段，并增加行级 BF16 KV workspace；原因是将两种 record 格式的 gather/解码与在线 attention 分离，保持 attention 数据形状单一。workspace 不承载 FD 部分输出，padding 由 gather kernel 初始化。
