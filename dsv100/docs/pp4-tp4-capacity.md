# PP4×TP4 双机 16 卡：精度上限、离线可行性、以及为什么现在跑不了

写于 2026-11-24。本文回答三个问题：16 卡能跑到什么精度、能否完全离线、缺什么。

## 一、精度上限：真正的瓶颈是每 stage 的卡，不是总显存

### 模型规模（从 GGUF 张量表实测，不是估算）

```
TOTAL params = 551,880,949,208   (551.88 B)
  IQ1_M    60 张量  271.79 B   1.75 bpw
  IQ2_XXS  42 张量  190.25 B   2.06 bpw
  IQ2_XS   18 张量   81.54 B   2.31 bpw
  Q5_K    244 张量    7.75 B   5.50 bpw
  Q8_0     80 张量    0.37 B   8.50 bpw
  BF16     71 张量    0.14 B  16.00 bpw
  F32     489 张量    0.04 B  32.00 bpw
```

按架构常量核算：每层专家 `384 × 3 × 5120 × 2304 = 13.590 B` 参数，
× 40 层 = 543.58 B，占全模型 98.5%。**这个模型几乎全部是 MoE 专家。**
（`text_config`：40 层、hidden 5120、384 路由专家 top-6、1 共享专家、moe_inter 2304。）

### 关键约束：PP 按层切，专家是层内局部

PP4 把 40 层切成 4 段，每段 10 层。**专家不能跨 stage 池化** ——
第 3 层的专家只能待在持有第 3 层的那个 stage 上。所以「512 GB 聚合显存」
不等于「单层专家能用 512 GB」。每个 stage 只有自己的 4 卡 × 32 GB = **128 GB**。

（对比：PP2 每段 20 层，也是 4 卡 128 GB。PP4 的真正好处是每段层数减半，
不是显存变多。）

### 每卡专家占用（TP4 把层内专家四分片）

| 量化 | bpw | PP2（20 层/段） | **PP4（10 层/段）** | PP8（5 层/段） |
|---|---|---|---|---|
| IQ1_M | 1.75 | 14.9 GB | **7.4 GB** | 3.7 |
| IQ2_XXS（当前） | 2.06 | 17.5 GB | **8.7 GB** | 4.4 |
| IQ2_XS | 2.31 | 19.6 GB | **9.8 GB** | 4.9 |
| Q3_K_M | 3.91 | 33.2 GB ✗ | **16.6 GB** | 8.3 |
| Q4_K_M | 4.50 | 38.2 GB ✗ | **19.1 GB** | 9.6 |
| Q5_K_M | 5.67 | 48.2 GB ✗ | **24.1 GB** | 12.0 |
| Q6_K | 6.56 | 55.7 GB ✗ | **27.9 GB** | 13.9 |
| Q8_0 | 8.50 | 72.2 GB ✗ | **36.1 GB ✗** | 18.0 |
| BF16 | 16.00 | 135.9 GB ✗ | 67.9 GB ✗ | 34.0 ✗ |

卡上限 32 GB，实际可用约 30.7 GB（`gpu-memory-utilization: 0.96`），
还要留 drafter / lm_head / CUDA graph / KV，实测余量约 **6 GB**。

**结论：PP4×TP4 的精度上限是 Q6_K（27.9 GB/卡专家 + 约 6 GB 开销 = 33.9 GB，
已略超；实际安全线在 Q5_K_M 的 24.1 GB）**。Q8_0 与 BF16 在 PP4 下**放不下**。

### 那么「原始权重」呢

原始 checkpoint 是 `dtype: bfloat16` + `quantization_config: {quant_method: fp8,
expert_dtype: fp4, weight_block_size: [32,32]}`。BF16 全量 **1,103.8 GB**，
即使 16 卡聚合 512 GB 也不够 —— **必须走 CPU 卸载或 PP8/TP8 更细的切分**。
FP8 权重（约 552 GB）同样超过 512 GB 聚合。

### GPU+RAM 合并能救 BF16 吗：不能，有三个独立原因

1. **引擎没有给这个模型装卸载钩子。** `vllm/config/offload.py` 里
   `cpu_offload_gb` 是通用能力，但
   `grep -rn "offload\|uva" src-pp2/vllm/models/deepseek_v41/*.py` **返回空** ——
   专家权重根本不会被 offload。
2. **即使装上，带宽方向错了。** 该路径是 UVA 零拷贝，每轮前向都从 pinned
   host 内存取权重。V100 SXM2 的 CPU-GPU 链路是 **PCIe Gen3 x16**（约 8 GB/s
   实测），不是 NVLink。MoE 每 token 挑 6/384 专家，访问是稀疏且不可预测的，
   这类访问在 PCIe 上会把 decode 拖到无法接受。**这是为什么本机一直把
   Engram 103 GiB 放 page cache 而不是权重 offload。**
3. **算术也不成立。** 每台 host 376 GiB RAM × 2 = 752 GiB，但要同时容纳
   Engram 103 GiB × 2 台 + 操作系统 + page cache 回收压力。BF16 需要 1,103.8 GB，
   减去 512 GB 显存还差 **592 GB**，两台 host 的 RAM 在扣掉 Engram 后
   只剩约 546 GiB —— **不够**。

**所以「提高精度」的现实上界是 Q5_K_M（每卡 24.1 GB 专家），而不是原始权重。**
原始 BF16 需要 PP8/TP8 级别的切分（每段 5 层），而 PP8 的每段只有 4 卡 ——
那已经不是 16 卡能覆盖的形态了。

### 还要加上 Engram

`DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf` = **110,595,290,816 B = 103.0 GiB**，
不是权重的一部分，必须额外驻留。当前 PP2 部署里它走 host 内存 / page cache
（这也是冷启动慢的原因：page cache 冷时首基准只有 12 tok/s）。

### 汇总容量

| 资源 | 数量 |
|---|---|
| 16 卡 VRAM | 512 GB 聚合，但 PP4 单 stage 仅 **128 GB** |
| 2 台 host RAM | 752 GiB（376 × 2） |
| 当前权重 | 138,238,893,056 B = 128.7 GiB |
| Engram | 103.0 GiB |
| mmproj | 972,208,096 B = 0.91 GiB |
| **当前合计装机** | **232.6 GiB** |

### 现在为什么跑不了：一行硬断言

`src-pp2/vllm/models/deepseek_v41/model.py:1366`：

```python
or p.pipeline_parallel_size not in (1, 2)      # <-- PP4 被拒
```

整段（`:1365-1390`）要求同时满足：CUDA、SM70、FP16、TP=4、PP∈{1,2}、DP=1、
无专家并行、`max_num_seqs` 在 1..4（或多请求关闭时 ==1）、同步调度、
`max_num_batched_tokens ≤ 16384`、`max_model_len ≤ 524288`（PACKED_KV）。

另有 `:1406`：`tuple(c.kv_source_layer_ids) != (2, 8, 14, 20)` 也直接 raise。
**层 20 正好落在 PP4 的边界上**（40 层四等分为 0-9 / 10-19 / 20-29 / 30-39），
所以改 PP4 必须同时重新推导 `kv_source_layer_ids`，代码里为此留了
`VLLM_V41_PP_BOUNDARY_SIM`（`:502`、`:972-974`、`:1081-1084`）。

### 12 卡方案作者自己拒绝 4 段

`StagePlan` **只接受**：1 段；2 段在层 20 切；3 段在层 14 和 28 切。
「其余组合都带理由拒绝」（`docs/ARCHITECTURE.md:90-94`）。
**16 卡 / 4 段流水线在该设计里是被明确拒绝的**，不能把它当成 12 卡方案的延伸。

PP4×TP4 唯一的存在形式是上游 1Cat-vLLM PR #1482：四个节点、走 InfiniBand、
**另一个调度器**（「它的 79 个开关名字里，我们一个都没有」，
`UPSTREAM-REVIEW-20261117.md:31-32`），该仓库作者从未构建过。

### 多机的前提条件当前不成立

```
mlx5_0: 1: DOWN          mlx5_1: 1: DOWN          (phys_state: Disabled)
唯一 UP 的口: enp142s0f1  192.168.3.155/24  1000 Mbps
```

IB 口全 DOWN，只有 1 Gbps 以太网。PP4 每步都要在 stage 之间传 hidden states
（hidden 5120 × 2 字节 = 10 KB 每 token），1 Gbps 下吞吐会被通信锁死。
**先解决网络，再谈 PP4。**

## 二、完全离线：能，但「起服」和「从零安装」是两件事

### 起服：零网络

当前引擎已经 air-gapped 运行。设 `VLLM_NO_USAGE_STATS=1`，
`XDG_CACHE_HOME` / `FLASHINFER_WORKSPACE_BASE` / `TRITON_CACHE_DIR`
全部指向本地 `run-pp2/cache`，不触网。12 卡仓库亦明确「downloads nothing」。

### 从零安装一台新机：需要下面全部

| 类别 | 内容 | 体积 |
|---|---|---|
| 权重组 | 目标量化的 GFUF 分片 + `mmproj-*.gguf` + Engram GGUF | 232.6 GiB（当前）|
| tokenizer/config | `/opt/dsv100-models/base/`：`config.json`(3,311 B)、`tokenizer.json`(6,367,257 B)、`tokenizer_config.json`(801 B)、`chat_template.jinja`(16,722 B)、`model.safetensors.index.json`(7,470,294 B)、`dspark/`、`encoding/` | 7.5 GB |
| 生成物 | `dspark-v41/`（**不在任何上游仓库**，须 `python -m benchmarks.deepseek_v41.prepare_dspark` 生成）| 196 K |
| 引擎 | `/opt/dsv100-bundle/`（deb + wheelhouse + 源码 + artifacts）| 10 GB |
| 内核缓存 | `run-pp2/cache`：Triton `cache/triton`、FlashInfer workspace、`XDG_CONFIG_HOME` | **303 MB** |
| venv | `.venv-pp2`（198 wheel + vLLM wheel）| 见 wheelhouse |
| NCCL | 仓库钉 2.27.5 | 含在 wheelhouse |
| 驱动 | `nvidia-driver-cuda` 580.196.07（最后支持 Volta 的分支）| 在 `packages/` |
| CUDA | 12.8（CUDA 13 已移除 sm_70）| 在 `packages/` |

### 两个必须纠正的点

1. **`/opt/dsv100-bundle` 需要重新生成**：现有 tarball
   `src-pp2-fa6521e8f112-t07m15.tar.gz`（63,475,532 B）**早于 `b055c9369`**，
   不含 T07。若离线包要携带三会话并发，必须重新打包并更新 `SHA256SUMS`。

2. **`base/` 里的 safetensors 是 drafter 的，不是主权重**：
   `model.safetensors.index.json` 存在但主模型 safetensors **不在**
   （只有 `dspark/model-0004{4,5,6}-of-00048.safetensors`）。
   主权重只有 GGUF。所以 `base/` 只是 tokenizer/config，**不能当 BF16 权重用**。

### 迁移步骤（见 `docs/offline-bundle.md`）

拷贝 bundle（10 GB）+ models（249 GB）+ `/opt/dsv100-tools/`，
装 CUDA 12.8，`install-offline.sh all`，核对 `verify` 全绿，起服。

## 三、无缝衔接：这三件事的依赖顺序

```
① 网络（IB 或至少 10 GbE）  ── 多机 PP4 的物理前提
        ↓
② 放松 model.py:1366 的 PP∈{1,2}  ── 并重新推导 kv_source_layer_ids（层 20 在边界上）
        ↓
③ 选量化（Q5_K_M 安全，Q6_K 勉强）── 每卡 24.1 / 27.9 GB 专家
        ↓
④ boot-gate.py 预检 → 起服 → determinism.sh 确认输出未变
```

**推荐先做 ①**。没有可用的 stage 间互联，②③④ 全部无意义 ——
PP4 的收益（每卡专家减半）只有在 stage 间能快速传 hidden states 时才成立。

---

## 四、2026-11-28 双机 16 卡原版 Safetensors `PP4×TP4` 实装与验收记录

上述前提条件已在 `gpu19`（Node 0，`172.31.0.1`）与 `gpu18`（Node 1，`172.31.0.2`）全部打通并完成实测验收：

1. **100G InfiniBand 互联**：双机 `ibp183s0f0`（`mlx5_0:1`）直连 UP，配置 `NCCL_SOCKET_IFNAME=ibp183s0f0`、`NCCL_IB_HCA=mlx5_0:1`、`NCCL_P2P_LEVEL=NVL`。
2. **原版混合精度 Safetensors 全驻留（`VLLM_V41_NATIVE=1`）**：
   - 官方 48 分片 checkpoint（`475.24 GiB`：稠密层 FP8 32×32 UE8M0 + 路由专家 MXFP4 + BF16/FP32）并非 1.1 TB 全 BF16；按 `VLLM_PP_LAYER_PARTITION=8,12,12,8` 切为 4 个 PP stage 后，16 张 V100-SXM2-32GB 完全装下全部权重（PP0 含 5 GiB HBM2 隔离带用 `23.3 GiB`、PP1 用 `25.0 GiB`、PP2 用 `24.2 GiB`、PP3 含 LM Head 与 DSpark drafter 用 `20.3 GiB`）。
   - `gpu19` 上的 `engram-01.rows`（95 GiB）与 `engram-14.rows`（95 GiB）共 190 GiB 全量预热常驻 host page cache。
3. **性能与功能实测结果**：
   - **单流（`bench_client.py` 512 tokens，`temperature=0`）**：四题平均 **177.38 tok/s**（20.65 ms/轮，3.693 tok/轮），其中 SQL/Pandas **236.73 tok/s**、Python LRU **202.52 tok/s**、B+ Tree **162.70 tok/s**、三峡散文 **107.57 tok/s**。
   - **多并发（`conc_bench.py`，`VLLM_V41_BATCH=1` + `VLLM_V41_PP_MICRO=1`）**：$N=1$ 聚合 **206.3 tok/s** → $N=2$ **239.1 tok/s** → $N=4$ **305.3 tok/s** → $N=8$ **462.9 tok/s**（单请求均速 70.3–72.0 tok/s，TTFT 0.18–0.68 s）。
   - **原生多模态视觉（`VLLM_V41_VISION=1`）**：PP0 直接从原版 safetensors 加载 `V41VisionTower` 与 40 层 `bias_vl`，`carrots.jpeg` 与 `corn.jpeg`（40.9 tok/s e2e）图文识别均一次通过。
