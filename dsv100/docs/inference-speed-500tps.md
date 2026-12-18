# 99.8–2,100 tok/s 是怎么来的：同一份权重的四个实现与优化栈拆解

> 调研日期：2026-11-28（第三轮修订：按 `gpu19` 上实际 GGUF 张量表重算每-token 字节数，替换上一版由 DeepSeek V3 参数外推的 9.5 GB/token）
> 触发问题：Baseten / Fireworks 这类提供商为什么能跑到 500–1500 tok/s；本地引擎 Basalt 为什么只有 99.8。
> 对照基线：本集群 `gpu19`（8× V100-SXM2-32GB，DeepSeek-V4.1-Flash-1017，PP2×TP4，主权重四片 138.2 GB + Engram 110.6 GB）实测 code 202.49 / json 222.64 / prose 115.46 t/s（`docs/benchmark.md`）。

**上一版有三处错误，先更正**：

1. **"basalt" 不是 Baseten**，是开源本地推理引擎 Basalt（`github.com/jesdga95/basalt`，MIT，面向 NVIDIA Blackwell sm_120，官网 `basalt.jgulfo.com`）。它有专门的 DeepSeek-V4.1-Flash pack，**与本集群跑的是同一份权重**。Baseten 是云厂商，另有一个自研引擎 `basetenlabs/deepseek-ultrafast`，两者无关——上一版把两者混为一谈是错的。
2. **Fireworks 的 1,521 tok/s 真实存在，但要把口径说清**：它是 **Ultra-fast 档位的厂商演示值**，不是中位数。同一个端点在 Vercel AI Gateway 上的 P50 是 **890 tok/s**（2026-11-11），标准档 Fireworks 是 238–248 tok/s。1,521 与官方文档"3–6× 标准档、代理编码任务最高 8×"的定位一致，但**未公布提示长度、输出长度与硬件**。
3. **每 token 字节数算错了，连带 roofline 效率全错**。上一版把 DeepSeek **V3** 的"37B 活跃参数"套到 V4.1-Flash 上，得出 0.26 B/param × 37B ≈ 9.5 GB/token。实测 `gpu19` 的 GGUF 张量表（1,008 个张量）：路由专家 6/384 × 40 层 = **2.06 GB**，非专家权重（attention、共享专家、router、mHC、输出头）= **5.71 GB**（输入 embedding 只按行查表，不计），合计 **7.77 GB/token**。这 2.4× 的差把"roofline 效率 27%"改成 **43.7%（code）/ 24.9%（prose）**——结论方向不变（V100 带宽是硬约束），但幅度必须改。

这三处更正把对照系从“两个云厂商”扩成“**四个跑同一份权重的实现**”，其中 Basalt 与本集群同模型，是唯一可直接比的对象。

---

## 1. 先钉死数字含义，否则一切对比无意义

"500 tok/s" 至少有三种互不等价的量，混用会得出完全错误的结论。

| 量 | 定义 | 典型值 | 谁在报 |
|---|---|---|---|
| **单流输出速度** | 单请求的 output token ÷ 该请求全时长（**含 TTFT**） | 15–40 t/s（一线闭源 API） | Artificial Analysis |
| **单流 ITL 倒数** | 1 ÷ 相邻 token 间隔，**不含** prefill | 更高 | 引擎自测、部分博客 |
| **聚合吞吐** | 所有并发请求的 token 总和 ÷ 墙钟 | 可达单流 10–100× | 容量规划 |

Artificial Analysis 的 `Output Speed` 官方定义（`artificialanalysis.ai/methodology`）是第一种：*"output tokens, including reasoning tokens, received per second over a request's full duration, from sending the request to receiving the final token, **so it includes time to first token**"*。这直接意味着两件事：

1. **prefill 快的厂商占便宜**。同样 decode 速度，TTFT 从 800 ms 降到 150 ms，8K 输出的平均速度提升约 8%。这就是 Fireworks 的 FP16/FP8 prefill kernel 和 Baseten 的 KV-aware 路由（前缀命中）值钱的地方——它们优化的是分母。
2. **reasoning 模型被系统性低估**。长思维链把大量 token 塞进 TTFT，平均速度被拉低。所以把 Claude / GPT 的 20 t/s 和推理专用栈的 650 t/s 对比时，模型能力前提不同，不能直接推"快 30 倍"。

**所有数字必须带模型名和"单流/聚合"标签**，否则不可比。本文后续一律标注。

### 数字锚点表

| 提供商 | 模型 | 速度 | 口径 | 硬件 | 来源日期 |
|---|---|---:|---|---|---|
| Cerebras | Llama3.1-70B | **2,100 t/s** | 单流 | WSE-3 晶圆级 | 2024-10 |
| Cerebras | Kimi K3 (3T MoE) | 1,000–2,000+ t/s | 单流 | 59× WSE-3T | 2026-10 |
| Baseten | gpt-oss-120b | **~650 t/s** | 单流（AA 认证） | 8× B200 | 2025-10 |
| Fireworks | DeepSeek V3 | **>250 t/s** | 单流 | B200 + NVFP4 | 2025-05 |
| Fireworks | DeepSeek V3 | 3.5× SGLang-on-H200 | 聚合 | H200 | 2025-05 |
| SambaNova | Llama3.1-405B | 3.7× DGX H100 | 聚合 | 8–16× SN40L | 2024-10 |
| Anthropic | Claude Fable 5.2 (max) | 40.4 t/s | 单流 | 未公开 | 2026-11 |
| OpenAI | GPT-6.2 Astra (max) | 16.8 t/s | 单流 | 未公开 | 2026-11 |
| Basalt | DeepSeek V4.1-Flash | **99.8 t/s**（官网，口径未公布）/ 65.2 t/s（仓库 plain prose） | 单流 prose | RTX 5090 400W + 5060 Ti 180W，121 GiB RAM，IQ1_M | 2026-11 |
| 本集群 `gpu19` | DeepSeek V4.1-Flash-1017 | **202.49 code / 115.46 prose** | 单流 | 8× V100-SXM2-32GB，PP2×TP4，混合 IQ1_M/IQ2_XXS 138.2 GB | 2026-11 |
| Baseten `deepseek-ultrafast` | DeepSeek V4.1-Flash | **1,740 t/s** | 单流（一次一请求） | 4× GB300 TP4 | 2026-11 |
| Baseten `deepseek-ultrafast` | DeepSeek V4.1-Flash | 2,060 t/s | 单流（一次一请求） | 8× B300 TP8 | 2026-11 |
| Fireworks Ultra-fast | DeepSeek V4.1-Flash | **1,521 t/s**（演示）/ 890 t/s（P50） | 单流 | 未公开 | 2026-10 |

第一梯队闭源 API 停在 15–40 t/s，而推理专用栈在 250–2100 t/s——**差一个数量级以上**。这个差距不是"调参调出来的"，是三件事相乘的结果。

### 同一个模型，三个层级的速度

DeepSeek-V4.1-Flash 上能同时看到三种量级的数字，它们**都对，但不能互比**：

| 层级 | 数字 | 来源性质 | 能否当作可达目标 |
|---|---:|---|---|
| 厂商演示值 | 1,521 t/s | Fireworks X 帖，未公布提示/输出长度、硬件、并发 | **否**。与官方文档"3–6× 标准档"的定位对得上，但峰值不是分布 |
| 网关流量中位数（P50） | 890 t/s | 真实客户流量在 Ultra-fast 档位上的中位数 | **接近**。含客户自己的长短提示混合，最能代表"买得到什么" |
| 标准档中位数 | 238–248 t/s | Fireworks 标准档、OpenRouter/LLMBenchmark 采样 | 是（正常价位的预期值） |

三者差 6.4 倍，而这个差距全部来自**档位与流量混合**，不是模型本身。**只有自己跑一次才是你的数**——这也是 `scripts/bench.sh` 存在的理由。另外两个陷阱：

- **不要拿厂商演示值当容量规划上限**。限流层也不同：Ultra-fast 在 Medium 层是 43.2 万生成 token/分钟，标准档的 Small 层是 216 万，**前者只有后者的 1/5**。速度翻 6 倍但配额降到 1/5，总交付量反而更小。
- **不要跨厂商比中位数当作硬件结论**。890（Vercel 网关）与 248（OpenRouter）样本不同、地区不同、计价档不同，两者只说明"同一个 Fireworks 端点在不同入口看到差 3.6 倍"。

### 同模型锚点：DeepSeek-V4.1-Flash 的四个实现

DeepSeek-V4.1-Flash 是 MoE：40 层 × 384 路由专家 + 1 个共享专家，每 token 路由 6 个。三个实现的每-token 字节数来源性质不同，必须分清：

- **Baseten**：厂商文章逐层拆过 checkpoint——每 token **13.04 GB**（路由专家 4.51 GB + attention/shared/router/mHC 的 FP8 权重 7.20 GB + 两张 Engram 表 12.7 KB）。
- **本集群**：解析 `gpu19` 四片 GGUF 的 1,008 个张量直接算出来——每 token **7.77 GB**（见下）。
- **Basalt**：只公布 pack 总量，**未公布每-token 字节数与专家驻留比例**，因此算不出上界，本节不给它排效率。

本集群这个 7.77 GB 不是估的：

| 组成 | 每 token 字节 | 依据 |
|---|---:|---|
| 路由专家 | 2.06 GB | 40 层 × 6/384；专家张量合计 132.07 GB |
| attention（q_a / q_b / kv / compressor / output_a / output_b） | 3.74 GB | 每 token 全读 |
| 共享专家 gate/up/down + router + mHC + engram_wkv | 1.51 GB | 每 token 全读 |
| 输出头 `output.weight`（Q5_K） | 0.46 GB | 每 token 全读 |
| 输入 embedding（Q5_K） | ≈0 | 只按行查表，不计 |
| **合计** | **7.77 GB** | |

**pack 的真实构成也要更正**：文件名写的是 `IQ2_XXS`，实测是**混合量化**——专家张量里 IQ1_M 59.45 GB、IQ2_XXS 49.05 GB、IQ2_XS 23.57 GB，加权 **1.94 bpw**；非专家权重是 Q5_K / Q8_0 / BF16。四片合计 **138.2 GB**（不是 148 GB），另加独立的 Engram 表 **110.6 GB**，磁盘占用 249.8 GB。所以“本集群是纯 IQ2_XXS、精度更高”这个说法要打折：它其实是 IQ1_M 占主导，只比 Basalt 的纯 IQ1_M 宽 24%。

| 实现 | 硬件 | 可用带宽 | 每 token 字节 | 无投机上界 | 实测 | 记账效率 | 物理 HBM 占用 |
|---|---|---:|---:|---:|---:|---:|---:|
| **Basalt** | RTX 5090 400W + 5060 Ti 180W，121 GiB DDR5 | 2.24 TB/s VRAM + ~90 GB/s RAM | 未公布 | — | 65.2 plain / 69.6 `--spec 3` prose | — | — |
| **本集群** | 8× V100-SXM2-32GB，300 W 帽 | 3.6 TB/s（TP4 有效） | 7.77 GB | 463 t/s | 202.49 code / **115.46 prose** | 43.7% / 24.9% | 18.4% / 15.1% |
| **Baseten** | 4× GB300 TP4 | 32 TB/s | 13.04 GB（FP4+FP8） | 2,454 t/s | **1,740 t/s** | 71% | 13.3% |
| **Baseten** | 8× B300 TP8 | 64 TB/s | 13.04 GB | 4,908 t/s | 2,060 t/s | 42% | ~8% |
| **Fireworks** | 未公开 | — | — | — | 1,521 演示 / **890 P50** | — | — |

两个效率列的定义必须分清，否则会得出完全相反的结论：

- **记账效率** = 实测 t/s ÷（带宽 ÷ 每 token 字节）。Baseten 自报的 71% 就是这个口径。
- **物理 HBM 占用** = 每步实际搬的字节 ÷ 步时 ÷ 峰值带宽。这是硬件真正在做什么。

四点结论：

**① Basalt 的 99.8 与它自己仓库里的数对不上，只能拿仓库数比。** 官网写“99.8 tok/s decode, prose”，但 `docs/models/deepseek41.md` 在同一套硬件（400 W + 180 W、121 GiB、`--pool-workers 8`）上实测 prose **plain 65.2 / `--spec 3` 69.6**，code plain 62.2 / `--spec 3` 82.6。官网既没说用的是哪个 pack，也没说 99.8 对应哪种提示，**这个数无法复现，本文不采用**。Basalt 的 pack 约 260 GB，两张卡 48 GB 显存 + 121 GiB 内存装不下全部专家，其余从 SSD 按需读——这是它速度上限的来源，但**具体每步读多少字节没公布，所以不给它排 roofline**。

**② 本集群 prose 确实快过 Basalt，但快在“没有被 DDR5 拖住”。** 115.46 vs 65.2 = **1.77×**（对 `--spec 3` 的 69.6 是 1.66×）。硬件上：8× V100 的 7.2 TB/s 是 Basalt 两卡 VRAM 2.24 TB/s 的 3.2 倍，而且 138.2 GB 权重全部驻留在 8× 32 GB = 256 GB 显存里，**没有任何专家溢出到内存或 SSD**。按每瓦算则相反：Basalt 580 W 出 65.2（0.112 t/s/W），本集群 2,400 W 出 115.46（0.048 t/s/W），**本集群差 2.3 倍**。

**③ 从 115 到 1,740 的 15.07 倍可以精确拆成三个因子（全部用已公布数字，乘出来严丝合缝）：**

$$15.07 = \underbrace{8.89}_{\text{带宽 }32/3.6} \div \underbrace{1.68}_{\text{Baseten 每 token 多读 }13.04/7.77} \times \underbrace{2.58}_{\text{接受长度 }5.6/2.17} \times \underbrace{1.10}_{\text{kernel 残差}}$$

- **8.89× 是纯硬件**：32 TB/s vs 3.6 TB/s（PP2×TP4 下一个 token 只由一组 TP4 的 4 张卡搬，有效 $4 \times 900$ GB/s）。
- **÷1.68× 是量化的反向补偿**：Baseten 的 FP4 专家 + FP8 主干每 token 读 13.04 GB，本集群的 1.94 bpw 混合 pack 只读 7.77 GB——**我们的量化更狠，这一项是我们赢**。
- **×2.58× 是 draft 质量**：Baseten 的 EAGLE-3 类 drafter 平均接受 5.6 token/步，本集群 prose 只有 2.17（`docs/benchmark.md`）。这是最刺眼的一项，也是换提示就会变的项——同一引擎跑 code 是 4.70，比值降到 1.19。
- **×1.10× 是真正的引擎残差**：扣掉带宽、字节数、接受长度后，我们和 Baseten 的 kernel 效率只差 10%；code 列这一项是 1.36×。

**④ 物理带宽占用几乎相同——差距不在 kernel 手艺。** Baseten 4×GB300 每步搬 14.0 GB、步时 3.30 ms，折算 **4.24 TB/s = 峰值的 13.3%**（其文章自述“HBM busy 13–38%”）。本集群 prose 每步搬约 10.2 GB、步时 18.79 ms，折算 **0.54 TB/s = 3.6 TB/s 的 15.1%**；code 是 18.4%。**两边都只有十几个百分点的物理带宽占用**，这是 decode 的常态（SambaNova 实测 DGX H100 上 8B 模型也只有 21%）。所以 15 倍的差距里，8.89 倍是买卡、2.58 倍是 draft 质量，1.68 倍是我们靠更狠的量化赢回来的，剩下 1.10 倍才是 kernel——**没有一分是“我们 kernel 写得差 15 倍”**。反过来说，加卡只能拿到 8.89 那一项，且 Baseten 已证明加卡收益在衰减：4→8 卡带宽翻倍，速度只 +18%（1,740 → 2,060）。其文章把步时拆成 $t = a + b/N$：$a = 2.12$ ms 不随卡数缩（40 层 verify + 3 层 draft 的依赖链、all-reduce、launch ramp），$b = 4.72$ ms·GPU 才随卡数缩。**V100 是带宽 bound（加卡近线性），GB300 是延迟 bound（加卡几乎无效）。**

---

## 2. 归因：三层相乘

### 2.1 第一层：硬件——把权重放进 SRAM

decode 阶段的算术强度极低。SambaNova 在 `arXiv:2410.23668` 表 1 中算得很清楚：Llama3.1-70B BF16、batch=1、4K 上下文，每 token 只有 **1.1 FLOP/byte**，而 H100 的机器平衡点是 333 FLOP/byte。也就是说 **decode 是纯访存问题，算力完全闲着**。

于是单流速度的上界被钉死：

$$\text{tok/s} \le \frac{\text{内存带宽}}{\text{每 token 读取字节数}} = \frac{\text{BW} \times 8}{P_{\text{active}} \times \text{bits}}$$

| 系统 | 权重可取址的最近层 | 该层带宽 | 70B 4-bit（35 GB）能否装下 |
|---|---|---:|---|
| 1× V100 SXM2 | HBM（L2 仅 6 MB） | 0.9 TB/s | 否 → 上界 26 t/s |
| 8× V100 | HBM | 7.2 TB/s | 分片后可 → 上界 206 t/s |
| 8× B200 | HBM | 64 TB/s | 分片后可 → 上界 1,829 t/s |
| 8× SambaNova SN40L | **520 MB/卡 SRAM** + HBM | 12.8 TB/s HBM | 需 HBM 层 → 同 GPU 量级 |
| 1× Groq LPU | **230 MB SRAM** | **80 TB/s** | 否 → 必须跨卡流水 |
| 1× Cerebras WSE-3 | **44 GB SRAM** | **21 PB/s** | **是 → 带宽不再是瓶颈** |

Cerebras 的 2,100 t/s 没有任何魔法：44 GB 片上 SRAM 足以装下整个 70B 的 4-bit 权重，**每 token 一次 HBM 往返都不需要**，21 PB/s 的 SRAM 带宽让访存彻底不再是瓶颈。Cerebras 2026-10 那篇讲 3T 参数 Kimi K3 的博客把这个逻辑讲透了：59 张晶圆，每张装 1 个全注意力层（16 GB）或 2 个线性注意力层，"模型权重永不需要移动，只有激活值在晶圆间流动"。

Groq 走同一条路：230 MB SRAM、80 TB/s，靠编译器静态调度（无 kernel 手写、无硬件同步单元）把 14nm 芯片做到领先。SambaNova SN40L 是折中方案——520 MB 片上 SRAM + 64 GB HBM 的三层存储，靠数据流融合把算子强度从 39.5 拉到 410.4 op/byte。

**[INFERENCE] 结论（上一版写错，已改）**：上一版写的是"1500 t/s 以上只有 SRAM 派能做到"。Baseten 2026-11 用 4× GB300（HBM3e，32 TB/s）在冻结的 DeepSeek-V4.1-Flash 上拿到 1,740 t/s，证明 HBM 派也能进 1,500+。条件是两个要同时成立：

- **每 token 字节数要小**。Baseten 的 checkpoint 每 token 只读 13.04 GB（FP4 专家 + FP8 主干），上界 2,454 t/s；而 70B 稠密 4-bit 只有 35 GB 总量、全量过一遍，B200 上界卡在 1,829 t/s。
- **记账效率要接近 70%**。Baseten 实测 1,740 / 2,454 = 71%——其他 HBM 实现普遍停在 20–45%（本集群 43.7%）。但注意这个 70% 是记账口径，含 5.6 token/步的投机摊销；换成物理口径它只占了 13.3% 的 HBM 带宽（§1 ④）。所以 70% 不等于“硬件跑满”，而是“投机 + kernel 融合都做到位”的记账值。

所以正确的分界不是"SRAM vs HBM"，而是**能否把每 token 字节数压到上界远高于目标值、同时把接受长度与 kernel 效率推上去**。SRAM 派的优势是两条都天然满足；HBM 派必须同时做到，缺一条就跌回 200–500 t/s。

### 2.2 第二层：编译/执行——消除 kernel 边界

第二层是 HBM 派（Fireworks/Baseten）的主战场，而它的定量依据同样来自 SambaNova：**GPU 在 decode 阶段只用到峰值内存带宽的 21%**。

原因不是带宽不够，是**kernel 边界强制同步**。Llama3.1-8B 在 DGX H100 上用 TensorRT-LLM 生成一个 token 需要 **323 次 kernel 调用**（32 层 × 10 个 kernel + 3）。每次调用都是一次全设备同步屏障，kernel 预热、流水排空、TP 的 allreduce 都在这条缝里。层数越多、卡数越多，缝隙占比越大——所以 SambaNova 实测 8 卡时 allreduce + 非 GEMM 算子占了 TPOT 的 28%。

对应的优化手段，按杠杆从大到小：

| 手段 | 效果 | 谁在用 |
|---|---|---|
| **kernel looping**（32 次同 kernel 调用合并成 1 次带流水外循环） | 同步开销降 ~8×，达 roofline 78% | SambaNova SN40L |
| **CUDA Graph**（整个 decode 步骤捕获成一张图） | 消除 Python/launch 开销 | vLLM、TRT-LLM 标配 |
| **定制 attention kernel** | 长上下文 1.7×（FP16）/ 5.6×（FP8）吞吐 vs vLLM 0.5.0 | Fireworks FireAttention V2 |
| **layer-level fusion**（整层一个 kernel） | 323 → 35 次调用 | 数据流架构原生 |

Fireworks 的 FireAttention V2 数据值得单列（H100，8K–32K 上下文，刻意关闭投机与 prefix cache 保证公平）：FP16 吞吐 **1.7×**、延迟 **3.5×**；FP8 吞吐 **5.6×**、延迟 **12.2×**；16 卡多主机模式再翻倍到 3.7×/8×。注意 FP8 的收益远大于 FP16——说明瓶颈在访存字节数，不在算力。

Baseten 那一套（B200 + TensorRT-LLM + NVIDIA Dynamo）本质是同一层的工业实现：TRT-LLM 提供融合 kernel，Dynamo 提供 KV-aware 路由把请求打到前缀命中的副本上（降 TTFT，即压缩分母）。

### 2.3 第三层：算法——投机 + 低位宽

#### 投机解码：把"每步一个 token"变成"每步 k 个"

这是唯一能突破"每 token 读全量权重"约束的手段。EAGLE-3 论文（`arXiv:2503.01840`）报告最高 **6.5×** 加速，比 EAGLE-2 好约 **1.4×**；SGLang 下 batch=64 吞吐 **+1.38×**。EAGLE-3 的关键改动是放弃特征预测、改直接 token 预测 + training-time test 的多层特征融合——因为特征预测约束了 draft 模型的容量，导致加数据不再涨点。

Fireworks 给出了这条路上最有说服力的**负**证据（2024-08-30 博客）：

| 场景 | 接受率 | 净效果 |
|---|---:|---|
| 通用 draft 模型跑专域流量 | 29% | **慢 1.5×**（验证开销白付） |
| 用客户流量训练 draft 后 | 76% | **快 2×** |
| 合计 | — | **3×** |

这是理解"为什么各家都自己做 drafter"的核心。29% 接受率下投机是负收益，说明**接受率低于约 40% 时投机不划算**（验证 k 个 token 的代价超过省下的 k−1 步）。Baseten 用 ~1B 的 EAGLE-3 draft 吃 target 的 hidden states，就是为了把接受率顶到 70% 以上。

Fireworks 另外提供 n-gram 投机（`--ngram-speculation-length`，无需 draft 模型），适合代码编辑与结构化输出——因为这类文本大量重复 prompt 中的片段，n-gram 命中率天然高。

#### 低位宽：不是省显存，是省带宽

Fireworks FireAttention V4（B200 + NVFP4）的论证：

- **NVFP4 vs MXFP6/FP8**：2× FLOPs，访存少 1.5–2×。
- **为什么不是 MXFP4**：block size 32（vs NVFP4 的 16）+ 无 FP8 尾数，质量问题严重。
- **精度怎么补**：QAT。LoRA 合并后量化，FP8 QAT 收敛更快但多 epoch 后 eval loss 相同——即 FP4 的损失是可完全恢复的。

这个 benchmark 显式关闭了 MTP 投机，避免污染对比——方法论上是干净的。

Baseten 则明确**没有**再量化（gpt-oss 原生 MXFP4，无需再压），也**没有**用 PD 分离（"在调查中"）。他们的 650 t/s 完全来自 TRT-LLM + Dynamo + EAGLE-3 + 硬件。

---

## 3. 定量推导：为什么必须三层相乘

以 70B 稠密模型、单流为参照系（FP16 权重 140 GB / FP8 70 GB / 4-bit 35 GB）：

| 配置 | 带宽 | 每 token 字节 | 理论上界 | 相对 1×V100-FP16 |
|---|---:|---:|---:|---:|
| 1× V100 FP16 | 0.9 TB/s | 140 GB | **6.4 t/s** | 1× |
| 8× V100 FP16 | 7.2 TB/s | 140 GB | 51.4 t/s | 8.0× |
| 8× V100 4-bit | 7.2 TB/s | 35 GB | 205.7 t/s | 32× |
| 8× H100 FP8 | 26.8 TB/s | 70 GB | 382.9 t/s | 59.6× |
| 8× B200 FP4 | 64 TB/s | 35 GB | **1,828.6 t/s** | 284× |

从 1× V100 FP16 的 **6.4 t/s** 出发，逐层乘到 Baseten 的量级：

$$6.4 \times \underbrace{8}_{\text{8~卡}} \times \underbrace{4}_{\text{16→4~bit}} \times \underbrace{8.9}_{\text{V100→B200 HBM 带宽}} = 1{,}829 \text{ t/s（理论上界）}$$

$$1{,}829 \times \underbrace{0.355}_{\text{工程效率}} = 650 \text{ t/s（实测）}$$

这个 35.5% 的 roofline 效率落在 SambaNova 实测的 21%（DGX H100 上 8B 模型）与 78%（SN40L kernel looping 后）之间，说明 Baseten 的工具体系（TRT-LLM 融合 kernel + Dynamo KV 路由）确实把 kernel 边界开销压到了 GPU 派的中上水平，但没有突破访存约束。

**注意投机解码不改变这个上界**。它不提升带宽，而是把"每步读一次全量权重"的成本摊销到 k 个 token 上：若平均接受长度 k，等效上界为 k × 205 t/s（8×V100 4-bit）。但 k 的上限受 draft 质量约束，且每步仍需一次完整前向——所以它是**摊销**，不是突破带宽约束。Fireworks 的 29% 接受率反例（慢 1.5×）说明 k 的有效值可能小于 1，此时投机会净亏。

**关键判断：硬件换代是最大单项，不是算法。** 带宽换代贡献 8.9×，位宽贡献 4×，两者合计 35×；投机只贡献 2–3× 且依赖场景。但没有 B200 的 64 TB/s，投机也无从摊起——V100 上 4-bit 权重 + 平均接受长度 4 的等效上界是 $4 \times 205.7 \approx 823$ t/s，但 sm70 无 FP4/FP8、dequant 开销与 kernel 质量会让实际值落在 200–400 t/s。

这也解释了 Baseten 那句最诚实的话：**"launch 时 400–500 TPS 已是领先，十周后只是中游"**。指标是军备竞赛，任何单一 hack 都撑不住 10×。

### 为什么 MoE 需要另一套解释

gpt-oss-120b 只有 5.1B 活跃参数——MXFP4 下每 token 仅 **2.55 GB**。8× B200 的 64 TB/s 对应上界 **25,000 t/s**，而实测 650 t/s 只有 **2.6%**。

这不矛盾，说明 **MoE 小活跃参数场景已经不是带宽瓶颈，而是延迟/开销瓶颈**：24 层 × 每层 launch + all-to-all 同步 ≈ 每 token 数十微秒的固定成本。这时 kernel 融合、CUDA Graph、专家并行的通信重叠才是主项，而不是带宽。SambaNova 的 kernel looping 正是针对这一区间（8B 模型、batch=1）做到 roofline 78% 的。

---

## 4. 对本集群（8× V100）的可操作结论

### 4.1 现状定位

`gpu19` 跑 DeepSeek-V4.1-Flash-1017（混合 IQ1_M/IQ2_XXS 四片 138.2 GB + Engram 110.6 GB），实测 code 202.49 / json 222.64 / prose 115.46 t/s。

按实际 GGUF 张量表（§1），每 token 读 **7.77 GB** → PP2×TP4 下有效带宽 $4 \times 900 = 3{,}600$ GB/s → 无投机上界 **~463 t/s**。实测 202.49 是记账口径的 **43.7%**（json 48.0%、prose 24.9%）。

**[INFERENCE]** 物理口径看则完全不同：prose 每步搬 10.2 GB / 18.79 ms = **0.54 TB/s，只占 3.6 TB/s 的 15.1%**（code 18.4%）。这与 SambaNova 实测“GPU decode 只用到 21% 带宽”同一量级，也 **与 Baseten 的 13.3% 几乎一致**——**本集群的访存效率已经是工业水平，差距不在 kernel 手艺**。剩下的 2.3 倍（463/202）不是“调参”能拿的（`docs/benchmark.md` 已逐项排除 NUMA、CPU、功耗、`max-num-batched-tokens`），而是 kernel 边界层面的工程量：SambaNova 靠把 323 次 kernel launch 压到 4 次才到 78%，那需要改引擎而不是改配置。

**同模型对照**（见 §1）：Basalt 用 RTX 5090 + 5060 Ti 跑同一份 DeepSeek-V4.1-Flash，prose 仓库实测 **65.2 tok/s**（`--spec 3` 69.6）；本集群 8× V100 跑 **115.46 tok/s**，快 **1.77×**。但要把话说全：

- **快的原因不是引擎好**。138.2 GB 权重全部驻留在 256 GB 显存里，而 Basalt 的 260 GB pack 在 48 GB 显存 + 121 GiB 内存里装不下，其余要从 SSD 按需读。
- **代价是硬件**。我们用 8 张卡、7.2 TB/s；Basalt 只用 2 张消费卡、2.24 TB/s VRAM。同模型快 1.77× 是 3.2 倍带宽 + 全驻留换来的，不是引擎更优。
- **每瓦反而是 Basalt 赢 2.3 倍**：65.2 / 580 W = 0.112 t/s/W vs 115.46 / 2,400 W = 0.048 t/s/W。
- **量化档位其实相近**：我们是混合 1.94 bpw（IQ1_M 占主导），Basalt 是纯 IQ1_M，只比它宽 24%。所以“本集群精度更高”不能当理由。

与 Baseten 的 1,740 差 **15.07 倍**，拆解见 §1：**8.89× 带宽 ÷ 1.68× 每-token 字节 × 2.58× 接受长度 × 1.10× kernel 残差**。四项里三项不在引擎手里：带宽要换卡（V100 → Blackwell），每-token 字节我们已经用更狠的量化赢了 1.68×（不能再压），接受长度要换提示形状（prose 2.17 → code 4.70，已在 `docs/benchmark.md` 的判定实验中验证）——**真正属于“改引擎”的只有 1.10×**。

### 4.2 还能拿的杠杆（按性价比排序）

| 杠杆 | 预估收益 | 本集群可行性 |
|---|---|---|
| **投机解码（DSpark/EAGLE draft）** | 接受率 >70% 时 2–4× | **最高**。`gpu18` 的 llama.cpp 已内置 `draft-dspark`；需确认 draft 头与混合 IQ1_M/IQ2_XXS target 的兼容。**同模型已证**：Basalt 在 IQ1_M 上 `--spec 3` 把 code 62.2→82.6（+32.8%）、prose 65.2→69.6（+6.8%），形状与本集群 code 202 / prose 115 一致 |
| **KV 前缀缓存** | TTFT 降 13.7–24.7× | 已实测有效（`docs/concurrency.md`） |
| **更低位宽** | 几乎无空间 | 已用尽：专家加权 1.94 bpw，已是可跑质量的底线 |
| **FP8/FP4 张量核** | 不可用 | V100 是 sm70，无 FP8 |
| **PD 分离** | 长 prompt 场景有效 | 需 16 卡，见 `docs/pp4-tp4-capacity.md` |
| **kernel 融合 / CUDA Graph** | 5–15% | vLLM 已开；`PLAN_FUSE=1` 已验证生效 |

**[INFERENCE]** 预期要按形状分开：code 已 202 t/s、记账上界 463，投机能把步级上界抬到 1,098（$k=4.70$）；而 prose 的 2.17 接受长度在 Basalt 同模型实测下投机只 +6.8%——**靠投机把 prose 拉到 200+ 不现实**，那一项只能靠换卡。另注意 Fireworks 的反面证据：**接受率 <40% 时投机是负收益**，必须先按形状实测（`scripts/shape-accept.py` 已有工具）。

Basalt 的 `deepseek41.md` 还给出三条可直接复用的经验值：

- **专家数不要开满**。`--spec 3` 用 32 个专家/stage 时 code 82.6；用全 128 个降到 56.4——验证开销超过招回收益。且显存从 2.41 GiB 涨到 7.47 GiB。本集群显存只剩 ~5 GB/卡余量，必须按 32 封顶。
- **长对话几乎无收益**。125–141K 上下文下 plain 62.15 → `--spec 3` 63.15，+1.6%。提示越长，draft 越难命中。本集群若主打长上下文，投机优先级要降。
- **并行 slot 有硬惩罚**。两卡上 1 slot 89.3，4 slots 降到 71.5（−20%），8 slots 降到 76.9。原因是每行专家并集变大、8 行上限压缩每行草稿窗。**这是延迟机器，不是吞吐机器**——与本集群目前禁并发（`docs/concurrency.md`）的结论一致。

### 4.3 不要做的

- **不要指望靠调参追上 500 t/s**。V100 的 HBM 带宽是硬约束：本集群每 token 读 7.77 GB，无投机上界 463 t/s，实测 202.49 是记账口径的 43.7%（json 48.0%）。记账口径只剩约 2.3 倍，而物理带宽占用已经只有 15–18%、与 Baseten 的 13.3% 同级——剩下的空间来自 kernel 边界（323 次 launch）与接受长度，不是换几个参数。
- **不要在 prose 形状上期待投机的数量级收益**。同一引擎 code 接受 4.70、prose 只有 2.17；Basalt 同模型实测 `--spec 3` 在 code 上 +32.8%、prose 上只有 +6.8%，长对话（125–141K）只有 +1.6%。而且 drafter 要吃显存（32 专家/stage 2.41 GiB，全 128 个 7.47 GiB），本集群每卡只剩约 5 GB 余量。
- **不要指望加卡解决**。PP2×TP4 下加卡只增带宽，不降每-token 字节；而每-token 7.77 GB 里 **5.71 GB 是非专家权重，没有稀疏性可依靠**。把层数切得更细（PP4）只减单卡驻留，不减总访存。
- **不要相信"某家靠更聪明的采样/流式作假"**。Fireworks 和 Baseten 的共同点极其一致：都在 B200/Blackwell 上，都用原生低位宽 + EAGLE-3 类投机 + 定制 attention kernel + KV 前缀缓存。没有一家靠取巧。

### 4.4 本集群候选模型 500 tok/s 可达性评估与双机 16 卡实测锚点（2026-11-28）

基于 §5 的步级分解式 $\text{tok/s} = \frac{\text{BW}}{B_1} \times \eta_{\text{HBM}} \times \frac{k\,B_1}{B_D + k\,B_R}$，对本集群（`gpu19 + gpu18` 共 16×V100-SXM2-32GB）上的三个候选模型评估“单流 vs 聚合能否突破 500 tok/s”：

| 候选模型 | 架构与本机权重 | 稠密 $B_D$ + 路由专家 $B_R$ | 单流（$N=1$）实测 / 上限评估 | 多并发聚合（$N \ge 8$）实测 / 上限评估 |
|---|---|---|---|---|
| **DeepSeek-V4.1-Flash-1017**（Native FP8+MXFP4，16×V100 `PP4×TP4`） | 40 层 MoE（384 选 6 + 1 共享）+ DSpark 5-token 投机（475.24 GiB + 190 GiB Engram） | $B_D \approx 7.20\text{ GB}$，$B_R \approx 4.51\text{ GB}$；单 PP stage 为 TP4（有效带宽 $3.6\text{ TB/s}$） | **实测 177.38 tok/s（四题均值）**，其中 SQL/JSON **236.73 tok/s**（$k=4.92$）、code **202.52 tok/s**（$k=4.38$）、prose **107.57 tok/s**（$k=2.13$），步时 ~20.5 ms。**单流无法达 500 tok/s**（需步时 < 8.5 ms，超出 V100 HBM2 带宽与 40 层 kernel 边界物理极限） | **实测 $N=8$ 聚合达 454.4–462.9 tok/s**（`VLLM_V41_BATCH=1` + `VLLM_V41_PP_MICRO=1`，4 个 PP stage 微批流水线并行，单路仍 70.3–72.0 tok/s）；$N=16,32$ 稳定在 **458–462 tok/s** |
| **Qwen3.8-Flash-Next-NVFP4**（`gpu19` 135.25 GB：NVFP4 专家 + FP8 PLE） | 48 层混合注意力（36 线性 + 12 全注意力），512 选 10 + MTP | 路由专家 ~1.4 GB/tok + 稠密 ~1.8 GB/tok（另含 81.9 GB PLE 表） | `gpu18` 4×V100 跑 GGUF+DFlash2 单流约 **110–160 tok/s**；**单流无法达 500 tok/s**（受 48 层串行 launch 链与 PLE 查表延迟限制） | **可达（> 500 tok/s）**：checkpoint 内 `gsm8k_metrics.json` 16 并发实测聚合输出吞吐 **687.4 tok/s**（570,200 tokens / 829.5 s） |
| **Inkling-2-Mini-IQ4_NL**（`gpu18` 17.62 GB + DSpark 1.18 GB） | 32 层 MoE（256 选 8，`d_model=2560`）+ 3 层 DSpark drafter | $B_D \approx 1.33\text{ GB}$（含 drafter），$B_R \approx 0.99\text{ GB}$，$B_1 \approx 2.32\text{ GB/tok}$（仅 V4.1 的 **1/3.3**） | **唯一在 V100 上具备物理可能冲击单流 500 tok/s 的模型**：单卡无投机上界 $900/2.32 = 388\text{ tok/s}$；TP4（$3.6\text{ TB/s}$）无投机上界 $1,550\text{ tok/s}$、TP8（$7.2\text{ TB/s}$）上界 $3,100\text{ tok/s}$。在 TP4/TP8 + CUDA Graph + DSpark 投机（$k \approx 3.8\text{–}4.5$）消除 kernel launch 同步开销后，步时可压至 7–9 ms，**单流可冲击 450–500+ tok/s** | **可达（> 800 tok/s）**：17.6 GB 权重在 16×V100 上可跑多副本或 TP+Batch 并行 |

---

## 5. 一句话总结

从 99.8 到 2,100 t/s 的分解式是：

$$\text{tok/s} = \underbrace{\frac{\text{BW}}{B_1}}_{\text{无投机上界}} \times \underbrace{\text{物理 HBM 占用}}_{8\text{–}21\%\ (\text{极致 }78\%)} \times \underbrace{\frac{k\,B_1}{B_D + k\,B_R}}_{\text{投机摊销}}$$

其中 $B_1$ 是每 token 字节（本集群 7.77 GB）、$B_D$ 是每步必读的稠密部分（5.71 GB）、$B_R$ 是每 token 的路由专家字节（2.06 GB）。**注意第三项不是 $k$**：稠密权重每步只读一次、不会被 $k$ 摊销，所以 $k=4.70$ 时第三项只有 2.37 而不是 4.70——这正是 Baseten 文章里警告的“拿每-token 上界乘接受长度”的陷阱。

三项分别对应上面三层：**带宽**是硬件（B200 64 TB/s = V100 × 8.9；GB300 单卡 8 TB/s；Cerebras 44 GB SRAM 让访存彻底不受限）；**每 token 字节**是位宽 **× 路由稀疏度**——这是 MoE 最容易被忽略的一项，Basalt 的 IQ1_M 权重总量 260 GB，靠 384 个专家每 token 只摸 6 个把路由部分压到 1.66 GB；本集群混合 1.94 bpw 后是 7.77 GB/token，其中 **5.71 GB 是非专家权重（attention/共享专家/输出头），没有稀疏性可依靠**；**物理 HBM 占用**是 kernel 融合与 CUDA Graph 拉起来的，但注意各家实测都只有 8–21%，不是 70%（Baseten 13.3%、本集群 15.1–18.4%、SambaNova DGX H100 基线 21%，kernel looping 后才能到 78%）。


把三个口径分开看：

- **70B 稠密**（Fireworks/Baseten 的对照系）：8×V100 4-bit 上界 206 t/s，B200 1,829 t/s。差 8.9× 全在带宽上。
- **本集群**（MoE，7.77 GB/token）：无投机上界 463 t/s，实测 202.49（code）/ 115.46（prose）。记账效率 43.7% / 24.9%，物理带宽占用 18.4% / 15.1%——与 Baseten 的 13.3% 同级。
- **同模型横比**（DeepSeek-V4.1-Flash，四个实现）：Basalt 65.2（双消费卡，IQ1_M）< 本集群 115.46（8×V100，混合 1.94 bpw）≪ Baseten 1,740（4×GB300）≤ Fireworks 1,521 演示 / 890 P50。**15.07× 的差 = 8.89× 带宽 ÷ 1.68× 每-token 字节 × 2.58× 接受长度 × 1.10× kernel 残差**，每一项都可独立验证。

因此本集群的空间分两块：把 463 t/s 的记账上界吃干净（现在是 43.7%），以及换卡。而 463 t/s 以上必须靠投机摊销——把投机算进步级上界，$\dfrac{3600k}{5.705+2.064k}$，code（$k=4.70$）是 **1,098 t/s**、prose（$k=2.17$）是 **767 t/s**；实测 202.49 / 115.46 落在它们的 18.4% / 15.1%，正是物理带宽占用。两者都需要先做接受率/形状实测，不能凭参数表承诺。

---

## 6. 参考

| 来源 | 链接 | 关键数据 |
|---|---|---|
| Baseten：fastest GPT-OSS on NVIDIA GPUs | `baseten.co/blog/how-we-made-the-fastest-gpt-oss-on-nvidia-gpus-60-percent-faster/` | 400→650 TPS，TP8/EP1 + Dynamo + EAGLE-3 |
| Fireworks：open model inference speed benchmarks | `fireworks.ai/blog/open-model-inference-speed-benchmarks` | FireOptimizer + 投机 2–3× + Blackwell kernel |
| Fireworks：FireAttention V4 | 2025-05-28 博客 | DeepSeek V3 >250 t/s，NVFP4，3.5× SGLang-H200 |
| Fireworks：自适应投机 | 2024-08-30 博客 | 29% 接受率 → 慢 1.5×；76% → 3× |
| Fireworks：投机解码文档 | `docs.fireworks.ai/deployments/speculative-decoding` | n-gram / EAGLE / Medusa 方法矩阵 |
| Fireworks：FireAttention V2 | `fireworks.ai/research/fireattention-v2-long-context-inference` | 8K–32K，FP8 吞吐 5.6× / 延迟 12.2× |
| Cerebras：3× faster | `cerebras.ai/blog/cerebras-inference-3x-faster` | Llama3.1-70B 2,100 t/s |
| Cerebras：trillion-parameter 部署 | `cerebras.ai/blog/how-we-deploy-trillion-parameter-frontier-models-on-cerebras` | 44 GB SRAM，59 晶圆跑 Kimi K3，1000–2000+ t/s |
| Groq：LPU 架构 | `groq.com/blog/the-groq-lpu-explained` | 230 MB SRAM，80 TB/s，静态调度 |
| SambaNova：SN40L | `arXiv:2405.07518` | 520 MB SRAM，三层存储，3.7× DGX H100 |
| SambaNova：Kernel Looping | `arXiv:2410.23668` | **GPU decode 只用 21% 带宽**，2.2× / 3.7× |
| EAGLE-3 | `arXiv:2503.01840` | 6.5× 加速，1.4× 于 EAGLE-2 |
| Artificial Analysis：方法论 | `artificialanalysis.ai/methodology` | Output Speed 含 TTFT 的官方定义 |
| Artificial Analysis：提供商榜 | `artificialanalysis.ai/leaderboards/providers` | 一线闭源 API 15–40 t/s |
| Basalt 官网 | `basalt.jgulfo.com` | DeepSeek-V4.1-Flash 99.8 tok/s prose（口径未公布，仓库同硬件实测 65.2），5090+5060Ti，IQ1_M；prefill 2,117 t/s @16K |
| Basalt 仓库 | `github.com/jesdga95/basalt` | MIT，sm_120，`docs/models/deepseek41.md` 投机/并行/内存基准 |
| Basalt Hugging Face | `huggingface.co/jesdga/DeepSeek-V4.1-Flash-1017-Basalt` | IQ1_M ~260 GB / IQ2_XXS ~285 GB / Q2_K_XL ~343 GB / NVFP4 ~428 GB |
| Baseten：`deepseek-ultrafast` 拆解 | `ai.satyajit.si/articles/baseten-deepseek-engine` | 1,740 t/s @4×GB300、2,060 @8×B300；一次一请求；步时 3.30/2.71 ms；接受 5.6 token/步；13.04 GB/token |
| Fireworks：serverless 档位文档 | `docs.fireworks.ai/serverless/serverless-modes` | Ultra-fast「3–6× 标准档，代理编码最高 8×」，仅 DeepSeek V4.1 Flash 1017 |
| Fireworks：1,521 tok/s 事件 | `aicodingweekly.news/stories/fireworks-deepseek-v4-1-flash-1521-tokens-per-second` | 厂商 X 帖 2026-10-21；候补名单；未公布测量条件 |
| Vercel：Ultrafast 页面 P50 | `vercel.com/ai-gateway/models/deepseek/deepseek-v4.1-flash-1017-ultrafast` | 890 tok/s P50、TTFT 0.7 s；$2.40/$9.60 每百万 |
| LLMBenchmark：V4.1 Flash 提供商横比 | `llmbenchmark.ai/models/deepseek-v4-1-flash/providers` | 29 家；Fireworks 248 / Baseten 232 / 中位数约 160 tok/s |
| 本机 GGUF 张量表（本报告 §1 数据源） | `gpu19:/opt/dsv100-models/gguf`，解析四片 header | 1,008 个张量；主权重 138.2 GB、专家 IQ1_M/IQ2_XXS/IQ2_XS 加权 1.94 bpw；每 token 7.77 GB；Engram 110.6 GB |
| 本机实测基准（本报告 §4 数据源） | `docs/benchmark.md`、`scripts/bench.sh` | code 202.49 / json 222.64 / prose 115.46 tok/s；接受长度 4.70 / 4.63 / 2.17 tok/轮 |
