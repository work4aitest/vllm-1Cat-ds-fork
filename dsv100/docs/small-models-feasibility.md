# Qwen3.8-Flash-Next 与 Inkling-2-Mini 在 V100 集群上的部署可行性调研

> 调研日期：2026-11-26  
> 目标集群：`gpu19`（8× V100-SXM2-32GB，剩余磁盘 818 GB，当前常驻 DeepSeek-V4.1-Flash-1017）与 `gpu18`（7× 健康 V100-SXM2-32GB，GPU5 硬件故障已屏蔽，剩余磁盘 158 GB，内存 376 GB，当前常驻 Inkling-2-Small）。

---

## 1. 总结结论（TL;DR）

两款模型在现有 V100 (`sm70`) 集群上均**高度可行**，且**无需从零造轮子**——现有两套引擎（`gpu19` 的 `1Cat-vLLM` `src-pp2` 与 `gpu18` 的 `llama.cpp`）已经内置核心架构支持：

| 模型 | 参数规模 / 架构 | 推荐 V100 引擎 | 最少卡数 | 预估 / 实测速度 (V100) | 多模态 | 投机解码 | 综合可行性 |
|---|---|---|---|---|---|---|---|
| **Qwen3.8-Flash-Next** | 125B MoE (`qwen4_exp`, HC+GDN+QSA+PLE), 256K | **1Cat-vLLM (`src-pp2`, TP4)**（纯文本极速）<br>`llama.cpp`（含视觉多模态） | 4× V100 (TP4)<br>4–7× V100 | **实测 92–150 t/s**（4×V100 NVFP4/IQ3_S + MTP4/5；C4 聚合 **280 t/s**） | `llama.cpp` 支持；`1Cat-vLLM` SM70 路线当前仅 `--language-model-only` | 原生 MTP4/5（1Cat-vLLM 已内置） | **极高（首选高吞吐主力）** |
| **Inkling-2-Mini** | 26.4B MoE / 3.4B 实际激活 (5.4B 等效), `inkling2_loop` 24 物理层→48 逻辑层, 1M | **`llama.cpp`**（`gpu18` 现成二进制已内置 `inkling2_loop` + `draft-dspark`） | **1× V100**（17.6 GB 4-bit 或 22.9 GB 8-bit） | 预估 **80–130+ t/s** [INFERENCE]（单卡 + DSpark 2-draft，无跨卡通信） | **原生支持**（`mmproj-F16.gguf` 639 MB） | **DSpark**（`--spec-type draft-dspark --spec-draft-n-max 2`） | **极高（开箱即用、零代码改动）** |

**最佳集群排布建议**：
- `gpu19`（8× V100）：继续专跑 **DeepSeek-V4.1-Flash-1017**（PP2×TP4，180 t/s + 512K + 视觉）。
- `gpu18`（7× V100）：若替代当前的 `Inkling-2-Small`（42/48 层、23.5 t/s），可实现**一机双模**：
  - **4× V100（TP4）** 跑 **Qwen3.8-Flash-Next**（`1Cat-vLLM` NVFP4/IQ3_S + MTP4/5，单流 92–150 t/s，256K 上下文）；
  - **剩余 3× V100** 跑 **1–3 个独立单卡 `Inkling-2-Mini` 副本**（`llama.cpp` + `mmproj` + `DSpark`，单卡自带视觉与 128K 上下文）。

---

## 2. Qwen3.8-Flash-Next 详细分析

### 2.1 模型规格与量化体积
- **架构**：`Qwen4ExpForConditionalGeneration`（`qwen4_exp`），**125B** 总参数 MoE，采用 Qwen4 架构：Hyper-Connections（`hc_count=4, hc_lowrank=320`）+ Gated DeltaNet 线性注意力 + QSA 稀疏注意力 + PLE / N-gram 查表（`ngram_vocab_size_base=20M`），原生 **256K** 上下文，支持图文/视频多模态。
- **Unsloth Dynamic v3.1 GGUF 体积与精度**（来源：[Unsloth Qwen3.8-Flash-Next 文档](https://unsloth.ai/docs/models/qwen3.8-next)）：

| 量化档位 | 体积 | Top-1 恢复率 | Mean KLD | 7× V100 (224 GB) 适配 |
|---|---:|---:|---:|---|
| `UD-IQ3_XXS` | 82.0 GB | 85.41% | 0.1651 | 4 卡可全装（含 PLE 卸载） |
| `UD-Q3_K_XL` | 90.0 GB | 88.32% | 0.1065 | 4 卡可全装 |
| `UD-IQ4_XS` | 93.7 GB | 89.55% | 0.0836 | 4–5 卡全装 |
| **`UD-Q4_K_XL`** | **111.3 GB** | **92.26%** | **0.0469** | **5–6 卡全装（推荐 GGUF 甜点）** |
| `UD-Q5_K_XL` | 158.3 GB | 93.68% | 0.0304 | 6–7 卡全装 |
| `UD-Q6_K_XL` | 169.2 GB | 94.09% | 0.0271 | 7 卡全装 |
| `Q8_0` | 188.2 GB | 94.12% | 0.0266 | 7 卡极限全装 |

- **共享 MTP 模块**（`mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf`）：仅 **2.79 GB**（复用主模型 embedding）。

### 2.2 V100 (`sm70`) 引擎支持现状

#### 路线 A：`1Cat-vLLM`（`gpu19:/opt/dsv100-engine/src-pp2`）——已验证生产级支持
检查本集群现有 `src-pp2` 源码发现，该仓库**已完整合入 Qwen3.8-Flash-Next 的 SM70 (V100) 生产内核**（`vllm/models/qwen4_exp/nvidia/sm70_*.py`、`qsa.py`、`vllm/model_executor/model_loader/gguf_adapters/qwen4exp.py` 及 `csrc/sm70_turbomind/ops/mxfp4_qpn_m1_sm70.cu`），并附有两份实测文档：

1. **NVFP4 路线**（来源：`src-pp2/docs/design/sm70_qwen38_flash_next_nvfp4.md` 与 `sm70_qwen38_reproducible_baseline.md`）：
   - 硬件与并行：**4× V100-SXM2-32GB，TP4 / PP1**，FP16 激活与 KV，TurboMind W4A16 执行 NVFP4 专家；PLE 采用**磁盘 mmap prefill + rank-local pinned-UVA decode**；支持 **262,144 (256K)** 上下文。
   - **实测吞吐（4× V100）**：
     - 无 MTP 精度保持基线：**~67.6 t/s**；
     - 原生 **MTP4**（HumanEval8 无思考）：**126.81 t/s**（平均接受长度 4.747，接受率 93.7%）；
     - 原生 **MTP5**（direct-NVFP4 verifier）：**150.17 t/s**（平均接受长度 4.8125，接受率 95.3%，每轮 verifier 23.41 ms）；
     - 64-prompt 官方思考模式审计：**82.13 t/s** 加权纯解码（全局 MTP4 平均接受长度 2.671）。
   - **限制**：SM70 路线当前显式要求 `--language-model-only`（关闭视觉塔，避免 Qwen3.5 多模态私有 API 不匹配）。

2. **GGUF 路线**（来源：`src-pp2/docs/design/sm70_flashnext_gguf_mtp4_operator_routes.md`）：
   - 模型：`Flash-Next GSQ-RCO IQ3_S` + FP16 MTP4，**4× V100-SXM2-32GB，TP4**。
   - **实测吞吐**：
     - C1（8192 输入 / 256 输出）：**92.27 t/s**（26.07 ms/轮）；
     - C4（4 并发）：聚合 **280.44 t/s**（52.06 ms/轮）。

#### 路线 B：`llama.cpp`（`gpu18:/opt/dsv100-engine/llama.cpp`）——支持多模态
- `gpu18` 当前已编译的 `llama.cpp` 已包含 `LLM_ARCH_QWEN4EXP`（`src/llama-arch.cpp:49`、`src/models/models.h:2973`），可直接加载 GGUF + `mmproj-BF16.gguf` 跑**完整图文多模态**，且 `UD-Q4_K_XL` (111.3 GB) 可全层放进 `gpu18` 7× V100（零 CPU 卸载）。
- 若要在 `llama.cpp` 中开启 MTP（`--spec-type draft-mtp --spec-draft-n-max 5`，1.3–1.7× 提速），需合入上游 `danielhanchen/llama.cpp` 的 `qwen4exp/mtp` 分支。

### 2.3 风险与前置条件
- **磁盘空间**：`gpu18` 根分区仅剩 158 GB（`Inkling-2-Small` 占 ~224 GB），若与 Small 共存仅够放 `UD-Q4_K_XL` (111 GB) 或 `UD-IQ4_XS` (94 GB)；若移除 Small 或放到 `gpu19`（剩 818 GB）则无压力。
- **拓扑要求**：`1Cat-vLLM` TP4 需要 4 张同板 NVLink 互联 V100（`gpu19` 板 B `0,1,2,3` 或板 C `4,5,6,7`；`gpu18` 需选健康 4 卡如 `0,1,2,3`，避开故障 GPU5）。

---

## 3. Inkling-2-Mini 详细分析

### 3.1 模型规格与循环架构特点
- **架构**：`Inkling2LoopForConditionalGeneration`（`inkling2_loop`），Apache 2.0 协议，**26.4B** 物理总参数 MoE（8/128 SwiGLU 专家），每遍实际激活 **3.4B**（循环后等效 **5.4B**），`hidden_size=2304`，`intermediate=1152`，24 Q 头 / 8 KV 头，5:1 滑动窗口（1024）与全注意力交替，全注意力层带动态 K/V 短卷积，原生 **1M** 上下文，支持图文多模态。
- **循环机制**：仅存 **24 个物理层**——层 0–5 执行 1 遍、层 6–17 **循环执行 3 遍**（共享权重）、层 18–23 执行 1 遍，共 **48 次逻辑层访问**；第 2、3 遍通过跨遍 `messages` 与 rank-64 门控融合前一遍残差输出。
- **KV Cache 注意事项**：循环节省了权重显存，但 **48 次逻辑层访问各自保留独立 KV 与短卷积状态**。得益于 5/6 层为 1024 滑动窗口且仅 8 个 KV 头，真正随上下文线性增长的只有 8 个逻辑全注意力层：
  - 单卡 32 GB V100 上，`UD-Q4_K_XL` (17.63 GB) + `mmproj-F16` (0.64 GB) + `dspark-Q8_0` 后剩余 ~12 GB，跑 **64K–128K**（Q8_0 KV）非常充裕；
  - 1M 上下文在单卡 32 GB 上装不下，如需 256K–1M 需 2 卡或 KV 量化。
- **Unsloth GGUF 体积与精度**（来源：[Unsloth Inkling-2-Mini 文档](https://unsloth.ai/docs/models/inkling-2-mini) / [Authon 整理](https://blog.authon.dev/run-inkling-2-mini-locally-vram-quants-1m-context)）：

| 量化档位 | 体积 | Mean KLD (vs Q8) | Top-1 一致率 | V100-32GB 单卡适配 |
|---|---:|---:|---:|---|
| `UD-IQ3_XXS` | 11.66 GB | 0.0269 | 94.7% | 单卡极宽松 |
| `UD-Q3_K_XL` | 13.63 GB | 0.0174 | 96.3% | 单卡宽松 |
| `UD-IQ4_XS` | 15.73 GB | 0.0109 | 97.7% | 单卡宽松（几乎与 Q4_K_XL 等质） |
| **`UD-Q4_K_XL`** | **17.63 GB** | **0.0107** | **98.0%** | **单卡推荐（含 mmproj + DSpark + 64K–128K KV）** |
| **`UD-Q8_K_XL`** | **22.87 GB** | 参考基线 | — | **单卡可跑 32K–64K，双卡可跑 256K+** |

- 配套文件：`mmproj-F16.gguf`（639 MB）、`dspark-Inkling-2-Mini-Q8_0.gguf`（DSpark 草稿头）。

### 3.2 V100 (`sm70`) 引擎支持现状

#### 路线 A：`llama.cpp`（`gpu18:/opt/dsv100-engine/llama.cpp`）——开箱即用，零改动！
已检查 `gpu18` 现成源码与二进制确认：
- 已内置 `LLM_ARCH_INKLING2_LOOP`（`src/models/inkling2-loop.cpp`、`src/llama-arch.cpp:188`）；
- 已内置 `--spec-type draft-dspark` 投机解码支持（`common/arg.cpp:364`）；
- 甚至我们刚为 `Inkling-2-Small` 打好的 `-sm tensor` 补丁（`llama-model.cpp:668/683/739`、`llama-memory-recurrent.cpp:128`）也已同步覆盖 `LLM_ARCH_INKLING2_LOOP`。
- **单卡即可部署，无需多卡通信**：1× V100-SXM2-32GB 具备 900 GB/s HBM2 带宽，配合 3.4B 实际激活参数和 DSpark 2-token 投机解码（`--spec-draft-n-max 2`），预计单流 decode 可达 **80–130+ t/s** [INFERENCE]（参考：RTX 5090 实测 ~104 t/s、M5 Max ~125 t/s）。
- **下载文件注意**：Unsloth 仓库根目录的 GGUF 使用其私有分叉布局，**主线 `llama.cpp` 应下载 `ggml-org/Inkling-2-Mini-GGUF`（`IQ4_NL` / `Q8_0`）或 `unsloth/Inkling-2-Mini-GGUF` 的 `Mainline_Support/` 目录下文件**。

#### 路线 B：vLLM / SGLang——不建议上 V100
- `gpu19` 的 `1Cat-vLLM` (`src-pp2`) 当前**无 `inkling2` 模型实现**；上游 vLLM/SGLang 的 Day-0 支持面向原版 NVFP4+MXFP8 权重与 Blackwell/Hopper（FA4/SM103），移植到 V100 投入产出比远不如直接用现成 `llama.cpp`。

### 3.3 使用注意点
- 官方模型卡指出 Inkling-2-Mini 在调试代码时偶发长思考循环，且平均输出 token 数比 Qwen3.8-27B 多约 38%，接入代理/CLI 时建议配置 `max_tokens` 与最大轮次上限。
- 推荐采样与投机参数：`--spec-type draft-dspark --spec-draft-n-max 2 --n-gpu-layers-draft 99 --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0`。

---

## 4. 下一步执行建议

1. **最快落地验证（< 30 分钟）**：在 `gpu18` 下载 `ggml-org/Inkling-2-Mini-GGUF`（`IQ4_NL` ~17 GB + `mmproj-F16.gguf` + `dspark-Inkling-2-Mini-Q8_0.gguf`），用现有 `llama-server` 在单张 V100 上实测吞吐、DSpark 接受率与 128K 上下文表现。
2. **高吞吐 125B 落地**：若决定上线 **Qwen3.8-Flash-Next**，优先走 `1Cat-vLLM` (`src-pp2`) 的 **4× V100 TP4** 路线（`RadixArk/Qwen3.8-Flash-Next-NVFP4` 或 GGUF `IQ3_S` + MTP4/5），可直接获得 **92–150 t/s** 单流与 **280 t/s** 并发吞吐；如需视觉能力则用 `gpu18` 的 `llama.cpp` 跑 `UD-Q4_K_XL` + `mmproj-BF16.gguf`。
