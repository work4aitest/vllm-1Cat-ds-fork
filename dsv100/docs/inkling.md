# Inkling-2-Small 在 V100 上的实测（gpu18 / gpu19）

> 工作记录。所有数字均为真机输出，标注来源文件。
> 建立于 2026-11-25，最后一次更新见文末。

## 0. 一句话结论

| 问题 | 答案 | 证据 |
|---|---|---|
| 13.6 t/s 是量化超显存导致的吗？ | **是，但不止"超一点"**：7 张可用 V100 装 210.45 GiB 权重 + 2.64 GB 计算缓冲，只能 `-ngl 45` → **4 层（约 364 MB 专家权重）留 CPU** | `tmp/g45.log`、`llama-model.cpp:1898` |
| 多模态测过吗？ | **测过**，`--mmproj mmproj-F16.gguf --image`，四色全对 | 见 §3 |
| 并发测过吗？ | **本文件 §4 首次测**（历史三次 `llama-server` 全加载失败，从未有 serving 基准） | §4 |

## 1. 模型与量化事实

- 权重 **226,644,230,688 B = 210.45 GiB**（不要写成 212 GiB）。
- 1092 个张量的实际类型分布：

```
{'BF16': 48, 'F32': 658, 'IQ2_S': 40, 'IQ3_S': 48, 'IQ4_XS': 8, 'Q6_K': 122, 'Q8_0': 168}
```

**没有任何张量是 IQ3_XXS** —— 那个只是 ftype 标签。
层 0–39 专家是 IQ2_S(gate_up)/IQ3_S(down)；层 40–47 升级到 IQ3_S/IQ4_XS。

- 架构：`inkling2`，48 层，每层 384 专家、top-8（sigmoid，`expert_weights_scale=8.0`，SITU），
  **无共享/稠密 FFN**；`ffn_gate_up_exps{4608,4608,384}` + `ffn_down_exps{2304,4608,384}`。
  每 token 激活约 12.23 G 参数 ≈ 24.5 GFLOP。
- 每第 6 层（5,11,17,23,29,35,41,47）是 SWA。
- 元数据：`block_count=48`、`embedding_length=4608`、`head_count=48`、`head_count_kv=8`、`ROPE_TYPE_NONE`。

## 2. 为什么必须掉到 CPU（gpu18，7 卡）

### 2.1 `-ngl 45` 实际是 4 层在 CPU，不是文档说的 3 层

`llama-model.cpp:1898`：

```cpp
i_gpu_start = max(n_layer + 1 - n_gpu_layers, 0) = max(49 - 45, 0) = 4
```

反证（两条独立）：
1. 若为 3 层，则 `i_gpu_start = 3`，第 47 层要落卡时 `devices.at(7)` 越界 → 起不来。
2. dev3 实测峰值 26060 MiB，对应 L24–29（24.89 GiB）；若为 L23–29 则需 29.04 GiB，差 3.9 GiB。

### 2.2 每卡 VRAM 账本（`CUDA_VISIBLE_DEVICES=0,1,2,3,4,6,7` 重编号后）

| CUDA dev | 物理 GPU | peak MiB | 承载 |
|---|---|---|---|
| 0 | 0 | 29190 | L4–9 + 2.64 GB 计算缓冲 |
| 1 | 1 | 30296 | |
| 2 | 2 | 30330 | |
| 3 | 3 | 26060 | L24–29 |
| 4 | 4 | 30320 | |
| 5 | **6** | 29840 | L37–42 |
| 6 | **7** | 28868 | L43–47 + output（output ≈ 0.65 GiB） |

**陷阱**：CUDA dev5 = 物理 GPU6。`--tensor-split` 的 7 个值与 `i_gpu_start` 都按重编号后的 dev 下标算。

### 2.3 为什么 `-ngl 46` 也不行

计算缓冲 2.64 GB 只能落 CUDA0；而 CUDA0 在 `-ngl 45` 下只剩约 2988 MiB。
实测：`g46b.log:4` = `2641533184 B`、`g46.log:4` = `2730203392 B` → OOM。

### 2.4 为什么 `--split-mode row` 也不行

```
device CUDA0 does not support split buffers     # row.log:3-9
```

IQ 系专家张量没有 split buffer。

### 2.5 性能账：排除算力与带宽墙

333 GFLOPS ≈ 单卡 FP32 峰值的 2.1%、FP16 tensor 的 0.27%；
≈ 95 GB/s ≈ 7 卡 HBM 合计的 1.6%。

→ **不是算力/带宽瓶颈**，是「48 级严格串行 + 其中 4 级在 CPU」的结构。

Deeper：每 token 在 CPU 上处理约 364 MB IQ2_S/IQ3_S 专家权重（24 线程解量化 + matmul），
按 5–10 GB/s 有效带宽约 36–73 ms；44 级在 7 卡上逐层串行。实测 73.5 ms/token 与该预算吻合。

## 3. 多模态（已测，通过）

命令（`llama-cli`）：

```bash
--mmproj /opt/dsv100-engine/models/mmproj-F16.gguf --image <png>
```

- mmproj 是 **F16，658,223,328 B**。
- 输出标志：`mtmd batch encoding done in 70 ms`。
- 结果：四色图（红绿蓝白）识别**全对**。
- 冷加载 507 s；热加载约 70 s。

## 4. 并发与投机解码（本文件首测）

### 4.1 并发（`-ngl 45 -np 8`，无投机，N_PREDICT=96）

服务：`/tmp/start_srv.sh 45 8`，`-c 8192 -t 24 -b 512 -ub 256 -fa on`，
`--tensor-split 0.8566,0.9993,0.9993,1.0000,0.9993,0.9821,0.9231`。
基准：`/tmp/inkling_bench.py 1 2 4 8`。

| 并发 | 聚合 t/s | 相对单路 | 单请求 decode t/s | ms/token |
|---|---|---|---|---|
| 1 | 12.89 | 1.00× | 13.96 | 70.9 |
| 2 | 18.88 | 1.46× | 10.10 | 98.0 |
| 4 | 24.64 | 1.91× | 6.75 | 147.3 |
| 8 | **28.78** | **2.23×** | 4.01 | 247.2 |

**结论**：8 路并发只拿到 2.23×，且 4→8 的边际收益仅 1.17×——批处理已饱和。
单请求 decode 从 13.96 掉到 4.01（−71%），因为 layer-split 是**串行流水**：
批内多请求共用同一趟 48 级流水，GPU 时间被摊销，但每级里 batch 内的 token 要一起排队。
`-np 4` 时代复测值 1路 12.85–13.97 / 2路 18.88–19.55 / 4路 25.18–26.03，与上表自洽。

`/metrics` 拆分（累计 68 prompt / 224 predicted）：

```
llamacpp:prompt_tokens_seconds        28.0853   # prefill ≈ 28.2 t/s
llamacpp:predicted_tokens_seconds      7.88198  # 逐槽平均，被并发拉低
llamacpp:n_busy_slots_per_decode       2.30303  # 批处理确实生效
llamacpp:n_decode_total                     99
```

所有并发级别的 `mean_decode_ms_per_tok` 与 `n_busy_slots_per_decode` 都证明：
**瓶颈不是调度，是每 token 的权重读取**。

### 4.2 ngram 投机解码（`--spec-type ngram-simple`）

**陷阱**：只写 `--spec-type ngram-simple`（不显式给 `-size-n/-size-m`）会让
**请求永久挂死**——`health=200` 但 `tokens_predicted_total` 恒为 0，
`spec_decode_num_draft_tokens_total` 也恒为 0。加了显式参数才工作：

```bash
--spec-type ngram-simple --spec-ngram-simple-size-n 2 \
  --spec-ngram-simple-size-m 4 --spec-ngram-simple-min-hits 1
```

实测（`-np 4`）：

| 并发 | 无投机 t/s | ngram 投机 t/s | 变化 |
|---|---|---|---|
| 1 | 12.89 | **14.64** | +13.6% |
| 4 | 24.64 | **14.24** | **−42%** |

接受统计（累计 84 轮草稿 / 330 draft token / 140 接受 = **1.67 tok/轮**）：

```
spec_decode_num_drafts_total                 84
spec_decode_num_draft_tokens_total          330
spec_decode_num_accepted_tokens_total       140
accepted_per_pos{position="0"}               43   # 51% 命中
accepted_per_pos{position="1"}               34
accepted_per_pos{position="2"}               32
accepted_per_pos{position="3"}               31
```

**结论**：`ngram-simple` 靠文档内 n-gram 重复，算术/推理题几乎不重复 → 1.67 tok/轮远达不到
DS 的 4.70。且 ngram 缓存按槽位隔离，并发时互相挤占，4 路直接退化 42%。
**这条路线对通用对话没有收益**，只有高度模板化输出（代码补全、结构化生成）才值得开。

## 5. 张量并行（`-sm tensor`）改造与 7 卡实测（2026-11-26）

### 5.1 引擎侧改造与数值门（已全部通过）

在 `gpu18:/opt/dsv100-engine/llama.cpp` 实现了 `inkling2` 的 `-sm tensor` 完整支持：

1. **四站点短卷积状态行**：`llama-memory-recurrent.{h,cpp}` 为 `inkling2` 每层分配独立状态行 `cache_r_l%d_{k,v,post,ffn}`（宽 `(n_shortconv_l_cache - 1) * channels_site`，F32）；`k/v` 按 `AXIS_0` 以 `(n_conv - 1) * granularity_kv|v` 拆分，`post/ffn` 保持 `MIRRORED`；`inkling2.cpp` 的 `convolve()` 逐站点读写。
2. **卷积与逐头偏置对齐**：`llama-model.cpp` 将 `attn_{k,v}_conv`、`attn_{k,v}_conv_proj`（按 KV 头粒度）、`attn_rel`、`attn_rel_clip`、`attn_sink_proj` 纳入 `AXIS_1` 头拆分；`inkling2.cpp` 的 `zero_sinks` 改为每层独立 `ggml_fill`（避免 `-ngl < 48` 时 CPU/Meta 跨后端共享拷贝丢掉 `GGML_OP_FILL`）。
3. **Meta 后端修复（`ggml-backend-meta.cpp`）**：
   - `handle_flash_attn_ext` 放行 `AXIS_2` 逐头相对位置 bias（`src[3]`）；
   - `ggml_backend_meta_buffer_init_tensor_impl` 修复 `split_internal_offset`（增加 `t_ij->view_offs < tensor->nb[split_dim]`），消除 `convolve()` 中 `lag >= 2` 动态 tap 视图偏移被错误按比例缩放的问题。
4. **V100 NCCL 兼容**：`gpu18` 系统自带 `NCCL 2.32.6+cuda13.5` 已移除 Volta `sm_70` 内核（`ncclLaunchKernel: named symbol not found`）；使用 `gpu19` venv 内的 `NCCL 2.27.5+cuda12.9`（`LD_PRELOAD=/tmp/libnccl_sm70.so.2`）恢复正常。

2 卡数值门（`CUDA_VISIBLE_DEVICES=0,1`，真实 NCCL 2.27.5）：

- `test-llama-archs -a inkling2`：`CUDA0` `3.95e-08`、`CUDA1` `3.95e-08`、**`Meta` `OK (3.95e-08)`**（4/4 通过）。
- `test-llama-archs -a '^llama$'`：Dense `5.42e-10`、MoE `9.54e-10`（8/8 通过）。

### 5.2 7 卡真模型实测（`gpu18`，`CUDA_VISIBLE_DEVICES=0,1,2,3,4,6,7`，`llama-bench -fa 1 -p 128 -n 64 -r 3`）

| 配置 | CPU 层数 | `pp128` (t/s) | `tg64` (t/s) | 源日志 |
|---|---:|---:|---:|---|
| `-ngl 45 -sm layer`（基线） | 4 | 28.2 | 13.6 | §2 / §4 |
| `-ngl 45 -sm tensor`（NCCL 2.27.5） | 4 | **109.93 ± 40.10** | 7.86 ± 0.51 | `gpu18:/tmp/ink_tp7_ngl45_nccl.log` |
| `-ngl 47 -sm tensor`（NCCL 2.27.5） | 2 | **180.14 ± 36.72** | 7.95 ± 1.04 | `gpu18:/tmp/ink_tp7_ngl47_nccl.log` |
| `-ngl 99 -sm tensor`（7 卡） | 0 | OOM（dev3 需 32,288 MiB） | — | `gpu18:/tmp/ink_tp7_bench.log` |

### 5.3 健康 8×V100 实测（`gpu19`，`-ngl 99` 全量 48 层落卡）

> 注：`gpu19` GPU 2 在高显存页有 9 个 retired DBE page（~22 GiB 以上触发 Xid 48），通过 `-ts` 将 GPU 2 限在 ≤ 19 GiB 后 8 卡全量稳定运行。

| 配置 | CPU 层数 | `pp128` (t/s) | `pp512` (t/s) | `tg64` (t/s) | 源日志 |
|---|---:|---:|---:|---:|---|
| 8 卡 `-ngl 99 -sm layer`（`-ts 0.90/1/0.65/1/1/1/0.90/0.75`） | 0 | 161.84 ± 3.93 | **291.99 ± 0.71** | **24.96 ± 0.71** | `gpu19:/tmp/ink_gpu19_layer8_ngl99.log` |
| 8 卡 `-ngl 99 -sm tensor`（NCCL 2.27.5，`-ts 1/1/0.65/1/1/1/1/1`） | 0 | **388.30 ± 175.83** | — | **22.83 ± 3.86** | `gpu19:/tmp/ink_gpu19_tp8_ngl99_nccl.log` |

**8 卡 `llama-server` 128K + 2 并发 + 多模态实测**（`-ngl 99 -sm layer -ts 6,7,4,7,7,7,5,5 -mmdev CUDA7 -ctk q8_0 -ctv q8_0 -c 131072 -np 2 -b 256 -ub 64`，源日志 `gpu19:/tmp/ink_gpu19_srv_bench.log`）：

- **单流 decode**：**23.5 t/s**（TTFT 268 ms，3 轮全 23.5 t/s）；
- **2 路并发**：聚合 **31.1 t/s**（单路 18.9 / 18.8 t/s）；
- **128K 上下文显存关键参数**：Inkling-2 相对位置偏置 `kq_b`（`48 * n_kv * n_ubatch * 4 B`）在 `-c 131072 -ub 256` 下需 6.38 GiB 计算缓冲，改为 **`-ub 64`** 后降至 1.60 GiB，配合 **`-mmdev CUDA7`**（避开 CUDA0）即可全量落卡。

**关键发现**：

1. **去掉 CPU 掉层后，8 卡全 GPU 让单流 decode 翻倍**：`13.6 → 24.96 t/s`（`-sm layer`），`-sm tensor` 也从 7 卡 `7.95 t/s` 升至 `22.83 t/s`、且 `pp128` 达 **388.30 t/s**（相对 7 卡层切分 `28.2 t/s` 提速 **13.8×**）。
2. **为什么仍达不到 100 t/s**：`llama.cpp` 即使全 48 层落 8×V100，decode 仍停在 **23–25 t/s**（40–44 ms/token），原因有二：(a) `llama.cpp` 无 Inkling-2 的 5 层 RNN DSpark 投机草稿头；(b) `-sm tensor` 的 Meta 后端无多卡 CUDA Graph，每 token ~94 次跨卡 AllReduce 抵消了张量并行的带宽收益。

### 5.4 引擎选型评估（能否在 V100 上把 Inkling-2-Small 做到 100+ t/s）

| 引擎 | 上游支持状态 | 在 V100（sm_70, 32 GB × 8）上的落地成本 |
|---|---|---|
| **llama.cpp** | 已支持 `UD-IQ3_XXS`（210.45 GiB）+ 多模态 + 本次补齐 `-sm tensor` | **当前唯一可跑引擎**。Prefill 达 180 t/s，多模态可用；但缺多卡 CUDA Graph 与 DSpark RNN 投机头，decode 停在 8–14 t/s（层切分 8 路聚合 28.78 t/s）。 |
| **vLLM** | Day-0 支持（PR #67325，11-12） | 官方权重为 **394 GB NVFP4+MXFP8**，依赖 Hopper/Blackwell（TensorRT-LLM/FlashInfer/FA4/Gluon tcgen05/NVLink multicast）。移植到 V100 需重写 GGUF IQ2_S/IQ3_S 专家缓存 + sm_70 相对偏置注意力 + 4 站点短卷积 + DSpark RNN 投机头，工程量等同整套 DS-V4.1 V100 fork（数月级），**不建议投入**。 |
| **SGLang** | Day-0 支持（PR #50186） | 同上，仅支持 H200/B200/GB200/GB300/MI350X/TPU7x（FA4 + DeepGEMM MegaMoE），不支持 sm_70 与 GGUF IQ 量化，**不建议投入**。 |

## 6. 校验与收尾记录

- `gpu18:/opt/dsv100-engine/models/mmproj-F16.gguf`（658,223,328 B）sha256：`f7f518e8ebe3b2c1fdd7109a22f9cda302cbe429c024ba5850647605438116dc`。
- 已修正 `gpu18:/opt/dsv100-engine/offline/REBUILD.md` 两处「3 layers on CPU」→「4 layers on CPU」。
- `gpu19` 八卡 `-ngl 99` 对照已完成（见 §5.3），随后 `gpu19` 已切回生产 DS 1017 `serve-pp2`。
- `gpu18` 已常驻 `llama-server`（端口 `18043`，本地隧道 `127.0.0.1:18044`，`-ngl 42 -sm layer -ts 5,7,6,7,6,5,5 -mmdev CUDA6 -ctk q8_0 -ctv q8_0 -c 131072 -np 2 -b 256 -ub 64`），并在 `~/.omp/agent/models.yml` 注册为 `gpu18/inkling-2-small`（文本 + 图像均通过隧道与 `omp` CLI 验证）。

> 最后更新：2026-11-26
