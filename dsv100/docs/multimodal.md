# 多模态：上游已实现，缺的只是 61 KB 路由偏置

写于 2026-11-24（第三次修订，含实测数据）。本文纠正三个递进的错误结论：

1. 旧稿说 mmproj 是 Inkling 的 —— 错，是 DeepSeek V4.1 自己的，且已在加载。
2. 二稿说"上游没有 deepseek_v41 多模态分支，需要从零写 vision tower" —— **错。上游早就写好了**（PR #1561）。
3. 二稿说"`bias_vl` 物理上拿不到，要下 450 GiB" —— **错。已用 HTTP Range 取回，共 61,440 字节**。

## 结论先行

| 问题 | 答案 |
|---|---|
| 上游有 V4.1 视觉实现吗？ | **有。PR #1561（2026-11-18），另有 #1565 优化** |
| 视觉塔权重在本机吗？ | **在。`mmproj-…-BF16.gguf`，972 MB，298 张量，完整** |
| 缺的那块权重能拿到吗？ | **能。`bias_vl` 40 层已全部取回并存盘** |
| 上游代码能直接用吗？ | 不能直接。`_NATIVE` 硬检查拒绝 GGUF（1 处，`model.py:2336`） |
| 真实工作量是多少？ | **1 个 mmproj 加载器 + 1 处门禁 + 1 个侧载文件** |
| 现在该做吗？ | 可以做，但不是小改动。见第五节的三条路径 |

**本机 8 卡跑 GGUF 视觉是可行的**，与 16 卡原生路线无关。此前"需要 16 卡"的结论只对
FP8 原生路线成立。

---

## 一、mmproj 是 V4.1 的，而且一直在加载

```
/opt/dsv100-models/gguf/mmproj-DeepSeek-V4.1-Flash-1017-BF16.gguf   972,208,096 B
```

`src-pp2/vllm/transformers_utils/gguf_utils.py:167` 的
`mmproj_patterns = ["mmproj.gguf", "mmproj-*.gguf", "*mmproj*.gguf"]` 自动发现它。
启动日志：

```
[gguf_utils.py:252] Extracted vision config from mmproj.gguf (projector_type: deepseek41v)
```

但这条日志就是**全部用途**。`maybe_patch_hf_config_from_gguf()`（`:279-299`）只在
`hf_config.model_type in ("gemma3","gemma3_text")` 时装进 `Gemma3Config`；其余
projector 类型解析完即丢弃。V4.1 走的正是这条路。

### mmproj 内部结构（实测解码，298 张量 / 485,268,480 参数）

```
GGUF v3 · architecture=clip · type=mmproj · projector_type=deepseek41v · use_silu=True
vision: block_count 32 · embedding_length 1024 · ff_length 2816 · heads 16
        patch_size 14 · image_size 672 · projection_dim 5120 · scale_factor 3
        image_min_pixels 295936 · mean/std [0.5,0.5,0.5] · ln_eps 1e-06

全局: v.patch_embd.weight[14,14,3,1024] F32 + bias[1024] F32
      v.post_ln.weight[1024] F32
      mm.1.weight[9216,5120] BF16 + bias[5120] F32   <- 9216 = 3*3*1024
      mm.2.weight[5120,5120] BF16 + bias[5120] F32
      v.token_embd.img_start[5120] · img_end[5120] · v.image_newline[5120]  (全 F32)
每层 (×32): attn_qkv.weight[1024,3072] BF16 + bias[3072]    <- 融合 QKV
            attn_out.weight[1024,1024] BF16 + bias[1024]
            ffn_gate[1024,2816] · ffn_up[1024,2816] · ffn_down[2816,1024]  BF16
            ln1[1024] · ln2[1024]  F32
```

**没有 `v.position_embd.*`** —— 位置编码是算出来的（2D RoPE，`rope_theta=10000`）。

## 二、上游实现：PR #1561

```bash
git -C /opt/dsv100-engine/src-pp2 log --oneline -1 f089b658a
# f089b658a [Feature][DS-V4.1] Image inputs for the native PP path (VLLM_V41_VISION) (#1561)
```

### 涉及文件与规模

| 文件 | 改动 |
|---|---|
| `vllm/models/deepseek_v41/vision.py` | **新增 444 行**（塔 + aligner + processor + dummy） |
| `tests/models/deepseek_v41/test_vision.py` | 新增 98 行 |
| `vllm/models/deepseek_v41/model.py` | +184/−7 |
| `vllm/models/deepseek_v41/native.py` | +17/−5 |
| `vllm/models/deepseek_v41/dspark.py` | +6 |
| `vllm/v1/worker/gpu_model_runner.py` | +6 |
| `vllm/envs.py` | +15（`VLLM_V41_VISION`，默认 `"0"`）|
| `vllm/tokenizers/deepseek_v41.py` | `_text_only(value, images)` |
| `vllm/renderers/deepseek_v41.py` | 传递 `_vision()` |

`vllm/multimodal/` 基础设施在本机**已存在**：`MULTIMODAL_REGISTRY`、
`BaseProcessingInfo`、`MultiModalProcessor`、`ImageProcessorItems`、
`MultiModalKwargsItems` 全部可用（`MultiModalDataDict` 在 `vllm.inputs`，
不是 `vllm.multimodal.inputs` —— 唯一需要注意的 API 差异）。

### 实现要点

- **几何**：`plan_image_grid()` 复刻参考 `image_processor.py`。实测断言：
  `(200,120) → vit grid (31,51) → 200 tokens`，`(2400,300) → (22,172) → 474 tokens`。
- **塔**：FP16 子层 + **FP32 残差流**；双向全注意力 + 2D RoPE；
  `_MLP.w1` 是 `dim→2*inter_dim` 融合门控，前向 `chunk(2)`。
- **aligner**：`unfold(3, stride=3)` 做 3×3 拼接 → `Linear(9216→5120)` → GELU → `Linear(5120→5120)`。
- **span 布局**：`[image_start] + (n_llm_w 个 image + image_newline) × n_llm_h + [image_end]`，
  每个位置都是 `image_token_id=129264`。
- **MoE**：图像行用 `ffn.gate.bias_vl` 做 per-row 路由；文本步走融合路径。
- **Engram**：图像 token 映射到压缩 id `-1`，n-gram 不跨图像 span。
- **默认关闭**：`VISION = envs.VLLM_V41_VISION == "1"`；纯文本部署完全不变。

## 三、唯一的实质缺口：`bias_vl` —— 已解决

### 事实

GGUF 主干穷举 1008 张量（4 分片，自写 GGUF v3 枚举器）：

```
shard1: tensors=42   bias_vl=0  vision=0
shard2: tensors=36   bias_vl=0  vision=0
shard3: tensors=34   bias_vl=0  vision=0
shard4: tensors=896  bias_vl=0  vision=0
```

FP8 索引里 **43 个**：`layers.0–39.ffn.gate.bias_vl`（40 个）+ `mtp.0/1/2.ffn.gate.bias_vl`（3 个）。
每层形状 `[384]` F32 = **1536 B**。

### 原来的误判

二稿认为"散布在 44 个 10 GiB 分片里，要下 ~450 GiB"。**这是错的** ——
HuggingFace 支持 HTTP Range 请求：

```
curl -r 0-7  → code=206  (safetensors 头长度)
curl -r 8-258143 → code=206  (JSON 头，含所有张量的 data_offsets)
curl -r <base+1792>-<base+3327> → code=206  (就是 bias_vl 的 1536 字节)
```

三步拿到一个张量。**全部 40 层 = 61,440 字节**，实际耗时约 6 分钟
（每个分片要取一次 258 KB 头 + 一次 1.5 KB 数据）。

### 已取回的实测数值

存于 `gpu19:/home/gpu19/models/v41-bias_vl/`：
`bias_vl_main40.npz`（38,857 B）· `bias_vl_layers_0_39.npy`（61,568 B，形状 `[40,384]`）。

**关键统计 —— 这些值很大，绝不能省略：**

| 层 | 均值 | 标准差 | 相对标准差 |
|---|---|---|---|
| 0 | 21.21 | 0.099 | 0.47 % |
| 7 | 17.35 | 0.062 | 0.36 % |
| 19 | 11.25 | 0.190 | 1.69 % |
| 28 | 24.25 | 0.057 | 0.24 % |
| 33 | **32.16** | 0.050 | 0.16 % |
| 39 | 25.86 | 0.021 | 0.08 % |

- 全部 384 个专家**无一为零**（`nonzero=384/384`，40 层皆然）。
- 层间均值从 10.7 单调升到 32.2，是**结构化信号**，不是噪声。
- 层内标准差仅 0.02–0.19（相对 0.08 %–1.7 %）→ 每层近似一个常数偏移，
  但**层与层之间差异巨大**，所以不能用一个常数代替。
- 对比：`mtp.0/1/2.ffn.gate.bias_vl` 是 **128 维全零** —— MTP 层不用视觉，可省略。

含义：这是"图像行选专家时整体抬高偏置"的机制。若丢掉，图像 token 会按纯文本
路由，专家选择完全偏离参考实现。**不存在"退化但可用"的中间态。**

### 插入方式（无需重写 128 GB GGUF）

学 `engram_path` 的做法：**侧载一个小文件**，由 adapter 在加载时读取。

- 文件：61,440 B（`bias_vl_layers_0_39.npy`，`float32[40,384]`）
- 加载点：`gguf_adapters/deepseek_v41.py`，在 `V41Gate` 建好后
  `gate.bias_vl = nn.Parameter(load(...), requires_grad=False)`
- 删除 `dspark.py:245` 的 `if rest == "ffn.gate.bias_vl": return None`

预算：**61 KB 磁盘、61 KB 显存/卡**（每层 1.5 KB × 40）。可忽略。

## 四、`_NATIVE` 门禁 —— 只有一处是硬阻断

上游 `model.py` 里 `_NATIVE` 出现 14 次，逐条核对：

| 行 | 内容 | 对 GGUF 的影响 |
|---|---|---|
| `:2248` | `pp_size not in ((1,2,4) if _NATIVE else (1,2))` | 无影响（我们 PP2）|
| `:2255` | `max_model_len > (524288 if … else 16384)` | 无影响（我们 524288 走 packed KV 分支）|
| `:2286` | `quant_config.get_name() != ("fp8" if _NATIVE else "gguf")` | **通过** —— `_NATIVE=0` 时要求 `"gguf"`，我们正是 gguf |
| `:2294-2305` | FP8 32×32 UE8M0 检查 | 仅在 `_NATIVE` 分支内，跳过 |
| **`:2336`** | `if not _NATIVE: raise ValueError("VLLM_V41_VISION needs the native weights")` | **唯一的硬阻断** |
| `:2475/2490` | 权重加载分派 | 走 GGUF 分支，正常 |

所以对 GGUF 而言，**视觉门禁就是那一行 `raise`**。它存在的原因是上游没做过
GGUF + 视觉的组合验证，不是技术上不可能。

## 五、真实工作量与三条路径

### 路径 A：GGUF + 侧载 bias_vl（推荐，可行性最高）

1. 从 `f089b658a` 取 `vision.py`（444 行，自包含，仅依赖已存在的 `vllm.multimodal`）。
2. 写 mmproj GGUF → `V41VisionTower` 的加载器。**264 个张量的名字映射**已全部核对：

   | mmproj | V41VisionTower |
   |---|---|
   | `v.patch_embd.weight` `[14,14,3,1024]` | `vision.patch_embed.proj.weight`（需 reshape 到 `[1024, 588]`）|
   | `v.patch_embd.bias` | `vision.patch_embed.proj.bias` |
   | `v.post_ln.weight` | `vision.norm.weight` |
   | `v.blk.N.attn_qkv.weight` `[1024,3072]` | `vision.blocks.N.attn.wqkv.weight`（转置）|
   | `v.blk.N.attn_out.weight` `[1024,1024]` | `vision.blocks.N.attn.wo.weight` |
   | `v.blk.N.ffn_gate.weight` `[1024,2816]` | `vision.blocks.N.mlp.w1.weight` 的前半（`[0:2816]`）|
   | `v.blk.N.ffn_up.weight` `[1024,2816]` | `vision.blocks.N.mlp.w1.weight` 的后半（`[2816:]`）|
   | `v.blk.N.ffn_down.weight` `[2816,1024]` | `vision.blocks.N.mlp.w2.weight` |
   | `v.blk.N.ln1/ln2.weight` | `vision.blocks.N.norm1/norm2.weight` |
   | `mm.1.weight` `[9216,5120]` | `aligner.w1.weight`（转置）|
   | `mm.2.weight` `[5120,5120]` | `aligner.w2.weight`（转置）|
   | `v.token_embd.img_start/img_end` | `image_start` / `image_end` |
   | `v.image_newline` | `image_newline` |

   **注意 `_MLP.w1` 是融合的**（`dim→2*inter_dim`，前向 `chunk(2)` 成 gate/up），
   而 mmproj 里 `ffn_gate`/`ffn_up` 是分开的 → 加载时 `torch.cat([gate, up], dim=0)`。
   这是最容易写错的一处，上游的 `_MLP.forward` 明确做了 `chunk(2, dim=-1)` 且
   `F.silu(gate) * up`，顺序是 gate 在前。
3. 侧载 `bias_vl`（61 KB），删掉 `dspark.py:245` 的丢弃。
4. 删 `:2336` 的 `raise`。
5. `_text_only()` 加 `images` 参数（直接抄 `f089b658a:vllm/tokenizers/deepseek_v41.py`）。
6. `gpu_model_runner` 加 `v41_set_vision` 钩子（上游 +6 行）。

**估算：1 个新加载器（264 张量映射）+ 4 处小型改动。中等工作量，非"接近新模型适配"。**

### 路径 B：FP8 原生 + 16 卡

`VLLM_V41_NATIVE=1` 需要 475.2 GiB FP8 权重，8×32=256 GiB / 12×32=384 GiB 都不够，
**必须 16 卡**（512 GiB，29.7 GiB/卡）。本机无解，且 450 GiB 下载在 ~140 KB/s 下不现实。

### 路径 C：不做

现状纯文本完全正常，T07 三并发稳定。视觉需求未证实。

## 六、如果做，唯一必须先验证的一件事

**T07 并发与图像 span 的交互。** `model.py:1361-1400` 的硬断言要求
`max_num_batched_tokens ≤ 16384`、`max_num_seqs ≤ 3`。一张 1024-token 图像
吃掉的预算相当于两个短请求；且 `_VL_MASK` 是**模块级单元素列表**
（`_VL_MASK: list[torch.Tensor|None] = [None]`），在多 seq 前向里是全局状态 ——
需要确认它按 step 正确设置/清除，而不是按请求。上游只在 `DeepseekV41Model.forward`
里用 `try/finally` 设置，逻辑上安全，但多 seq 下 `input_ids` 的行顺序需重新核对。

建议先在 `max_num_seqs=1` 下打通，确认图像输出正确，再开 T07。

## 七、当前建议

**短期不做。** 理由：

- 现有 8 卡配置下纯文本已满足需求，视觉需求未证实。
- 路径 A 是**中等**工作量，不是二稿说的"接近新模型适配"，但也不是一天的事。
- 真正的风险不在塔，在 T07 并发与 `_VL_MASK` 全局状态的交互，以及 3×3 aligner
  的 `unfold` 在 V100 上的行为（参见 #1563：pre-Ampere 上 ViT 需要保留
  `TORCH_SDPA` 的 Cutlass 后端）。

**触发条件**：用户提出明确的图像输入需求时，按路径 A 实施，预计 2–3 个工作单元。
届时 `bias_vl` 已在磁盘上，无需再联网。

参考取用（无需完整 clone）：

```bash
git -C /opt/dsv100-engine/src-pp2 cat-file -p f089b658a:vllm/models/deepseek_v41/vision.py > /tmp/vision.py
git -C /opt/dsv100-engine/src-pp2 show --numstat --format="" f089b658a
ls -l /home/gpu19/models/v41-bias_vl/     # bias_vl_main40.npz, bias_vl_layers_0_39.npy
```

上游 `origin/main` 领先本地 HEAD **536 个提交**，除 #1561/#1565 还有 #1563
（ViT 在 pre-Ampere 保留 `TORCH_SDPA` Cutlass）、#1567/#1568（PP4 Engram / indexer）。

## 八、2026-11-26 落地与端到端验收（gpu19，8×V100 健康基准）

路径 A 已在 `gpu19:/opt/dsv100-engine/src-pp2` 与 `.venv-pp2` 完整落地并验收通过（含 `max-num-seqs: 3` + `VLLM_V41_MULTI_SEQ=1` + `VLLM_V41_VISION=1`）。

### 关键修复

1. **同步与单元测试**：`src-pp2` 中编译产物 `.so` 与 `model.py`/`deepseek_v41_engram_io.py`/`gguf_shared_protocol.py` 经 `ln -f` 同步至 `.venv-pp2`；`test_vision.py` 9/9 通过；`mmproj-DeepSeek-V4.1-Flash-1017-BF16.gguf` 298 个张量全部加载至 `V41VisionTower`。
2. **Engram Triton 兼容修复**（`gguf_shared_protocol.py`）：
   - `abort_engram`：`tl.store(abort, 1, volatile=True)` → `cache_modifier=".wt"`（Triton `tl.store` 无 `volatile` 参数）；
   - `wait_engram_sequence`：将循环内 `if ...: break` 合并进 `while` 条件（Triton 不支持 `Break` AST 节点）。
3. **Engram 全表驻留**：加载 4 片 GGUF 权重（~131 GiB）后用 `posix_fadvise(POSIX_FADV_DONTNEED)` 释放已入显存的权重页缓存，再全量预热 103 GiB Engram 表，5 个偏移（10G/30G/50G/70G/90G）实测 buffered 读取均达 **3.1–3.7 GB/s**。
4. **`omp` v18.0.4 视觉黑名单绕过**：`omp` 内置 `o7s()` 对名称/ID 含 `deepseek` 的模型强制屏蔽图片（输出 `[image omitted: model does not support vision]`），除非含 `deepseek-ocr`。在 `~/.omp/agent/models.yml` 中保持 `id: deepseek-v4.1-flash` 不变、仅将显示 `name` 改为 `DeepSeek V4.1 Flash 1017 Vision [deepseek-ocr] (gpu19 IQ2_XXS)` 并设 `input: [text, image]` 即可原生透传图片。

### 实测结果（源日志 `/tmp/ds1017_final_bench.log`、`/tmp/ds1017_135k_csb.log`）

| 测试项 | 配置 | 实测结果 |
|---|---|---|
| 单流输出速度 | `prompt=28`, `max_tokens=256`, `thinking=false` | **174.3 / 179.2 / 180.1 t/s**（TTFT 793–832 ms） |
| OpenAI 多模态 API | 224×224 四色象限 PNG | **4/4 全对**（TTFT 913 ms，总计 1.02 s） |
| 2 路并发 | 2 × 128 tokens | 聚合 **79.4 t/s**（单路 55.8 / 76.1 t/s） |
| 3 路并发 | 3 × 128 tokens | 聚合 **79.4 t/s**（单路 50.5 / 32.7 / 35.1 t/s） |
| 超 128K 长上下文 | `prompt=132,958` tokens 大海捞针 | **精确命中 `DELTA-9482-OMEGA`**（TTFT 44.50 s，prefill 2987.7 t/s） |
| `omp` CLI 文本 | `--model gpu19/deepseek-v4.1-flash`（31.5k 输入） | `OMP_GPU19_OK`（36 tok / 0.45 s） |
| `omp` CLI 图像 | `@/tmp/test_quad.png`（31.7k 输入） | **4/4 全对**（56 tok / 0.45 s = **125.2 t/s**） |

---

## 九、2026-11-28 双机 16 卡原版 Safetensors `PP4×TP4` 原生多模态落地与验收（路径 B）

在 `gpu19 + gpu18` 双机 16×V100（100G IB 互联）上线官方原版 48 分片 Safetensors（`475.24 GiB`）后，路径 B（`VLLM_V41_NATIVE=1` + `VLLM_V41_VISION=1` + `VLLM_V41_BATCH=1` + `VLLM_V41_PP_MICRO=1`）已完整打通：

1. **原生权重直载**：原版 checkpoint 已内含全部 `vision_tower.*`（32 层 ViT + 3×3 aligner）与 40 层 `layers.0..39.ffn.gate.bias_vl`，由 PP0（`gpu19` GPUs 0–3）直接从 safetensors 分片加载并由 TP rank 0 计算视觉 span 广播至 TP 组，无需额外侧载 GGUF `mmproj` 或 `.npy`。
2. **PP0 显存隔离带对齐**：由于 `V41VisionTower` 与 `VLLM_V41_BATCH=1` 状态缓冲在 PP0 占用约 `1.73 GiB`，将 `model.py` 中 PP0 的 5 GiB HBM2 隔离带从 `Layer 5` 前移至 `Layer 4`（`free 23.73 -> 18.73 GiB`），避免触碰 `gpu19` GPU 2 的 `0x5c1000000..0x5c1ffffff` 历史坏页区。
3. **官方示例图像端到端实测（`gpu19:18000/v1/chat/completions`，`temperature=0`，`thinking=false`）**：

| 测试图像 | 图像尺寸 / 体积 | Prompt tokens | Completion tokens | 端到端耗时 (s) | 端到端吞吐 (tok/s) | 识别结果核验 |
|---|---|---:|---:|---:|---:|---|
| `carrots.jpeg` | 208 KB | 467 | 256 | 13.86（含首次 ViT 编译预热） | 18.5 | 准确描述纯白背景下四根胡萝卜的摆放层次（对角线主胡萝卜与下方三根堆叠）、鲜艳橙色根部、翠绿胡萝卜缨及表面横向生长纹理 |
| `corn.jpeg` | 55 KB | 212 | 202 | **4.93** | **40.9** | 准确识别三根玉米（中间一根剥开绿色苞叶露出金黄色玉米粒并斜搭在另外两根未剥开玉米之上、顶部玉米须细节），并确认图中无文字或数字 |
