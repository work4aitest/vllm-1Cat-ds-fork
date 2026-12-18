# DS1017 交接与执行指南：Laya / Inner-Jev 决策模型部署与 Inkling-2-Mini (`1Cat-vLLM` SM70) 代码级移植手册

> **面向对象**：`DeepSeek-V4.1-Flash-1017`（DS1017）执行代理  
> **最后更新**：2026-11-27（已补齐上游 `vllm` commit `ab18334a4` 全量 95 个合并后源码文件，并在 `gpu18` V100 `sm_70` 上实测排雷所有 AST 符号差异与 Triton PTX 报错）  
> **目标**：
> 1. 在 `gpu18` 空闲 V100 卡（GPUs 4、6）上部署 **Laya** 与 **Inner-Jev (`Jeff-1.1`)** 决策服务（兼容 `/v1/systemone` 协议），并补拉 `Jeff-1.1-Large` 合并权重；
> 2. 基于已完整拉取的 `vllm-ab18334-full` 源码树，按本手册给出的**精确代码补丁**将 **Inkling-2-Mini (`inkling2_loop`)** 移植进 `1Cat-vLLM` (`src-pp2`) SM70，实现 4× V100 (NVLink TP4) 高速推理。

---

## 0. 集群现状与已就绪资产清单（必读）

### 0.1 节点与 GPU 分配现状
- **`gpu19`（`192.168.3.155` / 内网 `172.31.0.1`）**：
  - 8× V100-SXM2-32GB，根分区剩余 **619 GiB**，**具备外网访问**。
  - **外网下载铁律**：`huggingface.co` 与 `hf-mirror.com` 在本机被限速至 `25–160 KB/s`；**所有大文件（LFS blobs）必须走 ModelScope CDN（`https://modelscope.cn/models/...`，实测 `~11 MB/s`），下载后用 `sha256sum` 与 HF API `lfs.oid` 或仓库内 `SHA256SUMS` 严格比对**。
- **`gpu18`（内网 `172.31.0.2`，从 `gpu19` 经 IB 内网 `rsync` 速度 `360–380 MB/s`）**：
  - 7× 健康 V100-SXM2-32GB（**PCI 总线上的 GPU 5 有硬件 ECC/Xid 故障，所有命令必须加 `export CUDA_DEVICE_ORDER=PCI_BUS_ID` 并避开 GPU 5**），根分区剩余 **214 GiB**，**无外网**。
  - `gpu18` 已同步完整 `1Cat-vLLM` 运行环境：`/opt/dsv100-engine/.venv-pp2` 与 `/opt/dsv100-tools/python`。
  - `gpu18` GPU 占用表：
    - **GPUs 0, 1, 2, 3（NVLink 全互联）**：常驻 `Qwen3.8-Flash-Next-NVFP4`（`1Cat-vLLM` TP4+MTP4，监听 `127.0.0.1:18045`，工作站隧道 `127.0.0.1:18045`，实测 208–228 t/s）。**请勿停止**。
    - **GPU 7**：常驻 `Inkling-2-Mini-IQ4_NL`（`llama.cpp` + DSpark + 视觉，监听 `127.0.0.1:18043`，工作站隧道 `127.0.0.1:18044`，实测 56–60 t/s）。**请勿停止（兼作移植的黄金数值 Oracle）**。
    - **GPUs 4, 6（2× 32 GB V100）**：**完全空闲（仅占 4 MiB）**，专门留给你部署 `Laya`、`Inner-Jev (Jeff)` 以及单卡/双卡验证 `Inkling-2-Mini` SM70 移植。

### 0.2 已下载并完成校验的离线包
全量文件清单与哈希见：`gpu19:/opt/dsv100-models/MANIFEST-downloads-2026-11-26.json`。

1. **Laya 决策模型包**（`gpu19:/opt/dsv100-models/decision-models/laya/`，3.8 GiB）：
   - `repo/`：`https://github.com/NandhaKishorM/laya`（commit `8f445c62`，含 `laya/serve.py` `/v1/systemone` 服务端与 `verify/laya_smoke_test.py`）
   - `weights/laya/`（2.37 GB，ModernBERT-large 421M）、`weights/laya-multilingual/`（678 MB，mmBERT-base 322M）、`weights/laya-typed-decisions/`（846 MB）
   - `wheels/`：`laya-0.5.5-py3-none-any.whl`、`vegaml-0.20.1-py3-none-any.whl`
2. **Inner-Jev / Jeff 决策模型包**（`gpu19:/opt/dsv100-models/decision-models/inner-jev/`，7.5 GiB）：
   - `repo/`：`https://github.com/j-geuter/Jeff`（commit `938ac5a0`，含 `src/jeff/{serve,model,prompting,head,reasoning}.py`）
   - `OpenDecisions/`：2,352 条评测集 `opendecisions.jsonl` + 零样本字母 logit 评测脚本 `predict_letters.py` + 评分脚本 `score.py`
   - `adapters/`：4 套 LoRA 适配器 + 16-slot 残差决策头（`Jeff-1.1-Large` 2.97 GB、`Jeff-1.1-Qwen-27B` 2.63 GB、`Jeff-1.1-Medium` 1.61 GB、`Jeff-1.1-Qwen-4B` 752 MB）
3. **Inkling-2-Mini 离线移植包**（`gpu19:/opt/dsv100-models/offline-inkling2-porting-kit/`，其中 `references/` 和 `wheels/` 已同步至 `gpu18:/opt/dsv100-engine/offline-inkling2-porting-kit/`）：
   - `weights/Inkling-2-Mini/`（在 `gpu19`）：官方原版 `thinkingmachines/Inkling-2-Mini`（`model-00001-of-00001.safetensors` 19.53 GB NVFP4+MXFP8+BF16 + `mtp.safetensors` 635.8 MB + `hf_quant_config.json` + `config.json` + `tokenizer.json`）
   - **`references/vllm-ab18334-full/`（最核心！已在 `gpu18` 与 `gpu19` 双端就绪）**：上游 `vllm-project/vllm` PR #69028 合并提交 `ab18334a4f60da74db7de89fe95594e5ed0cda36` 的**完整合并后文件树（共 95 个完整源文件）**，包含：
     - `vllm/models/inkling2/**`（全部 38 个文件）
     - `vllm/models/inkling/**`（全部 19 个基础依赖文件，含 `sconv_swa_attn.py` 的 `InklingConvState`）
     - `vllm/renderers/{inkling.py,inkling_encoding.py,registry.py}`、`vllm/tokenizers/registry.py`
     - `vllm/utils/humming.py`、`vllm/model_executor/warmup/jit_warmup.py`、`vllm/v1/worker/gpu/sample/greedy_argmax.py`、`vllm/v1/worker/gpu/spec_decode/dspark/{config,speculator,utils}.py`
     - `csrc/inkling2/*.cu`、`tests/models/inkling2/*.py`
   - `references/transformers-5.24.1-inkling2/`：从 `transformers 5.24.1` 提取的 10 个官方 PyTorch 参考实现文件
   - `wheels/transformers-5.24.{0,1}-py3-none-any.whl`

---

## 任务一：在 `gpu18` (GPU 4) 部署 Laya 决策服务

### 1.1 同步与安装（使用 `--system-site-packages` 派生轻量 venv，不污染生产 `.venv-pp2`）
```bash
# 1. 从 gpu19 同步 Laya 到 gpu18
ssh gpu19 "rsync -a /opt/dsv100-models/decision-models/laya/ gpu18:/opt/dsv100-engine/decision-models/laya/"

# 2. 在 gpu18 基于 .venv-pp2 创建轻量 venv 并安装离线 wheel
ssh gpu18 "
  /opt/dsv100-tools/python/bin/python3.12 -m venv --system-site-packages /opt/dsv100-engine/.venv-decision
  /opt/dsv100-engine/.venv-decision/bin/pip install --no-index --find-links=/opt/dsv100-engine/decision-models/laya/wheels \
    /opt/dsv100-engine/decision-models/laya/wheels/vegaml-0.20.1-py3-none-any.whl \
    -e /opt/dsv100-engine/decision-models/laya/repo --no-deps
"
```

### 1.2 绑定本地权重并启动 `/v1/systemone` 服务（端口 `18046`，占用 GPU 4 约 3 GB 显存）
检查 `laya/common.py` 中默认模型目录（把 `weights/{laya,laya-multilingual,laya-typed-decisions}` 软链到 `repo/models/`），然后启动 `laya.serve`：
```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=4
export LAYA_HOST=127.0.0.1
export LAYA_PORT=18046
export LAYA_DEVICE=cuda:0
export LAYA_PRELOAD=1
export LAYA_MODELS=english,multilingual,typed-decisions
export LAYA_AUTO_TASK=1
/opt/dsv100-engine/.venv-decision/bin/python -m laya.serve
```

### 1.3 验收标准
1. 运行 `python verify/laya_smoke_test.py` 全部通过；
2. 请求 `POST http://127.0.0.1:18046/v1/systemone` 验证 `choice` 与 `noul` 返回校准概率且延迟 `< 50 ms`；按 `deploy/start-inkling2-mini-gpu18.sh` 模板固化为 `deploy/start-laya-gpu18.sh`。

---

## 任务二：部署 Inner-Jev (`Jeff-1.1`) 决策服务（双轨并行）

### 2.1 第一步（立即可用，零额外显存）：基于线上 `Qwen3.8-Flash-Next` / `Inkling-2-Mini` 的 Inner-Jev 零样本网关
参照 `/opt/dsv100-models/decision-models/inner-jev/OpenDecisions/predict_letters.py` 与 `repo/src/jeff/prompting.py` 的 **SemIf `direct-options-v1` 标准协议**，写一个轻量 HTTP 服务（监听 `gpu18:18047`，接口兼容 `POST /v1/systemone`），后端转发给本机已在线的 `Qwen3.8-Flash-Next`（`http://127.0.0.1:18045/v1/chat/completions`）或 `Inkling-2-Mini`（`http://127.0.0.1:18043/v1/chat/completions`）：
1. **Prompt 构造（与 `OpenDecisions/predict_letters.py` 完全一致）**：
   - `SYSTEM = "Apply the supplied criterion to the supplied evidence. Choose exactly one listed option. Respond with only its uppercase letter, with no explanation or reasoning."`
   - `user`: `json.dumps({"evidence": state, "criterion": instructions, "options": [{"letter": "ABCDEFGHIJKLMNOP"[i], "description": f"{opt_id}: {desc}"} for i, (opt_id, desc) in enumerate(opts)]}, ensure_ascii=False)`（`noul` 固定映射为 `A -> "true: ..."`, `B -> "false: ..."`）。
2. **单步前向 Logits 读出**：
   - 请求 `/v1/chat/completions`：`max_tokens=1, temperature=0.0, logprobs=True, top_logprobs=20`；
   - 关闭思考：对 `Qwen3.8-Flash-Next` 传 `"chat_template_kwargs": {"enable_thinking": False}`；对 `Inkling-2-Mini` 传 `"chat_template_kwargs": {"reasoning_effort": "none"}`；
   - 取第 1 个输出 token 的 `top_logprobs` 中字母 `A..P` 的 logprob 做 softmax 得到各选项概率。
3. **验证**：用 `OpenDecisions/score.py` 在 `opendecisions.jsonl` 抽样 200 条评测准确率与校准分。

### 2.2 第二步（按用户要求补拉）：下载并部署 `Jeff-1.1-Large` 完整合并权重
- 当前 `gpu19:/opt/dsv100-models/decision-models/inner-jev/adapters/Jeff-1.1-Large/` 已下好 **2.97 GB** 的 LoRA 适配器 + `head.safetensors` + `SHA256SUMS`。
- `jgeuter/Jeff-1.1-Large` 仓库根目录还有 **13 个已合入 `gemma-4-31B-it` 基座的完整权重分片** `model-00001-of-00013.safetensors` .. `model-00013-of-00013.safetensors` + `model.safetensors.index.json`（合计 ~62 GB，全部 13 个分片的官方 SHA-256 已在本地 `Jeff-1.1-Large/SHA256SUMS` 中）。
- **执行步骤**：
  1. 在 `gpu19` 优先走 ModelScope CDN (`https://modelscope.cn/models/jgeuter/Jeff-1.1-Large/resolve/master/...`) 用 `aria2c -c -x 16 -s 16` 拉齐这 13 个分片与 `model.safetensors.index.json`，然后运行 `sha256sum -c SHA256SUMS`（必须 26/26 OK）。
  2. 修改 `repo/src/jeff/model.py`：在 V100 (`sm70`) 上支持 INT8/NF4（或双卡 `device_map="auto"` on GPUs 4,6）加载并把 `bfloat16` 设为 `float16`，在 `gpu18:18048` 启动 `python -m jeff.serve`。

---

## 任务三：将 `Inkling-2-Mini` (`inkling2_loop`) 移植到 `1Cat-vLLM` (`src-pp2`) SM70 代码级手册

> **为什么不需要你自己从零写 CUDA 内核？**  
> 我们已经把上游 `vllm-project/vllm` 合并提交 `ab18334a4` 的**全套 95 个完整文件**拉到了 `/opt/dsv100-engine/offline-inkling2-porting-kit/references/vllm-ab18334-full/`，并在 `gpu18` GPU 6 (V100 `sm_70`) 上实测验证过：
> 1. **`gpu18` 的 PyTorch 2.10+cu128 与 Triton 3.6 原生支持 V100 上的 `tl.dot(bf16, bf16)` 和 `torch.mm(bf16, bf16)`**（已实测通过，无需把全模型的 `bfloat16` 改写成 `float16`！）；
> 2. **上游 `vllm/models/inkling2/nvidia/` 中 95% 的核心算子已经是纯 Triton + PyTorch 实现**：
>    - 4 站点因果短卷积 + 动态 K/V 短卷积 + Q/R L2 Clip + 相对位置剪切表：`ops/sconv.py` + `ops/norm.py`（**100% 纯 Triton**）
>    - Block Attention Residual 混合 + RMSNorm：`ops/attn_res.py`（**100% 纯 Triton**）
>    - 24 物理层 → 48 逻辑层循环调度 + Rank-64 跨遍 `messages` 门控：`loop.py` + `ops/loop.py`（**100% 纯 PyTorch + Triton**）
>    - 相对位置偏置 + Learned Sink + Output Gate 注意力（含 Prefill、Decode、DSpark Draft）：`ops/attention_sm90.py:rel_attention`（**100% 纯 Triton**，且当 `not use_sm100_kernels()` 时，`attention.py` 已经自动把 Prefill 和 Decode 全部路由给它！）
>    - MXFP8 专家 GEMM（物理层 20–23）：`ops/moe_sm120.py:_mxfp8_gemm`（**100% 纯 Triton**，寄存器内反量化 E4M3 + `tl.dot`）
>    - DSpark 3 层草稿 Transformer + Markov RNN 头：`dspark.py` + `ops/dspark.py` + `speculator.py`（**100% 纯 PyTorch + Triton**）

因此，你只需要解决我们在 `gpu18` V100 上实测扫出来的 **6 个精确差异点（Blockers 1–6）**，就能在 V100 上跑通完整模型！请严格按下面 6 步执行，**不要自己发明新结构**。

---

### 步骤 0：准备独立叠加目录（不重新编译 386 MB 的 `_C.abi3.so`！）

`gpu18` 和 `gpu19` 的 `.venv-pp2` 是非 editable 安装，C++ 扩展 `_C.abi3.so` 在 `site-packages/vllm/` 下。**最安全、零重编 C++ 的开发方式**是在 `/opt/dsv100-engine/inkling2-overlay/vllm` 下建立 Python 包叠加层（或者直接复制进独立备份后的 `.venv-pp2` 副本）：

```bash
# 在 gpu18 上创建独立测试环境（共享 .venv-pp2 的二进制 .so，但拥有独立可改的 vllm Python 文件）
ssh gpu19 "rsync -a /opt/dsv100-models/offline-inkling2-porting-kit/weights/Inkling-2-Mini/ gpu18:/opt/dsv100-engine/models/Inkling-2-Mini-safetensors/"

ssh gpu18 "
  cp -a /opt/dsv100-engine/.venv-pp2 /opt/dsv100-engine/.venv-inkling2
  R=/opt/dsv100-engine/offline-inkling2-porting-kit/references/vllm-ab18334-full
  V=/opt/dsv100-engine/.venv-inkling2/lib/python3.12/site-packages/vllm
  cp -a \$R/vllm/models/inkling \$V/models/
  cp -a \$R/vllm/models/inkling2 \$V/models/
  cp -a \$R/vllm/renderers/inkling.py \$R/vllm/renderers/inkling_encoding.py \$V/renderers/
  cp -a \$R/vllm/model_executor/warmup/jit_warmup.py \$V/model_executor/warmup/
  mkdir -p \$V/v1/worker/gpu/sample
  cp -a \$R/vllm/v1/worker/gpu/sample/greedy_argmax.py \$V/v1/worker/gpu/sample/
  cp -a \$R/vllm/v1/worker/gpu/spec_decode/dspark/config.py \$R/vllm/v1/worker/gpu/spec_decode/dspark/utils.py \$V/v1/worker/gpu/spec_decode/dspark/
"
```

---

### 步骤 1（Blocker 1）：一键清除 SM90+ 专属的 `gdc_wait` / `launch_pdl` / `cooperative_grid`

- **实测报错**：V100 (`sm_70`) 编译含 `tl.extra.cuda.gdc_wait()` 或 `tl.extra.cuda.gdc_launch_dependents()` 的 Triton 内核会直接报：
  `PTXASError: Instruction 'griddepcontrol' requires .target sm_90 or higher`。
- **修复原因**：PDL（Programmatic Dependent Launch）仅是 SM90+ 隐藏相邻 kernel 启动延迟的硬件提示；在同一 CUDA stream 上去掉它**数学结果 100% 相同**。同时在 `ops/moe.py` 中把 `FUSED_ROUTING_MAX_TOKENS = 16` 改为 `0`，避开 `_fused_route_kernel` 的 `launch_cooperative_grid=True` 跨 CTA 自旋锁死风险。
- **执行下面这段 Python 脚本一键修复 `models/inkling` 与 `models/inkling2` 下所有 Triton 文件**：

```python
import glob, re

V = "/opt/dsv100-engine/.venv-inkling2/lib/python3.12/site-packages/vllm"
for p in glob.glob(f"{V}/models/inkling*/**/*.py", recursive=True):
    src = open(p).read()
    orig = src
    # 1. 把 gdc_wait / gdc_launch_dependents 替换为 pass
    src = re.sub(r"tl\.extra\.cuda\.gdc_wait\(\)", "pass", src)
    src = re.sub(r"tl\.extra\.cuda\.gdc_launch_dependents\(\)", "pass", src)
    # 2. 去掉 launch_pdl=... 参数
    src = re.sub(r",\s*launch_pdl=[^,\)\n]+", "", src)
    # 3. 禁用 ops/moe.py 的 cooperative grid 融合路由（统一走稳定的 _route_tokens_kernel + _scatter_kernel）
    if p.endswith("models/inkling2/nvidia/ops/moe.py"):
        src = src.replace("FUSED_ROUTING_MAX_TOKENS = 16", "FUSED_ROUTING_MAX_TOKENS = 0")
    # 4. 禁用 ops/linear.py 的 Hopper TMA 分支（tokens >= 2048 时走 _k_group_kernel）
    if p.endswith("models/inkling2/nvidia/ops/linear.py"):
        src = src.replace("TMA_MIN_TOKENS = 2048", "TMA_MIN_TOKENS = 10**9")
        src = src.replace(
            "from vllm.utils.flashinfer import is_flashinfer_autotuning",
            "is_flashinfer_autotuning = lambda: False",
        )
    if src != orig:
        open(p, "w").write(src)
        print("Cleaned GDC/PDL in:", p)
```

---

### 步骤 2（Blocker 2）：清理 `ops/attention.py` 中的 Blackwell `@gluon.jit` 与 `tml_fa4` 顶层依赖

- **实测报错**：`vllm/models/inkling2/nvidia/ops/attention.py` 顶层导入了 `from vllm.triton_utils import gl, gluon`、`_bw = gl.nvidia.blackwell` 以及 `vllm.third_party.tml_fa4`，这些是 Blackwell `tcgen05` 专属模块，`src-pp2` 中不存在。
- **关键事实**：在 `attention.py` 和 `ops/attention.py` 中，当 `use_sm100_kernels()` 为 `False` 时：
  - Prefill (`_fa4_attention`) **已经自动走 `ops/attention_sm90.py:rel_attention(..., mode=MODE_OUT_LSE)` + `gate_sink(...)`**；
  - Decode 与 DSpark Draft (`_decode_attention`) **已经自动走 `ops/attention_sm90.py:rel_attention(..., mode=MODE_GATED / MODE_PARTIAL)` + `_rel_decode_combine_kernel`**！
- **精确改法**：
  1. 在 `vllm/models/inkling2/nvidia/ops/attention.py` 中：
     - 删除 `from vllm.models.inkling.nvidia.ops.fa4_rel_attention import _num_warps_bucket, bucket_max_seqlen_q`（或定义 `bucket_max_seqlen_q = lambda x: x`）；
     - 将 `from vllm.triton_utils import gl, gluon, tl, tldevice, triton` 改为 `from vllm.triton_utils import tl, tldevice, triton`；
     - 删除 `_INKLING2_FA4_REL_ATTENTION_KERNEL` 类定义（設 `_INKLING2_FA4_REL_ATTENTION_KERNEL = None`），以及 `_bw = gl.nvidia.blackwell` 到 `def rel_decode_attention` 之间的 6 个 `@gluon.jit` 函数（`_gl_ex2`, `_gl_ex2_emu`, `_gl_sigmoid`, `_gl_rcp`, `_gl_lg2`, `_verify_load_block`, `_verify_load`, `_verify_p`, `_verify_mma`, `_verify_softmax`, `_rel_verify_kernel`）和末尾的 `_launch_rel_verify` 函数。
  2. 在 `vllm/models/inkling2/nvidia/attention.py` 中：
     - 将 `from vllm.models.inkling.nvidia.ops.fa4_rel_attention import bucket_max_seqlen_q` 替换为 `bucket_max_seqlen_q = lambda x: x`；
     - 将 `from vllm.v1.attention.backend import AttentionBackend, CommonAttentionMetadata, max_decode_query_len` 中的 `max_decode_query_len` 替换为：
       ```python
       def max_decode_query_len(vllm_config: VllmConfig) -> int:
           spec = vllm_config.speculative_config
           return 1 + (spec.num_speculative_tokens if spec is not None else 0)
       ```
  3. 在 `vllm/models/inkling2/nvidia/vision.py` 中（若启用视觉塔）：
     - 将 `vllm.third_party.tml_fa4` 调用替换为 `vllm.vllm_flash_attn.flash_attn_varlen_func`（或 PyTorch `F.scaled_dot_product_attention`）；前期纯文本压测可先加 `--language-model-only`。

---

### 步骤 3（Blocker 3）：适配 `src-pp2` 的 `get_kv_cache_spec` 接口（3 处）

上游 `ab18334a4` 的 `AttentionLayerBase` 方法名叫 `get_kv_cache_config(self, vllm_config) -> KVCacheLayerConfig`，而 `src-pp2`（见 `vllm/model_executor/layers/attention_layer_base.py` 与 `vllm/v1/kv_cache_interface.py`）的方法名是 **`get_kv_cache_spec(self, vllm_config: VllmConfig) -> KVCacheSpec`**！

请修改以下 2 个文件中的 3 个类：

1. **`vllm/models/inkling2/nvidia/attention.py`**：
   - 将 `from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheLayerConfig` 改为：
     ```python
     from vllm.v1.kv_cache_interface import (
         FullAttentionSpec,
         KVCacheSpec,
         SlidingWindowSpec,
     )
     ```
   - 将 `_kv_cache_layer_config` 改为返回 `KVCacheSpec`：
     ```python
     def _kv_cache_layer_spec(
         vllm_config: VllmConfig,
         num_kv_heads: int,
         head_dim: int,
         sliding_window: int | None,
     ) -> KVCacheSpec:
         dtype = kv_cache_dtype_str_to_dtype(
             vllm_config.cache_config.cache_dtype, vllm_config.model_config
         )
         block_size = vllm_config.cache_config.block_size
         if sliding_window is not None:
             return SlidingWindowSpec(
                 block_size=block_size,
                 num_kv_heads=num_kv_heads,
                 head_size=head_dim,
                 dtype=dtype,
                 sliding_window=sliding_window,
             )
         return FullAttentionSpec(
             block_size=block_size,
             num_kv_heads=num_kv_heads,
             head_size=head_dim,
             dtype=dtype,
         )
     ```
   - 在 `Inkling2AttentionPassCache` 和 `Inkling2Attention` 中同时提供 `get_kv_cache_spec(self, vllm_config: VllmConfig) -> KVCacheSpec`（调用 `_kv_cache_layer_spec`）。

2. **`vllm/models/inkling/nvidia/sconv_swa_attn.py`（`InklingConvState`）**：
   - 将 `from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheLayerConfig` 改为 `from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheSpec, SlidingWindowSpec`；
   - 在 `InklingConvState` 中定义 `get_kv_cache_spec(self, vllm_config: VllmConfig) -> KVCacheSpec`：
     ```python
     def get_kv_cache_spec(self, vllm_config: VllmConfig) -> KVCacheSpec:
         return SlidingWindowSpec(
             block_size=self.block_size,
             num_kv_heads=self.num_kv_heads,
             head_size=self.head_size,
             head_size_v=0,
             dtype=self._dtype,
             sliding_window=self.sliding_window,
         )
     ```
   - 同时检查 `InklingSconvMetadataBuilder.__init__` 第一参数类型注解改为 `kv_cache_spec: KVCacheSpec`。

---

### 步骤 4（Blocker 4）：MoE 专家在 V100 (`sm70`) 上的精确实现（`ops/moe_sm120.py` + `moe.py`）

先看 `vllm/models/inkling2/nvidia/moe.py` 的現有分派逻辑：
- 当 `self.sm120` 为 `True` 时，`Inkling2MoE` 使用纯 Triton 的 `ops.moe.route` + `ops.moe_sm120.bmm` + `ops.activation.swiglu_quantize` + `ops.moe.combine`！
- 在 `ops/moe_sm120.py` 中：
  - **后 4 层（layers 20–23，MXFP8 `weight.dtype == torch.float8_e4m3fn`）**：走 `_mxfp8_gemm`，已经在 Triton 寄存器内调用 `_dequant_e4m3(w, w_scale)` 和 `_dequant_e4m3(a, a_scale)` 转成 `tl.bfloat16` 后调用标准 `tl.dot(...)`！**但要注意 V100 上 Triton 指针不支持 `torch.float8_e4m3fn` 直接 `tl.load`**——只需在 `bmm()` 调用 `_mxfp8_gemm`（以及 `ops/mxfp8.py`、`ops/nvfp4.py`）时把 `float8_e4m3fn` 张量 `.view(torch.uint8)` 传入 Triton，在 Triton 内核里对 `uint8` 做 IEEE FP8 E4M3 位解包即可！
  - **前 20 层（layers 0–19，NVFP4 `weight.dtype == torch.uint8`）**：走 `_expert_gemm`，原代码第 68 行调用了 SM120 专属的 `acc = tl.dot_scaled(a, a_scale, "e2m1", w, w_scale, "e2m1", acc)`。

#### 4.1 必改开关（让 SM70 走纯 Triton 路线，跳过 Hopper C++ `inkling2_conv_mix` 与 `Humming`）
1. **`vllm/models/inkling2/quant_config.py`**：
   - 将 `get_min_capability(cls) -> int:` 从 `return 90` 改为 `return 70`。
2. **`vllm/models/inkling2/nvidia/ops/conv_mix.py`**：
   - 第 105 行 `if current_platform.is_device_capability_family(120):` 改为：
     ```python
     if current_platform.is_device_capability_family(120) or current_platform.is_device_capability(70):
     ```
     （这样在 V100 上自动走纯 Triton 的 `short_conv` + `attn_res`，无需编译 Hopper 专属的 `csrc/inkling2/conv_mix.cu`！）
3. **`vllm/models/inkling2/nvidia/moe.py`**：
   - 第 160 行 `self.sm120 = current_platform.is_device_capability_family(120)` 改为：
     ```python
     self.sm120 = current_platform.is_device_capability_family(120) or current_platform.is_device_capability(70)
     ```

#### 4.2 在 `ops/moe_sm120.py` 中替换 `tl.dot_scaled` 为 V100 兼容的 Triton 寄存器反量化 + `tl.dot`
在 V100 上，我们先用下面这段 **纯 Triton 寄存器级 E2M1 + E4M3 反量化** 替换 `_expert_gemm` 中的 `tl.dot_scaled`（先把全模型 48 逻辑层端到端跑通并通过 Gate 1/2 数值门，之后再按 4.3 节切到 `csrc/sm70_turbomind/ops/mxfp4_qpn_m1_sm70.cu` 冲 150–180 t/s）：

```python
@triton.jit
def _fp8_e4m3_to_fp32(u8):
    """IEEE E4M3fn (uint8) -> fp32 in registers on SM70 (no hardware cvt needed)."""
    u = u8.to(tl.uint32)
    sign = (u & 0x80) << 24
    exp = (u >> 3) & 0x0F
    mant = u & 0x07
    # Normal: 2^(exp - 7) * (1 + mant/8) -> fp32 biased exp = exp + 120
    norm_bits = sign | ((exp + 120) << 23) | (mant << 20)
    # Subnormal (exp == 0): 2^-6 * (mant/8) = mant * 2^-9
    sub_val = tl.where(u & 0x80 != 0, -1.0, 1.0) * (mant.to(tl.float32) * (1.0 / 512.0))
    return tl.where(exp == 0, sub_val, norm_bits.to(tl.float32, bitcast=True))

@triton.jit
def _e2m1_nibble_to_fp32(nib):
    """4-bit E2M1 nibble (0..15) -> fp32 value: {0, 0.5, 1, 1.5, 2, 3, 4, 6}."""
    u = nib.to(tl.uint32)
    sign = tl.where((u & 8) != 0, -1.0, 1.0)
    code = u & 7
    exp = code >> 1
    mant = (code & 1).to(tl.float32)
    mag = tl.where(
        exp == 0,
        mant * 0.5,
        tl.where(exp == 1, 1.0 + mant * 0.5, tl.where(exp == 2, 2.0 + mant, 4.0 + 2.0 * mant)),
    )
    return sign * mag
```

> **提示（最快验证捷径）**：在 `gpu18` 的 4× V100 (TP4 = 128 GB 总显存) 上，`Inkling-2-Mini` 每个 TP rank 只分到 **32 个专家（`128 / 4 = 32`）**！  
> 算一下显存：24 物理层 × 32 本地专家 × `(2304×2304 + 2304×1152)` 参数 × 2 bytes (BF16/FP16) = **每张卡仅 11.4 GiB**！  
> 这意味着在 TP4 下，你甚至可以在 `Inkling2Experts.process_weights_after_loading()` 中**直接把每张卡分到的 32 个本地专家一次性反量化为 BF16/FP16 常驻显存（每卡仅占 11.4 GiB，连运行时反量化和激活量化的开销都彻底省掉，直接调用 cuBLAS / Triton BF16 grouped GEMM）**！
> - **强烈建议优先采用“加载时将每卡 32 个本地专家反量化为 BF16/FP16”方案作为阶段 1 主路径**：
>   1. 彻底绕开 SM70 上所有的 FP8/FP4 Triton 指针限制；
>   2. 省去每层 2 次激活量化（`_quantize_x` 和 `swiglu_quantize`）的 kernel 发射开销；
>   3. 4× 32GB V100 上每卡权重仅 ~12.5 GiB（含 attention/embed），剩余近 20 GiB 显存足够 48 逻辑层 KV Cache + FULL CUDA Graph + DSpark！

下面给出在 `Inkling2Experts.process_weights_after_loading()` 中把 NVFP4 (layers 0–19) 与 MXFP8 (layers 20–23) 精确反量化为 `bfloat16` 的完整 PyTorch 函数（可直接粘贴使用）：

```python
def dequant_inkling2_expert_weight_to_bf16(
    weight: torch.Tensor,
    scale: torch.Tensor,
    amax: torch.Tensor | None,
    denom: torch.Tensor | None,
    nvfp4: bool,
) -> torch.Tensor:
    """
    Exact dequantization of Inkling-2-Mini checkpoint expert weights to BF16.
    - NVFP4 (layers 0..19):
      weight: uint8 [E_local, N, K // 2] (low nibble = col 2j, high nibble = col 2j+1)
      scale:  float8_e4m3fn [E_local, N, K // 16]
      amax:   float32 [E_local]
      denom:  float32 [1]
      value = e2m1(nibble) * fp32(scale) * (amax[:, None, None] / denom)
    - MXFP8 (layers 20..23):
      weight: float8_e4m3fn [E_local, N, K]
      scale:  uint8 [E_local, N, K // 32] (UE8M0 exponent: scale = 2^(exp - 127))
    """
    if nvfp4:
        lut = torch.tensor(
            [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
             -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
            dtype=torch.float32, device=weight.device,
        )
        lo = lut[(weight & 0x0F).long()]
        hi = lut[(weight >> 4).long()]
        w_fp32 = torch.stack([lo, hi], dim=-1).flatten(-2)  # [E, N, K]
        s_fp32 = scale.to(torch.float32).repeat_interleave(16, dim=-1)
        global_s = (amax / denom)[:, None, None]
        return (w_fp32 * s_fp32 * global_s).to(torch.bfloat16)
    else:
        w_fp32 = weight.to(torch.float32)
        exp = scale.to(torch.int32)
        s_bits = torch.where(exp == 0, 0x00400000, exp << 23)
        s_fp32 = s_bits.view(torch.float32).repeat_interleave(32, dim=-1)
        return (w_fp32 * s_fp32).to(torch.bfloat16)
```

---

### 步骤 5（Blocker 5）：补齐 2 处细小符号差异（`processing.py` 与 `renderers/inkling.py`）

1. **`vllm/models/inkling2/processing.py`**：
   - `from vllm.config.multimodal import MultiModalDummyOptions`：在 `src-pp2` 中 `BaseDummyInputsBuilder.get_dummy_processor_inputs` 不接收 `MultiModalDummyOptions`（或该类为 `dict | None`）。把 `from vllm.config.multimodal import MultiModalDummyOptions` 改为：
     ```python
     try:
         from vllm.config.multimodal import MultiModalDummyOptions
     except ImportError:
         MultiModalDummyOptions = Any
     ```
2. **`vllm/renderers/inkling.py`**：
   - 将 `from vllm.renderers.chat_utils import ...` 改为 `from vllm.entrypoints.chat_utils import ...`（与 `src-pp2/vllm/renderers/deepseek_v4.py` 一致）。

---

### 步骤 6（Blocker 6）：在 `src-pp2`（`.venv-inkling2`）的 8 个注册表中登记 `Inkling2`

把下面 8 处注册表条目加进 `/opt/dsv100-engine/.venv-inkling2/lib/python3.12/site-packages/vllm/` 对应文件（参考 `/opt/dsv100-engine/offline-inkling2-porting-kit/references/vllm-ab18334-full/` 中的同名文件）：

1. **`vllm/model_executor/models/registry.py`**：
   - 在 `_TEXT_GENERATION_MODELS` / `_MULTIMODAL_MODELS` 加入：
     ```python
     "Inkling2LoopForConditionalGeneration": ("vllm.models.inkling2", "Inkling2LoopForConditionalGeneration"),
     "Inkling2ForConditionalGeneration": ("vllm.models.inkling2", "Inkling2ForConditionalGeneration"),
     ```
   - 在 `_SPECULATIVE_DECODING_MODELS` 加入：
     ```python
     "Inkling2DSparkModel": ("vllm.models.inkling2", "Inkling2DSparkModel"),
     ```
2. **`vllm/transformers_utils/configs/__init__.py`** 与 **`vllm/transformers_utils/config.py`**：
   - 在 `_CLASS_TO_MODULE` 加入：
     ```python
     "Inkling2ModelConfig": "vllm.models.inkling2.configs",
     "Inkling2MMConfig": "vllm.models.inkling2.configs",
     "Inkling2LoopMMConfig": "vllm.models.inkling2.configs",
     ```
   - 在 `vllm/transformers_utils/config.py` 的 `_CONFIG_REGISTRY` 加入：
     ```python
     inkling2="Inkling2MMConfig",
     inkling2_loop="Inkling2LoopMMConfig",
     inkling2_model="Inkling2ModelConfig",
     ```
3. **`vllm/model_executor/layers/quantization/__init__.py`**：
   - 在 `QuantizationMethods` 和 `get_quantization_config` 字典中加入 `"inkling2": Inkling2QuantConfig`。
4. **`vllm/config/model.py`**：
   - 在 `overrides` 列表首项加入 `"inkling2"`；
   - 在 `tokenizer_mode` 自动推导处加入 `"Inkling2ForConditionalGeneration", "Inkling2LoopForConditionalGeneration"` -> `self.tokenizer_mode = "inkling"`（或保持 `"auto"` 使用 checkpoint 自带的 `chat_template.jinja`）。
5. **`vllm/config/speculative.py`**：
   - 在 `hf_config.model_type in ("inkling2", "inkling2_loop"):` 分支加入：
     ```python
     from vllm.models.inkling2.configs import Inkling2DSparkConfig
     hf_config = Inkling2DSparkConfig.from_target(hf_config)
     ```
6. **`vllm/tokenizers/registry.py`** 与 **`vllm/renderers/registry.py`**：
   - `tokenizers/registry.py` 加入 `"inkling": ("hf", "CachedHfTokenizer")`；
   - `renderers/registry.py` 加入 `"inkling": ("inkling", "InklingRenderer")`。

---

### 步骤 7：分阶段验收门控（每步都有明确命令与通过标准）

#### Gate 1：单卡（`gpu18` GPU 6）配置、算子编译与单层前向冒烟
在 `gpu18` 空闲的 GPU 6 上测试配置加载与算子 JIT 编译（耗时 < 30 秒）：
```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=6 \
/opt/dsv100-engine/.venv-inkling2/bin/python -c '
from vllm.transformers_utils.config import get_config
cfg = get_config("/opt/dsv100-engine/models/Inkling-2-Mini-safetensors", trust_remote_code=False)
print("Config loaded:", type(cfg), "visits=", cfg.text_config.num_layer_visits)
'
```

#### Gate 2：与在线 `llama.cpp` Oracle（`gpu18:18043`）做 Greedy 输出一致性比对
在 4× V100（测试时可临时停掉 `gpu18:18045` 的 Qwen3.8 借用 GPUs 0–3，或者在 `gpu19` 空闲时用 GPUs 0–3）启动 `Inkling-2-Mini`（先不开 DSpark）：
```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3 \
VLLM_USE_V2_MODEL_RUNNER=1 \
VLLM_SM70_TP4_PUSH_ALLREDUCE=1 \
VLLM_SM70_TP4_PUSH_ALLREDUCE_SMALL_MESSAGES=1 \
/opt/dsv100-engine/.venv-inkling2/bin/python -m vllm.entrypoints.openai.api_server \
  --model /opt/dsv100-engine/models/Inkling-2-Mini-safetensors \
  --served-model-name inkling-2-mini-vllm \
  --tensor-parallel-size 4 \
  --dtype bfloat16 \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.90 \
  --language-model-only \
  --port 18049
```
用同一条 `temperature=0.0` prompt 同时请求 `18049`（vLLM）与 `18043`（`llama.cpp` Oracle），确认输出语义与推理步骤完全一致。

#### Gate 3：开启 DSpark（`mtp.safetensors`）与 CUDA Graph 冲击高吞吐
在启动参数中加入投机配置：
- 注意：上游 `Inkling2DSparkModel.__init__` 默认检查 `num_speculative_tokens == config.draft_block_size - 1`（checkpoint 中 `block_size = 8`，即 `num_speculative_tokens = 7`）。
- 如果 `num_speculative_tokens = 7` 在 V100 上使单轮 target verify 变慢，只需在 `Inkling2DSparkModel.__init__` 中将 `if num_spec != config.draft_block_size - 1:` 放宽为 `if not (1 <= num_spec <= config.draft_block_size - 1):` 并将 `config.draft_block_size = num_spec + 1`，即可自由测试 `num_speculative_tokens = 2 / 3 / 4 / 7` 的最优吞吐甜点！
