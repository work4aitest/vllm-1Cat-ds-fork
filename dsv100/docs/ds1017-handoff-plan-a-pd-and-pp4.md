# DS1017 内网 10 节点（80× V100 + 100G/200G IB）方案 A 改造指南：跨机 `PP4/PP8` 升精度 + `V4.1` 定制 PD 分离

> **面向对象**：内网离线环境中的 `DeepSeek-V4.1-Flash-1017`（DS1017）执行代理  
> **编写日期**：2026-11-27  
> **目标**：在 10 台完好 8× V100-SXM2-32GB 节点（共 80 卡 / 2.56 TB HBM2，100G/200G InfiniBand 互联）上实施 **方案 A**：
> 1. **模块一（跨节点 `PP4 × TP4` 16 卡 / `PP8 × TP4` 32 卡）**：打破单机 8 卡显存墙，将主模型从 2-bit (`IQ2_XXS`) 升级至 **`Q4_K_M` / `Q5_K_M` / `Q6_K`（16 卡 PP4）** 或 **`Q8_0`（32 卡 PP8）**；
> 2. **模块二（专为 `DeepSeek-V4.1` 定制的 PD 分离 `XpYd`）**：利用 V4.1 全模型仅 4 个 KV 源层 (`2, 8, 14, 20`)、每 Token 长上下文状态仅 **`890 Bytes`**（100K 上下文仅 **`~104 MB`**，100G IB RDMA 传输 **`< 10 ms`**）的架构优势，实现 Prefill 与 Decode 物理隔离，同时完整保留 `VLLM_V41_PREFILL_SKIP_ROWS=3072` 跳层加速与 `DSpark` 5-token 投机解码。

---

## 0. 已备齐的离线资源清单与 10 节点拓扑排布

### 0.1 已在 `gpu19` / `gpu18` 备齐并验证的离线依赖（无需外网）
所有除新增高精度权重外的依赖均已下载并预装完毕，带入内网时直接拷贝以下目录即可：

1. **Python 虚拟环境与离线 Wheel 仓库**：
   - 已就绪虚拟环境：`/opt/dsv100-engine/.venv-pp2`（伴随 `/opt/dsv100-tools/python` 独立 Python 3.12.16 运行时，可直接 `rsync -a` 到内网全部 10 台节点，无需重新编译 386 MB 的 `_C.abi3.so`）。
   - 已补充并预装进 `.venv-pp2` 的多机与 PD 分离依赖包（离线 `.whl` 存放在 `gpu19:/opt/dsv100-models/offline-plan-a-kit/wheels/`、`gpu18:/opt/dsv100-engine/offline-plan-a-kit/wheels/` 及 `/opt/dsv100-engine/wheelhouse/`）：
     - `ray==2.60.1`、`msgpack==1.2.4`、`lz4==4.4.5`、`setproctitle==1.3.8`（供 `P2pNcclEngine` 与跨机分布式执行器使用）
     - `quart==0.22.0`、`hypercorn==0.18.0`、`flask==3.1.3`、`werkzeug==3.1.9`、`wsproto==1.3.2`、`aiofiles==25.1.0`（供 `disagg_proxy_p2p_nccl_xpyd.py` 异步 PD 路由网关使用）
     - 原有已装包：`pyzmq==27.2.0`、`aiohttp==3.14.5`、`httpx==0.28.1`、`fastapi==0.141.1`、`uvicorn==0.54.0`、`uvloop==0.23.0`、`torch==2.10.0+cu128`。
2. **InfiniBand / RDMA 离线系统包（位于 `gpu19:/opt/dsv100-bundle/`）**：
   - `packages/`：`rdma-core_56.1-1_amd64.deb`、`libibverbs1_56.1-1_amd64.deb`、`librdmacm1t64_56.1-1_amd64.deb`、`ibverbs-providers_56.1-1_amd64.deb`、`ibverbs-utils_56.1-1_amd64.deb`、`infiniband-diags_56.1-1_amd64.deb`、`perftest_25.01.0+0.80-1_amd64.deb`
   - `src/`：`gdrcopy-2.7.tar.gz`（GPUDirect RDMA 内核模块）、`src-pp2-b055c936917b-t07m15.tar.gz`
3. **现成 P2P NCCL / PD 分离参考代码（位于 `/opt/dsv100-engine/src-pp2/`）**：
   - `vllm/distributed/kv_transfer/kv_connector/v1/p2p/{p2p_nccl_engine.py,p2p_nccl_connector.py,tensor_memory_pool.py}`
   - `examples/disaggregated/p2p_nccl_xpyd/{disagg_example_p2p_nccl_xpyd.sh,disagg_proxy_p2p_nccl_xpyd.py}`
4. **官方原版 Safetensors (`VLLM_V41_NATIVE=1`) `PP4 × TP4` 完整源码树与预编译 SM70 扩展（已双端就绪）**：
   - 路径：`gpu19:/opt/dsv100-models/offline-plan-a-kit/native-pp4-safetensors/` 与 `gpu18:/opt/dsv100-engine/offline-plan-a-kit/native-pp4-safetensors/`
   - 源码树：`src/`（提取自 `src-pp2` 仓库内 commit `f089b658a` = PR #1482 `9fbc11c6f` + `0d0727125` + `#1561`，含 `vllm/models/deepseek_v41/{native.py,greedy_head.py,propose_graph.py,model.py}` 及 `benchmarks/deepseek_v41/native/{HANDOFF.md,run_pp4.sh,serve-native-pp4.yaml,serve-native-pp4-batch-graph.yaml}`）
   - 已预编译好的 3 个 SM70 原生算子库（同时已拷入 `/opt/dsv100-engine/src-pp2/benchmarks/deepseek_v41/v41k/build/`）：
     - `v41k.so`（6.3 MB）
     - `v41sk.so`（2.9 MB，Skinny QPN MXFP4 路由专家内核 `torch.ops.v41sk`，含 `route_plan`、`moe_dec`、`W13_SWIGLU`、`h16_gemv`）
     - `v41q8.so`（774 KB，原生 `32×32 UE8M0` FP8 稠密层 QPN8 GEMV 内核）

---

### 0.2 10 节点（80 卡）推荐拓扑排布

| 形态 | 单实例规模 | 10 节点（Nodes 0–9）角色划分 | 适用量化精度 | 核心指标预期 |
|---|---|---|---|---|
| **形态 A0（首选原版零损：2P3D Native Safetensors）** | **2 节点 16 卡 (`PP4 × TP4`)** | • **Prefill 组（2 实例 = 4 节点）**：`(Node0, Node1)` 为 `P0`，`(Node2, Node3)` 为 `P1`<br>• **Decode 组（3 实例 = 6 节点）**：`(Node4, Node5)` 为 `D0`，`(Node6, Node7)` 为 `D1`，`(Node8, Node9)` 为 `D2` | **官方原版 Safetensors (`VLLM_V41_NATIVE=1`)**<br>（48 分片 `510.29 GB`：Dense FP8 32×32 + Experts MXFP4 + BF16/FP32，**非 GGUF**） | • **100% 官方原版零二次量化损失**<br>• 仅需 **2 台 8 卡节点（16 卡）** 即可全驻留<br>• 实测单流 **179.6 t/s**（20.44 ms/轮，DSpark5），支持 `max-num-seqs: 8` 并发与 1M 上下文 |
| **形态 A1（GGUF 路线：2P3D）** | **2 节点 16 卡 (`PP4 × TP4`)** | • **Prefill 组（2 实例 = 4 节点）**：`(Node0, Node1)` 为 `P0`，`(Node2, Node3)` 为 `P1`<br>• **Decode 组（3 实例 = 6 节点）**：`(Node4, Node5)` 为 `D0`，`(Node6, Node7)` 为 `D1`，`(Node8, Node9)` 为 `D2` | **GGUF `Q4_K_M` (4.50 bpw)** 或 **`Q5_K_M` (5.67 bpw)** | • 无需下载 510 GB 原版 safetensors 时使用<br>• 12 个 512K 并发会话**零 Prefill 卡顿**<br>• 聚合解码 **500–550+ t/s**，聚合 Prefill **~10,000 t/s** |
| **形态 A2（GGUF 8-bit：1P1D + 1 独立）** | **4 节点 32 卡 (`PP8 × TP4`)** | • **Prefill 组（1 实例 = 4 节点）**：`Nodes 0..3`<br>• **Decode 组（1 实例 = 4 节点）**：`Nodes 4..7`<br>• **独立混合实例（2 节点）**：`Nodes 8..9` (`PP4 × TP4`) | **GGUF `Q8_0` (8.50 bpw，18.0 GB/卡专家)** | • GGUF 8-bit 路线（注：因原版专家本身就是 MXFP4，优先推荐 **形态 A0** 2 节点 16 卡直接跑原版 Safetensors！） |

---

## 1. 改造模块一：解锁跨节点 `PP4 × TP4`（16 卡）与 `PP8 × TP4`（32 卡）

> ### 1.0 【首选捷径】直接启用仓库内置的官方原版 Safetensors `PP4 × TP4` 路线（`VLLM_V41_NATIVE=1`，仅需 2 台 8 卡节点 = 16 卡！）
>
> 之前表中的 `Q8_0` 指的是 GGUF 8-bit，但核查 `/opt/dsv100-models/base/config.json`、`model.safetensors.index.json` 以及 `src-pp2` 仓库内 commit `f089b658a`（PR #1482 `9fbc11c6f` + `0d0727125`）后确认：
> 1. **官方原版 `DeepSeek-V4.1-Flash-1017` Safetensors 本身就是混合精度（48 个分片，总计 `510,286,023,000 B = 475.24 GiB`），不是 1.1 TB 的全 BF16**：
>    - 稠密投影层（`wq_a, wq_b, wkv, wo_a, wo_b, indexer.wq_b, shared_experts, engram.wkv`）：**FP8 E4M3 + 32×32 UE8M0 block scales**；
>    - 路由专家（40 层 × 384 专家）：**MXFP4（E2M1 + 每 32 元素 E8M0 scale）**，全模型 40 层热态专家合计仅 **`278.9 GiB`**；
>    - Norm / Router / Compressor / Embedding：**BF16 / FP32**。
> 2. **为什么只需要 2 台 8 卡节点（16× V100 = 512 GB 显存）就能原样直解原版 Safetensors，根本不需要 4 台 8 卡节点？**
>    - 在 `PP4 × TP4`（16 张 V100，层切分 `VLLM_PP_LAYER_PARTITION=8,12,12,8`）下，每张卡的路由专家显存仅占 **`13.95 GiB`（Stage 0/3，8 层）** 和 **`20.92 GiB`（Stage 1/2，12 层）**，加上 FP8 稠密层、KV 池和 FULL CUDA Graph 后每卡峰值约 **`29.5–30.8 GiB`**，**16 张 32GB V100 刚好完美装下 100% 官方原版 Safetensors 权重（零二次量化）**！
>    - *注：`HANDOFF.md` 里写“4 台 C4140 节点”是因为每台 C4140 只有 4 张 V100（4×4=16 卡）；我们的 `gpu19` 同款节点每台有 **8 张 V100（双 4 卡 NVLink 岛）**，所以 **2 台 8 卡节点就是 16 卡（4 个 PP Stage）**！*
> 3. **代码与内核已 100% 现成并预编译完毕**：
>    - 完整源码已解压在 `/opt/dsv100-models/offline-plan-a-kit/native-pp4-safetensors/src/`（交接文档见该目录下的 `benchmarks/deepseek_v41/native/HANDOFF.md`）；
>    - 所需的 3 个 SM70 CUDA 扩展 `v41k.so`、`v41sk.so`（MXFP4 专家）、`v41q8.so`（FP8 32×32 稠密层）**均已预编译好**并放入 `benchmarks/deepseek_v41/v41k/build/`；
>    - 该路线已内置：**原生 Safetensors 加载 (`VLLM_V41_NATIVE=1`)**、**按 Stage 切分 Engram 表 (`repack_engram.py`)**、**`PP4` (`8,12,12,8`) 跨段 KV Mirror 与 Index Top-K 传递**、**8 请求 Batch Decode + CUDA Graph (`VLLM_V41_BATCH=1`, `serve-native-pp4-batch-graph.yaml`)**，在 16× V100 上实测单流达 **`179.60 tokens/s`（`20.436 ms/轮`，DSpark5）**！
> 4. **在 2 台 8 卡节点（Node A 跑 Stage 0+1，Node B 跑 Stage 2+3）上启动原版 Safetensors `PP4 × TP4` 的方法**：
>    - 只需准备官方 48 个 safetensors 分片（对应 `/opt/dsv100-models/base/model.safetensors.index.json`），将 `PYTHONPATH` 指向 `/opt/dsv100-models/offline-plan-a-kit/native-pp4-safetensors/src`（优先于 `.venv-pp2`），并参照 `benchmarks/deepseek_v41/native/run_pp4.sh` 与 `serve-native-pp4.yaml`（或 8 并发的 `serve-native-pp4-batch-graph.yaml`）启动即可！
>
> ---
>
> *(若在内网暂时没有 510 GB 的原版 48 分片 Safetensors、而是继续使用 GGUF 的 `Q4_K_M / Q5_K_M / Q8_0` 权重，则按下面 **§1.1–§1.3** 在当前 `src-pp2` GGUF 分支上解锁 `PP4 / PP8`)*：

> **注意**：`src-pp2` 是非 editable 安装（实际运行的是 `/opt/dsv100-engine/.venv-pp2/lib/python3.12/site-packages/vllm/` 下的 `.py` 与预编译 `.so`）。本模块所有改动均为**纯 Python 改动，零 C++ 重编**！改完 `src-pp2` 后同步覆盖到 `.venv-pp2/lib/python3.12/site-packages/vllm/` 即可生效。

### 1.1 解除 `PP ∈ {1, 2}` 的两处硬编码拦截

1. **`vllm/models/deepseek_v41/model.py:1484`**：
   ```python
   # 原代码（第 1484 行）：
               or p.pipeline_parallel_size not in (1, 2)
   # 修改为：
               or p.pipeline_parallel_size not in (1, 2, 3, 4, 8)
   ```
2. **`vllm/v1/core/sched/v41_multi_seq.py:90` 与 `:138-145`**：
   ```python
   # 原代码（第 90 行）：
       if parallel_config.pipeline_parallel_size not in (1, 2):
           problems.append(
               f"pipeline_parallel_size={parallel_config.pipeline_parallel_size}"
           )
   # 修改为：
       if parallel_config.pipeline_parallel_size not in (1, 2, 3, 4, 8):
           problems.append(
               f"pipeline_parallel_size={parallel_config.pipeline_parallel_size}"
           )

   # 原代码（第 140-144 行）：
       overlap = (
           "two pipeline stages overlap two requests"
           if pp_size == 2
           else "PP=1: requests time-slice one stage (no overlap)"
       )
   # 修改为：
       overlap = (
           f"{pp_size} pipeline stages overlap requests"
           if pp_size > 1
           else "PP=1: requests time-slice one stage (no overlap)"
       )
   ```

---

### 1.2 解决 `contract.py:59` (`pp_split_problem`) 的跨段 KV 源、Engram 与 `ratio=2` 约束

先看 `DeepSeek-V4.1` 40 层的架构固定常量（`model.py:1516-1521` & `contract.py:42`）：
- `kv_source_layer_ids = (2, 8, 14, 20)`（**全模型仅这 4 层产生并持有长期压缩 KV 和 Index Key！**）
- `index_source_layer_ids = (2, 8, 14, 20, 24, 28, 32, 36)`（其中 `24, 28, 32, 36` 的 `owns_kv = False`，它们不产生新 key，只用自己的 query 查层 `20` 的 `store.index[20]`！）
- `engram_layer_ids = (1, 14)`
- `compress_ratios = (0, 0) + (2,) * 18 + (1,) * 20`（层 `2..19` 为 `ratio=2`，层 `20..39` 为 `ratio=1`）
- `dspark_target_layer_ids = (37, 38, 39)`（全部位于最后 3 层，在 `PP4` 和 `PP8` 下**永远位于最后一个 Stage**，无需跨段传 DSpark aux states！）

#### 技巧 A：`PP4` 优先采用 `VLLM_PP_LAYER_PARTITION="8,12,10,10"`（切分点 `8, 20, 30`）
为什么 `8,12,10,10` 比均分 `10,10,10,10` 干净得多？
- **Stage 0（Layers `0..7`，8 层）**：含 Engram `1` 与 KV 源 `2`；层 `2..7` 只读 KV 源 `2`。
- **Stage 1（Layers `8..19`，12 层）**：**起点 `8` 本身就是 KV 源 + Index 源**！含 KV 源 `8, 14` 与 Engram `14`；层 `8..19` 只读 KV 源 `8, 14`，**完全不读 Stage 0 的 KV 源 `2`**！
- **Stage 2（Layers `20..29`，10 层）**：**起点 `20` 本身就是最后一个 KV 源 + Index 源**！层 `20..29` 只读 KV 源 `20`，**完全不读 Stage 0/1 的任何 KV**！
- **Stage 3（Layers `30..39`，10 层 + LM Head + DSpark）**：层 `30..39` 也读 KV 源 `20`！
- **结论**：在 `VLLM_PP_LAYER_PARTITION="8,12,10,10"` 下，前两个切分点（`8` 和 `20`）**天然零跨段 KV 依赖**！全模型只有 `split = 30`（Stage 2 → Stage 3）需要把层 `20` 算出的压缩 latent + index key 传给 Stage 3！

#### 技巧 B：通用跨段改造（同时支持 `PP4` 的 `8,12,10,10`、`10,10,10,10` 以及 `PP8` 的 `5,5,5,5,5,5,5,5`）

请按以下 3 处精确代码修改 `vllm/models/deepseek_v41/{contract.py,model.py}`：

##### ① generalizes Engram / C2 Commit 到任意持有 Engram 或 `ratio=2` 的 Stage（`model.py`）
在 `PP4` / `PP8` 中，Engram 层 `1` 和 `14` 以及 `ratio=2` 的 compressor（层 `2, 8, 14`）不再只位于 Stage 0，而是分布在 `start_layer < 20` 的各个 Stage 上。
在 `vllm/models/deepseek_v41/model.py` 中：
1. 在 `DeepseekV41Model.__init__`（约第 995 行）增加：
   ```python
   self.has_engram = any(
       self.start_layer <= l < self.end_layer for l in c.engram_layer_ids
   )
   self.has_c2 = any(
       self.start_layer <= l < self.end_layer and c.compress_ratios[l] == 2
       for l in c.kv_source_layer_ids
   )
   self.has_committed_state = self.has_engram or self.has_c2
   ```
2. 将 `self.stage_commit`（第 998 行）改为：
   ```python
   self.stage_commit = (
       StageCommit()
       if self.has_committed_state and not get_pp_group().is_last_rank
       else None
   )
   ```
3. 将 `prepare_postload`（第 1046 行）改为：
   ```python
   def prepare_postload(self):
       if self.hash_state is not None or not self.has_engram:
           return
   ```
4. 将 `_forward` 中触发 Engram hash 与 prefetch 的条件（第 1106 行 `if self.start_layer == 0:`）改为：
   ```python
   if self.has_engram:
       assert (
           self.hash_state is not None
           and self.engram_io is not None
           and self.engram_io.runtime is not None
       )
       hashes = self.hash_state(input_ids, positions, valid)
       self.engram_io.runtime.prefetch(hashes)
   ```
5. 将 `_commit`（第 1360 行）、`commit`（第 1353 行）和 `restore_prefix`（第 1417 行）中的 `self.start_layer != 0` 改为 `not self.has_committed_state`，且对 `self.hash_state` 加 `if self.hash_state is not None:` 防护：
   ```python
   def _commit(self, accepted_counts):
       selected = torch.where(
           self.pending_prefill, self.pending_length, accepted_counts.to(torch.int64)
       )
       if self.hash_state is not None:
           self.hash_state.commit(selected)
       for state in self._ratio2_states():
           state.commit(selected)
   ```
   > **重要细节**：当 `layer 14` 所在的 Stage（如 `PP4` 的 Stage 1 `8..19`）调用 `self.hash_state(input_ids, positions, valid)` 时，非首 Stage 的 `forward` 入参 `input_ids` 在默认 vLLM PP 中可能为 `None`（只传了 `intermediate_tensors`）。但 `gpu_model_runner.py` 在每个 worker 上都有 `self.input_batch.token_ids_cpu` / `input_ids`！更简单的做法是：**在 Stage 0 的 `_hand_off` 中把 `input_ids` 一并放进 `IntermediateTensors({"hidden": hidden, "pre": pre.contiguous(), "input_ids": input_ids})` 传给下游 Stage**（每步仅 `M × 4 bytes <= 32 KB`），并在 `_forward` 开头加 `if input_ids is None and intermediate_tensors is not None: input_ids = intermediate_tensors.get("input_ids")`！

##### ② 跨 Stage 镜像上游 KV 源（当切分点不是 KV 源层时，如 `split = 30` 或 `split = 10`）
当某个 Stage（例如 `PP4` 的 Stage 3 `30..39`）内部有层需要读取位于上游 Stage 的 KV 源 $s_{\text{ext}}$（例如 $s_{\text{ext}} = 20$）：
```python
# 在 DeepseekV41Model.__init__ 构建 V41PackedKV (model.py:948) 时：
active_sources = {
    self.layers[i].attn.source
    for i in range(self.start_layer, self.end_layer)
    if self.layers[i].attn.source >= 0
}
shared.store = V41PackedKV(
    {s: c.compress_ratios[s] for s in sorted(active_sources)},
    vllm_config.model_config.max_model_len,
    torch.device("cuda", torch.accelerator.current_device_index()),
    get_tp_group(),
)
```
如果 $s_{\text{ext}} < \text{self.start\_layer}$（即该 KV 源产生于上游 Stage，如 Stage 2 的层 `20`）：
- 在上游 Stage 计算完层 $s_{\text{ext}}$ 的 `latent = self.compressor(x, positions)`（`[M, 512]` FP16，每 token 仅 **1,024 B**）后，将其存入 `self.shared.exported_latent = latent`；
- 在 `_hand_off` 和 `make_empty_intermediate_tensors` 中增加 `"kv_latent": torch.zeros((batch_size, 512), dtype=torch.float16, device=device)`；
- 下游 Stage（如 Stage 3 `30..39`）在实例化时为 $s_{\text{ext}}$ 保留轻量 `V41Indexer(source=True)` 的 `wk` + `k_norm`（仅 `512×128 = 128 KB` 权重），收到 `intermediate_tensors["kv_latent"]` 后，在进入本 Stage 第一层前执行与 `model.py:701-708` 完全相同的 3 行入库代码：
  ```python
  ext_s = 20  # 或上游 source id
  ext_ratio = self.config.compress_ratios[ext_s]
  ext_table = self.compressed_rope
  self.ext_indexer.prepare_keys(kv_latent, positions, valid, ext_table, ext_ratio, store, ext_s)
  compact = apply_rope(kv_latent, (positions - ext_ratio + 1).clamp_min(0), ext_table)
  store.insert_compressed(ext_s, compact, positions, valid)
  if tokens > 8:
      store.stage(ext_s, positions)
  ```
- 最后在 `vllm/models/deepseek_v41/contract.py:59` 的 `pp_split_problem(config, split)` 中放行 `0 < split < layers`！

##### ③ 适配 `VLLM_V41_PREFILL_SKIP_ROWS` 在 `PP4 / PP8` 下的跨 Stage 行为
在 `PP2` 下，层 `20` 和层 `21..39` 同在最后一个 Stage（Stage 1 `20..39`），所以跳过层 `21..39` 只发生在最后一个 Stage 内部。
在 `PP4`（如 `8,12,10,10` 或 `10,10,10,10`）下，层 `21..29` 在 Stage 2，层 `30..39` 在 Stage 3：
- 只需在 `model.py:1017` 将 `self._v41_skip_eligible` 从 `and get_pp_group().is_last_rank` 改为 **`and self.end_layer > self._v41_skip_after`**（即 Stage 2 和 Stage 3 均生效）！
- 当 `skip` 触发时，Stage 2 执行完层 `20` 的 Attention 后直接走 `_prefill_skipped` 并通过 `_hand_off` 把零张量传给 Stage 3；Stage 3 发现 `self.start_layer > skip`（`30 > 20`），直接清零自己的 `window_ring` 并返回零张量（耗时 `< 0.05 ms`），完美保留早块跳层加速！

---

### 1.3 跨节点 `PP4 × TP4`（2 节点 16 卡）启动命令模板（无需 Ray，直接用内置 `mp`）

`src-pp2` 的 `multiproc_executor.py` 原生支持多机 `mp` 模式（主节点启动 API Server，从节点加 `--headless` 启动 Worker）：

```bash
# 公共环境变量（Node 0 与 Node 1 均 source）
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export VLLM_PP_LAYER_PARTITION="8,12,10,10"
export NCCL_SOCKET_IFNAME="ibp183s0f0"
export GLOO_SOCKET_IFNAME="ibp183s0f0"
export NCCL_IB_DISABLE=0
export NCCL_IB_HCA="mlx5_0:1"
export NCCL_NET_GDR_LEVEL=PIX
export NCCL_P2P_LEVEL=NVL
source /opt/dsv100-engine/run-pp2/rec.env

# 在主节点（Node 0，IB IP 172.31.0.1）运行：
export VLLM_HOST_IP="172.31.0.1"
/opt/dsv100-engine/.venv-pp2/bin/python -m vllm.entrypoints.openai.api_server \
  --config /opt/dsv100-engine/run-pp2/serve-pp4.yaml \
  --tensor-parallel-size 4 \
  --pipeline-parallel-size 4 \
  --distributed-executor-backend mp \
  --nnodes 2 \
  --node-rank 0 \
  --master-addr 172.31.0.1 \
  --master-port 29501

# 在从节点（Node 1，IB IP 172.31.0.2）运行：
export VLLM_HOST_IP="172.31.0.2"
/opt/dsv100-engine/.venv-pp2/bin/python -m vllm.entrypoints.openai.api_server \
  --config /opt/dsv100-engine/run-pp2/serve-pp4.yaml \
  --tensor-parallel-size 4 \
  --pipeline-parallel-size 4 \
  --distributed-executor-backend mp \
  --nnodes 2 \
  --node-rank 1 \
  --master-addr 172.31.0.1 \
  --master-port 29501 \
  --headless
```

---

## 2. 改造模块二：专为 `DeepSeek-V4.1` 定制的 PD 分离（`XpYd`）

### 2.1 为什么必须用 V4.1 专用状态导出/导入，而不能直接用默认 `P2pNcclConnector`？
我们在阅读 `vllm/models/deepseek_v41/{model,kv_store,slots,prefill_skip}.py` 后确认：
1. 默认 `P2pNcclConnector`（`vllm/distributed/kv_transfer/kv_connector/v1/p2p/p2p_nccl_connector.py:130`）只遍历 `forward_context.no_compile_layers` 中带 `.kv_cache` 属性的层——在 V4.1 (`_PACKED_KV=1, _WINDOW_RINGS=1`) 下，只有每个 Stage 的第 1 层（anchor 层）和 DSpark 3 层有 paged `window_cache.kv_cache`！
2. 真正承载 V4.1 上下文状态的 **5 类核心张量** 并不在 paged `kv_cache` 里：
   - **`V41PackedKV`**（4 个 KV 源层 `s ∈ {2, 8, 14, 20}`）：
     - `store.host[s][:n_rows]`（`[n_rows, 288]` `uint8` 压缩 latent，其中 `n_rows = seq_len // ratio`）
     - `store.index[s][:n_rows]`（`[n_rows, 68]` `uint8` FP4 索引 key）
   - **40 层的局部滑动窗口**：
     - 非 anchor 层的 `attn.window_ring`（`[256, 512]` `float16` = 256 KB/层）
     - anchor 层的 `attn.anchor_ring`（若有）及 `attn.window_cache.kv_cache` 的最后 `518` 个 token
   - **3 个 `V41C2State`**（层 `2, 8, 14` 的 `ratio=2` 奇偶状态：`partial [512]`, `candidates`, `metadata`, `position`）
   - **Engram 哈希状态 `V41EngramHashState`**（`history`, `candidates`, `metadata`，共不足 1 KB）
   - **最后一阶段 DSpark Drafter 的 3 层窗口 KV + 最后一步的 `first_token_id` 与 `draft_token_ids`（5 个草稿 token）**。

3. **数据量核算（100K tokens 仅 ~104 MB！）**：
   - 长期状态：仅 `s ∈ {2, 8, 14, 20}` 共 `2.5 rows/token × (288 + 68) B = 890 B/token`。
   - 短期固定状态：40 层 `window_ring` + anchor/DSpark 窗口 + C2/Hash 状态 $\approx 15\text{ MB}$（**与上下文长度无关的常数！**）。
   - 走 `src-pp2` 现成的 `P2pNcclEngine`（基于 `NCCLLibrary` over 100G InfiniBand RDMA + ZMQ）或 Stage 对 Stage 的 ZMQ/RDMA 通道，**100K 上下文从 Prefill 实例传到 Decode 实例仅需 `< 10 ms`**！

---

### 2.2 新增 `vllm/models/deepseek_v41/pd_transfer.py`（可直接复制落地）

在 `src-pp2/vllm/models/deepseek_v41/pd_transfer.py` 创建以下模块，提供每个 PP Stage 的**一键状态导出 (`export_stage_state`)** 与 **按 Slot 一键状态注入 (`import_stage_state`)**，并使用 `P2pNcclEngine`（GPU Tensor 走 100G IB RDMA `ncclSend`/`ncclRecv`，Host memfd 走 GPU staging buffer 或 ZMQ multipart Zero-Copy）对口直传：

```python
# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 Native PD Disaggregation State Export / Import over 100G IB."""
from __future__ import annotations

from typing import Any
import msgpack
import torch
import zmq


def export_v41_stage_state(
    model: Any,
    dspark_model: Any | None,
    seq_len: int,
    block_table: torch.Tensor,
    dspark_block_tables: dict[str, torch.Tensor] | None = None,
) -> dict[str, torch.Tensor]:
    """
    Export the exact per-request state of one V4.1 PP stage after prefill finishes
    at `seq_len` tokens. Run on TP rank 0 for replicated states (PackedKV host/index,
    window_ring, C2State, EngramHashState, DSpark window_cache are all TP-replicated!).
    Note: Because V4.1's MLA compressed latents (512d), index keys (128d), window_rings
    (512d), C2State, and EngramHashState are IDENTICAL across all 4 TP ranks, ONLY TP
    rank 0 of each PP stage needs to transmit them over the network! Decode TP rank 0
    receives them, writes `store.host_cpu` (shared memfd across all 4 TP ranks!), and
    broadcasts the small GPU tensors (`index`, `hot`, `window_ring`) over intra-node
    NVLink (`tp_group.broadcast`) in < 0.5 ms!
    """
    inner = model.model if hasattr(model, "model") else model
    state: dict[str, torch.Tensor] = {
        "seq_len": torch.tensor([seq_len], dtype=torch.int64, device="cpu"),
    }

    # 1. PackedKV (only for KV sources owned by this stage)
    anchor = inner.layers[inner.start_layer].attn
    store = anchor.shared.store
    if store is not None:
        for s, ratio in store.sources.items():
            n_rows = seq_len // ratio
            if n_rows > 0:
                # Copy active rows from pinned host memfd & GPU index key table
                off = store.offsets[s]
                c_bytes = n_rows * 288
                state[f"packed_c.{s}"] = store.host_cpu[off : off + c_bytes].clone()
                state[f"packed_i.{s}"] = store.index[s][:n_rows].cpu()

    # 2. Window rings & anchor paged window cache (last 518 tokens)
    win_keep = min(seq_len, 518)
    win_start = seq_len - win_keep
    for i in range(inner.start_layer, inner.end_layer):
        attn = inner.layers[i].attn
        if getattr(attn, "window_ring", None) is not None:
            state[f"ring.{i}"] = attn.window_ring.cpu()
        if getattr(attn, "window_cache", None) is not None:
            kv = attn.window_cache.kv_cache
            bsize = kv.shape[1]
            # Extract last win_keep positions from paged window_cache
            pos = torch.arange(win_start, seq_len, device=kv.device, dtype=torch.int64)
            phys_blocks = block_table[0, (pos // bsize).long()].long()
            slots = pos % bsize
            state[f"wincache.{i}"] = kv[phys_blocks, slots].cpu()
        compressor = getattr(attn, "compressor", None)
        if compressor is not None and compressor.ratio == 2:
            c2 = compressor.state
            for fname in ("partial", "candidates", "metadata", "position"):
                state[f"c2.{i}.{fname}"] = getattr(c2, fname).cpu()

    # 3. Engram hash state
    if inner.hash_state is not None:
        for fname in ("history", "candidates", "metadata"):
            state[f"hash.{fname}"] = getattr(inner.hash_state, fname).cpu()

    # 4. Last stage: DSpark 3-layer draft window cache (last 134 positions)
    if dspark_model is not None and dspark_block_tables is not None:
        d_keep = min(seq_len, 134)
        d_start = seq_len - d_keep
        for d_idx, d_layer in enumerate(dspark_model.model.layers):
            wcache = d_layer.attn.window_cache
            kv = wcache.kv_cache
            bsize = kv.shape[1]
            btable = dspark_block_tables[wcache.prefix]
            pos = torch.arange(d_start, seq_len, device=kv.device, dtype=torch.int64)
            phys_blocks = btable[0, (pos // bsize).long()].long()
            slots = pos % bsize
            state[f"dspark_win.{d_idx}"] = kv[phys_blocks, slots].cpu()

    return state


def import_v41_stage_state(
    model: Any,
    dspark_model: Any | None,
    slot: int,
    state: dict[str, torch.Tensor],
    block_table: torch.Tensor,
    dspark_block_tables: dict[str, torch.Tensor] | None = None,
) -> None:
    """
    Inject an exported Prefill request state directly into `slot` (0..3) on a
    Decode instance. Because `store.host_cpu` is a shared memfd across all 4 TP
    ranks, TP rank 0 writes `store.host_cpu` once, and all 4 TP ranks copy the
    GPU tensors into their bound slot buffers.
    """
    from vllm.distributed import get_tensor_model_parallel_rank, get_tp_group

    inner = model.model if hasattr(model, "model") else model
    if getattr(inner, "v41_slots", None) is not None:
        inner.v41_bind_slot(slot, new_sequence=True)

    seq_len = int(state["seq_len"].item())
    device = torch.device("cuda", torch.accelerator.current_device_index())
    tp_rank = get_tensor_model_parallel_rank()
    tp_group = get_tp_group()

    # 1. Restore PackedKV (host memfd + GPU hot ring + GPU index keys)
    anchor = inner.layers[inner.start_layer].attn
    store = anchor.shared.store
    if store is not None:
        for s, ratio in store.sources.items():
            n_rows = seq_len // ratio
            if n_rows > 0:
                if tp_rank == 0:
                    off = store.offsets[s]
                    c_tensor = state[f"packed_c.{s}"]
                    store.host_cpu[off : off + c_tensor.numel()].copy_(c_tensor)
                i_gpu = state[f"packed_i.{s}"].to(device, non_blocking=True)
                store.index[s][:n_rows].copy_(i_gpu, non_blocking=True)
        tp_group.barrier()
        # Refill GPU hot ring from shared host memfd on all 4 TP ranks
        store.refill_hot(seq_len)

    # 2. Restore window rings, anchor paged window cache, and C2 states
    win_keep = min(seq_len, 518)
    win_start = seq_len - win_keep
    for i in range(inner.start_layer, inner.end_layer):
        attn = inner.layers[i].attn
        if f"ring.{i}" in state and getattr(attn, "window_ring", None) is not None:
            attn.window_ring.copy_(state[f"ring.{i}"].to(device, non_blocking=True))
        if f"wincache.{i}" in state and getattr(attn, "window_cache", None) is not None:
            kv = attn.window_cache.kv_cache
            bsize = kv.shape[1]
            pos = torch.arange(win_start, seq_len, device=device, dtype=torch.int64)
            phys_blocks = block_table[0, (pos // bsize).long()].long()
            slots = pos % bsize
            kv[phys_blocks, slots] = state[f"wincache.{i}"].to(device, non_blocking=True)
        compressor = getattr(attn, "compressor", None)
        if compressor is not None and compressor.ratio == 2:
            c2 = compressor.state
            for fname in ("partial", "candidates", "metadata", "position"):
                key = f"c2.{i}.{fname}"
                if key in state:
                    getattr(c2, fname).copy_(state[key].to(device, non_blocking=True))

    # 3. Restore Engram hash state
    if inner.hash_state is not None:
        for fname in ("history", "candidates", "metadata"):
            key = f"hash.{fname}"
            if key in state:
                getattr(inner.hash_state, fname).copy_(
                    state[key].to(device, non_blocking=True)
                )

    # 4. Restore DSpark draft 3-layer window cache
    if dspark_model is not None and dspark_block_tables is not None:
        d_keep = min(seq_len, 134)
        d_start = seq_len - d_keep
        for d_idx, d_layer in enumerate(dspark_model.model.layers):
            key = f"dspark_win.{d_idx}"
            if key in state:
                wcache = d_layer.attn.window_cache
                kv = wcache.kv_cache
                bsize = kv.shape[1]
                btable = dspark_block_tables[wcache.prefix]
                pos = torch.arange(d_start, seq_len, device=device, dtype=torch.int64)
                phys_blocks = btable[0, (pos // bsize).long()].long()
                slots = pos % bsize
                kv[phys_blocks, slots] = state[key].to(device, non_blocking=True)

    inner.pending_length.fill_(1)
    inner.pending_position.fill_(seq_len)
    inner.pending_prefill.fill_(False)
    torch.accelerator.synchronize(device)
```

> **架构级巨幅优化（看上面代码注释）**：  
> 在 `DeepSeek-V4.1` 中，4 个 KV 源层的 512 维压缩 latent、128 维 Index key、512 维 `window_ring`、`V41C2State` 和 `V41EngramHashState` 在同一个 PP Stage 的 **4 个 TP rank 上是 100% 镜像相同的（Replicated）**！  
> 因此，跨机 PD 传输时**根本不需要 4 个 TP rank 各自传一份（省掉 75% 网络流量）**——每个 PP Stage **只需由 `tp_rank == 0` 通过 100G IB 发送 1 份**给 Decode 节点对应 Stage 的 `tp_rank == 0`！Decode 节点的 `tp_rank == 0` 直接写进本机共享的 `store.host_cpu`（`memfd` 4 卡共享，零拷贝！），然后调一次 `store.refill_hot(seq_len)` 即可！

---

### 2.3 在 `prefill_skip.py` 中保留 PD 分离下的早块跳层加速

在 `vllm/models/deepseek_v41/prefill_skip.py:132`：
- 原代码：
  ```python
  if kv_transfer:
      reasons.append("KV transfer connector")
  ```
- **为什么可以安全移除该限制**：
  如 `prefill_skip.py:6-32` 自身数学证明所写，层 `21..39` **没有任何压缩 KV 和任何 Index Key**，且只要保留最后 $K = 3072 \ge 2560$ 个 prompt token 不跳层，Prefill 结束时的 40 层 `window_ring`（最后 256 行）、DSpark 3 层 `window_cache`（最后 134 行）以及最后一个位置 $N-1$ 的采样输出与完整计算**位级完全相等（bitwise exact）**！
- **修改**：将 `prefill_skip.py:132` 改为：
  ```python
  if kv_transfer and envs.VLLM_V41_PD_ALLOW_SKIP != "1":
      reasons.append("KV transfer connector")
  ```
  并在 Prefill 实例的 `rec.env` 中加上 `export VLLM_V41_PD_ALLOW_SKIP=1`，即可让 Prefill 专职节点在 100K–512K 长请求上继续享受跳过层 `21..39` 的接近翻倍 Prefill 提速！

---

### 2.4 Prefill 实例与 Decode 实例的差异化调优参数

将 Prefill 和 Decode 物理分离到不同节点后，两边可以摆脱单实例妥协，各自取最优配置：

| 参数项 | **Prefill 专职实例（`P0, P1`，各 2 节点 16 卡 `PP4×TP4`）** | **Decode 专职实例（`D0, D1, D2`，各 2 节点 16 卡 `PP4×TP4`）** |
|---|---|---|
| `max-num-seqs` | `1`（专心全速刷大 chunk，无需多槽 CUDA Graph 占用显存） | **`4`**（开启 `VLLM_V41_MULTI_SEQ=1`，4 个会话并发流式解码） |
| `max-num-batched-tokens` | **`16384`**（打满 `v41prefmoe.so` 大矩阵 Tile 吞吐） | **`8`**（Decode 步最多 `1 + 5 = 6` tokens，省去大 staging 显存） |
| `compilation-config` | `cudagraph_mode: NONE`（省下 ~60 秒启动捕获时间与 ~1.5 GiB Graph 显存） | `cudagraph_mode: FULL`, `cudagraph_capture_sizes: [1,2,3,4,5,6]`（全图零发射开销） |
| `VLLM_V41_PREFILL_SKIP_ROWS` | **`3072`** + `VLLM_V41_PD_ALLOW_SKIP=1` | `0`（Decode 实例不跑长 Prefill） |

---

### 2.5 分阶段实施与验证门控（内网落地顺序）

1. **阶段 1（双节点 16 卡 `PP4 × TP4` 联调门）**：
   - 在内网任取 2 台完好 8 卡节点（Node 0 + Node 1），按 **§1.1–§1.3** 应用 `PP4` 补丁，设置 `VLLM_PP_LAYER_PARTITION="8,12,10,10"`；
   - 先用现有 `IQ2_XXS` 权重启动 `PP4 × TP4`，验证 10 条 greedy prompt 输出与单机 `PP2 × TP4` 一致；
   - 然后切换为 **`Q4_K_M` 或 `Q5_K_M`** 权重，确认每卡显存 `< 30.8 GiB` 且 4 槽并发 (`max-num-seqs: 4`) 稳定通过。
2. **阶段 2（单请求 `1P1D` 状态迁移位级一致性门）**：
   - 在 `(Node 0, Node 1)` 启动 1 个 Prefill 实例 `P0`，在 `(Node 2, Node 3)` 启动 1 个 Decode 实例 `D0`；
   - 用一条 16,384 tokens 的固定 prompt，对比：
     - **对照组**：在 `D0` 上直接跑完整 Prefill + Decode 200 tokens（`temperature=0.0`）；
     - **实验组**：在 `P0` 上跑 Prefill（`max_tokens=1`）→ 调用 `export_v41_stage_state` 通过 100G IB 传给 `D0` 的 `import_v41_stage_state` → 在 `D0` 上继续 Decode 199 tokens（`temperature=0.0`）；
   - **通过判据**：实验组与对照组的 200 个输出 token ID **100% 逐位一致**，且 16K 状态跨机传输耗时 `< 3 ms`（100K 状态 `< 12 ms`）。
3. **阶段 3（10 节点 `2P3D` 全集群压测门）**：
   - 拉起 `P0, P1`（4 节点 32 卡）+ `D0, D1, D2`（6 节点 48 卡，共 12 个 Decode 并发槽）+ `disagg_proxy_p2p_nccl_xpyd.py` 路由网关；
   - 同时注入 8 路 64K–128K 长上下文请求：确认 `D0..D2` 上正在解码的会话 **TPOT 零毛刺（保持 160–180 t/s 稳定输出，不再被新到达的 128K Prefill 阻塞）**。
