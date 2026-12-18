# DS1017 优化实施指南：单机 4 槽并发 + Engram 物理锁存与双机 12 卡 (`PP3 × TP4`) 升精度改造

> **面向对象**：`DeepSeek-V4.1-Flash-1017`（DS1017）执行代理  
> **编写日期**：2026-11-27  
> **目标**：
> 1. **优化一（零代码侵入，立即可上）**：在 `gpu19` 上锁死 103 GiB Engram 页缓存消除冷退化，并将 `DS1017` 从 3 并发槽扩容至 **4 并发槽**（`MAX_SLOTS = 4`）；
> 2. **优化二（跨机 100G IB 改造）**：利用 `gpu19`（8 卡）+ `gpu18`（GPUs 0–3，4 卡）凑成 **3 个完整 NVLink TP4 岛（12 卡 `PP3 × TP4`）**，通过 `ibp183s0f0`（100G EDR InfiniBand）互联，将单卡层数从 20 层降至 13–14 层，使 `DS1017` 可从 `IQ2_XXS`（2.06 bpw）升级至 **`Q3_K_M`（3.91 bpw）/ `Q4_K_M`（4.50 bpw）**。

---

## 一、优化一：`gpu19` 单机 Engram 物理内存锁定 + 开启第 4 并发槽

### 1.1 背景与精确算术依据
1. **为什么只差 2.50 MiB 就能开第 4 槽**：
   - `gpu19:/opt/dsv100-engine/run-pp2/state/serve-pp2.log` 实测：`kv-cache-memory-bytes: 268435456`（`256.00 MiB`）分配出 `2,076,870 tokens` 的窗口 KV 池（约 `129.25 B/token`），对 `max-model-len: 524288` 支持 `3.96x` 并发。
   - 4 个 524,288 槽位共需 `2,097,152 tokens`（差 `20,282 tokens ≈ 2.50 MiB`）。
   - 同时 `src-pp2/vllm/models/deepseek_v41/slots.py` 中硬上限 `MAX_SLOTS = 4`（`model.py:1488` `1 <= s.max_num_seqs <= MAX_SLOTS`）**已经支持 4 槽**！
   - 将 `kv-cache-memory-bytes` 从 `268435456`（256 MiB）上调至 **`276824064`（264 MiB，+8 MiB）**，`max-num-seqs` 从 `3` 改为 **`4`**，即可在不触发 OOM 的前提下开启 4 会话并发。
2. **为什么必须用 `mlock` 锁死 103 GiB Engram 表**：
   - `DeepSeek-V4.1-Flash-Engram-IQ4_NL.ms.gguf`（`110,595,290,816 B = 103.0 GiB`）通过 OS page cache 读取。当 4 槽长上下文并发分配 host memfd（Packed-KV 每槽在 PP0 占 ~216 MiB、PP1 占 ~144 MiB）或跑大文件 I/O 时，Linux 内核可能回收 Engram 页面，导致解码从 180 t/s 跌到 12 t/s。
   - `gpu19` 拥有 **376 GiB** 物理内存，常驻锁死 103 GiB 后仍余 >250 GiB RAM。

### 1.2 实施步骤

#### 步骤 1：在 `gpu19` 部署零依赖 Python `mlock` 守护脚本
`gpu19` 未预装 `vmtouch`，直接用 Python `mmap` + ` ctypes.CDLL("libc.so.6").mlock` 编写 `/opt/dsv100-engine/run-pp2/tools/lock_engram.py`：

```python
#!/usr/bin/env python3
"""Lock the 103 GiB Engram GGUF into physical RAM using mlock(2)."""
import ctypes, mmap, os, signal, sys, time

PATH = sys.argv[1] if len(sys.argv) > 1 else "/opt/dsv100-models/gguf/DeepSeek-V4.1-Flash-Engram-IQ4_NL.ms.gguf"
libc = ctypes.CDLL("libc.so.6", use_errno=True)
libc.mlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
libc.mlock.restype = ctypes.c_int

fd = os.open(PATH, os.O_RDONLY)
size = os.fstat(fd).st_size
mm = mmap.mmap(fd, size, mmap.MAP_SHARED, mmap.PROT_READ)
addr = ctypes.addressof(ctypes.c_char.from_buffer(mm))

# Fault in and lock in 1 GiB chunks so progress is visible
CHUNK = 1 << 30
t0 = time.monotonic()
for off in range(0, size, CHUNK):
    n = min(CHUNK, size - off)
    rc = libc.mlock(ctypes.c_void_p(addr + off), ctypes.c_size_t(n))
    if rc != 0:
        err = ctypes.get_errno()
        print(f"mlock failed at offset {off}: errno={err} ({os.strerror(err)})", file=sys.stderr)
        sys.exit(1)
print(f"ENGRAM_LOCKED: {size / (1<<30):.2f} GiB in {time.monotonic() - t0:.1f}s (pid={os.getpid()})", flush=True)
signal.pause()
```

> **注意**：若非 root 用户 `ulimit -l`（max locked memory）受限，先检查 `ulimit -l`；若非 `unlimited`，可在 `/etc/security/limits.d/99-engram.conf` 设 `gpu19 - memlock unlimited`，或使用 `posix_fadvise(fd, 0, size, os.POSIX_FADV_WILLNEED)` + `mmap` 周期性 touch 保活。

#### 步骤 2：修改 `/opt/dsv100-engine/run-pp2/serve-pp2.yaml`（先备份）
```bash
cp -a /opt/dsv100-engine/run-pp2/serve-pp2.yaml /opt/dsv100-engine/run-pp2/serve-pp2.yaml.bak-3slot
```
将以下两行修改为：
```yaml
max-num-seqs: 4
kv-cache-memory-bytes: 276824064
```

#### 步骤 3：重启与四项强门控验收
```bash
# 1. 启动服务并等待就绪
bash /opt/dsv100-engine/run-pp2/start-pp2.sh
~/.local/bin/gpu19-up

# 2. 检查日志确认 KV 池 >= 2,097,152 tokens (> 4.00x) 且 4 槽激活
grep -E 'GPU KV cache size|Maximum concurrency|MULTI_SEQ=1 active' /opt/dsv100-engine/run-pp2/state/serve-pp2.log | tail -10

# 3. 跑 4 会话并发基准测试（带 NONCE 防前缀缓存假阳性）
NONCE=$(date +%s) python3 /tmp/csb_nonce.py 4 30000 50000 70000 90000
```
- **回滚命令**：若 GPU 0 或 GPU 4 在 graph capture 时报 OOM，立即恢复 `cp /opt/dsv100-engine/run-pp2/serve-pp2.yaml.bak-3slot /opt/dsv100-engine/run-pp2/serve-pp2.yaml` 并重启。

---

## 二、优化二：跨机 12 卡 `PP3 × TP4`（`gpu19` 8 卡 + `gpu18` 4 卡，100G IB）升精度方案

### 2.1 硬件与网络拓扑基础
- **3 个完整的 NVLink TP4 岛（共 12× V100-SXM2-32GB = 384 GB 显存）**：
  - **Stage 0（Layers 0–13，14 层）**：`gpu19` Board B（GPUs `0,1,2,3`，同板 NVLink 全互联）
  - **Stage 1（Layers 14–27，14 层）**：`gpu19` Board C（GPUs `4,5,6,7`，同板 NVLink 全互联）
  - **Stage 2（Layers 28–39，12 层 + LM Head + DSpark Drafter）**：`gpu18` Board 1（GPUs `0,1,2,3`，同板 NVLink 全互联，完全避开 `gpu18` 损坏的 GPU 5）
- **跨机链路**：
  - `gpu19` (`ibp183s0f0 = 172.31.0.1`) ↔ `gpu18` (`ibp183s0f0 = 172.31.0.2`) 已连通 **100 Gb/s (4X EDR) Mellanox ConnectX-5 InfiniBand**。
  - 每个推理步在 Stage 1 → Stage 2 之间仅传输一次 4-stream HC 残差 `(hidden, pre)`（`M=1` 时约 `80 KB`），100G RDMA 下跨机延迟 `< 25 µs`。
- **显存与精度收益**：
  - 每张卡负责的层数从 20 层降至 **14 / 14 / 12 层**，单卡专家权重体积立减 **30%–40%**：
    - `IQ2_XXS` (2.06 bpw)：每卡专家从 `17.5 GB` 降至 **`12.2 GB`**；
    - **`Q3_K_M` (3.91 bpw)**：每卡专家约 **`23.2 GB`**（Stage 0/1）和 **`19.9 GB`**（Stage 2），**12 卡可直接全驻留运行 ~4-bit 级别精度**！

---

### 2.2 `src-pp2` 源码必须修改的 3 处硬约束（精确到文件与行号）

> **工作区规范**：在 `/opt/dsv100-engine/src-pp2` 创建独立分支或 worktree（如 `src-pp3`），切勿直接覆盖线上 `src-pp2`。

#### 改动 1：放开 `model.py:1484` 的 `pipeline_parallel_size` 断言并支持 `VLLM_PP_LAYER_PARTITION=14,14,12`
在 `vllm/models/deepseek_v41/model.py`：
1. **第 1484 行**：
   ```python
   # 原代码：
   or p.pipeline_parallel_size not in (1, 2)
   # 改为：
   or p.pipeline_parallel_size not in (1, 2, 3)
   ```
2. **第 899–915 行 `v41_stage_bounds(config)`**：
   `get_pp_indices(40, rank, 3)` 默认按均分或 `VLLM_PP_LAYER_PARTITION=14,14,12` 返回 `(0, 14)`, `(14, 28)`, `(28, 40)`，切分点为 **`split = 14`** 和 **`split = 28`**。

#### 改动 2：解决 `contract.py:59` (`pp_split_problem`) 在 `split = 14` 与 `split = 28` 的两项跨段依赖
先看 `vllm/models/deepseek_v41/contract.py:59-84` 为什么在默认规则下会拦截 `split = 14` 和 `split = 28`：
- 模型常量：
  - `c.kv_source_layer_ids = (2, 8, 14, 20)`
  - `c.index_source_layer_ids = (2, 8, 14, 20, 24, 28, 32, 36)`
  - `c.engram_layer_ids = (1, 14)`
  - `c.compress_ratios = (0, 0) + (2,)*18 + (1,)*20`（即层 `2..19` 为 `ratio=2`，层 `20..39` 为 `ratio=1`）

##### ① 切分点 `split = 14`（Stage 0 `0..13` → Stage 1 `14..27`）
- **好消息**：层 `14` 本身**既是 KV source (`14 in (2,8,14,20)`) 又是 Index source (`14 in (2,8,14,20,24,28,32,36)`)**！所以层 `14..27` 完全不需要读 Stage 0 (`0..13`) 的任何 KV 或 Index 缓存！
- **唯一需要改的**：层 `14` 拥有第 2 个 Engram 表（`engram_layer_ids = (1, 14)`），且层 `14..19` 的 `compress_ratios == 2`（有 `V41C2State`）。原代码假定只有 Stage 0 (`get_pp_group().is_first_rank`) 才初始化 `hash_state`、`engram_io` 和 `StageCommit`（见 `model.py:998, 1029`）。
- **精确改法**：
  1. 在 `model.py` 中定义辅助属性：
     ```python
     self.owns_engram_or_c2 = (
         any(self.start_layer <= l < self.end_layer for l in c.engram_layer_ids)
         or any(c.compress_ratios[l] == 2 for l in range(self.start_layer, self.end_layer))
     )
     ```
  2. 将 `model.py:998` (`self.stage_commit = ...`)、`model.py:1029` (`prepare_postload`)、以及 `model.py:1417` (`restore_prefix` 中 `if self.start_layer != 0: return`) 的判断条件从 `self.start_layer == 0` / `get_pp_group().is_first_rank` 改为 **`self.owns_engram_or_c2`**！这样 Stage 0 (`0..13`) 和 Stage 1 (`14..27`) 各自独立维护并 commit 自己的 Engram hash 与 C2 compressor 状态（两段都在 `gpu19` 本机上，共享同一份 page-cache 锁定的 Engram 文件，零额外物理内存消耗！）。

##### ② 切分点 `split = 28`（Stage 1 `14..27` → Stage 2 `28..39`）
- **好消息**：层 `28` 本身**已经是 Index source (`28 in (2,8,14,20,24,28,32,36)`)**，且层 `28..39` 无 Engram、无 `ratio=2`（全为 `ratio=1`）！
- **唯一需要改的**：全模型最后一个 KV source 是层 **20**（`kv_source_layer_ids = (2, 8, 14, 20)`），因此 Stage 2 上的层 `28..39` 的 `self.source` 都是 `20`（需要读层 20 的 `512` 维 `ratio=1` 压缩 KV latent）。
- **精确改法（在 `_hand_off` 顺带传层 20 的 `512` 维 latent，每 token 仅多传 `1 KB`）**：
  1. 在 Stage 2 (`self.start_layer == 28`) 初始化 `V41PackedKV`（`model.py:948`）时，把源 `20` (`{20: 1}`) 也加入 Stage 2 的 `V41PackedKV` sources，并在 `shared.layers[20]` 注册一个轻量 `V41SourceProxy(ratio=1)`；
  2. 在 Stage 1 (`14..27`) 执行完层 20 的 compressor 得到 `latent_20` (`[M, 512]` FP16，每 token 仅 1,024 字节) 后暂存到 `shared.last_latent_20`；
  3. 在 Stage 1 → Stage 2 的 `_hand_off` (`model.py:1179`) 中，将 `latent_20` 与 `(hidden, pre)` 一起通过 `IntermediateTensors` 发给 Stage 2；Stage 2 在进入层 28 前调用 `insert_c_rows(shared.store, 20, latent_20, positions, valid_tokens, ratio=1)` 写入本地 `V41PackedKV`！
  4. 在 `contract.py:59` 的 `pp_split_problem(config, split)` 中放行 `split in (14, 20, 28)`。

#### 改动 3：跨机 Ray / MP 启动与 NCCL 100G IB 环境变量
在 `gpu19`（Master，`172.31.0.1`）与 `gpu18`（Worker，`172.31.0.2`）上启动 `PP3 × TP4` 时，必须指定以下 NCCL 环境变量以强制跨机走 100G InfiniBand (`mlx5_0:1` / `ibp183s0f0`)，同时保持机内 TP4 走 NVLink Push All-Reduce：
```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export VLLM_PP_LAYER_PARTITION="14,14,12"
export VLLM_HOST_IP="172.31.0.1"          # gpu18 上设为 172.31.0.2
export NCCL_SOCKET_IFNAME="ibp183s0f0"
export GLOO_SOCKET_IFNAME="ibp183s0f0"
export NCCL_IB_DISABLE=0
export NCCL_IB_HCA="mlx5_0:1"
export NCCL_NET_GDR_LEVEL=PIX             # ConnectX-5 与 Board 2 同处 PIX PCIe Switch，开启 GPUDirect RDMA
export NCCL_P2P_LEVEL=NVL                 # 机内 TP4 走 NVLink，跨板/跨机 PP 走 IB/SHM
```

### 2.3 分步验证门控
1. **Gate 1（单机 `VLLM_V41_PP_BOUNDARY_SIM` 位级一致性验证）**：
   - 在改动跨机之前，先在 `gpu19` 上用现有 `IQ2_XXS` 跑 `VLLM_V41_PP_BOUNDARY_SIM=14` 与 `VLLM_V41_PP_BOUNDARY_SIM=28`（参考 `benchmarks/deepseek_v41/tools/pp2_m1.py`），确认切分点 `14` 和 `28` 的窗口 ring 与 anchor cache 行为与 `PP2` 位级一致。
2. **Gate 2（双机 12 卡 `IQ2_XXS` 连通与延迟基线）**：
   - 先不换权重，把 `IQ2_XXS`（128.7 GiB）拷到 `gpu18`，用 `gpu19` (GPUs 0–7) + `gpu18` (GPUs 0–3) 拉起 `PP3 × TP4`；
   - 验证 `/health == 200`、10 条 greedy prompt 输出与 `PP2` 完全一致，且单流解码吞吐保持在 **165–180+ t/s**。
3. **Gate 3（升级 `Q3_K_M` / `Q4_K_M` 权重）**：
   - 替换主模型 GGUF 为 `Q3_K_M`（或 `Q4_K_M`），验证每卡显存峰值 `< 31.0 GiB` 并对比 HumanEval / 代码生成准确率提升。
