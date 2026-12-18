# 三会话并发（T07，2026-11-24 上线）

`max-num-seqs: 3` + `VLLM_V41_MULTI_SEQ=1`，跑在 V1 model runner 上。

## 结论先行

| 项目 | 数值 |
|---|---|
| 单请求代价 | **−9.7%**（201.7/221.5/115.3 → 183.1/201.4/104.0，代码/JSON/散文） |
| 三会话并发收益 | 热 TTFT **57.6× / 74.3× / 74.8×**（54.0K / 90.9K / 137.1K，真冷基线） |
| 三会话一轮墙钟 | 4.18–4.48 s（三个 24-token 输出） |
| 槽位上限 | 3（KV 预算算术决定，非随意） |

## 为什么必须关 MRV2

两个实现互斥，引擎拒绝启动：

```
ValueError: VLLM_V41_MULTI_SEQ=1 does not support: the V2 model runner
```

`rec.env:37` 的 `VLLM_USE_V2_MODEL_RUNNER=0` 不是性能开关，是**功能前置条件**。
9.7% 就是 V1 runner 的代价，槽位表本身在噪声内免费。

## 为什么是 3 而不是 4

引擎启动日志自己给了答案：

```
GPU KV cache size: 2,076,870 tokens
Maximum concurrency for 524,288 tokens per request: 3.96x
```

| 槽数 | 需求 token | 池内余额 |
|---|---|---|
| 1 | 524,288 | +1,552,582 |
| 2 | 1,048,576 | +1,028,294 |
| 3 | 1,572,864 | **+504,006** |
| 4 | 2,097,152 | **−20,282** |

按 129.25 字节/token（256 MiB ÷ 2,076,870）折算：3 槽需 193.88 MiB，4 槽需 **258.50 MiB**，
配置给的是 256.00 MiB —— **只差 2.50 MiB**。

所以：
- 3 不是任意选的，是 KV 预算的下取整
- 4 也不是被引擎挡的（`MAX_SLOTS = 4` 允许），是差 3 MiB 预算
- 抬 `kv-cache-memory-bytes` 到约 262 MiB 应该能开第 4 槽，但每槽还多吃 host 内存
  （PP0 约 216 MiB + PP1 约 144 MiB）和一套 CUDA graph，需实测确认

**诚实标注**：3 最初是**照抄** `repo/docs/levers.md:204` 的三个聊天做出来的，
上面这套算术是事后补的。事后算术确认它确实是上界，但决策顺序是先选后验。

## 测量方法：不要用错工具

`session_bench.py` 是**串行轮转**，一次只有一个会话存活，`begin_step` 走不到槽位表
（请求一结束就 `forget`）。用它量并发会得到「只值 1.1–1.2×」的错误结论 ——
上一轮就是这么误判的。

必须用 `concurrent_session_bench.py`：

```bash
NONCE=$(date +%s) python3 /tmp/csb_nonce.py 3 54000 90900 137100
```

三个会话**同时**打开，各自冷启动一次，然后各自回访。

冷启动前 4–5 轮会读出 120/160/58 → 165/190/91 → 176/197/92 → 182/201/104，
收敛后才可比。**少于 3 轮的数字不要引用。**

### 第二个陷阱：并发下的「冷 TTFT」包含排队

一次 2 轮、20K/30K/40K 的快速复测暴露了这点：

```
round1 s20k  ttft=  4807.6 ms     round2 warm= 2779.3 ms   -> 1.7x
round1 s30k  ttft=  1038.2 ms     round2 warm= 1296.2 ms   -> 0.8x  ← 明显错误
round1 s40k  ttft= 18233.5 ms     round2 warm= 2047.2 ms   -> 8.9x
```

30K 的「冷」TTFT 比 20K 还低，倍率算成 0.8×。原因不是缓存，是**调度顺序**：
三个请求同时提交，而槽位表设计是「每步推进一个请求」，所以先被调度的会话
先出首 token，后两个的「冷 TTFT」里含了排在别人 prefill 后面的等待。

**后果**：上下文越短，排队占比越大，冷值越小，倍率被髙估或低估都可能。
上面引用 44.7×/89.0×/58.0× 的那组测的是 **54K/90.9K/137.1K**，
prefill 本身足够长，排队的影响被稀释；且跑的是 3 轮。

所以引用并发倍率时必须同时给出：上下文长度、轮数、以及是「同轮并发提交」
还是「逐个冷启动后再并发回访」。三者的倍率不可直接互比。
### 第二个陷阱：前缀缓存跨进程存活，确定性语料量不到冷值

这比第一个陷阱隐蔽得多。`concurrent_session_bench.py` 的 `filler(size, salt)`
是**确定性**的：同样的 `salt` 和 `size` 永远生成同一段文本。而
`enable-prefix-caching: true` 的 KV 在请求结束后**不释放**，直到被容量淘汰。

同一命令连跑两次，第二次的「round 1 冷」：

```
第一次 round2 s20k = 2779.3 ms
第二次 round1 s20k =  959.7 ms   ← 比上一遍的热值还快
第二次 round1 s30k = 2499.5 ms
```

**整个第二轮运行都命中了第一轮留下的缓存**，「冷」列归零。
早期的 `round1 s30k = 1038.2 ms`、倍率 `0.8×` 就是这么来的 ——
不是调度排队（排队只会更慢，不可能让 30K 比 20K 还快），而是缓存。

**正确做法**：每次量冷基线必须换语料。脚本已加 `NONCE` 环境变量：

```bash
NONCE=$(date +%s) python3 /tmp/csb_nonce.py 3 54000 90900 137100
```

`NONCE` 进入 filler 的 `tolerance` 字段，生成全新文本，确保冷基线真的是冷的。

### 真冷基线与修正后的倍率

用 `NONCE` 重测 54K / 90.9K / 137.1K，三轮：

| 会话 | 真冷 TTFT | 热 TTFT（round2/3） | 倍率 |
|---|---|---|---|
| 54.0K | 138.6 s | 2.50 / 2.41 s | **57.6×** |
| 90.9K | 236.9 s | 3.30 / 3.19 s | **74.3×** |
| 137.1K | 296.5 s | 4.12 / 3.97 s | **74.8×** |

对比早期表格的 113.4 / 162.2 / 194.0 s —— **早期「冷」值偏快**，
因为那些数字也部分命中了更早运行留下的缓存。真冷值高 22–53%。
热 TTFT 和一轮墙钟（4.18–4.48 s）与早期一致，**这部分是可复现的**。

**所以引用并发倍率时必须同时给出**：上下文长度、轮数、语料是否带 nonce、
以及是「同轮并发提交」还是「逐个冷启动后再并发回访」。四者缺一不可比。

## 当时的崩溃与修复

`gpu_model_runner.py:5299` 断言 `num_scheduled_tokens[req_idx] >= draft_len + 1`。
长提示分块 prefill，最后一块落地后 `num_tokens == num_computed_tokens`，
即「有 base row 可校验、但无在途 token」。旧的 `can_run` 比较 `num_tokens_with_spec`
（含 5 个 draft），于是 `10384 == 10384` 被算成 `5 > 0`，放行了一个只调度 draft 行的步。

修复：`can_run` 只数 `num_tokens`。且在 `num_scheduled_spec_tokens > 0` 分支内断言
base row 已落地 —— **不能**改成「静默丢弃 draft」，那会让
`_calc_spec_decode_metadata` 读到上一个请求的 hidden states。
`request.spec_token_ids = []` 必须留在分支外，否则请求无限重试。

## 运维

```bash
# 验收（四项全过才算真上了并发路径）
curl -s -o /dev/null -w '%{http_code}\n' 127.0.0.1:18042/health          # 200
grep -c 'MULTI_SEQ=1 active' run-pp2/state/serve-pp2.log                  # 3
grep -cE 'Traceback|AssertionError' run-pp2/state/serve-pp2.log           # 0
python3 /tmp/concurrent_session_bench.py 3 20000 30000 40000

# 回滚（两个文件必须同时还原，只还原一个会起不来）
bash run-pp2/rollback-t07.sh --check    # 只读
bash run-pp2/rollback-t07.sh            # 还原 + 重启 + 轮询 450 s
```

## 长上下文实测（同一构建）

单请求 118K / 238K / 472K（TTFT 156 / 131 / 162 s）；三个并发 118–121K
在同一个 156 s 窗口内 3/3 完成。无错误、无 Xid、ECC uncorrected 0。

## 遗留

- 六个 `test_gpu_model_runner.py` 失败是**既有问题**：把两处源码修复 stash 掉、
  重新同步 site-packages 后仍然 `2 failed, 41 deselected`。测试用
  `GPUModelRunner.__new__`（`test_gpu_model_runner.py:298,326`）绕过 `__init__`，
  没设 `_runtime_trace`，而 `gpu_model_runner.py:9374` 会读它。

---

## 双机 16 卡 `PP4×TP4` 原生 Batch 多并发实测（2026-11-28 上线，`gpu19 + gpu18`）

在 `gpu19`（Node 0，PP0 层 0–7 + PP1 层 8–19）与 `gpu18`（Node 1，PP2 层 20–31 + PP3 层 32–39 + LM Head + DSpark 5-token drafter）共 16 张 V100-SXM2-32GB 上，通过 100G InfiniBand（`ibp183s0f0`，`172.31.0.1` ↔ `172.31.0.2`）运行官方原版混合精度 Safetensors（`VLLM_V41_NATIVE=1`），开启原生多请求 Batch Decode、微批流水线与多模态视觉：

- **核心开关**：`VLLM_V41_NATIVE=1 VLLM_PP_LAYER_PARTITION=8,12,12,8 VLLM_V41_BATCH=1 VLLM_V41_WINDOW_RING=0 VLLM_V41_PP_MICRO=1 VLLM_V41_VISION=1 VLLM_V41_INDEX_SHARD=1 VLLM_V41_SESSION_PREFIX=1`
- **CUDA Graph**：`cudagraph_mode: FULL_DECODE_ONLY`，`cudagraph_capture_sizes: [6, 12, 18, 24, 30, 36, 42, 48]`（覆盖 1–8 并发请求 × 每步 6 tokens 投机验证）
- **PP0 HBM2 隔离带修正**：因开启 `VLLM_V41_BATCH=1`（256 槽位状态缓冲）与 `VLLM_V41_VISION=1`（PP0 加载 `V41VisionTower`）在模型构造前段额外占用约 `1.73 GiB`，将 `model.py` 中 PP0 的 5 GiB HBM2 隔离带从 `i == 5` 前移至 `i == 4`，实测隔离区间保持 `free 23.73 -> 18.73 GiB (used 8.01 -> 13.01 GiB)`，精确包络 `gpu19` GPU 2 的历史坏页物理地址 `0x5c1000000..0x5c1ffffff`（`free ≈ 23.02 GiB`）。全套压测后 16 卡 `ecc.errors.uncorrected.volatile.total = 0`。
- **Engram 页缓存驻留**：权重入显存后对 `model-*.safetensors` 执行 `POSIX_FADV_DONTNEED`，并将 `engram-01.rows`（95 GiB）与 `engram-14.rows`（95 GiB）共 190 GiB 预热常驻 `gpu19` 系统页缓存（`buff/cache = 224 GiB`，`free = 124 GiB`）。

### 1. 单流四题基准（`bench_client.py`，512 tokens，`temperature=0`，`thinking=false`）

| 题型 | TTFT (s) | 生成 tokens | 投机轮数 (rounds) | 每轮耗时 (ms/round) | 接受长度 (tok/round) | 单流解码速度 (tok/s) |
|---|---:|---:|---:|---:|---:|---:|
| Python 线程安全 LRU 缓存 | 0.471 | 512 | 117 | 21.57 | 4.376 | **202.52** |
| B+ Tree 插入与节点分裂 | 0.169 | 512 | 153 | 20.53 | 3.346 | **162.70** |
| 长江三峡地理历史散文 | 0.177 | 470 | 221 | 19.73 | 2.127 | **107.57** |
| SQL & Pandas 月度营收计算 | 0.180 | 512 | 104 | 20.76 | 4.923 | **236.73** |
| **四题平均 (MEAN)** | **0.249** | — | — | **20.65** | **3.693** | **177.38** |

### 2. 多并发扩展基准（`conc_bench.py --n 1,2,4,8,16,32 --tokens 256`）

| 并发数 $N$ | 每轮耗时 min..max (mean ms) | 单请求均速 (tok/s) | **聚合解码吞吐 (tok/s)** | 平均接受长度 (tok/round) | TTFT 范围 (s) | 总墙钟 (s) |
|---:|---:|---:|---:|---:|---:|---:|
| **1** | 20.3..20.5 (20.4) | **177.1–180.3** | **205.0–206.3** | 4.18 | 0.18..0.20 | 1.4 |
| **2** | 25.8..28.7 (26.8) | **116.2–120.2** | **229.6–239.1** | 3.42–3.49 | 0.17..0.32 | 2.3–2.4 |
| **4** | 28.3..36.8 (32.2) | **92.1–94.1** | **301.2–305.3** | 3.25–3.29 | 0.17..0.49 | 3.5–3.6 |
| **8** | 36.4..44.8 (39.4) | **70.3–72.0** | **454.4–462.9** | 3.13–3.15 | 0.18..0.68 | 4.6–4.7 |
| **16** | 32.2..55.0 (45.7) | **48.9** | **458.2** | 3.27 | 0.20..6.13 | 9.1 |
| **32** | 32.1..54.8 (49.0) | **32.2** | **461.9** | 3.26 | 0.21..15.10 | 17.9 |

**对比单机 PP2 GGUF 的 `VLLM_V41_MULTI_SEQ=1`（3 并发聚合 79.4 tok/s）**：
- 双机 `PP4×TP4` 在 `VLLM_V41_BATCH=1` + `VLLM_V41_PP_MICRO=1` 下将 4 个 PP 阶段填满微批流水线，$N=8$ 时聚合吞吐达 **454.4–462.9 tok/s**（较单流提升 **2.26×**，较单机 PP2 3 并发提升 **5.83×**），同时单路仍维持 **70.3–72.0 tok/s**。
- **页缓存回温对比**：若不释放 `model-*.safetensors` 页缓存、导致 `engram-01/14.rows` 从磁盘冷读，则 $N=1$ 跌至 `12.9 tok/s`（302.8 ms/round）、$N=8$ 仅 `80.7 tok/s`；预热 190 GiB `.rows` 入 RAM 后恢复至单流 `180.3 tok/s`、8 并发 `462.9 tok/s`。
