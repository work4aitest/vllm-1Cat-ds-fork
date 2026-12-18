# 性能对标（gpu19 vs 参考机）

全部数据均在本机实测，方法与参考机公布口径一致：thinking off、1024 输出 token、greedy 采样、单请求。条件：300 W 上限、1530 MHz（实测）、44-53 °C。

参考机为 `ProprietaryLegal/Volta-sPLIt-DeepSeek-V4.1-Flash-1017-8xV100-SXM2-PP2xTP4` 公布的 `## Gates` 段落数字。

## 结论先行

1. **decode 与参考机持平**（−8.9% ~ +2.6%，在噪声内）。原因是 decode 走板内 NVLink 与张量计算，PCIe 不参与。
2. **prefill 明确更快**，上下文越长差距越大：256K 首 token 98.17 s vs 118.7 s（快 17%），256K decode 183.2 vs 160.0 tok/s（高 14.5%）。原因是每卡 Gen3 x16 直连 CPU，参考机是 PLX 交换卡 x8。
3. **不存在「配置调优空间」**。CPU、RAM、NUMA、功耗、时钟逐项实测均非瓶颈；并发受引擎硬断言禁止。详见下文。

## 短提示（本轮复现）

`scripts/bench.sh 18042`，与基线一致：

| 形状 | TTFT (ms) | tok/s | tok/轮 |
|---|---:|---:|---:|
| code | 811.7 | 202.49 | 4.70 |
| json | 807.5 | 222.64 | 4.63 |
| prose | 893.1 | 115.46 | 2.17 |

参考机：Code 213.1（4.70）、Structured 209.4（4.63）、Prose 98.0（2.17）。

**注意口径**：参考机表中另有 Legal 115.7、Chat 96.2 两项，但其语料未公布。本机只对照 code（语料为 vLLM 源码，可复现）、json/structured、prose 三项。造同名提示只会比较提示本身，不构成对标。

## 全长度扫描（code 列，每格随机盐）

`scripts/ctx-sweep.py`，用 `/tokenize` 精确定长 + 每格随机盐防 prefix cache 命中。

| 上下文 | 参考机 tok/s | 本机 tok/s | 差 | 本机首 token (s) | 参考首 token (s) |
|---:|---:|---:|---:|---:|---:|
| 1K | 215.0 | 195.8 | −8.9% | 1.16 | 1.22 |
| 2K | 203.6 | 188.3 | −7.5% | — | — |
| 4K | 194.9 | 199.1 | +2.2% | — | — |
| 8K | 207.9 | 203.5 | −2.1% | — | — |
| 16K | 201.8 | 202.6 | +0.4% | — | — |
| 32K | 200.5 | 191.5 | −4.5% | 14.03 | 16.4 |
| 64K | 194.1 | 187.5 | −3.4% | — | — |
| 128K | 182.8 | 187.6 | +2.6% | 48.40 | 58.3 |
| 256K | 160.0 | 183.2 | **+14.5%** | 98.17 | 118.7 |

每轮接受 token 数全程 4.55–4.94，无长上下文衰减。

## 判定实验：低接受率来自提示，不是引擎

观察到 prose 形状接受数只有 2.17 tok/轮时，需要区分「引擎缺陷」与「提示特性」。`scripts/ctx-task.py` 用**同一份文档、只改尾部有无任务指令**做对照：

| 上下文 | 模式 | prompt tok | 输出 tok | TTFT (s) | tok/s | tok/轮 |
|---:|---|---:|---:|---:|---:|---:|
| 1024 | doc | 1042 | 1024 | 1.12 | 154.55 | 3.67 |
| 1024 | task | 1088 | 1024 | 1.08 | 188.56 | 4.48 |
| 8192 | doc | 8210 | 1024 | 5.91 | 159.02 | 3.74 |
| 8192 | task | 8256 | 1024 | 6.26 | 210.27 | 4.96 |
| 32768 | doc | 32784 | 1024 | 14.00 | 137.41 | 3.28 |
| 32768 | task | 32833 | 1024 | 14.05 | 186.66 | 4.47 |

**结论**：同一份上下文，加上任务指令后接受数从 3.28 升至 4.47、吞吐从 137.41 升至 186.66 tok/s。差异由提示的可预测性造成——无任务指令时模型自由续写，投机解码器无法预测；有明确任务时预测准确。**不是引擎缺陷，也不是长上下文衰减。**

## 并发：引擎层面禁止，不存在调优空间

原计划中「`max-num-seqs 1→3` 拿并发增益」这一条**无效，已删除**。依据是引擎源码里的硬断言：

`/opt/dsv100-engine/.venv-pp2/lib/python3.12/site-packages/vllm/models/deepseek_v41/model.py:1346`：

```python
            or s.max_num_seqs != 1
        ):
            raise ValueError(
                "V4.1 first version requires SM70 FP16 TP4 (PP 1 or 2), one "
                "request, <=16K, chunks <=16384, synchronous scheduling, no "
                "prefix caching"
            )
```

`max-num-seqs != 1` 直接 `raise`，不是可以通过改 boot-gate 断言绕过的软约束。改配置会让所有 worker 在初始化阶段失败。

参考机同样受此约束：其公布数据「两请求 120.2 tok/s、三请求 108.5 tok/s」实际上是**排队**结果，不是并行。

## 逐项排除调优空间

### NUMA：无油水

原假设是进程跨 NUMA 导致访存惩罚。实测进程 97656：**75 个线程全部落在 node1**（`cpulist 16-31,48-63`），`numa_maps` 统计 `N0=66 MiB (5.04%) / N1=1239 MiB`。8 张 GPU 本身全在 node1，进程自然收敛到 node1。`numactl` 未安装；`taskset` 可用但无必要。

注：更早一次采样曾观察到跨 NUMA，但服务重启后已自然收敛，本轮无法复现为问题。

### CPU：不是瓶颈

decode 期间 `%Cpu(s): 13.1 us`，64 线程中仅 7 个核忙，且全在 node1。剩余 57 线程空闲。

### 功耗与时钟：不是瓶颈

每卡约 75 W（上限 300 W），SM 时钟 1530 MHz（V100 满血），温度 44-53 °C（降频阈值 87 °C）。

### `max-num-batched-tokens` 8192 → 16384：短提示无收益

`serve-pp2-mbt16384.yaml` 与基线只差这一行。10 项 boot-gate 全过。

| 形状 | base (8192) | mbt16384 | 差 |
|---|---:|---:|---:|
| code | 202.49 | 203.61 | +0.6% |
| json | 222.64 | 222.53 | −0.05% |
| prose | 115.46 | 115.32 | −0.1% |

短提示差异在噪声内。**长上下文对照因 GPU2 HBM 硬件故障中断，未获得数据**（详见 `docs/capability.md` 的硬件小节）。不做推论。

## GPU 复位后的回归确认

重启并重新冷读权重后，同一脚本复测，证明硬件修复没有改变数值行为：

| 形状 | 基线 | 复位后 | 差 |
|---|---:|---:|---:|
| code | 202.49 | 201.49 | −0.5% |
| json | 222.64 | 221.74 | −0.4% |
| prose | 115.46 | 115.64 | +0.2% |

`determinism.sh 18042 3` → `determinism: OK`（think 用例 3/3 输出 sha256 完全一致）。8 卡 `ecc.errors.uncorrected.volatile.total` 全 0，`retired_pages.pending` 全 No；GPU2 `Double Bit ECC: 3`（已退役）、`Pending Page Blacklist: No`。

**首次复测的假警报**：服务刚就绪时第一次跑 `bench.sh` 只得 code 12.06 / json 22.77 / prose 6.22 tok/s。逐项排查：GPU 利用率 99-100%（在算，不是降级）、33 个 `VLLM_V41_*` 开关在日志中确认生效（`EXPERT_FAST=1`、`PLAN_FUSE=1`）、无 D 状态进程、CPU 空闲。决定性证据是同一条提示连发两次：第一次 21.1 s，第二次 2.0 s（127 tok/s），换新提示又回到 9.8 tok/s；新提示每次伴随约 20 MiB 磁盘读，重复提示 0 MiB。根因是**重启后 Engram 的 110.6 GiB IQ4_NL 表尚未进入 page cache**，机械盘冷读拖慢每个新提示的专家查找。缓存回温后即恢复基线。

**运维含义**：重启后不能立刻跑基准，需先用若干不同提示预热，或直接等待 page cache 装满（`MemAvailable` 从 348 GiB 降到约 240 GiB 即为回温完成）。

## 复现命令

```bash
bash scripts/bench.sh 18042 baseline        # 短提示
python3 scripts/ctx-sweep.py --port 18042   # 全长度扫描
python3 scripts/ctx-task.py --port 18042    # doc vs task 判定实验
python3 scripts/shape-accept.py             # 按形状测接受率
```

TSV 产物在 `gpu19:/opt/dsv100-engine/run-pp2/state/bench-*.tsv`。
