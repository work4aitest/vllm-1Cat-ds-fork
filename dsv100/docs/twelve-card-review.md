# 12 卡方案研读（PP3×TP4，单机 12 GPU）

研读于 2026-11-24。仓库：
`ProprietaryLegal/Volta-12X-AmPLIfy-DeepSeek-V4.1-Flash-1017-NVFP4-12xV100-SXM2-PP3xTP4`

## 一句话结论

**它是文档 + 工具包，不是可部署产物。** 而且它**明确拒绝 4 段流水线**，
所以不能当成本机 16 卡 PP4×TP4 的路线图。

## 它是什么

- 单台 **12 GPU** 主机，PP3×TP4
- 层切分：0-13 / 14-27 / 28-39，`VLLM_PP_LAYER_PARTITION=14,14,12`
- 12 卡不是奢侈，是**必需品**：全部 15,360 个路由专家在 NVFP4 热态需
  **278.9 GiB**（`docs/ARCHITECTURE.md:54-55`），而 12 卡只有 381 GiB、
  8 卡只有 254 GiB —— **8 卡装不下**

## 可核对的数字

| 项 | 值 | 出处 |
|---|---|---|
| 每卡专家记录（按 stage） | 24.40 / 24.40 / 20.92 GiB | `ARCHITECTURE.md` §7 |
| 每卡上限 | `VLLM_V41_CARD_LIMIT_MIB=31998` | 同上 |
| 实测峰值 | 30,832 MiB（b4a/b3a） | 同上 |
| KV 池 | 1,389,057 tokens | `measurements.md:223` |
| 第 4 槽成本 | 约 345 MiB（最满卡） | 同上 |
| 单流代码解码 | 153–184 tok/s | — |
| 冷 prefill | 约 4.5k tok/s | — |
| 128K TTFT | 冷 28.07 s / 缓存命中 0.43 s | — |
| 3 流合计 | 344–444 tok/s | — |

## 为什么它不延伸到 16 卡

`StagePlan` **只接受三种**：

1. 单段
2. 两段，在层 20 切
3. 三段，在层 14 和 28 切

「其余组合都带理由拒绝」（`ARCHITECTURE.md:90-94`）。

**16 卡 / 4 段在该设计里被明确拒绝。** 唯一的 PP4×TP4 是上游 1Cat-vLLM
PR #1482 —— 四个节点、InfiniBand、**另一个调度器**：

> 「它的 79 个开关名字里，我们一个都没有」（`UPSTREAM-REVIEW-20261117.md:31-32`）

该仓库作者从未构建过它。

## 无法从仓库复现

- 安装需要**未发布**的引擎树，commit `f20d155`
- NVFP4 专家包来自**私有 pack maker**（「not in this repository」）
- `apply.sh` 是 sha256 门禁的文件复制：「No pip, no build, no restart」
- `NOT-YET-PUBLISHED.md` 明确扣留：window driver 与 chains、启动器
  `run/swap_arm12.sh`、bench/prefix 工具、C7 重切工具、kit PP3KIT9P

**端到端复现不可能。**

## 未说明的关键信息

- 磁盘下限：已点名约 381.9 GiB（专家 278.9 + Engram 103.0），其余未列
- **host RAM 需求全文未提**：「The host CPU, host memory and the driver and
  CUDA versions are not in this build's sources」（`README.md:510-511`）

## 对本机有价值的三点

1. **独立佐证 D36（TP8/PP1 不划算）**：他们在 2026-11-17 关闭 TP8/PP1，
   理由是窗口 d9 没有更快（`KERNEL-AND-OPTIMIZATION-PLAN.md:195-196`）。
   与本机 D36（建模 24.65 ms/轮 vs 22.0 ms 门槛）结论一致，
   且**两条独立路径得出同一结论**，可信度提高。

2. **12 卡 vs 8 卡的门槛是专家总量**：278.9 GiB 热态专家 vs 8 卡 254 GiB，
   这是「为什么必须 12 卡」的硬理由。本机当前 IQ2_XXS 下专家总量远低于此，
   所以 8 卡够用；但**若要提精度，8 卡会先撞这堵墙**。

3. **NVFP4 是另一条量化路线**：本机用 GGUF IQ2_XXS（1.87 bpw 平均），
   他们用 NVFP4（约 4 bpw）。同样是 V100/SM70，他们走了 Q4 级别的精度。
   这反过来说明：**本机提精度的路径是存在的**，只是受 PP∈{1,2} 和每卡容量限制。

## 不要做的事

- 不要把 PP4×TP4 说成「12 卡作者的下一步」—— 作者明确拒绝 4 段
- 不要试图从该仓库复现 —— 关键的 pack maker 和启动器未发布
- 不要把它的 12 卡当作本机 16 卡的目标形态 —— 数量接近，约束完全不同
