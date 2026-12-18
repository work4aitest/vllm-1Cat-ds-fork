# Volta-Max-uPLIft 方案评估

## 结论

**不建议提上日程。**

单一确凿理由不足以否决一个方案，但下列四条叠加后没有留下可行空间：

1. 单请求 decode 全面落后 12–22%，且上下文越长差距越大。
2. 权重包 556 GB，本机 1.7 TB 盘剩余 1.3 TB，仅为刚好够；而下载与校验的工程量按天计。
3. 质量未确立。其 README 第 180、473 行明确写 `quality not established`，native-slots1 未跑 closeness 测试。
4. tier map 依赖**私有**路由统计（README 第 21-22 行）。包里带最终结果，但无法自行重新规划。

## 方案机制

仓库：`ProprietaryLegal/Volta-Max-uPLIft-FP4-DeepSeek-V4.1-Flash-1017-NVFP4-8xV100-SXM2-PP2xTP4`（21 stars，public，MIT）。
权重包：`...-hot_iq-8xV100-SXM2-PP2xTP4`，546 GiB ≈ 556 GB。

核心做法：15,360 个 routed expert 中挑 5,936 个（两槽默认）提升到 NVFP4 精确值，其余 9,424 个保留 IQ2 记录。

NVFP4 在这套 V100 上走 `sm70_skinny` QPN 内核与 `dnv2003/v100-skinny` 路径。**Volta 没有 FP8/BF16 tensor core，NVFP4 只能软件反量化**，这决定了它不可能在算力上占优。

## 速度（第四版 close-out，条件 E：300 W、1530 MHz，与本机条件一致）

| 项目 | 本机 | uPLIft | 差 |
|---|---:|---:|---:|
| code 1K (tok/s) | 195.8 | 172.0 | −12% |
| code 32K (tok/s) | 191.5 | 162.6 | −15% |
| code 256K (tok/s) | 183.2 | 142.7 | **−22%** |
| 256K 首 token (s) | 98.2 | 86.7 | uPLIft 更快 |
| 两请求 (tok/s) | — | 158.7（1.33×） | — |
| 三请求 (tok/s) | — | 176.2（1.48×） | — |

唯一占优的是 prefill：uPLIft 的 `prefill-rb4` 内核达 2,876–3,132 tok/s，本机 2,671 tok/s，因此 256K 首 token 86.7 s vs 98.2 s。

**并发优势不可移植**：本机构建在 `model.py:1346` 硬断言 `max-num-seqs == 1`，两/三请求只能排队。1.33×/1.48× 需要另一个引擎构建，不是改配置能拿到的。

## 质量

uPLIft 自跑 513 题 MMLU 得 83.6%，NVFP4 参考 83.8%，KL 0.0794 nats，同下一 token 一致率 95.1%。

但 README 第 180、473 行写 `quality not established`：`native-slots1` 配置未跑 closeness 测试。也就是说**官方只对两槽默认配置给了质量结论，而那正是比本机慢的原因**。

本机同题得分 84.60% ±1.59（详见 `docs/capability.md`），三方在统计误差内不可区分。换言之：uPLIft 花 556 GB 与 12–22% 速度，换不到可测的质量提升。

## 私有依赖

tier map 由私有路由统计生成（README 第 21-22 行）。包内附带生成结果，但没有生成它的统计与工具，**无法针对自己的流量分布重新规划**。这意味着这套权重是固定制品，不能作为可维护的部署基础。

## 两个可独立借鉴的部件

不必为它们付出 556 GB：

**1. `prefill-rb4` 内核**（prefill 更快，不需要完整权重包）

本机 prefill 2,671 tok/s，uPLIft 2,876–3,132 tok/s。差距在 8–17%，只影响首 token。可评估是否能把该内核移植进本机构建；不移植也不影响 decode 吞吐。

**2. follow-up 快照（prefix caching）——本机已具备且更强**

uPLIft 宣称的独占优势是追问时首 token 从 30.99 s 降到 0.690 s（100,340 token 上下文）。**本机实测已具备同等能力，且覆盖更长上下文**（`scripts/prefix-hit.py`）：

```
prompt 46,773 tok:  cold TTFT 16.438 s → warm 1.204 s   (13.7×)
prompt 148,199 tok: cold TTFT 51.661 s → warm 2.091 s   (24.7×)
```

profile 中 `enable-prefix-caching: true` 且 `VLLM_V41_SESSION_PREFIX=1`，实测生效。148K 上下文 24.7× 加速，优于 uPLIft 的 30.99→0.690（约 45×，但上下文仅 100K）。

因此 uPLIft 宣称的实质独占优势归零。

## 决策

| 维度 | 判断 |
|---|---|
| 单请求 decode | 落后，且随上下文恶化（−22% @256K） |
| prefill | 略优，但只影响首 token |
| 并发 | 本机构建禁止，优势不可移植 |
| 质量 | 未确立；已确立的部分与本机无统计差异 |
| 可维护性 | tier map 依赖私有数据，不可重规划 |
| 成本 | 556 GB 下载 + 校验，盘仅剩 1.3 TB |

**维持现有 Volta sPLIt 部署。** 若后续需要压 prefill 延迟，单独评估 `prefill-rb4` 内核移植，不引入整个权重包。
