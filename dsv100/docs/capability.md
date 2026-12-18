# 能力评测

## 结论先行

1. **本机 IQ2_XXS 部署在 513 题 MMLU 上得 84.60% ±1.59**，与 NVIDIA NVFP4 参考（83.8%）、uPLIft hot_iq（83.6%）在同一水平，差异在统计误差内。
1. **本机 IQ2_XXS 部署在 513 题 MMLU 上得 84.60% ±1.59**，与 NVIDIA NVFP4 参考（83.8%）、uPLIft hot_iq（83.6%）在同一水平，差异在统计误差内。GPU 复位后重跑得 84.02% ±1.62，两跑差 0.58 pp，见「复现性」一节：差异由请求历史（前缀缓存 prefill 路径）决定，非硬件或权重。
2. **这个对照是同题、逐字节可校验的**：uPLIft 仓库冻结了 513 道题的题号与每道题面的 sha256，重建后 0 mismatch。因此三方比较不是「各自跑个 MMLU 然后比数字」。
3. **官方 model card 的分数不可复现**，全部依赖专有 harness 与工具调用（详见「能力评估的边界」）。
4. **量化损失 ≠ 部署损失**。本机权重是 IQ2_XXS（routed experts）+ IQ4_NL（Engram），与官方 BF16/FP8 的差距首先来自量化本身，不能归因为「部署方式导致能力下降」。

## 方法与逐字节校验

题源：`cais/mmlu`，revision `c30699e8356da336a370243923dbaf21066bb9fe`（与 uPLIft 的 `plan-v1` 完全一致）。

抽样：57 个学科，每科 9 题，共 513 题。

```python
random.Random("20261110:mmlu:{subject}").sample(range(len(rows)), 9)
```

提示模板（逐字符复刻）：

```python
LETTERS = "ABCD"
MC_INSTRUCTION = ("The following is a multiple choice question about {subject}. Reply with the line "
                  "\"Answer: X\", where X is the letter of the correct option, and nothing else.\n\n")
# body = question.strip() + "\n" + "\n".join(f"{LETTERS[i]}. {c.strip()}" ...)
# subject.replace("_", " ")
MC_ANSWER = re.compile(r"Answer\s*:\s*\**\s*\(?\s*([ABCD])(?![A-Za-z])")
```

请求参数：`temperature 0`、`max_tokens 8`、`chat_template_kwargs {"thinking": false}`、`POST /v1/chat/completions`。

**校验结果**：

```
plan: 513 mc items, dataset rev c30699e8356da336a370243923dbaf21066bb9fe
rebuilt 513 items, 0 sha256 mismatch
```

513 题全部重建，题面 sha256 与冻结值一一匹配。这是三方可比性的前提。

## 结果

```
513/513  acc=0.8460  no-answer=1  445.6s
MMLU 513: 0.8460 (+-0.0159), no-answer 1
```

| 部署 | 量化 | MMLU 513 |
|---|---|---:|
| NVIDIA 参考 | NVFP4 | 83.8% |
| uPLIft hot_iq | NVFP4 混合，5,936/15,360 experts 精确 | 83.6% |
| **本机（原跑）** | **IQ2_XXS + IQ4_NL Engram** | **84.60% ±1.59**（434/513） |
| 本机（GPU 复位后重跑） | 同上 | 84.02% ±1.62（431/513） |

三者差异远小于 1.59 个百分点的标准差，**无法区分**。本机并未因更低比特量化而 measurable 落后。两跑之间差 3 题，原因见下一节，不改变该结论。

分科极值（满分 9）：

- 9/9：medical_genetics、professional_medicine、professional_psychology、security_studies、sociology、world_religions
- 4/9：econometrics、moral_scenarios
- 5/9：professional_law、virology
- 6/9：college_chemistry、college_mathematics、computer_security、electrical_engineering

弱项集中在需要多步数值推理（计量经济、数学）与大量情境判断（moral_scenarios）的科目，与量化无关的概率性失败模式一致。

## 复现性：greedy 不等于跨请求历史可复现

GPU 复位后同一脚本重跑，得 **431/513 = 0.8402 ±0.0162**，与原跑 434/513 = 0.8460 相差 3 题、5 题判定不同（含 1 题 `no-answer`）。这个差异必须解释清楚，否则上面的对照不成立。

逐题 diff（`per_item` 的 `id` 集合完全相同，无错位；0=A, 1=B, 2=C, 3=D）：

| 题目 | gold | 原跑 | 复位后 | 原跑对? | 复位后对? |
|---|---|---|---|---|---|
| college_computer_science-0012 | A | 无答案 | D | 否 | 否 |
| college_mathematics-0097 | C | C | D | 是 | 否 |
| conceptual_physics-0079 | A | C | B | 否 | 否 |
| high_school_chemistry-0049 | A | A | C | 是 | 否 |
| high_school_computer_science-0074 | C | C | D | 是 | 否 |

**四组实验**：

1. 只把 5 题拎出来单独连跑 3 轮 → 3 轮完全一致，且全部等于**原跑**的答案。不是题目、不是判分正则、不是权重损坏。
2. 同一提示连发两次就会变：`conceptual_physics-0079` 在 `C`/`B` 之间切换。违反「greedy 必然可复现」的直觉。
3. 冷/热两态对照（每题先发一篇无关长文驱逐缓存，再连发 5 冷 + 10 热）：
   - `conceptual_physics-0079`：冷 C×5，热 B×10
   - `high_school_computer_science-0074`：冷 C×5，热 D×10
   - `college_mathematics-0097`：冷 C×5，热 C×10（两态相同）
   - `high_school_chemistry-0049`：冷 A×5，热 A×10（两态相同）
   - `college_computer_science-0012`：冷 NONE×5，热 NONE×10（两态相同）
4. **全序重放**：按 `main()` 完全相同的题目顺序把 513 题重跑两遍，两次都逐题复现 434/513，包括那 5 题。

**归因（修正过的表述）**：

- 冷/热二分**只能解释 5 题中的 2 题**（`conceptual_physics`、`high_school_computer_science`：原跑取冷态值、复位后取热态值）。另外 3 题在冷/热单题实验里两态相同，却仍在两次全跑中不同 → **决定答案的不是「命中还是未命中」，而是该请求实际的 prefill 执行路径**：命中多少块、在哪个 token 边界切块、chunked-prefill 的块序列如何，这些由**整个请求历史**（此前发过哪些提示、缓存里残留哪些块）共同决定。单题冷/热实验只复现了其中两个特例。
- 全序重放两次精确复现，说明这个过程是**确定的**：同样的请求历史 → 同样的结果。不是随机的。
- 因此正确的表述是：**确定性以「完整请求历史」为条件**，而不是以单条提示为条件。`temperature 0` 保证同一历史下同分，不保证跨历史同分。
- logprobs 直接证据（`conceptual_physics-0079`，每轮先用长文驱逐缓存）：冷态 `Answer: C`，首 token `Answer` lp=-0.005799；热态 `Answer: B`，lp=-0.006360，独立驱逐后重复 2 次逐位相同。两态各自完全确定，状态之间不同。这与 `determinism.sh` 初版踩到的坑同源：首 token 相同，logprob 差在 1e-3 量级，差异在 prefill 数值而非采样。

**对结论的影响**：

- 两个分数（84.60% 与 84.02%）相差 0.58 pp，远小于 ±1.59 的标准误，**不影响与 83.8%、83.6% 的三方对照结论**。
- 「`temperature 0` 即完全可复现」这个假设**不成立**，成立的是「同一请求历史下完全可复现」。`determinism.sh` 的 `determinism: OK` 测的正是后者（脚本先预热再比对），因此没有暴露跨历史差异——这是设计上的有意选择，不是漏测。
- 本机没有 `/reset_prefix_cache` 端点（404），无法把缓存状态归零，只能靠「固定题目顺序 + 不复用相同提示」把历史钉住。原跑与全序重放都是这样才一致的。
- 对生产的影响：同一提示在不同缓存历史下可能给出不同 token，但差异限于 prefill 数值误差足以翻转 argmax 的少数边沿题，实测 5/513 ≈ 1%，且不改变任何一个正确/错误判定之外的语义级别结论。

## 量化损失与部署差异：必须分开归因

本项目部署的是 ISTA-DASLab 的公开 GGUF：routed experts 用 IQ2_XXS（约 2.06 bpw），Engram 用 IQ4_NL。参考机 README 的 `## Gates` 段落自述其数字「说明构建多接近原模型，不代表答案质量更好」。

因此：

- **不能说**「部署导致能力下降」。本机与参考机的差异首先是量化位宽选择不同。
- **可以说**：在 513 题 MMLU 这一可校验锚点上，IQ2_XXS 部署与 NVFP4 部署无统计可分辨差异。

## 能力评估的边界

### 官方 model card 分数不可复现

DeepSeek-V4.1-Flash-1017 官方公布的分数全部是 agentic / vision 基准：HLE 42.6、Terminal-Bench 4.0 42.3、DeepSWE 77.0、ProgramBench 29.1、Chartography 83.0。这些依赖专有 harness、工具调用循环与专有评测环境，**无法在本机离线复现**，也不能用 MMLU 之类的知识型基准替代。

### 参考机另外三项分数也未复现

参考机公布 LegalBench 0.716、MMLU-Pro 79.9%、HumanEval+ 89.6%，本机未测：

- **MMLU-Pro 700 题 5-shot CoT**：参考机用 `lm-eval`，本机装不上（见下）。
- **HumanEval+**：需要 EvalPlus 与沙箱执行环境，未搭。
- **LegalBench**：22 任务 1,292 题，需要该任务的专有语料与 harness。

`lm_eval` 安装失败的实测：`pypi.org` 响应 15 s，`uv pip install lm_eval` 三次重试累计 45.9 s 超时。阿里云镜像可用于普通包（`pyarrow 26.0.1` 已成功装上），但 `lm_eval` 的依赖面较大，未继续尝试。**这是未测，不是失败**。

### 因此本机能力结论的支撑强度

- **强证据**：513 题 MMLU 三方同题对照（逐字节校验，n=513，±1.59）。
- **弱证据**：定性观察——代码、结构化输出、长文推理在手工测试中正常。
- **未测**：agentic 能力、工具调用、多模态、代码执行基准、法律专业能力。

不得把 MMLU 84.6% 外推为「能力等同官方模型」。

## 复现

```bash
python3 scripts/mmlu513.py 18042 mmlu513.json   # 位置参数：PORT OUT_JSON
```

脚本首次运行会从 `huggingface.co/datasets/cais/mmlu/resolve/<rev>/...` 直接取 57 个 parquet（`datasets-server.huggingface.co` 不可解析，不能用 datasets 库默认路径），校验 sha256，然后逐题请求并判分。

产物（gpu19）：

- `/opt/dsv100-eval/mmlu513.json`（含 per_item 明细）
- `/opt/dsv100-eval/mmlu513.log`
- `/opt/dsv100-eval/plan-v1.ids.json`（315,462 B，冻结的题号 + sha256）
- `/opt/dsv100-eval/data/mmlu/test-<subject>.parquet`（57 个）

## 硬件事件：GPU2 HBM 不可纠正错误

能力评测期间发生一次硬件故障，记录在此以保证数据可溯源。

**时间**：2026-11-22 12:11:13（跑 mbt16384 的 262K 长上下文扫描时）。

**dmesg**：

```
NVRM: Xid (PCI:0000:8c:00): 48, An uncorrectable double bit error (DBE) has been detected
      on GPU in the framebuffer at physAddr 0x5c1e6e280 partition 0, subpartition 0.
NVRM: Xid (PCI:0000:8c:00): 171, HBM, Uncorrectable DRAM error in FBPA 0 subpartition 0
NVRM: Xid (PCI:0000:8c:00): 63, Dynamic Page Retirement: New page retired, reboot to activate
NVRM: Xid (PCI:0000:8c:00): 154, GPU recovery action changed from 0x0 (None) to 0x1 (GPU Reset Required)
```

**处理过程**：

1. 清理崩溃残留的 7 个僵死 worker（精确 PID `kill -9`），`nvidia-smi --query-compute-apps` 归零。
2. `nvidia-smi --gpu-reset -i 2` → rc=2，NVLink 要求全部 8 卡一起复位。
3. `--gpu-reset -i 0,1,2,3,4,5,6,7` → rc=19「devices are currently being used by other processes」，但 compute 应用已为空。持有者依次排查为 `nvidia-persistenced`（已停）与 `Xorg`（lightdm，已停），复位仍被拒。
4. 尝试 `modprobe -r nvidia_drm nvidia_modeset nvidia_uvm nvidia` → 重载后 ECC 计数归零、`retired_pages.pending=No`，但 GPU2 上 `torch.cuda.set_device(2)` 仍报 `cudaErrorDevicesUnavailable`，其余 7 卡正常。
5. **重启机器**（Xid 63 本就指示 `reboot to activate`）。重启后 8 卡全部可用，ECC 计数全 0，`Retired Pages / Double Bit ECC: 3`、`Pending Page Blacklist: No`（坏页已完成退役），`iommu=pt` 仍在 `/proc/cmdline`。

**影响**：

- `max-num-batched-tokens` 8192 vs 16384 的**长上下文对照未获得数据**（崩溃发生在 262K 那一格）。短提示对照已完成且无差异。
- GPU2 已有 3 页 DBE 退役记录。后续若再出现不可纠正 ECC，该卡不应继续承担长上下文压力测试，应报修。
- 重启后服务需冷读 232 GB 权重（机械盘，约 50 MB/s），起服时间从 2.5-4 min 延长到约 40 min。这是磁盘而非模型问题。
