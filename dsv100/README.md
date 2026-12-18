# dsv100 — gpu19 DeepSeek-V4.1-Flash-1017 部署

目标机器：`gpu19` (`192.168.3.155`)，8× NVIDIA Tesla V100-SXM2-32GB，Debian 13 (trixie)。

## 硬性约束：离线可复现安装

**本项目所有安装内容 MUST 在本地留有一份安装包或源码，且 MUST 支持在另一台同样的机器上离线重装。**

原因是 gpu19 之后要迁移到内网，同样的机器需要复制这套配置。因此：

1. **NEVER 直接运行在线安装脚本**（`curl ... | bash`、`wget ... -O- | sh`、远程 `pip install` 隐式联网等）。
2. **所有二进制安装包 MUST 先下载到 gpu19 本地**，归档到固定目录，然后从本地文件安装。
3. **所有源码 MUST 保留完整源码树或可复现的 tarball + 固定 commit**，不得只留构建产物。
4. **每个组件 MUST 有可重放的安装记录**：包名+精确版本、下载 URL、SHA256、安装命令。
5. 在线 apt/pip 源只允许用于**解析依赖关系和下载**，安装动作本身必须在断网条件下可重复。
6. 交付物必须包含一个可在目标机直接执行的 `install-offline.sh`，以及校验 `SHA256SUMS`。

### 目录布局约定

```
/home/default/code/dsv100/
├── README.md                  # 本文件：约束与总览
├── docs/                      # 构建、部署、离线交付三份实录
├── docs/                      # 构建、部署、离线交付 + 并发/多模态/16 卡容量/12 卡研读
├── packages/                  # 下载的 .deb / 二进制安装包
│   └── SHA256SUMS
├── src/                       # 源码树 / 源码 tarball
├── scripts/                   # 采集、校验、离线安装、起服、测试、客户端调用脚本
└── logs/                      # 安装与验证实录
```

gpu19 上对应的暂存根目录：`/opt/dsv100-bundle/`（约 10 GB）：

```
/opt/dsv100-bundle/
  packages/     100 个 .deb + SHA256SUMS
  wheelhouse/   198 个 .whl + SHA256SUMS（4.7 GB，venv 完整依赖）
  artifacts/    libs/*.so  wheel/*.whl  requirements-{lock,offline}.txt  SHA256SUMS  vendor-provenance.txt
  scripts/      install-offline.sh  start-pp2.sh  smoke.sh  bench.sh  longctx.sh
                determinism.sh  preflight-weights.sh  gguf-header.py  envprobe.py
                verify-tensor-coverage.py  selftest-smoke-probe.sh  after-download.sh …
  src/          6 个源码 tarball（含 .git，可复现 tree）+ SHA256SUMS
  logs/         安装与验证实录
```

## 硬件核对（gpu19）

| 项目 | 实测 | 方案要求 | 结论 |
|---|---|---|---|
| GPU | 8× Tesla V100-SXM2-32GB (`10de:1db5`)，GV100GL | 8× V100-SXM2-32GB | 满足 |
| 板卡分组 | 板 B = GPU0-3、板 C = GPU4-7（`nvidia-smi topo -m` 实测：板内 NV1/NV2，跨板 `NODE`） | 两块四卡 SXM2 板 | 满足 |
| NVLink | 48 条全活；板内 23.9-46.9 GB/s，跨板 10.1-10.2 GB/s | — | 满足 |
| PCIe | 每卡 Gen3 x16，8 卡直连 CPU | 方案为四块 PLX 交换卡，每卡 Gen3 x8 | 仅带宽更宽（不等于整机更强） |
| CPU | 2× Xeon Gold 6130，16C/路，64 线程 | Threadripper PRO 3945WX 12C | 满足 |
| 内存 | 376 GB（`MemAvailable` 366 GiB） | 251 GB，单 NUMA | 优（但双 NUMA） |
| 磁盘 | 1.7 TB，可用 1.4 TB | — | 满足 |
| NUMA | 8 卡全部 node1 | — | 需绑核 |
| OS | Debian 13 trixie，kernel `6.12.86+deb13-amd64`（cmdline 含 `iommu=pt`） | Linux, Python 3.12 | 满足 |
| 驱动 | `580.196.07`，8 卡全 P0 | 580 | 满足 |
| CUDA | `12.8.2-1`，`nvcc V12.8.93`，含 `compute_70` | 12.8 | 满足 |
| 安全启动 | disabled / Setup Mode | — | 满足 |

**关于「优于」的边界**：上表只有 PCIe 一项确实宽于参考方案（本机每卡 Gen3 x16 直连 CPU，参考方案是四块 PLX 交换卡、每卡 Gen3 x8）。其余各项不能笼统说「更好」：参考机 CPU 为 Threadripper PRO 3945WX（12 核 Zen2），**单核性能强于**本机 2× Xeon Gold 6130；本机内存 376 GB 对参考 251 GB，但 Engram 只需约 110 GB，多出的内存不产生速度。实测为凭：decode 期间 CPU 总占用 13.1%（64 线程中仅 7 个核忙），CPU 不是瓶颈。

**PCIe 带宽只在 prefill 兑现**：decode 走板内 NVLink + 张量计算，不经过 PCIe，因此 1K–128K 与参考机持平（实测 −8.9% ~ +2.6%）；prefill 需要搬 KV 并走 PP 管道，x16 直连优势在此体现——256K 首 token 98.17 s 对比参考 118.7 s（快 17%），256K decode 183.2 对比 160.0 tok/s（高 14.5%）。详见 `docs/benchmark.md`。

## 方案选型

选定 **Volta sPLIt**（`ProprietaryLegal/Volta-sPLIt-DeepSeek-V4.1-Flash-1017-8xV100-SXM2-PP2xTP4`），TP4×PP2。

理由：

- 硬件描述与本机**逐项对应**（8× V100-SXM2 32GB、双四卡板、PP2×TP4）
- 第七次发布，有 MEASURED 数据（约 132 tok/s 单请求、524K 上下文）
- 权重为公开 GGUF（ISTA-DASLab IQ2_XXS + IQ4_NL Engram），总计约 248.8 GB，可离线获取
- 对比 `Volta-Max-uPLIft`（NVFP4 混合）：后者需 556 GB 私有 tier map 包，依赖未公开的路由统计，不适合作为首个部署

**驱动/CUDA 选择（关键约束）**：

- CUDA 13.x **已移除 Volta (sm_70) 支持** → 必须用 CUDA 12.8
- 驱动 **580 是最后一个支持 Volta 的分支** → 锁 `580.196.07-1`
- 必须用**专有** `nvidia-kernel-dkms`；`nvidia-open` 不支持 Volta
- Volta 只有 FP16 `mma.sync.m8n8k4`：无 FP8/BF16 tensor core、无 `cp.async`、无 `ldmatrix`；IQ 量化在软件里解码成 FP16

## 进度

### 已完成

**基础环境**

- [x] 硬件核对，确认方案可部署；方案选型
- [x] 离线安装驱动 `580.196.07`（100 个 .deb，`packages/SHA256SUMS`）
- [x] 离线安装 CUDA 12.8（`cuda-toolkit-12-8 12.8.2-1`）
- [x] 8 卡就绪 + 48 条 NVLink 全活
- [x] **NVLink P2P 修复**：Xid 62 根因是 IOMMU Translated 域阻断 P2P；`iommu=pt` 后跨板 **0.2 → 10.1-10.2 GB/s**，Xid 计数 0
- [x] glibc 2.41 × CUDA 12.8 头冲突修复（`math_functions.h` 补 4 条字面 `noexcept`）

**引擎构建**

- [x] 引擎源码 + 59 补丁（`git write-tree` = `e082b9540245`）
- [x] venv（190 包，`torch 2.10.0+cu128` / `triton 3.6.0` / `transformers 5.22.1`）
- [x] **vLLM wheel 构建**（284,658,096 B，0 error，sm_70 codegen 实证）
- [x] 四个自定义 `.so`（`v41idx`/`v41pidx`/`v41prefmoe`/`v41k`，全 rc=0）
- [x] DSpark drafter 生成（2401 张量，7.93 GB）
- [x] **Engram 权重**（110,595,290,816 B，sha256 吻合，符号链接已建）

**离线交付**

- [x] 离线交付包：100 deb + 285 MB wheel + 4 libs + **198 wheel（4.7 GB，完整依赖）** + `install-offline.sh`
- [x] `install-offline.sh check` / `verify` 全绿（rc=0）
- [x] 离线交付包端到端实证：全新 venv `--no-index` 装出 201 包，导入 + CUDA 可见 8 卡
- [x] 源码归档可复现：解压后 `git write-tree` = `e082b9540245`（TREE MATCH）

**节点监控**

- [x] `dsv100-monitor`：`0.0.0.0:19100` JSON API（`/v1/snapshot|node|gpus|network|storage|faults`），
      `0.0.0.0:19100` JSON API（`/v1/snapshot|node|gpus|network|storage|faults`），
      Python 3.13 标准库 + systemd，无第三方 Python 依赖；已部署 gpu19 + gpu18
- [x] 采集 CPU/页缓存/PSI、网卡与 IB、磁盘 IO/文件系统/MD、8 卡 ECC/retired pages/throttle/NVLink
- [x] SMART 自动发现 MegaRAID 物理盘（gpu19 `megaraid:6`、gpu18 `sat+megaraid,4` → `megaraid:4`）
- [x] Xid/MCE/AER/IO error/链路/OOM 事件环（持久化、去重、恢复事件）
- [x] gpu18 实测命中：GPU1 Xid 63 + retired pages；GPU5 Xid 48/171/63/154 + uncorrected ECC
- [x] gpu18 重启后：pending 页退休生效、ECC volatile 归零；GPU5 仍留 1 个 retired double-bit 页（warning）
- [x] gpu19 复查：GPU2 已退休 **10 个 double-bit 页**，`pending=Yes`、uncorrected=1（critical）
- [x] 离线包：`packages-monitor/smartmontools_7.4-3_amd64.deb` + SHA256SUMS；安装/验证全绿

**部署与测试工具**

- [x] 部署配置 `run-pp2/`（`env.sh` / `run_serve.sh` / `rec.env` / `serve-pp2.yaml`）
- [x] `start-pp2.sh`（自包含 pre-flight：板卡分组/端口/8 卡空闲/四分片/Engram/drafter/MemAvailable/板内 P2P）
- [x] `run-pp2/` 自包含化：`env.sh` 自定位 `ENGINE_HOME` 并从 `gpus.env` 推导 `CUDA_VISIBLE_DEVICES`；`run_serve.sh` 自动 source `rec.env`
- [x] `smoke.sh`（起服冒烟 5 段；开关判据是 `/proc/<pid>/environ`，不是日志——引擎不打印激活行）
- [x] `bench.sh`（流式测 TTFT + decode tok/s，三种 prompt 形状，结果追加 TSV）
- [x] `longctx.sh`（长上下文探针，默认 8K/64K/256K，验证 packed-KV 路径）
- [x] `determinism.sh`（贪婪输出逐字节可复现性，thinking 开/关各一组）
- [x] `preflight-weights.sh` + `gguf-header.py`（四片布局门禁，header-only 解析）
- [x] **起服链路实证**：pre-flight 全绿 → 8 worker 启动 → 走到 GGUF 张量校验

**权重**

- [x] **GGUF 四片全部下载并 sha256 校验通过**（合计 138,238,893,056 B）
- [x] Engram sidecar 110,595,290,816 B VERIFIED；DSpark drafter 已生成

**离线迁移盘**

- [x] gpu19 `/dev/sdb`（SEAGATE ST2400MM0129，2.4 TB，10500 rpm，Serial `WBM95TZX0000K433017N`）
      GPT + `mkfs.ext4 -m 1 -i 65536`，UUID `fc2e5c71-0321-4c88-9c7b-e90ed3b37cf4`，挂 `/mnt/dsv100-migrate`，`fstab` `nofail`
- [x] 裸盘写 **279 MB/s**；gpu19 根盘 pass 1 平均 **191 MB/s**（2:15:40），gpu18 经 IB 平均 **197–207 MB/s**（32:14）
- [x] 两棵独立树：`gpu19/` 1,543,688,585,216 B + `gpu18/` 400,927,875,072 B，合计 1.77 TiB，剩 392 GiB
- [x] 终验 dry-run：两树 `created=0` / `deleted=0`；源端 1,556,366,667,776 B − 排除 12,883,316,736 B = 1,543,483,351,040 B，与目标差 205 MB（活动日志漂移）
- [x] 收敛删除 114,892 项运行时垃圾（containerd 已 GC 的孤立快照 15.7 GB、minio `.trash`、`pg_stat`），释放 15.7 GB
- [x] 权重 SHA256 抽样 **9/9 MATCH**（含 101.5 GB 的 `model-00048-of-00048.safetensors`、110.6 GB 的 Engram、3 个 dspark 分片）
- [x] 硬链接去重验证：`UD-IQ3_XXS` 与 `Inkling-2-Small-GGUF/UD-IQ3_XXS` 目标端同 inode（`4327319/4327320`，`nlink=2`），226 GB 只占一份
- [x] 绝对符号链接审计：199 个中 186 个在 `dsv100-images/stage/`，余 13 个业务链接以目标根重新解析**全部可解析**，0 dangling、0 outside
- [x] 排除 `/var/tmp/ex` 12.16 GB（磁盘克隆遗留）与 gpu18 `/lost+found` 47 GB（torch/nvidia `.so` 的 fsck 碎片）；源盘未删
- [x] 停机窗口 665 s（`docker` + `docker.socket` + `dsv100-vllm-bridge`），完成后 10 个容器与 bridge 全部恢复
- [x] 详见 `docs/migration-dsv100-migrate.md`

### 起服结果（已通过）

- [x] **`SMOKE PASSED`** —— 11 个 worker、33 个开关全到、无 traceback、greedy `SMOKE OK`
- [x] 基线：code 32→256 **198.89 tok/s** / json **137.21** / prose **96.95**
- [x] 长上下文 8K / 64K / **256K** 全 OK（256K prefill 120.73 s）
- [x] `determinism.sh` → `determinism: OK`（密钥：必须先预热前缀缓存，见下）

### 已修复的阻塞缺陷

- [x] `preflight-weights.sh` 用 `find -name` 找家族，**把自己留下的
      `.verified-*`（65 字节）当成了分片** → 在四片完好的情况下报 FATAL。
      改用 bash 路径 glob（`*` 不匹配开头的点）并增加多家族保护。
- [x] `v41prefmoe.so` **从未被装到 site-packages**：`gguf_prefill_iq.py` 按模块
      自身目录解析且无环境变量可重定向，而 site-packages 在 `PYTHONPATH` 前置。
      起服在 `determine_available_memory` 处失败。已在 `install-offline.sh` 的
      `libs` 阶段加复制、`verify` 阶段改查真实路径并功能性验证算子注册。
- [x] `bench.sh`/`determinism.sh` 探活嗅探 `/health` 响应体，但该端点
      **200 且体为空** → 对健康服务报「not serving」。改判 HTTP 状态码。
- [x] `determinism.sh` 以第一次运行为基线，`think` 用例**必然**失败。
      首 token 相同但 logprob 不同，是缓存命中/未命中走不同 prefill 路径。
      改为每用例先发一次丢弃请求预热。

### 已修复的历史缺陷

- [x] `dlseg.sh` 用 `grep` 嗅探二进制载荷：16 字节出现 `0x3c`(`<`) 概率约 6%，
      每段都可能被误判为 HTML 错误页而整段丢弃。片 2 的 seg017 因此在
      803,734,161 B 处空转 5 小时。改用 HTTP 状态码判据后 4 分钟下完。最终弃用
      自研下载器，改用 `aria2c`。详见 `docs/engine-build.md`「下载器加固」。
- [x] `env.sh` 依赖外部导出的 `ENGINE_HOME`，裸跑 `bash run_serve.sh` 直接 rc=1。
      改为从 `BASH_SOURCE` 自定位，显式导出仍然优先。
- [x] `run_serve.sh` 不 source `rec.env`：33 个开关全部回落到默认关闭路径，
      **引擎照常启动、不报错、只是跑慢基线**——这是最危险的静默降级。
      改为启动时自动 source 同目录的 `rec.env`。
- [x] 社区 `repo/harness/serve-pp2.sh` 在本部署无法用：它读字面量
      `/path/to/gpus.env`、要求 `logs/phase-pp2check.done`、调
      `tools/engram_lock.py`（本构建不存在）。改由 `start-pp2.sh` 自带 pre-flight。

### 待办

### 对标与能力评测（已定案）

- [x] **全长度性能对标**：decode 与参考机持平（1K–128K 差 −8.9% ~ +2.6%），prefill 更快（256K 首 token 快 17%、decode 高 14.5%）→ `docs/benchmark.md`
- [x] **判定实验**：低接受率由提示造成（同一文档加任务指令，接受数 3.28 → 4.47），非引擎缺陷
- [x] **NUMA/CPU/功耗/时钟逐项排除**：非瓶颈，无调优空间
- [x] **三会话并发已上线**（2026-11-24）：原判断「引擎硬断言 `max-num-seqs == 1`、不可调」
      **已作废**。硬断言确实存在，但多请求路径是另一套实现（`VLLM_V41_MULTI_SEQ=1`），
      它绕过该断言并自带槽位表。代价是强制 V1 model runner（`VLLM_USE_V2_MODEL_RUNNER=0`），
      单请求实测 −9.7%（201.7/221.5/115.3 → 183.1/201.4/104.0），三会话并发缓存命中
      **44.7× / 89.0× / 58.0×**。详见 `docs/concurrency.md`
- [x] **MMLU 513 同题对照**：本机 **84.60% ±1.59** vs NVFP4 参考 83.8% / uPLIft 83.6%，513 题逐字节 sha256 校验 0 mismatch → `docs/capability.md`
- [x] **uPLIft 方案裁决**：不建议（decode 落后 12–22%、556 GB、quality not established、私有 tier map）→ `docs/uplift-assessment.md`
- [x] **prefix cache 实测**：46K 冷→热 13.7×，148K 24.7×，使 uPLIft 宣称的独占优势归零
- [x] **GPU2 HBM 故障修复与回归**：ECC DBE（Xid 48/171/63/154）→ 全卡复位不通 → 重启；修复后 8 卡 ECC 全 0，code 201.49 / json 221.74 / prose 115.64（与基线差 −0.5% ~ +0.2%），`determinism: OK` → `docs/capability.md`
- [x] **重启后首次基准的假警报定位**：code 12 tok/s 非回归，是 Engram 110.6 GiB 表冷于 page cache；同提示第二次 127 tok/s、新提示每次 20 MiB 磁盘读为证 → `docs/benchmark.md`
- [x] **MMLU 复现性**：重跑 84.02% ±1.62 vs 原跑 84.60% ±1.59，5/513 翻转；全序重放两次精确复现原跑 → 确定性以**完整请求历史**为条件，非单条提示；冷/热二分只解释 2/5 题 → `docs/capability.md`

### 待办

- [ ] 逐项调优（每次只改一项，`boot-gate.py` 预检 → `determinism.sh` 确认）：
      `gpu-memory-utilization` / `capture_sizes` / `max-num-batched-tokens`。
      **不要动** `KV_HOT_POSITIONS=524288` 和 `kv-cache-memory-bytes`。
      有并发需求时改 `max-num-seqs`（当前 3，硬上限 `MAX_SLOTS=4`，见 `docs/concurrency.md`），
      必须**同时**保证 `rec.env` 有 `VLLM_V41_MULTI_SEQ=1` + `VLLM_USE_V2_MODEL_RUNNER=0`，否则起不来。
- [ ] 第 4 槽验证：4×524288 = 2,097,152 tok 超池 20,282，折算只差 **2.50 MiB**
      KV 预算（256.00 配置 vs 258.50 需求）。抬 `kv-cache-memory-bytes` 约 3 MiB 即可试，
      但需同时量每槽 host 内存（PP0 ~216 + PP1 ~144 MiB）与 CUDA graph 增量。
- [ ] 多模态：**当前不可用，且不是缺文件**。`mmproj` 已加载、`vision_config` 齐全，
      但 `vllm/tokenizers/deepseek_v41.py:19` 的 `_text_only()` 返回 400，
      且模型类无 `SupportsMultiModal`、无 vision tower。是引擎移植工作 → `docs/multimodal.md`
- [ ] `max-num-batched-tokens` 16384 的长上下文对照（短提示已测无差异；长上下文因 GPU2 HBM 故障中断，未获数据）
- [ ] 可选补测 MMLU-Pro 700 5-shot CoT 与 HumanEval+（`lm_eval` 装不上，需另找离线路径）
- [ ] 可选补测 MMLU-Pro 700 5-shot CoT 与 HumanEval+（`lm_eval` 装不上，需另找离线路径）
- [ ] 前缀缓存导致 5/513 MMLU 判定漂移：若需严格可复现分数，需固定缓存状态；本机无 `/reset_prefix_cache` 端点（404）
- [ ] 迁移到内网后离线重装验证

## 已证实的 GGUF 分片布局

未等下载完成，用 HTTP `Range` 只取各片头部即可解析张量表
（`scripts/gguf-header.py`，自解析不碰张量数据）：

| 片 | `split.no` | 张量数 | 覆盖层 | 关键内容 |
|---|---|---|---|---|
| `00001` | 0 | 42 | `blk.0..12` | **4 个顶层 engram hash 张量**（`token_map` I32[129280]、`primes`/`offsets` I64[24,2]、`multipliers` I64[4,2]）；`architecture=deepseek41`，81 个 metadata |
| `00002` | 1 | 36 | `blk.12..24` | —（无 engram） |
| `00003` | 2 | 34 | `blk.24..35` | —（无 engram） |
| `00004` | 3 | 896 | `blk.0..39` | 全部稠密层张量 + 层内 `blk.{1,14}.engram_{k,q,wkv}` + `token_embd` / `output` / `output_norm` |

$42+36+34+896 = 1008$，与四片共同声明的 `split.tensors.count` 精确相符；
`split.no` 恰为 `0,1,2,3`。

片 4 另含整套模型的入口与出口张量，缺任何一个都无法加载，已纳入
`preflight-weights.sh` 的禁止条件。

两件容易搞错的事：

- 层内 `blk.N.engram_k/q/wkv`（BF16 `[5120,4]` / Q5_K `[6144,25600]`）跟随各层所在的分片，
  **不受** `keep_on_stage()` 约束；只有顶层 `engram_*` 归 stage 1。
- 稀疏部分下载的片用 `gguf.GGUFReader` 读会报
  `ValueError cannot reshape array of size N into shape (...)`，因为它会实体化张量。
  必须用 header-only 解析。

## 已验证的测试手段

服务未起之前，以下逻辑已单独实证（不依赖模型加载）：

| 脚本 | 验证内容 | 结果 |
|---|---|---|
| `selftest-smoke-probe.sh` | `smoke.sh` 第 3 段的 `/proc` 扫描：进程组选取、缺失开关报告、干扰组不串扰、无效 pgid | `PROBE SELFTEST PASSED` |
| `start-pp2.sh` | pre-flight 全链：布局门禁 → 张量契约 → drafter → 内存 → 板内 P2P → 起服；缺片时在权重阶段即停，不进加载 | 三分支实测（缺片 rc=1 早停、四片齐全 rc=0 起服、张量契约接入后 `tensor contract: expert formats: IQ1_M x60, IQ2_XS x18, IQ2_XXS x42`） |
| `boot-gate.py` | 起服前十项硬断言（dtype/tp/pp/dp/专家并行/max-num-seqs/async/分块/长度上限/prefix caching）；开关集按 `run_serve.sh` 的真实顺序复现，因此 `PACKED_KV`、`SESSION_PREFIX` 这两个 `rec.env` 里没有的键也算得对 | 默认 profile **10 项全 OK rc=0**；把 `max-num-batched-tokens`→32768、`max-num-seqs`→4、开 `expert-parallel`、`max-model-len`→1048576 后报 **4 处违规 rc=1**；缺失 profile rc=2 |
| `preflight-weights.sh` | 布局门禁：非符号链接、精确字节尺寸、`split.no` 唯一性、`split.tensors.count=1008`、first-stage 含 4 个 engram hash 张量 + `architecture`、last-stage 含 `token_embd`/`output`/`output_norm` | 六条失败路径各自准确报错（含 `FAIL size 96468992 != 39075714624 (0% downloaded, or truncated)`、`FAIL is a symlink`），正确布局 rc=0 |
| `bench.sh` | 流式 TTFT + decode 速率解析，含 HTTP 500 / 端口无服务两条失败路径 | mock SSE 上 TTFT 309 ms、92 tok/s，与模拟值吻合 |
| `gguf-header.py` | 不实体化张量地解析 GGUF 头部（`--names` 输出全量张量名，供集合判定） | 对完整片 2 的输出与 `gguf.GGUFReader` 逐项一致；片 4 头部 896 名全部列出 |
| `verify-tensor-coverage.py` | 张量契约：缺/多/形状/专家量化类型/gate-up 格式五项，期望集由适配器自己的 `expected_shapes()` 生成 | 六条路径实测：四片齐全 rc=0；缺片 rc=2；重复 `split.no` rc=2；头部截断 rc=2；改名报 1 缺 1 多 rc=1；改一维报 `gguf=(5121, 129280) expected=(5120, 129280)` rc=1 |
| `longctx.sh` | 长上下文探针，填充词长度命中 8190 / 65464 / 261841 token | 含 HTTP 400 失败路径 |
| `determinism.sh` | 贪婪输出可复现性：同一 prompt 多次请求逐字节对比 | mock 上一致→rc=0；注入变化的 mock→rc=1 并指出首个差异字符 |
| `env.sh` + `run_serve.sh` | `env -i` 洁净环境下自定位 `ENGINE_HOME`、从 `gpus.env` 推导 CVD、自动加载 `rec.env` | worker 环境 8 个键全命中 |
| `after-download.sh` | 四片就绪判定与自动接续：稀疏文件识别（`st_blocks` + `.aria2` 控制文件）、精确尺寸、摘要校验与 `.verified-` 标记复用、`--wait-only` 只校验不起服 | 六条路径实测：下载中（表观 37 GB/实占 6.7 GB）不计完成；符号链接不算；四片齐且摘要对 → rc=0 停于 `WAIT-ONLY`；摘要错 → rc=1；过期标记（内容不符目标）被拒并重算；同尺寸坏字节被摘要捕获 rc=1 |
| `after-download.sh` | 四片就绪判定与自动接续：稀疏文件识别（`st_blocks` + `.aria2` 控制文件）、精确尺寸、摘要校验与 `.verified-` 标记复用、`--wait-only` 只校验不起服；phase 4 依次跑 warmup/smoke/bench/determinism/longctx 并汇总 `FAILED` | 等待路径类实测：下载中（表观 37 GB/实占 6.7 GB）不计完成；符号链接不算；四片齐且摘要对 → rc=0 停于 `WAIT-ONLY`；摘要错 → rc=1；过期标记被拒并重算；同尺寸坏字节被摘要捕获 rc=1。phase 4 在 mock 后端上全链跑通：四项通过，`smoke.sh` 报 3 项（无 `/v1/models`、无进程组、日志含历史 traceback），均属 mock 不具备的能力而非脚本缺陷 |

详见 `docs/engine-build.md`（构建实录与实证发现）、`docs/deployment.md`（部署与运维）、
`docs/offline-bundle.md`（离线交付包与迁移）。

## 相关文档

本地：`docs/engine-build.md`（构建实录与实证发现）、`docs/deployment.md`（部署与运维）、
`docs/offline-bundle.md`（离线交付包与迁移）、`docs/benchmark.md`（性能对标）、
`docs/capability.md`（能力评测）、`docs/uplift-assessment.md`（uPLIft 方案评估）。
- `docs/docker-runtime.md` —— Docker CE 29.9.3 + buildx/compose + NVIDIA 容器运行时、
  Portainer 2.45.4 与 Open WebUI v0.13.5 的离线安装、验证与已知限制
- `docs/gateways-and-ui.md` —— 三套 LLM 网关（LiteLLM 18200 / SMG 18100 /
  Higress 18300）与四套 Web UI 的端口、凭据、离线镜像归档与网络限制
- `docs/docker-images.md` —— 模型容器化：llama.cpp 自包含镜像、vLLM 薄镜像、
  已调好的模型清单，以及全量镜像受 containerd 解包吞吐限制的实测结论
- `docs/node-monitor.md` —— 节点状态与故障后端 API（`0.0.0.0:19100`）：
  8 卡利用率/ECC/retired pages/throttle/NVLink、CPU/页缓存/PSI、网卡与 IB、
  磁盘 IO/文件系统/MD/SMART（含 MegaRAID 物理盘）、Xid/MCE/AER/IO error 事件环。
  Python 3.13 标准库，systemd 常驻，唯一外部依赖 smartmontools 7.4-3 离线 .deb。
- `docs/inference-speed-500tps.md` —— 为什么 Basalt/Baseten/Fireworks/Cerebras 能跑
  99.8–2100 tok/s：三层归因（片上 SRAM / kernel 边界 / 投机+低位宽）、
  含 TTFT 的口径辨析、V100 6.4→205.7 t/s 的上界推导、
  同模型四实现按实际 GGUF 张量表重算（本集群 7.77 GB/token、无投机上界 463 t/s、
  code 落在 roofline 43.7%、物理带宽占用 15–18% 与 Baseten 13.3% 同级）

并发与横向扩展：

- `docs/concurrency.md` —— 三会话并发 T07（2026-11-24 上线）：为什么是 3 槽、
  为什么必须关 MRV2、−9.7% 的代价与 44.7–89× 的收益、验收与回滚
- `docs/multimodal.md` —— 多模态：`mmproj` 已加载、`vision_config` 齐全，
  但 `_text_only()` 返回 400 且模型类无 vision tower
- `docs/pp4-tp4-capacity.md` —— 16 卡双机的精度上限（Q5_K_M 安全线）、
  为什么 BF16 不可能、完全离线需要下载什么
- `docs/twelve-card-review.md` —— 12 卡 PP3×TP4 方案研读：为什么它不延伸到 16 卡

Outline（已发布）：

- [构建实录：引擎 wheel、四个 .so、SM2/Volta 适配](https://docs.lan/doc/wheel-sosm2volta-sf9TdWdtZA)
- [部署与运维：起服、冒烟、性能基线、调参](https://docs.lan/doc/6yoo572y5lio6lq57u077ya6lw35pyn44cb5yas54of44cb5ocn6io95z657q44cb6lcd5yc-UWpr8R98Jm)
- [离线交付包：目录结构、安装、迁移验证](https://docs.lan/doc/56a757q5lqk5luy5yyf77ya55uu5b2v57ut5p6e44cb5a6j6kof44cb6lb56e76aqm6kb-lZ6t05TgAr)
