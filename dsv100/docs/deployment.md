# gpu19 部署与运维

## 目录约定

```
/opt/dsv100-engine/           引擎
  .venv-pp2/                  CPython 3.12.16，190 包
  src-pp2/                    1Cat-vLLM @ 899e9ed33 + 59 补丁，tree e082b9540245
  run-pp2/                    env.sh / run_serve.sh / serve-pp2.yaml / state/
  gpus.env                    DS41_GPUS_A=0,1,2,3  DS41_GPUS_C=4,5,6,7
  models   -> /opt/dsv100-models
  engram   -> /opt/dsv100-models/gguf
  vendor/{cutlass,triton,fa-src}
  wheel/                      1cat_vllm-...whl
  requirements-lock.txt
/opt/dsv100-models/
  base/                       config + tokenizer（deepseek-ai @ 1bae0e10）
  base/dspark/                FP8 drafter 三分片
  dspark-v41/                 生成物（prepare_dspark）
  gguf/                       IQ2_XXS 四分片 + Engram
/opt/dsv100-bundle/           离线交付包
  packages/                   100 个 .deb + SHA256SUMS
  artifacts/                  libs/ wheel/ requirements-lock.txt SHA256SUMS vendor-provenance.txt
  scripts/                    build-wheel.sh build-v41k.sh dlseg.sh fetch-*.sh engram-then-gguf.sh
  logs/
```

## 板卡与设备顺序

`nvidia-smi topo -m` 实测：GPU0-3（PCI `8a:00.0`-`8d:00.0`，root complex `85`）
= 板 B，彼此 NV1/NV2；GPU4-7（`b3:00.0`-`b6:00.0`，root complex `ae`）= 板 C；
两板之间 `NODE`。

- 板 B = stage 1，层 0-19 + Engram 查找
- 板 C = stage 2，层 20-39 + head + DSpark drafter
- **层 20 是唯一合法切分点**；TP 必须留在板内
- `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7`，**用索引不用 UUID**
  （vLLM 自定义 all-reduce 对条目调 `int()`）
- `CUDA_DEVICE_ORDER=PCI_BUS_ID`

`forks/1cat-4xv100-tp4/configs/4card.env` 里「8 卡机的 Board B 是 0,1,4,5」
是**另一台主机**的编号，本机不适用。

## 启动

```bash
cd /opt/dsv100-engine/run-pp2
bash /opt/dsv100-engine/run-pp2/start-pp2.sh
```

`start-pp2.sh` 是自包含落地脚本，替代社区 `repo/harness/serve-pp2.sh`——
后者读字面量 `/path/to/gpus.env`、要求 `logs/phase-pp2check.done`、并且用
`tools/engram_lock.py` 钉 Engram，而这三样本机都没有。它按序做：

1. 从 `gpus.env` 取板卡分组，导出 `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7`
2. 查端口 18042 空闲、8 卡无计算进程
3. 查四分片齐全 + Engram 文件 + drafter 目录（缺片立即报出来，而不是拖到加载中途）
   —— 并调 `preflight-weights.sh` 验证四片都是真实文件（非符号链接）、
   字节尺寸与钉版发布完全相等（下载中的片头部完整但载荷不全，只查头部
   会放行，加载时才报 `cannot reshape array of size ...`）、`split.no` 为
   0..3 无重复、`split.tensors.count` 为 1008、first-stage 片确实含四个
   engram hash 张量。
   布局不对时在加载前就失败，而不是拖到一半报一句误导性的
   `OSError: Repo id must be in the form ...`
4. 调 `verify-tensor-coverage.py` 校验张量契约：四片张量名并集必须正好
   等于适配器 `expected_shapes()` 的 1008 个键（不多不少）、每个形状逐项
   相等、每个专家张量的量化类型合法、每层 gate/up 格式相同。期望集直接来自
   适配器自身，因此不会与引擎漂移。约 15 s（需加载 vLLM config），换来的是
   不必花 2.5–4 分钟启动才发现一个错误张量名
5. 查 `MemAvailable` ≥ 115 GiB（Engram 110.6 GiB 走 page cache）
6. 板内 P2P 自检（`timeout` 包住，跨卡 CUDA 曾两次挂死整机）
7. `run_serve.sh` 起服

也可以手工起，**三步顺序是硬约束**：

```bash
cd /opt/dsv100-engine/run-pp2
export MODEL_HOME=/opt/dsv100-models    # 唯一需要外部提供的变量
bash ./run_serve.sh serve-pp2           # ENGINE_HOME 自定位，卡号从 gpus.env 推导，rec.env 自动 source
```

`ENGINE_HOME` 不再是必需的：`env.sh` 从 `BASH_SOURCE` 自定位，显式导出仍然优先。
已用 `env -i HOME=/home/gpu19 PATH=/usr/bin:/bin` 洁净环境实证：8 个关键开关
（`CUDA_VISIBLE_DEVICES`、`VLLM_V41_EXPERT_DIET=3`、`NCCL_P2P_LEVEL=NVL` 等）
全部出现在 worker 的 `/proc/<pid>/environ` 中。

`run-pp2/` 现在是自包含的：`env.sh` 从自身位置推导 `ENGINE_HOME`（
`run-pp2` 的父目录）并在 `CUDA_VISIBLE_DEVICES` 未设时从 `gpus.env` 取板卡分组；
`run_serve.sh` 自动 source 同目录的 `rec.env`。**不要**再手抄
`source repo/engine/configs/rec.env`——那份副本与 `run-pp2/rec.env` 是同一内容，
但如果 `ENGINE_HOME` 没导出，`rec.env` 里三个 `${ENGINE_HOME}/...so` 会变成
`/src-pp2/...`，起服时库路径直接失效。

启动 2.5-4 分钟。日志 `run-pp2/state/serve-pp2.log`，进程组 id
`run-pp2/state/serve-pp2.pid`。

预热（首个请求 JIT 编译约十个 Triton kernel，无编译缓存）：

```bash
python /opt/dsv100-engine/repo/harness/warmup.py
```

## 检查顺序

1. `GET /health`、`GET /v1/models`（`127.0.0.1:18042`，loopback，无 API key）
2. 8 个 worker 的环境里**确实带着**每个应 ON 的开关。判据是 `/proc/<pid>/environ`，
   不是日志——引擎对开关不打印任何激活行。本地实测：裸跑 `run_serve.sh` 后
   worker 环境含 `VLLM_V41_EXPERT_DIET=3`、`NCCL_P2P_LEVEL=NVL` 等。
3. 贪心输出与自己录的参考逐字节比对。

一键：`bash /opt/dsv100-bundle/scripts/smoke.sh`。它按上述顺序检查，
开关集从 `run-pp2/rec.env` 提取（`_LIB=` 与 `=0` 排除，`VLLM_V41_ASYNC`
在 PP2 下本就 `unset` 故也排除），共 33 项。

33 项开关已逐个回溯到读它的源码（扫描 `src-pp2/vllm` 全部 4624 个 `.py`，
共 33.9 MB）：**32 项由引擎代码真实读取，1 项 `NCCL_P2P_LEVEL` 由 NCCL 自身
消费**。即没有拼错的开关——拼错会静默失效，是这套 profile 最危险的降级方式。
注意 `VLLM_V41_INDEX_FUSE` 属间接读取：`index_fuse.py:53 KNOB="VLLM_V41_INDEX_FUSE"`
后经 `from_env(getenv=os.getenv)` 传入，纯字符串扫描会漏判。

另一个反向陷阱：**默认值也是生效值**。`envs.py:7928` 给
`VLLM_V41_INDEX_TOPK` 的默认是 `"1"`，而 `attention_ops.py:151` 要求
`INDEX_FUSE` 开启时它必须为 `1`，否则硬抛 `ValueError`。因此 `rec.env` 里
没有它并不构成缺陷，33 项预期集只覆盖显式设置的那些。

关闭 thinking：请求带 `chat_template_kwargs: {"thinking": false}`。

## 停止

```bash
kill -TERM -- -$(cat /opt/dsv100-engine/run-pp2/state/serve-pp2.pid)
```

或 `bash /opt/dsv100-engine/repo/harness/stop-pp2.sh`（60 s 升级，
并释放 Engram 内存锁）。

## 性能基线

`bench.sh` 用三种 prompt 形状（代码 / JSON / 散文）测首 token 延迟（TTFT，
即 prefill 代价）与解码速率（tok/s）。请求走流式，所以 TTFT 是从字节流
里量的，不是从 OpenAI `usage` 块反推——后者无法把 prefill 与 decode 分开。

```bash
bash /opt/dsv100-bundle/scripts/bench.sh 18042 baseline
# 改一项配置重启后：
bash /opt/dsv100-bundle/scripts/bench.sh 18042 mbt16384
```

结果追加到 `run-pp2/state/bench-<tag>.tsv`。**每次只改一项并单独打 tag**，
否则无法归因。贪心解码 + 关 thinking 固定了计算量，行间才可比。

吞吐数字只有在输出没变的前提下才有意义。每次调参前后跑一次：

```bash
bash /opt/dsv100-bundle/scripts/determinism.sh 18042 3
```

同一 prompt 跑 3 次贪婪解码，逐字节比 content 与 reasoning（thinking 开/关各一组，
后者走 coupled-draft 投机路径，最易受 kernel 数値变动影响）。第一次作基准，
不一致时打印首个差异字符位置与两侧上下文。预期的卡子（batching、cudagraph
capture size、all-reduce 路径、prefill tile 形状）都可能扰动数値，这一检查是
唯一能确保它们没把模型搞坏的信号。

参考机实测（非本机）：代码/JSON 约 200 tok/s，法律 110，散文 85-110。

**本机实测基线**（2026-11-22，thinking off / 1024 out / greedy / 单请求）：

| 形状 | TTFT (ms) | tok/s |
|---|---:|---:|
| code | 811.7 | 202.49 |
| json | 807.5 | 222.64 |
| prose | 893.1 | 115.46 |

全长度扫描与判定实验见 `docs/benchmark.md`。

可调项与显存静态预算（待实测确认）：

| 项 | 当前 | 说明 |
|---|---|---|
| `gpu-memory-utilization` | 0.96 | 预算上限 30.72 GiB。实测权重 stage1 占 16.09 GiB、stage2 占 18.27 GiB（含 drafter 1.85 + lm_head 0.33），余量 12-15 GiB |
| `kv-cache-memory-bytes` | 256 MiB | 非 0 时 vLLM **跳过显存 profiling**，启动更确定；PACKED_KV 的 KV 实体在 `V41PackedKV` 自己的 arena 里（host 216/144 MiB，GPU 268/179 MiB） |
| `max-num-batched-tokens` | 8192 | 硬上限 16384。`repo/engine/configs/serve-pp2-mbt16384.yaml` 是 16384 变体 |
| `capture_sizes` | 1-6 | 只覆盖 decode（`max-num-seqs=1`）；拉大无收益 |
| `max-num-seqs` | 1 | **不可调**。引擎源码硬断言（`vllm/models/deepseek_v41/model.py:1346`）：`s.max_num_seqs != 1` 直接 `raise ValueError`。改配置会让 worker 在初始化阶段全部失败，不是 boot-gate 能绕过的软约束。参考机的两/三请求数字是排队结果 |
| `VLLM_V41_KV_HOT_POSITIONS` | 524288 | 等于 `max-model-len`，即整个上下文都在 GPU 热环上。**降低它会转 host 暂存，大概率变慢** |

## 关键环境约束

- **CUDA 12.8 必须**（CUDA 13 已移除 sm_70）；驱动 580.196.07 是最后支持 Volta 的分支
- **必须专有 `nvidia-kernel-dkms`**，`nvidia-open` 不支持 Volta
- **`iommu=pt` 必须**：IOMMU Translated 域会阻断 P2P → Xid 62。修复后跨板
  P2P 从 0.2 GB/s 到 10.1-10.2 GB/s，板内 23.9-46.9 GB/s。Xid 计数 0。
- `NCCL_P2P_LEVEL=NVL`：NCCL 只在板内走 P2P，跨板 PP 交接走 NCCL host 路径
- 宿主内存需容纳 Engram 表 110.60 GB + packed-KV host arena
- 功耗保持默认 300 W

## `env.sh` 的导入顺序是硬约束

```bash
PYTHONPATH="${ENGINE_HOME}/.venv-pp2/lib/python3.12/site-packages:${ENGINE_HOME}/src-pp2:.../run-pp2/tools"
cd "${ENGINE_HOME}/run-pp2"
```

`src-pp2/vllm/` 是源码树，**没有** `_C` / `_C_gguf`；`python -m` 把工作目录
排在 `PYTHONPATH` 之前。所以 site-packages 必须最前，工作目录必须是 `run-pp2`。

手工验证时若 `cd src-pp2`，`import vllm._C` 必然
`ModuleNotFoundError` —— 是遮蔽，不是构建问题。

## 运维陷阱

- **venv 的 CPython 3.12.16 缺 memfd 封存常量——真实权重到位后会在建 arena 时炸**。
  `/opt/dsv100-tools/python/bin/python3.12`（Clang 23.1.3 构建）的 builtin `fcntl`
  没有 `F_ADD_SEALS`/`F_GET_SEALS`/`F_SEAL_*`（系统 python3.13.5 有）。
  `vllm/utils/shared_host.py:72` 在 `SharedHostArena.create()` 里读 `F_ADD_SEALS`，
  所以第一个 Engram 行缓冲或 packed-KV host arena 就会 `AttributeError`。
  这个缺陷直到真实权重到位才暴露：它发生在权重解析**之后**，之前假分片的
  `cannot reshape` 先一步把启动打断，把它挡住了。
  修法：`sitecustomize.py` 写入 venv 的 site-packages（每个解释器启动自动加载，
  spawn 子进程同样生效），不改引擎源码——源码树的 `git write-tree` 必须保持
  `e082b9540245`。已收入 `install-offline.sh` 的 `fcntl` 阶段，并在 `verify`
  里用**真实封存一次**（`F_GET_SEALS=7` 且增长被拒）而不是只查常量名。
- **`ctypes.CDLL` 加载 v41* 库前 MUST 先 `import torch`**：它们链到 `libc10.so`，
  否则 `OSError: libc10.so: cannot open shared object file`。引擎走
  `torch.ops.load_library` 天然满足，自写诊断脚本很容易踩。
- **`pkill -f` / `pgrep -f <pattern>` 会匹配并杀掉远程 shell 自身**。
  方括号技巧（`awk '/[p]attern/'`）只在 pattern 不出现在脚本自身路径时有效：
  本轮要杀的是 `/opt/dsv100-bundle/scripts/after-download.sh`，而 `bash -c` 的命令行
  里必须写出这个路径，于是 `[a]fter-download` 照样匹配。可靠做法是用 python 扫
  `/proc`，显式跳过 `argv[:2] == ["bash", "-c"]`。
- **`nohup setsid ... &` 经 SSH 启动会被立刻杀掉**。用
  `(setsid nohup ./script.sh > /dev/null 2>&1 </dev/null &)`。
- **`start-pp2.sh` 曾把 `PROFILE` 写死，调优变体根本选不中**。旧行是
  `PROFILE=serve-pp2.yaml bash run_serve.sh ...` —— 赋值在命令前，外部
  `PROFILE=xxx.yaml` 被无条件覆盖，`run_serve.sh:22` 的
  `${PROFILE:-$V41PKG_DEFAULT_PROFILE}` 永远取不到传入值，
  `repo/engine/configs/serve-pp2-mbt16384.yaml` 这类变体是够不着的。
  现已改为 `profile=${PROFILE:-serve-pp2.yaml}` 再 `PROFILE="$profile"` 透传；
  A/B 时务必确认 `boot gate` 那行打印的 profile 就是你想要的那个。
- **跨卡 CUDA 测试 MUST 用 `timeout` 包裹** + 每轮 `cudaDeviceSynchronize()`
  （已两次挂死整机）。
- **写 shell 脚本后 MUST `bash -n`**：本轮 `dlseg.sh` 第 61 行多一个右括号，
  但脚本被 `nohup` 吞掉输出，直到损坏 94 GB 数据才暴露。
- **下载器 MUST `sync -f`**：不干净关机曾蒸发 21.9 GB 已完成数据。
- **`/opt/dsv100-engine/models/gguf` 是指向 `/opt/dsv100-models/gguf` 的
  符号链接**，两者是同一个目录。在那里放测试用的替身分片会直接写进下载目录，
  与正在运行的 `aria2c` 抢同一个文件名。测试替身一律建在 `/tmp` 下的独立目录。
- **`/tmp` 是 189 GiB tmpfs（占用的是宿主 RAM）**，`cp` 两份 39 GB 分片曾把
   `/tmp` 塞到 100%。构造测试分片集用 `ln -s`，不要 `cp`；跨设备（`/tmp` 与
  `/opt`）无法 `ln` 硬链接，会报 `Invalid cross-device link`。
- **下载中的分片头部是完整的**：`aria2c` 先写稀疏文件再填内容，所以头部解析与
  张量名契约检查都会通过，直到加载到缺失的张量才报
  `cannot reshape array of size 90696128 into shape (384,2304,1120)`。
  `preflight-weights.sh` 因此用精确字节尺寸而不仅仅是头部做门禁。
- **下载中的分片头部是完整的**：`aria2c` 先写稀疏文件再填内容，所以头部解析与
  张量名契约检查都会通过，直到加载到缺失的张量才报
  `cannot reshape array of size 90696128 into shape (384,2304,1120)`。
  `preflight-weights.sh` 因此用精确字节尺寸而不仅仅是头部做门禁。
- **`stat -c %s` 不能当下载进度用**：`aria2c` 预分配后 `st_size` 立即就是
  **最终长度**。片 00003 在实占仅 6.67 GB 时 `st_size` 已报 37 GB，据此判定
  “已下完”会直接去哈希一个残缺文件。可靠判据是三条同时成立：
  `st_size == 预期字节数`、`st_blocks * 512 >= st_size`（无空洞）、
  且 `*.aria2` 控制文件已删除（aria2c 完成时才删）。进度统计用 `st_blocks*512`。
- **`uv` 不在 PATH**，用
  `/opt/dsv100-tools/uv-x86_64-unknown-linux-gnu/uv --python /opt/dsv100-engine/.venv-pp2/bin/python`。
- **venv 里没有 pip**（`No module named pip`）；`uv pip freeze` 输出 `@ file:///...`
  格式，`torch` 是 `torch @ https://mirrors.nju.edu.cn/...whl`。

## KV 内存几何（`V41PackedKV`，实测）

长上下文**不靠** `kv-cache-memory-bytes: 268435456`（256 MiB）。`VLLM_V41_PACKED_KV=1`
时 `model.py:881` 建 `V41PackedKV`，每个 PP stage 一组，按该 stage 自己的 KV source 层分槽：

| stage | KV source | ratio | host arena | GPU 侧（hot + index） |
|---|---|---|---|---|
| 1（层 0-19） | 2 / 8 / 14 | 2 | 0.21 GiB | 0.26 GiB |
| 2（层 20-39） | 20 | 1 | 0.14 GiB | 0.17 GiB |

`C_ROW=288`、`I_ROW=68`；`rows = max_len // ratio + 1`，`max_len=524288`。
三处 host arena 都由 `_share_arena` → `SharedHostArena.create` 建立，
**因此都要 memfd 封存**——这正是 `fcntl` 缺常量那个缺陷会炸的地方，且三处都在
权重解析之后、第一次真正用到 KV 时才触发。

`VLLM_V41_KV_HOT_POSITIONS=524288` 是贴边取值：`hot_rows = max(1, HOT//ratio)`，
比值全部满足 `hot_rows = rows - 1`（262144 / 524288 vs 262145 / 524289），
staging 缓冲因此只剩 1 行。**不要随手调大** `KV_HOT_POSITIONS` 或 `max-model-len`——
一旦 `hot_rows >= rows`，staging 变 `None`，冷行就没有中转区了。

## 起服前的静态验证（不需要四片齐全）

权重没到齐时，以下几项已经可以实证，且都能提前发现真问题：

| 项目 | 验证方式 | 实测结果 |
|---|---|---|
| PP 切分唯一性 | 对 40 层穷举 `pp_split_problem` | **只有 split=20 合法**；19 报「not a KV source layer」，21 同样。kv_source=`(2,8,14,20)`，engram=`(1,14)`，20 层后 ratio 全 1 |
| PP4 被拒 | `get_pp_indices(40,r,4)` 的边界 10/30 | 均非 KV source → 引擎会 `ValueError`，PP4 不可用 |
| DSpark 落点 | `dspark_target_layer_ids=[37,38,39]` 必须落在最后 stage | PP2 最后 stage `[20,40)` → 通过 |
| KV arena 实分配 | 在 V100 上真建 `_share_arena` | stage1 **226,493,280 B (0.211 GiB)**、stage2 **150,995,232 B (0.141 GiB)**，与公式逐字节吻合 |
| memfd 封存 | `F_GET_SEALS` + 试图 `ftruncate` | `seals=7`（SEAL/SHRINK/GROW 全置），`ftruncate` → `EPERM` |
| 真实 Engram sidecar | `engram_table_specs` + `SharedEngramOwner` | 110,595,290,816 B → 2 表，offset `416` / `55,296,888,608`，rows `384006168`/`384016682`；两表**恰好填满文件**（末端 = 文件末尾），RSS 仅 0.73 GB |
| 已完整片 2 的张量 | `GGUFReader` 头 + 适配器 `expected_shapes()` | 36/36 键命中，**0 处形状不符**，类型 IQ1_M×19 / IQ2_XXS×12 / IQ2_XS×5 |
| 开关有效性 | 对 2312 个 `.py` 做字符串审计 | 32/33 显式读取；仅 `NCCL_P2P_LEVEL` 无字面量匹配（NCCL 自身消费） |
| `TOPK_SEG` | `index_topk.SEG` 导入期取值 | `rec.env` 设 1024 → `SEG=1024`；`9999` → `ValueError`（合法值 1024/2048/4096/8192） |

Engram 两表填满文件的等式值得单记，它比 sha256 更强——证明头部声明的 `rows` 与磁盘字节精确对应：

```
416 + 384006168*144          = 55296888608   ← 表 1 起点
55296888608 + 384016682*144  = 110595290816  ← 文件末尾
```

## 首次起服遇到的三个真实缺陷（均已修复）

权重到齐后第一次起服并不是一次通过。三个问题都出在脚本层，不在引擎：

### 1. `preflight-weights.sh` 把自己的校验标记当成分片

`find -name '*-00001-of-00004.gguf'` **会匹配以点开头的文件**，而下载器留下的
`.verified-<family>-00001-of-00004.gguf`（65 字节）同样以该后缀结尾，且排序在前。
于是 `base` 变成 `.verified-<family>`，四个分片路径全部指向 65 字节的标记：

```
FAIL size 65 != 39075714624 (0% downloaded, or truncated)   ×4
WEIGHT LAYOUT INCOMPLETE OR INVALID
```

**在四片完好、sha256 全通过的情况下报了 FATAL。** 改用 bash 路径 glob
（`*` 不匹配开头的点），并增加「多于一个家族就报错」的保护，不再静默取第一个。
`verify-tensor-coverage.py` 未受影响——Python 的 `glob` 本身跳过点文件，
实测 `find` 返回 2 个、`glob` 返回 1 个。

### 2. `v41prefmoe.so` 从未被安装到 site-packages

`gguf_prefill_iq.py:71` 用 `Path(__file__).with_name('v41prefmoe.so')`，
**按模块自身所在目录解析，且没有任何 `VLLM_V41_*_LIB` 可以重定向**。
而 `PYTHONPATH` 中 site-packages 排在 src-pp2 之前，`install-offline.sh` 却只把
`.so` 构建到 `benchmarks/.../build/`，`phase_verify` 检查的也是 src-pp2 下那个
从未被加载的副本——检查通过，然后是启动时在 `determine_available_memory` 里炸：

```
RuntimeError: Worker failed with error 'Enabled prefill IQ requires
  .../site-packages/vllm/model_executor/layers/quantization/v41prefmoe.so'
```

修复：`phase_libs` 增加复制到 site-packages 的步骤；`phase_verify` 改查实际加载
的那个路径，并**功能性**验证模块可导入且 `torch.ops.v41prefmoe.gemm` 已注册。

另外三个库不受影响：`v41idx`/`v41pidx` 由 `rec.env` 的绝对路径指向 src-pp2，
`v41k` 由 `env.sh:26` 的 `VLLM_V41K_LIB` 指向 src-pp2（默认相对路径不生效，
但该变量已导出，且只在 `VLLM_V41_SWAP_FREE/INPLACE` 开启时才加载）。

### 3. `bench.sh` / `determinism.sh` 的探活条件过窄

`/health` 返回 **200 且响应体为空**。两个脚本原本嗅探响应体里的
`max_model_len`/`ok`/`OK`，于是对着一台健康运行的服务报
`is not serving; start it first`。改为匹配 HTTP 状态码。

## 测量协议：确定性检查必须先预热前缀缓存

`determinism.sh` 初版以第一次运行作基线，结果 `think` 用例**每次都**失败，且失败形态恒定：

```
run 1: sha256 31964a5b...  (reference)
run 2: sha256 1581cab1...  DIFFERS
run 3: sha256 1581cab1...  DIFFERS   ← 2 与 3 彼此相同
```

这不是随机性。同一提示连发 5 次全部一致；但只要中间插入一个**别的**请求，
下一个该提示的结果就变了。首 token 相同（`We`），logprob 不同
（`-0.001827` vs `-0.001226`）——差异在 prefill 数值，不在采样
（`temperature=0`）。

原因是命中与未命中前缀缓存走不同的 prefill 路径。**因此每个用例必须先发一次
丢弃请求预热，再比较后续运行。** 该协议在 3 轮、每轮之间主动扰动缓存的条件下
实测稳定。`determinism.sh` 已改为这个顺序。

## 实测基线（8×V100 SXM2，TP4×PP2，`serve-pp2.yaml`）

```
TAG        SHAPE       P_TOK     C_TOK   TTFT_ms       TOK/S
baseline   code           32       256    2568.0      198.89
baseline   json           34        33     785.6      137.21
baseline   prose          25       256     741.5       96.95
```

长上下文：

```
REQ_TOK       P_TOK     C_TOK  PREFILL_s      TOK/S RESULT
8192          11008         3       8.62      10.53 OK
65536         87943         3      24.20      14.31 OK
262144       351733         3     120.73      10.28 OK
```

`smoke.sh` 全项通过（11 个 worker、33 个开关、无 traceback、greedy 输出 `SMOKE OK`）。
