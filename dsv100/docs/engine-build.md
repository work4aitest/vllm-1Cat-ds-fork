# 引擎构建实录（2026-11-20 / 21，gpu19）

## 结果

| 产物 | 路径 | 大小 | 状态 |
|---|---|---|---|
| vLLM wheel | `/opt/dsv100-engine/wheel/1cat_vllm-1.5.2.dev1277+ds41v100.fork4card-cp312-cp312-linux_x86_64.whl` | 284,658,096 B | rc=0 |
| `v41idx.so` | `src-pp2/benchmarks/deepseek_v41/v41idx/build/` | 193 K | rc=0，67 s |
| `v41pidx.so` | `src-pp2/benchmarks/deepseek_v41/v41pidx/build/` | 230 K | rc=0，63 s |
| `v41prefmoe.so` | `src-pp2/vllm/model_executor/layers/quantization/` | 1.6 M | rc=0，74 s |
| `v41k.so` | `src-pp2/benchmarks/deepseek_v41/v41k/build/` | 6.3 M | rc=0，160 s |
| `dspark-v41/` | `/opt/dsv100-models/dspark-v41` | 7.93 GB | `{"tensors":2401,"payload_bytes":7932874632,"weight_conversion":false}` |

`cuobjdump` 实证只含 sm_70：`_C.abi3.so` 72×sm_70 + 4×sm_75（无 sm_80+）；
`_vllm_fa2_C.abi3.so` 12×sm_70；`v41k.so` 1×sm_70。

四个手建库的**运行时实证**（不只是编译成功）：

- `cuobjdump -lelf` 每个库都**只有 1 个 sm_70 cubin，无 PTX 回退**——
  在 V100 上是原生 SASS，不会走 JIT 慢路径。
- `torch.ops.load_library()` 全部成功注册，按其真实算子名解析：
  `v41idx::index_scores_tiled`、`v41pidx::index_head_sum`、
  `v41k::index_scores_decode`、`v41prefmoe::{gemm,resources}`。
- `v41prefmoe.resources(cuda_anchor)` 已在真 V100 上执行并返回非空资源表
  （每层 `[codec, slot, tile, bytes, threads, ...]` 六元组）——
  这是内核真的跑起来的最强证据。

**加载顺序约束**：这些库链到 `libc10.so`，直接 `ctypes.CDLL` 会报
`OSError: libc10.so: cannot open shared object file`。必须先 `import torch`
让符号就位。引擎走 `torch.ops.load_library`，天然满足这一点；
但 ad-hoc 诊断脚本很容易踩坑。

## 本轮的六个实证发现

### 1. vLLM wheel 必须 vendor 化**三个** FetchContent 依赖，不是一个

缺任何一个就永久卡在 GitHub（`codeload.github.com` 在 gpu19 上 DNS 失败，
直连 GitHub 约 96 KB/s）：

```bash
export VLLM_CUTLASS_SRC_DIR=/opt/dsv100-engine/vendor/cutlass
export TRITON_KERNELS_SRC_DIR=/opt/dsv100-engine/vendor/triton/python/triton_kernels/triton_kernels
export VLLM_FLASH_ATTN_SRC_DIR=/opt/dsv100-engine/vendor/fa-src
```

成功日志必须出现这三行，缺任何一行说明 vendor 没生效：

```
-- The VLLM_CUTLASS_SRC_DIR is set, using /opt/dsv100-engine/vendor/cutlass for compilation
-- [triton_kernels] Fetch from /opt/dsv100-engine/vendor/triton/python/triton_kernels/triton_kernels
-- vllm-flash-attn is available at /opt/dsv100-engine/vendor/fa-src
```

### 2. `VLLM_FLASH_ATTN_SRC_DIR` 会**跳过** 5 个 SM70 补丁

`cmake/external_projects/vllm_flash_attn.cmake` 的两个分支里，`SOURCE_DIR`
分支不执行 `PATCH_COMMAND` 列表 → 5 个补丁静默丢失。MUST 手工先打：

```bash
cd /opt/dsv100-engine/vendor/fa-src
for p in pipeline splitkv3 k_pingpong gqa_arch splitkv_n; do
    patch --batch --forward -p1 -l -i \
      /opt/dsv100-engine/src-pp2/cmake/patches/sm70_flash_attn_d256_$p.patch
done
```

（`splitkv3` 偏移 28 行，`k_pingpong` fuzz 2，其余干净；全部 rc=0。）

### 3. `triton_kernels` 不在 triton wheel 里

`triton-3.5.1` wheel 内 `triton_kernels` 条目数 = 0（`zipfile` 验证）。
只能从 git 仓库取 `python/triton_kernels/triton_kernels`（20 个条目）。
`TRITON_KERNELS_SRC_DIR` 语义是 `${triton_kernels_SOURCE_DIR}/` 直接拼，
所以要指到最内层目录。

### 4. gitee 的 triton 镜像不完整

`https://gitee.com/mirrors/triton` 的 `python/` 目录为空，clone 出来不可用。
用 `https://atomgit.com/triton-lang/triton.git`（v3.5.1，30 MB，完整）。

注意 cmake 要的是 **v3.5.1**，而 venv 里装的是 triton **3.6.0**（仅运行期用）。

### 5. `_vllm_fa2_C` 在 `vllm.vllm_flash_attn` 子包下

不是顶层 `vllm._vllm_fa2_C`。site-packages 内共 17 个 `.so`。

### 6. 构建脚本 MUST `flock`

本轮真实发生两个 build 实例并发写同一 build 目录，日志交错、结论误导。

## `v41k` 卡死的真因：手工预建了 `build/lock`

`torch.utils.cpp_extension` 的 `file_baton` 用 `O_CREAT|O_EXCL` 建
`<build_directory>/lock`：

- **目录不存在** → `FileNotFoundError`（rc=1）
- **锁文件已存在** → `try_acquire()` 返回 False → `_jit_compile` 进入
  `while` 轮询 + `time.sleep`，**无限等待且无任何输出**，nvcc 从不启动

症状：Python 进程 65 线程全部 `futex_wait_queue`，主线程
`hrtimer_nanosleep`（syscall 230 = `clock_nanosleep`），
`build/` 下只有那个 0 字节 `lock`，没有 `.o` / `.so` / `build.ninja`，
`timeout` 到点 rc=124。

修复：**只建目录，NEVER 预建锁文件**。

```bash
mkdir -p .../v41k/build && rm -f .../v41k/build/lock
```

修复后 160 秒构建完成。

## 路径遮蔽陷阱

`env.sh` 把 site-packages 放在 `PYTHONPATH` **最前**，且 `cd $RUN`，
因为：`src-pp2/vllm/` 是源码树，没有 `_C` / `_C_gguf`；`python -m` 会把
工作目录排在 `PYTHONPATH` 之前。手工验证时若 `cd src-pp2`，
`import vllm._C` 必然失败 —— 这是遮蔽，不是构建问题。

## 构建环境（全部必需）

```bash
export CUDA_HOME=/usr/local/cuda-12.8
export PATH=/opt/dsv100-engine/.venv-pp2/bin:$CUDA_HOME/bin:$PATH
export CC=gcc-14 CXX=g++-14
export TORCH_CUDA_ARCH_LIST=7.0
export CMAKE_CUDA_ARCHITECTURES=70
```

## 校验和（`/opt/dsv100-bundle/artifacts/SHA256SUMS`）

```
a22dff0ff8937e3e524eadb0488500140205139be99447f7b994e01b39544bcd  libs/v41idx.so
61b70bdf2e44b5253bc376946df827096f43ee9e94aa254e1b1dbf51725b935b  libs/v41k.so
0f2ccfc93adbe891f5abe6e6b43720a2513c9e84596758b4c50652fd18898e5d  libs/v41pidx.so
9a410307b6aefae6f031a7328ba158fd7adcaa5ab01984244b48b488e39def04  libs/v41prefmoe.so
dbd6bebdcbafe3cfa65a8f4b037dae4adde50487728c795c3e3900598df49c3e  wheel/1cat_vllm-1.5.2...+ds41v100.fork4card-cp312-cp312-linux_x86_64.whl
30174fcdc0b5ca07e0365acd169fdd41c05ce292b95d136d4ca50f7ed6bf579b  requirements-lock.txt
```

库构建**不**字节可复现（路径嵌进 `.so`）；补丁保证的是同源码、同 flag。

## vendor 溯源（`/opt/dsv100-bundle/artifacts/vendor-provenance.txt`）

| 目录 | 版本 | commit | 来源 |
|---|---|---|---|
| `vendor/cutlass` | v4.4.2 | `da5e086dab31d63815acafdac9a9c5893b1c69e2` | `gitee.com/mirrors_NVIDIA/cutlass`，94 s |
| `vendor/triton` | v3.5.1 | `0add68262ab0a2e33b84524346cb27cbb2787356` | `atomgit.com/triton-lang/triton`，30 MB |
| `vendor/fa-src` | — | `c2eda5e6115b98c3ba4bfd181570668742eece22` | `github.com/zhinianqin/flash-attention-v100`，约 8 min |
| `vendor/fa-src/csrc/cutlass` | — | `62750a2b75c802660e4894434dc55e839f322277` | `atomgit.com/NVIDIA/cutlass`，174 MB |

**FA 子模块的 cutlass 不是 v4.4.2 的 `da5e086d`**，是 `git ls-tree HEAD csrc/cutlass`
钉的 `62750a2b` —— 权威值是后者。

## 下载器加固（2026-11-21，缘于 94 GB 数据损坏）

`dlseg.sh` 原有两个缺陷，叠加导致数据损坏：

1. 两个 `dlseg.sh` 实例并发跑同一输出，各自的 32 个子 shell 写同一
   `segNNN.tmp`；`curl -o` 会先 `O_TRUNC`，两写者交错 → 坏数据；
   `cat tmp >> seg` 把坏数据固化进 seg 文件。
2. 无输出级锁，重试路径可叠加实例。

修复：
- `exec 8>"$DIR/.lock"` + `flock -n 8`，第二个实例立刻退出。
- `.tmp` 文件名加 `$$`：`tmp="$f.tmp.$$"`，永不共享在途文件。

另：原脚本第 61 行有语法错误（`i=$((i+1)))` 多一个右括号），
`bash -n` 才暴露 —— 写脚本后 MUST `bash -n`。

**症状识别**：`ps` 里同一 `segNNN.tmp` 有两个 `curl`，且其中一个父进程是 1
（孤儿），说明重试叠加。速率会掉到约 1.2 MB/s（单实例正常约 11.6 MB/s）。

### 第三个缺陷：用 `grep` 校验二进制载荷（2026-11-21，片 2 空转 5 小时）

```bash
sane() { [ -s "$1" ] && ! head -c 16 "$1" | grep -qE '(<|Found|Not Found|error)'; }
```

本意是拦截 HTML 错误页，但作用在**二进制**下载上。16 个随机字节里出现
`0x3c`（`<`）的概率约 6%，再加 `Found`/`error` 里的 ASCII 字节，几乎每个
段都会命中一次。命中后该段被 `rm -f "$tmp"` 丢弃，**已下载的整段白下**。

实测：片 2 的 seg017 在 803,734,161 B 处反复重拉，`.tmp` 每次涨到约 390 MB
就被判非法丢弃，循环 5 次、空转 5 小时，`seg017` 一字节没涨。判据错在
「看内容」而不是「看状态码」。

修复：用 `curl -w '%{http_code}'` 取代内容嗅探，并额外拦截续传陷阱 ——
非零偏移收到 `200` 说明服务器忽略了 `Range`、正在发整份文件，追加会污染
该段：

```bash
meta=$(curl -sSL ... -r "$off-$e" -o "$tmp" -w '%{http_code}' "$URL")
if [ "$meta" = 200 ] && [ "$off" -ne 0 ]; then rm -f "$tmp"; ...重试...; fi
case "$meta" in 200|206) : ;; *) rm -f "$tmp"; ...重试... ;; esac
[ -s "$tmp" ] || ...重试...   # 只有 0 字节不可用；被 speed-time 截断的前缀仍然有效
```

注意 `curl -f` 会吞掉状态码（4xx/5xx 直接以非零退出），因此去掉 `-f`，
被 `--speed-time` 杀掉时 curl 返回非零，但已写入的字节是**有效前缀**，
必须保留 —— 所以判据是「状态码对且字节数非零」，不是「curl 退出码为 0」。
实测 `-f` 下 `-w '%{http_code}'` 仍会输出 `404`（只是 `rc=22`），所以
去掉 `-f` 纯粹是为了不额外依赖退出码，状态码本身两条路径都拿得到。

**验证**：修后同一段 4 分钟内下完并 `VERIFIED`。回归用例：取 Engram 中间
偏移的 16 字节（首字节 `cd`），旧 `sane()` 判非法、新逻辑正常保存。

## 部署配置（`/opt/dsv100-engine/`）

```
run-pp2/env.sh run_serve.sh serve-pp2.yaml state/ tools/ cache/
gpus.env     DS41_GPUS_A=0,1,2,3  DS41_GPUS_C=4,5,6,7
models -> /opt/dsv100-models
engram -> /opt/dsv100-models/gguf
```

profile 的 `${ENGINE_HOME}/models/gguf/...` 与 `${ENGINE_HOME}/engram/...`
用符号链接满足，保持 profile 与上游逐字节一致。

`env.sh` 自检通过（`import vllm, vllm._C, vllm._C_gguf` 且来源是
`site-packages`）。

## 板卡分组实证

`nvidia-smi topo -m`：GPU0-3（PCI `8a:00.0`-`8d:00.0`，root complex `85`）
彼此 NV1/NV2，与 GPU4-7 之间 `NODE`。板 B = 0,1,2,3；板 C = 4,5,6,7。

**注意**：`forks/1cat-4xv100-tp4/configs/4card.env` 里写「8 卡机的 Board B 是
0,1,4,5」，那是**另一台主机**的编号，本机不适用。
