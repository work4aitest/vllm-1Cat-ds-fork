# 离线交付包（`/opt/dsv100-bundle/`）

10 GB。设计目标：在**一台同样硬件的全新机器**上，断网状态下从零重建整套引擎。

## 目录

```
/opt/dsv100-bundle/
├── packages/         3.8 GB  100 个 .deb（驱动 580.196.07、CUDA 12.8、依赖）+ SHA256SUMS
├── wheelhouse/       4.7 GB  198 个 .whl（venv 完整依赖树）+ SHA256SUMS
├── src/              1.4 GB  源码归档 + SHA256SUMS
│   ├── src-pp2-e082b9540245.tar.gz   1.14 GB，含 .git（tree 断言需要）
│   ├── vendor-cutlass.tar.gz          79 MB
│   ├── vendor-fa-src.tar.gz           76 MB（已打 5 个 SM70 补丁）
│   ├── vendor-triton.tar.gz           13 MB
│   ├── cpython-3.12.16-x86_64-install_only.tar.gz
│   └── uv-x86_64-unknown-linux-gnu.tar.gz
├── artifacts/        280 MB
│   ├── wheel/1cat_vllm-1.5.2.dev1277+ds41v100.fork4card-cp312-cp312-linux_x86_64.whl
│   ├── libs/{v41idx,v41pidx,v41prefmoe,v41k}.so
│   ├── requirements-lock.txt          199 行，原始 freeze 输出
│   ├── requirements-offline.txt       198 行，全部 `==` 钉版（离线安装用）
│   ├── SHA256SUMS
│   └── vendor-provenance.txt          四个 vendor 树的 commit
├── scripts/
│   ├── install-offline.sh             主编排脚本（check/debs/python/src/venv/fcntl/wheel/libs/verify）
│   ├── build-wheel.sh  build-v41k.sh  构建脚本
│   ├── fetch-gguf-aria2.sh            权重下载（aria2c，顺序单文件多源）
│   ├── fetch-engram-locked.sh         Engram 下载
│   ├── start-pp2.sh                   自包含 pre-flight 启动器
│   ├── smoke.sh                       起服烟测（5 段）
│   ├── bench.sh                       性能基线（TTFT + decode tok/s）
│   ├── longctx.sh                     长上下文探针（8K/64K/256K）
│   ├── envprobe.py                    读 /proc/<pid>/environ 校验开关
│   ├── selftest-smoke-probe.sh        自测 smoke 第 3 段的 /proc 扫描
│   ├── gguf-header.py                 不实体化张量的 GGUF 头部解析
│   ├── preflight-weights.sh           四片布局门禁（尺寸/符号链接/split.no/engram/embed/head）
│   ├── boot-gate.py                   起服前校验 DeepseekV41ForCausalLM 的十项硬断言（秒级）
│   ├── verify-tensor-coverage.py      张量契约（1008 键、形状、量化类型、gate/up）
│   ├── after-download.sh              四片就绪判定 + 自动校验（--wait-only 不起服）
│   ├── determinism.sh                 贪婪输出可复现性对比
│   ├── mock-openai.py                 mock 服务（无模型时自测脚本用）
│   ├── dlseg.sh  verify_segs.py       **已弃用**，仅作复盘存档
│   └── cleanup.sh
└── logs/             5.9 MB  全部构建与下载实录
```

`dlseg.sh` 不要再用于下载：它用 `grep` 嗅探二进制载荷，16 字节出现 `0x3c`
的概率约 6%，会把合法数据判为 HTML 错误页丢弃。改用 `fetch-gguf-aria2.sh`。

## `install-offline.sh`

```bash
/opt/dsv100-bundle/scripts/install-offline.sh check   # 前置条件 + tree 断言
/opt/dsv100-bundle/scripts/install-offline.sh all     # 全流程
```

阶段：`check` → `debs` → `python` → `src` → `venv` → `fcntl` → `wheel` → `libs` → `verify`。

单独跑某阶段用于排障，例如 `libs` 只重建四个 `.so`。

### 已在 gpu19 上实测通过

| 阶段 | 结果 |
|---|---|
| `check` | `check OK`（nvcc 12.8.93、uv、python、tree `e082b9540245`、FA 补丁存在、submodule `62750a2b`） |
| `verify` | rc=0：4 个库就位、`sm_70 x72`/`sm_70 x12`、导入链 `1.5.2.dev1277+ds41v100.fork4card`、`memfd sealing (F_GET_SEALS=7)`、22 项权重 sha256 全通过、`dspark-v41` 就位 |
| `venv`（等价流程） | 全新 venv `--no-index` 装 198 wheel + vLLM wheel → 201 包，`import vllm` OK，`torch 2.10.0+cu128`，8 卡可见 |
| `fcntl` | 幂等：已修则输出 `fcntl already exposes F_ADD_SEALS; nothing to do`；移走 `sitecustomize.py` 后重跑输出 `sitecustomize installed`，`F_ADD_SEALS` 从 `MISSING` 变 `1033` |

## 关键点

### 源码归档必须含 `.git`

`check` 阶段的判据是 `git write-tree` == `e082b9540245`。归档时
**NEVER** `--exclude=build`（会误伤 `requirements/build/`，实测少 4 个文件、
tree 变成 `cd2b3e10fbae`）。正确写法：

```bash
tar --exclude="./src-pp2/build" --exclude="./src-pp2/build/*" \
    -czf src-pp2-e082b9540245.tar.gz src-pp2
```

解出后 `git write-tree` 必须等于 `e082b9540245`。已验证。

### `requirements-offline.txt` 为什么另立一份

`uv pip freeze` 把三个 torch 包输出成 URL 形式：

```
torch @ https://mirrors.nju.edu.cn/pytorch/whl/cu128/torch-2.10.0%2Bcu128-cp312-...
```

这种行在 `--no-index` 下会去抓那个 URL（断网即失败）。
`requirements-offline.txt` 把它们转成 `torch==2.10.0+cu128`，198 行全部 `==`。

### wheelhouse 完整性

198 个 wheel = venv 里 199 个 dist-info 减去 `1cat-vllm`（它由
`artifacts/wheel/` 的 wheel 提供）。已用全新 venv 实测，无缺包。

### `v41k.so` 必须在目标机重建

它是 `torch.utils.cpp_extension` 构建的，与 venv 里的 torch ABI 绑定。
`libs` 阶段会在本机重编。**NEVER** 从别的机器复制。

先 `mkdir -p .../v41k/build && rm -f .../v41k/build/lock` ——
预建锁文件会让 torch 的 `file_baton` 无限轮询、nvcc 永不启动。

### 起服前先跑 `boot-gate.py`，别用四分钟试错

`DeepseekV41ForCausalLM.__init__`（`src-pp2/vllm/models/deepseek_v41/model.py:1336-1356`）
在模型初始化时 `raise ValueError`，除非十项条件同时成立。其中两项由
**`rec.env` 并不包含**的开关决定：

| 断言 | 依赖 | `rec.env` 有吗 |
|---|---|---|
| `max_model_len <= 524288` 还是 `<= 16384` | `VLLM_V41_PACKED_KV` | **没有**，`run_serve.sh:30` 追加 |
| 开了 prefix caching 就必须 `SESSION_PREFIX=1` | `VLLM_V41_SESSION_PREFIX` | **没有**，同上 |

所以只照 `rec.env` 推配置会算错上限。`boot-gate.py` 复现 `run_serve.sh` 的完整
开关集（`env.sh` → `rec.env` → 那四个追加项），再对照 profile YAML 逐项比对，
**一秒出结果**，`start-pp2.sh` 已把它接在权重预检之后、真正起服之前，失败即
`fail` 中止。

```
.venv-pp2/bin/python run-pp2/boot-gate.py [profile.yaml]   # rc=0 全通过 / 1 违规 / 2 无法判定
```

实测：默认 profile 十项全 OK；把 `max-num-batched-tokens` 改 32768、`max-num-seqs`
改 4、开 `expert-parallel`、`max-model-len` 改 1048576 后报告 **4 处违规、rc=1**。

### 权重不在离线包里

权重 248.8 GB（GGUF 138.24 GB + Engram 110.60 GB），单独管理：

```
/opt/dsv100-models/
├── gguf/    IQ2_XXS 四分片 + Engram（符号链接到 .ms.gguf）
├── base/    config + tokenizer + dspark/ 源分片
├── dspark-v41/   prepare_dspark 生成物
└── SHA256SUMS.weights   22 条，gpu19 上已验证全通过
```

`dspark-v41/` 是**生成物**，不在任何上游仓库里：

```bash
python -m benchmarks.deepseek_v41.prepare_dspark \
    --model-root /opt/dsv100-models --destination /opt/dsv100-models/dspark-v41
```

## 迁移到内网机器的步骤

1. 拷贝 `/opt/dsv100-bundle/`（10 GB）与 `/opt/dsv100-models/`（249 GB）。
2. 拷贝 `/opt/dsv100-tools/python`、`/opt/dsv100-tools/uv-x86_64-unknown-linux-gnu`
   （或从 `src/` 的两个 tarball 重建）。
3. 装 CUDA 12.8：从 `packages/` 里的 `cuda-toolkit-12-8_12.8.2-1_amd64.deb` 及其
   依赖组，装到 `/usr/local/cuda-12.8`。
4. `install-offline.sh all`。
5. 核对 `verify` 全绿，然后起服。
