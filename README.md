# vllm-1Cat-ds-fork

本仓库是 [1CatAI/1Cat-vLLM](https://github.com/1CatAI/1Cat-vLLM)（现重定向至 [1CatAI/1CatRT](https://github.com/1CatAI/1CatRT)）针对
**DeepSeek-V4.1-Flash-1017 (DS1017) 在 NVIDIA Tesla V100-SXM2-32GB (SM70) 上的部署**所做的 fork 与配套资料。

本仓库**不含**模型权重、wheel 与编译产物；只含源码改动、部署配置、脚本与实测文档。

## 分支

| 分支 | 基线 | 内容 |
|---|---|---|
| `main` | 1Cat-vLLM `899e9ed33`（PR #1277） | 单机 8×V100 PP2×TP4 部署：Volta sPLIt 49+10 补丁系列（`35090cb0b`）、T07 三会话并发（5 个提交）、多模态 GGUF 路径（vision/mmproj，17 文件） |
| `native-pp4` | 1Cat-vLLM `f089b658a`（PR #1561） | 双机 16×V100 PP4×TP4 部署：上游 `native` 路线 + 5 个本地改动文件 |

`main` 相对基线的关键本地改动：

- T07 多请求路径：`vllm/v1/core/sched/v41_multi_seq.py`、`vllm/v1/worker/v41_multi_seq_runner.py` 等
- 多模态 GGUF 路径：`vllm/models/deepseek_v41/vision.py`、`mmproj.py`、`tests/models/deepseek_v41/test_vision.py`
- Engram / GGUF 相关修复：`csrc/gguf_shared_engram.h`、`vllm/model_executor/layers/deepseek_v41_engram_io.py`、`gguf_shared_protocol.py`、`gguf_loader.py`

`native-pp4` 相对 `f089b658a` 的 5 个改动文件（约 230 行 diff）：

| 文件 | 改动 |
|---|---|
| `vllm/model_executor/layers/deepseek_v41_engram_io.py` | TP rank 判定改为 `device % 4 == rank`（跨机 16 卡每节点 4 rank） |
| `vllm/models/deepseek_v41/fp8_linear.py` | `attach_q8_fused(..., keep_individual=)` |
| `vllm/models/deepseek_v41/model.py` | PP0 在 Layer 4 前分配 5 GiB HBM2 隔离带；`skip_checkpoint_weight()`；`keep_individual` 仅 PP0；`empty_cache` 仅非 PP0 |
| `vllm/models/deepseek_v41/native.py` | 加载后对非本 stage 的 `model-*.safetensors` 做 `POSIX_FADV_DONTNEED` |
| `vllm/tokenizers/deepseek_v41.py` | `tools` 并入已有 system message |

## 资料目录（`dsv100/`）

- `dsv100/README.md` —— 项目总记录（进度、已完成项、缺陷与修复）
- `dsv100/docs/` —— 构建、部署、性能、能力、并发、多模态、离线交付、迁移盘等实测文档
  - `concurrency.md` —— 双机 16 卡 PP4×TP4 多并发实测
  - `multimodal.md` —— 多模态（单机 GGUF 路径 + §9 双机 native 路径）
  - `pp4-tp4-capacity.md` —— 双机 16 卡精度上限与 2026-11-28 实装验收
  - `inference-speed-500tps.md` —— 500 tok/s 可达性评估与双机 16 卡实测锚点
  - `engine-build.md`、`deployment.md`、`benchmark.md`、`capability.md`、`offline-bundle.md`、`migration-dsv100-migrate.md` 等
- `dsv100/deploy/` —— 单机部署配置（`env.sh`、`rec.env`、`run_serve.sh`、`serve-pp2.yaml`、`start-pp2.sh`、镜像 Dockerfile、网关与 UI compose）
- `dsv100/run-native-pp4/` —— 双机 16 卡配置：`run_node.sh`、`serve-native-pp4.yaml`、`serve-native-pp4-batch-graph.yaml`、`docker-compose.yaml`、基准脚本
- `dsv100/run-pp2/` —— 8 卡运行目录配置
- `dsv100/scripts/` —— 基准、校验、安装脚本

## 关键实测数字

单机 8×V100（PP2×TP4，GGUF IQ2_XXS + Engram IQ4_NL）：

- 基线 code 32→256：**198.89 tok/s**；json 137.21；prose 96.95
- 三会话并发（T07）：聚合约 79.4 tok/s，缓存命中 44.7–89×
- MMLU 513 题：**84.60% ±1.59**（重跑 84.02% ±1.62）

双机 16×V100（PP4×TP4，原版 48 分片 Safetensors，`VLLM_V41_NATIVE=1`，100G IB）：

- 单流四题平均 **177.38 tok/s**（SQL 236.73 / Python 202.52 / B+Tree 162.70 / 散文 107.57）
- 多并发聚合：N=1 206.3 → N=2 239.1 → N=4 305.3 → **N=8 462.9 tok/s**（单路 70.3–72.0 tok/s）
- 原生多模态（`VLLM_V41_VISION=1`）：`carrots.jpeg` / `corn.jpeg` 端到端识别通过（40.9 tok/s）

（全部数字出处见 `dsv100/docs/` 各文档。）