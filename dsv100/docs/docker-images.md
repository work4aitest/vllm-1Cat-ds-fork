# 模型容器化（gpu19，2026-11-27）

## 已调好的模型清单

| 模型 | 位置 | 运行时/并行 | 端口 | 状态 |
|---|---|---|---|---|
| DeepSeek-V4.1-Flash-1017 (GGUF IQ1_M/IQ2_XXS/IQ2_XS 混合 + Engram IQ4_NL + DSpark) | gpu19 `/opt/dsv100-models/gguf`（主权重 4 片 138.2 GB + Engram 110.6 GB，合计 249.8 GB） | 1Cat-vLLM PP2×TP4，8×V100 | 18042 | 已调好；当前因 GPU2 Xid 停机 |
| Qwen3.8-Flash-Next-NVFP4（125B MoE，MTP4） | gpu18 `/opt/dsv100-engine/models/Qwen3.8-Flash-Next-NVFP4` | 1Cat-vLLM TP4+MTP4，GPU0-3 | 18045 | 运行中 |
| Inkling-2-Mini IQ4_NL + DSpark + 视觉 | gpu18 `/opt/dsv100-engine/models/inkling-2-mini` | llama.cpp，GPU7 | 18043 | 运行中 |
| Inkling-2-Small UD-IQ3_XXS（6 分片，211 GB） | gpu19 `/opt/dsv100-models/UD-IQ3_XXS` | llama.cpp（本机 build 已就绪） | — | 未起服 |
| Laya / Inner-Jev (Jeff) 决策模型 | gpu19 `/opt/dsv100-models/decision-models` | 独立 Python 服务 | — | 仅下载，未部署 |

## 镜像

| 镜像 | 大小 | 内容 | 验证 |
|---|---|---|---|
| `dsv100/llama-sm70:2026-11-27` | 2.45 GB | llama.cpp build + CUDA 12.8 cublas/cudart + NCCL + OpenSSL 3.5 | `llama-server --version` OK |
| `dsv100/vllm-sm70:2026-11-27-thin` | 411 MB | `nvidia/cuda:12.8.1-base-ubuntu24.04` + 启动器；运行时挂载 `/opt/dsv100-{tools,engine,models}` | 容器内 `import vllm, torch` → `1.5.2.dev1277+ds41v100.fork4card` / `2.10.0+cu128`，`torch.cuda.device_count()=8` |

归档：`/opt/dsv100-bundle/containers/dsv100-llama-sm70-2026-11-27.tar.gz`（908 MB）、
`dsv100-vllm-sm70-2026-11-27-thin.tar.gz`。

## gpu18 构建实测（2026-11-27）

gpu18 已离线安装 Docker CE 29.9.3 + NVIDIA 容器运行时（复用 gpu19 的 14 个 deb），
并成功构建全量镜像：

| 项 | gpu19 | gpu18 |
|---|---|---|
| 磁盘 | INSPUR 1.6T HDD，`rotational=1` | INSPUR 446G，`rotational=1` |
| 顺序直读 1 GB | 128–274 MB/s | ~496 MB/s |
| context 传输（12 GB） | — | 40 s（IB，~300 MB/s） |
| 构建 COPY/RUN | 数小时未过 | ~2.5 min |
| 层导出/解包 | 30+ min 未完成 | 18.5 min |
| 结果 | 放弃 | `dsv100/vllm-sm70:2026-11-27`，17.7 GB |

容器内验证（`--gpus device=4`）：

```
1.5.2.dev1277+ds41v100.fork4card 2.10.0+cu128 1
```

结论：gpu18 明显更快（同一 12 GB/9 万文件上下文，约 20 分钟完成 vs gpu19 一小时
仍未完成），但瓶颈仍是 containerd 的层导出/解包，而不是单纯顺序读写。全量镜像
留在 gpu18；gpu19 继续用薄镜像。

## 为什么 vLLM 是薄镜像

先尝试把 11 GB venv + 3.7 GB 源码打进镜像。BuildKit 与 legacy builder 都能完成
context 传输，但在 **containerd 解包**阶段停滞：实测 `/var/lib/containerd` 增长约
**160 MB/min**，12 GB 需要 1 小时以上，且两次尝试都卡在同一阶段（`docker import`
同样）。这是 gpu19 的 containerd/文件系统吞吐问题，不是 Dockerfile 错误。

薄镜像保留 CUDA 基础与启动器，运行时只读挂载宿主路径（路径与镜像内一致）：
`/opt/dsv100-tools`、`/opt/dsv100-engine`、`/opt/dsv100-models`；
`run-pp2/{state,cache}` 单独读写挂载。模型本来就必须外挂（248 GB），
所以实际部署形态不变。

## 启动

```
docker compose -f deploy/images/models.yaml up -d llama-inkling-mini
docker compose -f deploy/images/models.yaml up -d vllm-deepseek
```

注意：

- DeepSeek 容器会按 `run-pp2/gpus.env` 使用 0-7 全部 8 卡；Qwen3.8 在 gpu18 用
  0-3，Inkling-2-Mini 用 GPU7，避免同机抢卡。
- `gpu19` 的 vLLM 引擎目前因 GPU2 HBM Xid 48/171 停机，容器起来后会立即失败，
  等 GPU 恢复后再起。
- llama 镜像的 `--list-devices` 在本机 build 上本来就会 abort（宿主同样），
  不影响实际起服。

## 复现

- `deploy/images/llama/Dockerfile` —— 自包含镜像，可直接 `docker build --network=none`。
- `deploy/images/vllm/Dockerfile.thin` —— 薄镜像。
- `deploy/images/vllm/Dockerfile` + `import-image.sh` —— 全量镜像的构建/导入脚本（受上述吞吐限制）。
