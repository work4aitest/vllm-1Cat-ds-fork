# Docker 运行时与构建链（gpu19）

2026-11-26 安装。目标不是「编译 gcc」，而是为后续**把定制 vLLM（`/opt/dsv100-engine`）与
llama.cpp 封装成镜像**准备运行时：dockerd + buildx/buildkit + compose + NVIDIA 容器运行时。

## 离线交付布局

全部安装物先落盘到 gpu19 本地，断网可重装：

```
/opt/dsv100-bundle/
├── packages-docker/     13 个 .deb + SHA256SUMS
└── containers/          portainer-ce 2.45.4 / open-webui v0.13.5 的 docker-save 归档
                         + portainer 2.45.4 静态二进制 tarball + SHA256SUMS
```

安装脚本：`scripts/install-docker-offline.sh`（仓库内，同时拷入
`/opt/dsv100-bundle/scripts/`）。阶段：`check → debs → images → ui → verify`。

```bash
bash /opt/dsv100-bundle/scripts/install-docker-offline.sh all
```

## 版本与来源

| 组件 | 版本 | 下载来源 |
|---|---|---|
| docker-ce / docker-ce-cli | `5:29.9.3-1~debian.13~trixie` | `download.docker.com/linux/debian/dists/trixie/pool/stable/amd64/` |
| containerd.io | `2.4.2-4~debian.13~trixie` | 同上 |
| docker-buildx-plugin | `0.39.1-1~debian.13~trixie` | 同上 |
| docker-compose-plugin | `5.8.0-1~debian.13~trixie` | 同上 |
| nvidia-container-toolkit(-base) | `1.18.2-1` | `developer.download.nvidia.com/compute/cuda/repos/debian12/x86_64/` |
| libnvidia-container1 / -tools | `1.18.2-1` | 同上 |
| iptables / libip4tc2 / libip6tc2 | `1.8.11-2` | Debian trixie main |
| pigz | `2.8-1` | Debian trixie main |
| Portainer CE | `2.45.4` | `github.com/portainer/portainer/releases/download/2.45.4/` |
| Open WebUI | `v0.13.5` | `ghcr.io/open-webui/open-webui:v0.13.5` |

逐文件校验和：`packages-docker/SHA256SUMS`、`containers/SHA256SUMS`。

## 安装要点

1. **用 `dpkg -i` 而不是 `apt-get install --no-download`**：apt 即使带
   `--no-download` 仍会去解析 `Recommended`（`docker-ce-rootless-extras`）并尝试联网，
   在断网机上直接失败。`dpkg -i` 只依赖包内 `Depends`，本目录已备齐。
2. `nvidia-ctk runtime configure --runtime=docker` 写入 `/etc/docker/daemon.json`，
   重启 docker 后 `docker info` 的 `Runtimes` 含 `nvidia`。
3. `usermod -aG docker gpu19` 后**必须重新登录**才生效；脚本用 `sg docker -c` 规避。
4. 镜像拉取：本机到 `registry-1.docker.io` / `ghcr.io` 的 blob 连接不稳定（超时/重置），
   实际拉取走镜像站 `docker.1ms.run` 与 `ghcr.m.daocloud.io`，拉回后 retag 成规范名，
   再 `docker save` 归档。归档文件是离线恢复的唯一凭据。

## 验证（gpu19 实测）

```
$ bash /opt/dsv100-bundle/scripts/install-docker-offline.sh verify
=== verify ===
29.9.3
 Runtimes: nvidia runc io.containerd.runc.v2
gpu passthrough OK
portainer OK
open-webui OK
```

- `docker run --rm --gpus all busybox:1.36 ls /dev/nvidia0` → 通过；容器内
  `/proc/driver/nvidia/version` 为 `580.196.07`。
- `docker buildx` 离线构建：`FROM busybox:1.36` 的 Dockerfile 构建成功并运行，
  证明 buildkit 链路可用（后续封装 vLLM/llama.cpp 的基础）。
- `docker compose version` → `v5.8.0`。

## UI 栈

`deploy/ui/docker-compose.yaml`（gpu19 上 `/opt/dsv100-ui/docker-compose.yaml`）：

| 服务 | 端口 | 说明 |
|---|---|---|
| Portainer CE 2.45.4 | `9000` (HTTP), `9443` (HTTPS) | 挂载 `/var/run/docker.sock`，数据在 `/opt/dsv100-ui/portainer-data` |
| Open WebUI v0.13.5 | `8080` | `network_mode: host`，以便访问只绑回环的 `127.0.0.1:18042/v1` |

- `curl http://192.168.3.155:9000/api/status` → `{"Version":"2.45.4",...}`
- `curl -o /dev/null -w '%{http_code}' http://192.168.3.155:8080/` → `200`
- 容器内 `curl http://127.0.0.1:18042/v1/models` 返回 `deepseek-v4.1-flash`，
  即 WebUI 已能直连现有引擎。

## 已知限制

- **Open WebUI 的 RAG embedding 模型未预置**。默认 `sentence-transformers/all-MiniLM-L6-v2`
  需要从 HuggingFace 下载；本机到 HF 实测约 **51 KB/s**（90 MB 模型不可行）。
  当前以 `OFFLINE_MODE=true`、`HF_HUB_OFFLINE=1` 启动，聊天不受影响，
  「知识库/文档问答」会报 embedding 加载失败。要启用需另行离线带入该模型目录。
- 本次只装运行时，**尚未构建 vLLM / llama.cpp 镜像**（按用户要求留到后续）。
- Docker 组等价 root；`gpu19` 加入后，该账号对整机具有 root 权限。
