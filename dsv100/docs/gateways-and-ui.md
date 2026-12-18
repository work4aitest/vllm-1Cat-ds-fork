# 网关与 Web UI 部署（gpu19，2026-11-26）

运行时基础见 `docs/docker-runtime.md`。本文记录三套 LLM 网关与四套 Web UI 的部署、
端口、凭据、离线归档与已知限制。

## 端口与访问

| 服务 | 端口 | 路径/说明 |
|---|---|---|
| LiteLLM Proxy | `18200` | OpenAI 兼容；`Authorization: Bearer sk-litellm-master-local` |
| LiteLLM 管理 UI | `18200/ui` | `admin` + `/opt/dsv100-gateways/litellm-secrets.env` 中的 `UI_PASSWORD` |
| SMG (Shepherd) | `18100` | OpenAI 兼容；**无 Web UI**，1.13 也没有 API key 参数 |
| Higress 网关 | `18300` | OpenAI 兼容；ai-proxy wasm 2.0.4，路由 `deepseek-v4.1-flash` |
| Higress 控制台 | `18301` | Web 控制台，无 TLS |
| Open WebUI | `8080` | 已接 `127.0.0.1:18042/v1` |
| Portainer | `9000` / `9443` | Docker 管理；admin 密码见 `/opt/dsv100-ui/portainer-admin-password` |
| AnythingLLM | `3001` | Generic OpenAI provider |
| LobeHub (v2) | `3210` | Postgres(ParadeDB) + MinIO；`/opt/dsv100-ui/lobehub-secrets.env` |
| MinIO S3 | `19000`（S3）/ `19001`（控制台） | LobeHub 文件/知识库后端，bucket `lobehub` |
| LobeChat v1（legacy） | 3210 | compose profile `legacy`，已停用 |
| LibreChat | `3080` | **未部署**（镜像未取到，见下） |

vLLM 只监听 `127.0.0.1:18042`。容器无法直接访问宿主 loopback，因此增加：

```
dsv100-vllm-bridge.service  socat TCP-LISTEN:18043,bind=172.17.0.1 -> 127.0.0.1:18042
```

所有桥接网络容器统一用 `http://172.17.0.1:18043/v1` 作为上游；host 网络的
LiteLLM / SMG 仍用 `127.0.0.1:18042`。

## 镜像与来源

| 组件 | 实际镜像 | 来源 |
|---|---|---|
| SMG | `lightseekorg/smg:1.13.0` | Docker Hub（1.15.0 仅在 GHCR，本网络不可达） |
| LiteLLM | `ghcr.io/berriai/litellm:main-stable` | GHCR，经华为 SWR 缓存拉取 |
| LiteLLM DB | `postgres:17` | Docker Hub，经华为 SWR |
| Higress | `higress-registry.cn-hangzhou.cr.aliyuncs.com/higress/all-in-one:latest`（2.2.6） | 阿里云 registry，速度正常 |
| AnythingLLM | `mintplexlabs/anythingllm:latest` | Docker Hub，经华为 SWR |
| LobeHub v2 | `lobehub/lobehub:latest` | Docker Hub，经华为 SWR（当前 2.3.x） |
| ParadeDB | `paradedb/paradedb:latest` | Docker Hub，经华为 SWR（LobeHub 需要 `pg_search`） |
| LobeChat v1 | `lobehub/lobe-chat:latest` | 旧缓存 1.51.3，仅 legacy profile |
| MongoDB | `mongo:7.0` | Docker Hub，经华为 SWR |
| Open WebUI | `ghcr.io/open-webui/open-webui:v0.13.5` | GHCR，经 daocloud |
| Portainer | `portainer/portainer-ce:2.45.4` | GitHub release + Docker Hub |

网络绕行结论（实测）：Docker Hub / GHCR 直连超时；`ghcr.nju.edu.cn` 会 503；
`docker.m.daocloud.io` / `docker.1ms.run` 可用但常被限速到 60–70 KB/s；**华为 SWR
`swr.cn-north-4.myhuaweicloud.com/ddn-k8s/<registry>/<repo>:<tag>` 最快（2–10 MB/s）**，
但只覆盖其已缓存仓库；LibreChat 不在其中，daocloud 白名单也拒绝。

## 配置要点

- `litellm-config.yaml`：`hosted_vllm/deepseek-v4.1-flash` → `http://127.0.0.1:18042/v1`；
  `LITELLM_OFFLINE_MODE=true`、`disable_model_info_refresh: true`，避免启动时外联。
- SMG 1.13.0 **不支持** `--webrtc-stun-server`、`--api-key`、`--tenant-api-key`；
  compose 中只保留 `--host/--port/--worker-urls/--policy/--disable-tokenizer-autoload`。
- Higress：
  - `/data` 目录**第一次必须为空**，否则镜像跳过默认配置播种，Envoy listener 一直
    `warming`、不监听端口。
  - 内置 ai-proxy 版本是 **2.0.4**，`WasmPlugin.spec.url` 必须指向
    `http://localhost:8002/plugins/ai-proxy/2.0.4/plugin.wasm`；写 1.0.0 会 404，
    listener 同样卡在 warming。
  - Envoy 实际监听 `GATEWAY_HTTP_PORT`（18300），所以 compose 映射 `18300:18300`，
    不是 `18300:8080`。
  - 静态上游在 `data/mcpbridges/default.yaml`，路由在 `data/ingresses/`，
    插件在 `data/wasmplugins/`。
- 所有 UI 容器都指向 socat 桥 `172.17.0.1:18043`，不使用 host 网络。

## 离线归档与恢复

镜像归档在 `/opt/dsv100-bundle/containers/`，`SHA256SUMS` 覆盖全部 `.tar.gz`：

```
higress-all-in-one-latest.tar.gz
litellm-main-stable.tar.gz
smg-1.13.0.tar.gz
anythingllm-latest.tar.gz
lobechat-latest.tar.gz
mongo-7.0.tar.gz
open-webui-v0.13.5.tar.gz
portainer-ce-2.45.4.tar.gz
portainer-2.45.4-linux-amd64.tar.gz   # 静态二进制，非镜像
```

恢复：

```bash
bash /opt/dsv100-bundle/scripts/install-gateways-offline.sh all
```

网络不稳时用 `docker compose up -d --pull never`，强制只用本地镜像，避免
compose 顺手去 registry 校验/拉取而卡住。

脚本校验 `SHA256SUMS` → `docker load` → 写 `/opt/dsv100-gateways` 与 `/opt/dsv100-ui`
配置 → `docker compose up -d` → 校验各端口。

## 验证记录

- LiteLLM：`GET /v1/models` → `200`，返回 `deepseek-v4.1-flash`。
- SMG：进程与端口正常；引擎停机时返回
  `503 {"code":"no_models_available"}`（worker 未就绪）。
- Higress：引擎在线时 `GET /v1/models` → `200`；引擎停机后 → `503`。
- AnythingLLM：`/` → `200`，容器 `healthy`。
- LobeHub v2：`/` → `302`，跟随跳转 `200`；启动日志 `Gateway: Started successfully`。
- Portainer：`/api/status` 200，`POST /api/auth` 200（admin 已预置）。
- Open WebUI：`healthy`，容器内 `GET 127.0.0.1:18042/v1/models` 曾返回模型列表。

## 已知限制

1. **LibreChat 未部署**：镜像 1 GB，Docker Hub/GHCR 直连不可用，SWR 无缓存，
   1ms 镜像约 70 KB/s（≈4 小时）。`deploy/ui/competitors.yaml` 已把它放进
   `librechat` profile，网络恢复后 `docker pull librechat/librechat:latest`
   再 `docker compose --profile librechat up -d` 即可。
2. **SMG 版本 1.13.0**：Docker Hub 的 `latest` 实际是 1.14.0，1.15.0 只在 GHCR；
   文档中的 `--api-key`/`--tenant-api-key` 在 1.13 不存在，当前网关无鉴权。
3. **LobeHub v2 依赖 ParadeDB + 完整 S3 配置**：
   - 普通 `postgres` 镜像迁移时报 `pg_search.control` 缺失；数据目录须 `chown 999:999`。
   - **S3 变量必须成套**（`S3_ENDPOINT`/`S3_BUCKET`/`S3_ACCESS_KEY_ID`/`S3_SECRET_ACCESS_KEY`）。
     只给 `S3_ENDPOINT` 会让每次 `user.getUserState` 抛
     `S3 environment variables are not set completely`，前端表现为所有页面空白/刷不出来。
     现已部署本地 MinIO（`minio/minio`，bucket `lobehub`，路径风格）。
   - **onboarding 门禁**：注册后未完成 `/onboarding/classic` 前，所有路由都会重定向回引导页，
     这是“功能刷新不出来”的第二个原因。
4. **Portainer 初始化超时**：镜像默认只给 5 分钟创建 admin，超时后必须重启。
   现通过 `--admin-password-file=/opt/dsv100-ui/portainer-admin-password` 预置
   admin，重启也不会再进超时态；登录后请立即改密。
5. **Higress standalone**：官方声明 Docker Compose 模式不适合大规模生产；
   `/v1/models` 由 ai-proxy 透传，主验证路径应使用 `/v1/chat/completions`。
6. **LiteLLM 管理 UI**：现已接 `postgres:17`（127.0.0.1:5433）并提供 `/ui`；
   模型、虚拟 key、用量在 UI 里管理。首次登录用 `UI_USERNAME`/`UI_PASSWORD`，
   登录后应创建个人 `proxy_admin` 并设置 `disable_env_credential_login: true`。
7. **SMG 无 Web 配置界面**：v1.13/1.15 都只有 API 与控制面包（`/workers`、
   `/metrics`、CLI 参数），没有类似 Higress Console 的页面；配置需走启动参数或 HTTP API。
8. **vLLM 引擎当前不可用**（非本次网关变更导致）：GPU2（PCI `8c:00`）在
   13:21 记录 Xid 48/171 HBM 不可纠正 DBE，GPU recovery action 置位；
   单卡复位后引擎仍报 `CUDA-capable device(s) is/are busy or unavailable`，
   按项目既有记录需要整机重启。GPU 由另一 agent 处理，本次未动。
