#!/usr/bin/env bash
# Offline restore of the gateway + UI stacks on gpu19.
#
# Expects:
#   /opt/dsv100-bundle/containers/*.tar.gz + SHA256SUMS   (docker save, gzip)
#   /opt/dsv100-bundle/config/                            (deploy/ copied verbatim)
#
# Usage: install-gateways-offline.sh [all|check|images|config|up|verify]
set -euo pipefail

BUNDLE=${BUNDLE:-/opt/dsv100-bundle}
IMG="$BUNDLE/containers"
CFG="$BUNDLE/config"
GW_DIR=${GW_DIR:-/opt/dsv100-gateways}
UI_DIR=${UI_DIR:-/opt/dsv100-ui}

if [ "$(id -u)" -eq 0 ]; then SUDO=(); else SUDO=(sudo); fi
in_docker_group() { id -nG | tr ' ' '\n' | grep -qx docker; }
dk() { if [ "$(id -u)" -eq 0 ] || in_docker_group; then docker "$@"; else sudo docker "$@"; fi; }

log() { printf '=== %s ===\n' "$1"; }
die() { echo "FATAL: $*" >&2; exit 1; }

phase_check() {
    log check
    [ -d "$IMG" ] || die "missing $IMG"
    [ -d "$CFG/gateways" ] || die "missing $CFG/gateways (copy deploy/ there)"
    ( cd "$IMG" && sha256sum -c SHA256SUMS >/dev/null ) || die "image checksums failed"
    echo "check OK: $(ls "$IMG"/*.tar.gz | wc -l) archives"
}

phase_images() {
    log images
    for tarball in "$IMG"/*.tar.gz; do
        case "$tarball" in
            *portainer-2.45.4-linux-amd64.tar.gz) continue ;;   # static binary, not an image
        esac
        echo "load $(basename "$tarball")"
        dk load -i "$tarball"
    done
    # docker load keeps the SWR mirror tag; normalise the names the compose files use.
    dk tag swr.cn-north-4.myhuaweicloud.com/ddn-k8s/docker.io/lightseekorg/smg:1.13.0 lightseekorg/smg:1.13.0 2>/dev/null || true
    dk tag swr.cn-north-4.myhuaweicloud.com/ddn-k8s/ghcr.io/berriai/litellm:main-stable ghcr.io/berriai/litellm:main-stable 2>/dev/null || true
    dk tag swr.cn-north-4.myhuaweicloud.com/ddn-k8s/docker.io/mintplexlabs/anythingllm:latest mintplexlabs/anythingllm:latest 2>/dev/null || true
    dk tag swr.cn-north-4.myhuaweicloud.com/ddn-k8s/docker.io/lobehub/lobe-chat:latest lobehub/lobe-chat:latest 2>/dev/null || true
    dk tag swr.cn-north-4.myhuaweicloud.com/ddn-k8s/docker.io/library/mongo:7.0 mongo:7.0 2>/dev/null || true
    dk tag swr.cn-north-4.myhuaweicloud.com/ddn-k8s/docker.io/lobehub/lobehub:latest lobehub/lobehub:latest 2>/dev/null || true
    dk tag swr.cn-north-4.myhuaweicloud.com/ddn-k8s/docker.io/paradedb/paradedb:latest paradedb/paradedb:latest 2>/dev/null || true
    dk tag swr.cn-north-4.myhuaweicloud.com/ddn-k8s/docker.io/minio/minio:latest minio/minio:latest 2>/dev/null || true
    dk tag swr.cn-north-4.myhuaweicloud.com/ddn-k8s/docker.io/minio/mc:latest minio/mc:latest 2>/dev/null || true
    dk tag swr.cn-north-4.myhuaweicloud.com/ddn-k8s/docker.io/library/postgres:17 postgres:17 2>/dev/null || true
}

phase_config() {
    log config
    "${SUDO[@]}" mkdir -p "$GW_DIR/litellm" "$GW_DIR/litellm-db" "$GW_DIR/higress/data" \
        "$UI_DIR"/{librechat-mongo,anythingllm,lobechat,open-webui-data,portainer-data}
    "${SUDO[@]}" chown -R "$(id -un):$(id -gn)" "$GW_DIR" "$UI_DIR"
    "${SUDO[@]}" chown 999:999 "$GW_DIR/litellm-db"

    # Admin UI credentials + DB URL for LiteLLM (UI is served at /ui).
    if [ ! -s "$GW_DIR/litellm-secrets.env" ]; then
        umask 077
        printf 'DATABASE_URL=postgresql://litellm:litellm-local@127.0.0.1:5433/litellm\nUI_USERNAME=admin\nUI_PASSWORD=%s\n' \
            "$(openssl rand -hex 16)" > "$GW_DIR/litellm-secrets.env"
    fi

    # LobeHub v2 runs on ParadeDB (Postgres + pg_search); the data dir must be
    # owned by the postgres uid inside the image (999), or initdb cannot chmod it.
    "${SUDO[@]}" mkdir -p "$UI_DIR/lobehub-pg"
    "${SUDO[@]}" chown 999:999 "$UI_DIR/lobehub-pg"
    dk network create dsv100-lobehub >/dev/null 2>&1 || true
    if [ ! -s "$UI_DIR/lobehub-secrets.env" ]; then
        umask 077
        printf 'AUTH_SECRET=%s\nKEY_VAULTS_SECRET=%s\n' \
            "$(openssl rand -base64 32)" "$(openssl rand -base64 32)" > "$UI_DIR/lobehub-secrets.env"
    fi
    if [ ! -s "$UI_DIR/portainer-admin-password" ]; then
        umask 077; openssl rand -base64 12 > "$UI_DIR/portainer-admin-password"
    fi

    # MinIO backs LobeHub file uploads/knowledge base. S3_* env in the compose
    # file needs a complete set, otherwise every tRPC call 500s.
    "${SUDO[@]}" mkdir -p "$UI_DIR/minio"
    "${SUDO[@]}" chown -R "$(id -un):$(id -gn)" "$UI_DIR/minio"
    if [ ! -s "$UI_DIR/.env" ]; then
        umask 077
        printf 'MINIO_PASSWORD=%s\n' "$(openssl rand -hex 16)" > "$UI_DIR/.env"
    fi

    install -m 0644 "$CFG/gateways/docker-compose.yaml" "$GW_DIR/docker-compose.yaml"
    install -m 0644 "$CFG/gateways/litellm-config.yaml" "$GW_DIR/litellm/config.yaml"
    install -m 0644 "$CFG/ui/competitors.yaml" "$UI_DIR/competitors.yaml"
    install -m 0644 "$CFG/ui/librechat.yaml" "$UI_DIR/librechat.yaml"
    install -D -m 0644 "$CFG/gateways/higress-data/mcpbridges/default.yaml" \
        "$GW_DIR/higress/data/mcpbridges/default.yaml"
    install -D -m 0644 "$CFG/gateways/higress-data/ingresses/ai-route-vllm.internal.yaml" \
        "$GW_DIR/higress/data/ingresses/ai-route-vllm.internal.yaml"
    install -D -m 0644 "$CFG/gateways/higress-data/wasmplugins/ai-proxy-2.0.4.yaml" \
        "$GW_DIR/higress/data/wasmplugins/ai-proxy-2.0.4.yaml"
}

phase_up() {
    log up
    ( cd "$GW_DIR" && dk compose up -d )
    ( cd "$UI_DIR" && dk compose up -d )
    ( cd "$UI_DIR" && dk compose -f competitors.yaml up -d anythingllm minio lobehub lobehub-pg )
    # Create the bucket once MinIO is up (idempotent: mb fails if it exists).
    sleep 5
    MINIO_PW=$(sed -n 's/^MINIO_PASSWORD=//p' "$UI_DIR/.env")
    dk run --rm --network dsv100-lobehub -e MINIO_PASSWORD="$MINIO_PW" \
        --entrypoint sh minio/mc:latest \
        -c 'mc alias set local http://minio:9000 dsv100 "$MINIO_PASSWORD" >/dev/null && mc mb -p local/lobehub || true' \
        2>/dev/null || true
}

phase_verify() {
    log verify
    curl -fsS -o /dev/null -H "Authorization: Bearer sk-litellm-master-local" \
        http://127.0.0.1:18200/v1/models && echo "litellm OK"
    curl -fsSL -o /dev/null http://127.0.0.1:18200/ui && echo "litellm ui OK"
    curl -fsS -o /dev/null http://127.0.0.1:3001/ && echo "anythingllm OK"
    curl -fsS -o /dev/null http://127.0.0.1:3210/ && echo "lobehub OK"
    curl -fsS -o /dev/null http://127.0.0.1:18301/ && echo "higress console OK"
    # SMG and Higress answer 503 while no worker is registered; check the socket.
    for p in 18100 18300; do
        if (exec 3<>"/dev/tcp/127.0.0.1/$p") 2>/dev/null; then echo "port $p open"; else echo "port $p CLOSED"; fi
    done
}

case "${1:-all}" in
    check) phase_check ;;
    images) phase_check; phase_images ;;
    config) phase_config ;;
    up) phase_up ;;
    verify) phase_verify ;;
    all) phase_check; phase_images; phase_config; phase_up; phase_verify ;;
    *) die "unknown phase: $1" ;;
esac
