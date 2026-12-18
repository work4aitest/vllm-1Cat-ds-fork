#!/usr/bin/env bash
# Offline install of the Docker runtime + build chain + UI stack on gpu19.
#
# Everything is pre-fetched into $BUNDLE and verified by SHA256 before use, so
# this script runs with no network:
#   packages-docker/   12 .deb (docker-ce 29.9.3, containerd 2.4.2, buildx 0.39.1,
#                      compose 5.8.0, nvidia-container-toolkit 1.18.2, iptables, pigz)
#   containers/        docker-save archives of portainer-ce 2.45.4 and
#                      open-webui v0.13.5, plus the portainer static binary tarball
#
# Usage: install-docker-offline.sh [all|check|debs|images|ui|verify]
set -euo pipefail

BUNDLE=${BUNDLE:-/opt/dsv100-bundle}
PKG="$BUNDLE/packages-docker"
IMG="$BUNDLE/containers"
UI_DIR=${UI_DIR:-/opt/dsv100-ui}
COMPOSE_SRC=${COMPOSE_SRC:-$UI_DIR/docker-compose.yaml}

# docker needs either root or membership in the docker group (re-login after usermod).
if [ "$(id -u)" -eq 0 ]; then SUDO=(); else SUDO=(sudo); fi
# A fresh SSH session is not in the docker group yet even after `usermod -aG docker`.
in_docker_group() { id -nG | tr ' ' '\n' | grep -qx docker; }
dk() {
    if [ "$(id -u)" -eq 0 ] || in_docker_group; then docker "$@"; else sudo docker "$@"; fi
}

log() { printf '=== %s ===\n' "$1"; }
die() { echo "FATAL: $*" >&2; exit 1; }

phase_check() {
    log check
    [ -d "$PKG" ] || die "missing $PKG"
    [ -d "$IMG" ] || die "missing $IMG"
    command -v dpkg >/dev/null || die "not a Debian host"
    case "$( . /etc/os-release && echo "$VERSION_CODENAME" )" in
        trixie) ;;
        *) die "packages are pinned for trixie" ;;
    esac
    echo "check OK: $(ls "$PKG"/*.deb | wc -l) debs, $(ls "$IMG"/*.tar.gz | wc -l) archives"
}

phase_debs() {
    log debs
    ( cd "$PKG" && sha256sum -c SHA256SUMS >/dev/null ) || die "deb checksums failed"
    # dpkg, not apt: apt insists on resolving Recommends from an online source
    # even with --no-download, which breaks the offline guarantee.
    "${SUDO[@]}" dpkg -i "$PKG"/*.deb
    "${SUDO[@]}" systemctl enable --now docker
}

phase_images() {
    log images
    ( cd "$IMG" && sha256sum -c SHA256SUMS >/dev/null ) || die "image checksums failed"
    dk load -i "$IMG/portainer-ce-2.45.4.tar.gz"
    dk load -i "$IMG/open-webui-v0.13.5.tar.gz"
}

phase_ui() {
    log ui
    install -d -o "$(id -un)" -g "$(id -gn)" "$UI_DIR/portainer-data" "$UI_DIR/open-webui-data"
    [ -f "$COMPOSE_SRC" ] || die "missing $COMPOSE_SRC (copy deploy/ui/docker-compose.yaml)"
    ( cd "$UI_DIR" && dk compose up -d )
}

phase_verify() {
    log verify
    dk version --format '{{.Server.Version}}'
    dk info | sed -n '/Runtimes/p'
    dk run --rm --gpus all busybox:1.36 sh -c 'ls /dev/nvidia0 >/dev/null' && echo "gpu passthrough OK"
    curl -fsS http://127.0.0.1:9000/api/status >/dev/null && echo "portainer OK"
    curl -fsS http://127.0.0.1:8080/ >/dev/null && echo "open-webui OK"
}

case "${1:-all}" in
    check) phase_check ;;
    debs) phase_check; phase_debs ;;
    images) phase_check; phase_images ;;
    ui) phase_ui ;;
    verify) phase_verify ;;
    all) phase_check; phase_debs; phase_images; phase_ui; phase_verify ;;
    *) die "unknown phase: $1" ;;
esac
