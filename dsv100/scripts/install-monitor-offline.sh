#!/usr/bin/env bash
# dsv100-monitor: offline staging, installation and verification for gpu19.
#
#   sudo bash scripts/install-monitor-offline.sh stage    # online: fetch smartmontools .deb
#   sudo bash scripts/install-monitor-offline.sh install  # offline: dpkg + systemd
#   sudo bash scripts/install-monitor-offline.sh verify   # live API assertions
#   sudo bash scripts/install-monitor-offline.sh all      # stage + install + verify
#   sudo bash scripts/install-monitor-offline.sh status
#   sudo bash scripts/install-monitor-offline.sh uninstall [--purge]
#
# Bundle layout:
#   /opt/dsv100-bundle/packages-monitor/smartmontools_*.deb + SHA256SUMS
#   /opt/dsv100-bundle/src/node-monitor/
#   /opt/dsv100-bundle/deploy/node-monitor/
#   /opt/dsv100-bundle/scripts/install-monitor-offline.sh

set -euo pipefail

BUNDLE_ROOT="${BUNDLE_ROOT:-/opt/dsv100-bundle}"
SMARTCTL_VERSION="${SMARTCTL_VERSION:-7.4-3}"
PKG_DIR="$BUNDLE_ROOT/packages-monitor"
BUNDLE_SRC="$BUNDLE_ROOT/src/node-monitor"
BUNDLE_DEPLOY="$BUNDLE_ROOT/deploy/node-monitor"
DEST="/opt/dsv100-monitor"
CONF_DIR="/etc/dsv100-monitor"
STATE_DIR="/var/lib/dsv100-monitor"
UNIT="/etc/systemd/system/dsv100-monitor.service"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/.." && pwd)"
REPO_SRC="$REPO_ROOT/src/node-monitor"
REPO_DEPLOY="$REPO_ROOT/deploy/node-monitor"
REPO_DOC="$REPO_ROOT/docs/node-monitor.md"

log()  { printf '[monitor] %s\n' "$*"; }
die()  { printf '[monitor] ERROR: %s\n' "$*" >&2; exit 1; }

require_root() {
  [ "$(id -u)" -eq 0 ] || die "run as root: sudo bash $0 $*"
}

require_cmd() {
  command -v "$1" >/dev/null 2>&1 || die "missing command: $1"
}

source_dir() {
  if [ -d "$BUNDLE_SRC/nm" ]; then
    echo "$BUNDLE_SRC"
  elif [ -d "$REPO_SRC/nm" ]; then
    echo "$REPO_SRC"
  else
    die "monitor source not found (looked in $BUNDLE_SRC and $REPO_SRC)"
  fi
}

stage_source_dir() {
  if [ -d "$REPO_SRC/nm" ]; then
    echo "$REPO_SRC"
  elif [ -d "$BUNDLE_SRC/nm" ]; then
    echo "$BUNDLE_SRC"
  else
    die "monitor source not found (looked in $REPO_SRC and $BUNDLE_SRC)"
  fi
}

deploy_dir() {
  if [ -d "$BUNDLE_DEPLOY" ]; then
    echo "$BUNDLE_DEPLOY"
  elif [ -d "$REPO_DEPLOY" ]; then
    echo "$REPO_DEPLOY"
  else
    die "deploy files not found (looked in $BUNDLE_DEPLOY and $REPO_DEPLOY)"
  fi
}

stage_deploy_dir() {
  if [ -d "$REPO_DEPLOY" ]; then
    echo "$REPO_DEPLOY"
  elif [ -d "$BUNDLE_DEPLOY" ]; then
    echo "$BUNDLE_DEPLOY"
  else
    die "deploy files not found (looked in $REPO_DEPLOY and $BUNDLE_DEPLOY)"
  fi
}

copy_tree() {
  local src="$1" dst="$2"
  local src_real dst_real
  src_real="$(realpath -m "$src")"
  dst_real="$(realpath -m "$dst")"
  if [ "$src_real" = "$dst_real" ]; then
    return 0
  fi
  rm -rf "$dst"
  mkdir -p "$dst"
  (cd "$src" && tar --exclude='__pycache__' --exclude='*.pyc' -cf - .) | tar -C "$dst" -xf -
}

port_from_config() {
  python3 - "$CONF_DIR/config.json" <<'PY'
import json, sys
try:
    cfg = json.load(open(sys.argv[1]))
except Exception:
    print(19100)
else:
    print(int(cfg.get("port", 19100)))
PY
}

health_ok() {
  python3 - "$1" <<'PY'
import sys, urllib.request
url = f"http://127.0.0.1:{sys.argv[1]}/healthz"
try:
    with urllib.request.urlopen(url, timeout=2) as rsp:
        if rsp.status != 200:
            sys.exit(1)
        body = rsp.read().decode()
        if any(token in body for token in ('"status":"ok"', '"status": "ok"',
                                            '"status":"degraded"', '"status": "degraded"')):
            sys.exit(0)
        sys.exit(1)
except Exception:
    sys.exit(1)
PY
}

wait_health() {
  local port="$1" i
  for i in $(seq 1 45); do
    if health_ok "$port"; then
      log "health OK after ${i}s"
      return 0
    fi
    sleep 1
  done
  log "health did not become OK in 45s; recent logs:"
  systemctl --no-pager --full status dsv100-monitor.service || true
  journalctl -u dsv100-monitor.service -n 120 --no-pager || true
  return 1
}

stage() {
  require_root "$@"
  require_cmd apt-get
  require_cmd sha256sum

  log "staging offline bundle under $BUNDLE_ROOT"
  mkdir -p "$PKG_DIR" "$BUNDLE_ROOT/src" "$BUNDLE_ROOT/deploy" "$BUNDLE_ROOT/scripts"

  local debs=()
  shopt -s nullglob
  debs=("$PKG_DIR"/smartmontools_*.deb)
  if [ "${#debs[@]}" -eq 0 ]; then
    log "downloading smartmontools=$SMARTCTL_VERSION .deb (online step)"
    (cd "$PKG_DIR" && apt-get download "smartmontools=$SMARTCTL_VERSION")
    debs=("$PKG_DIR"/smartmontools_*.deb)
  fi
  if [ "${#debs[@]}" -ne 1 ]; then
    die "expected exactly one smartmontools .deb in $PKG_DIR, found ${#debs[@]}"
  fi
  (cd "$PKG_DIR" && sha256sum smartmontools_*.deb > SHA256SUMS)
  log "package: $(basename "${debs[0]}")  $(sha256sum "${debs[0]}" | cut -d' ' -f1)"

  copy_tree "$(source_dir)" "$BUNDLE_SRC"
  copy_tree "$(stage_source_dir)" "$BUNDLE_SRC"
  copy_tree "$(stage_deploy_dir)" "$BUNDLE_DEPLOY"
  install -m 0755 "$HERE/$(basename "${BASH_SOURCE[0]}")" "$BUNDLE_ROOT/scripts/$(basename "${BASH_SOURCE[0]}")"
  if [ -f "$REPO_DOC" ]; then
    mkdir -p "$BUNDLE_ROOT/docs"
    install -m 0644 "$REPO_DOC" "$BUNDLE_ROOT/docs/node-monitor.md"
  fi
  log "source:  $BUNDLE_SRC"
  log "deploy:  $BUNDLE_DEPLOY"
}

install_service() {
  require_root "$@"
  require_cmd dpkg
  require_cmd systemctl
  require_cmd python3

  [ -f "$PKG_DIR/SHA256SUMS" ] || die "missing $PKG_DIR/SHA256SUMS; run 'stage' first"
  (cd "$PKG_DIR" && sha256sum -c SHA256SUMS)

  local src deploy
  src="$(source_dir)"
  deploy="$(deploy_dir)"

  local debs=()
  shopt -s nullglob
  debs=("$PKG_DIR"/smartmontools_*.deb)
  [ "${#debs[@]}" -eq 1 ] || die "expected exactly one smartmontools .deb in $PKG_DIR"
  log "installing $(basename "${debs[0]}")"
  dpkg -i "${debs[0]}"
  smartctl --version | head -1
  # smartmontools' postinst enables smartd. This service owns SMART polling;
  # a second daemon scanning the same devices only adds wake-ups and noise.
  systemctl disable --now smartmontools.service 2>/dev/null || true

  log "installing code to $DEST"
  install -d -m 0755 "$DEST" "$CONF_DIR"
  rm -rf "$DEST/nm" "$DEST/run.py"
  cp -a "$src/nm" "$DEST/nm"
  install -m 0755 "$src/run.py" "$DEST/run.py"
  find "$DEST" -type d -name __pycache__ -prune -exec rm -rf {} + 2>/dev/null || true
  chown -R root:root "$DEST"
  chmod -R go-w "$DEST"
  install -m 0644 "$REPO_ROOT/README.md" "$DEST/README.md" 2>/dev/null || true

  install -d -m 0750 "$STATE_DIR"
  if [ ! -f "$CONF_DIR/config.json" ]; then
    install -m 0644 "$deploy/config.json" "$CONF_DIR/config.json"
    log "installed default config $CONF_DIR/config.json"
  else
    log "keeping existing config $CONF_DIR/config.json"
  fi
  if [ ! -f "$CONF_DIR/env" ]; then
    install -m 0600 "$deploy/env.example" "$CONF_DIR/env"
    log "installed $CONF_DIR/env (API key disabled by default)"
  fi

  install -m 0644 "$deploy/dsv100-monitor.service" "$UNIT"
  systemctl daemon-reload
  systemctl enable dsv100-monitor.service
  systemctl restart dsv100-monitor.service

  local port
  port="$(port_from_config)"
  wait_health "$port"
}

verify() {
  require_root "$@"
  require_cmd python3
  systemctl is-active --quiet dsv100-monitor.service || die "dsv100-monitor.service is not active"
  local port
  port="$(port_from_config)"
  python3 - "$port" <<'PY'
import json, os, sys, urllib.request
port = int(sys.argv[1])
base = f"http://127.0.0.1:{port}"

api_key = ""
try:
    with open("/etc/dsv100-monitor/config.json") as fh:
        api_key = (json.load(fh).get("api_key") or "").strip()
except Exception:
    pass
try:
    with open("/etc/dsv100-monitor/env") as fh:
        for line in fh:
            line = line.strip()
            if line.startswith("MONITOR_API_KEY="):
                api_key = line.split("=", 1)[1].strip().strip('"\'')
except Exception:
    pass
headers = {"X-API-Key": api_key} if api_key else {}

def get(path):
    request = urllib.request.Request(base + path, headers=headers)
    with urllib.request.urlopen(request, timeout=10) as rsp:
        return rsp.status, json.load(rsp)

status, health = get("/healthz")
assert status == 200, (status, health)
assert health.get("status") in {"ok", "degraded"}, health
status, snap = get("/v1/snapshot")
assert status == 200
assert snap.get("schema") == "dsv100.monitor/v1", snap.get("schema")
assert snap.get("system", {}).get("memory", {}).get("total_bytes"), "missing memory total"
assert snap.get("network", {}).get("interfaces"), "missing network interfaces"
assert snap.get("storage", {}).get("disks"), "missing block devices"
gpus = snap.get("gpus", {})
assert gpus.get("ok"), gpus.get("error")
assert gpus.get("count", 0) > 0, "no GPUs detected"
smart = snap.get("storage", {}).get("smart", {})
assert smart.get("ok"), f"SMART unavailable: {smart.get('error')}"
status, faults = get("/v1/faults?limit=5")
assert status == 200
assert "active" in faults and "events" in faults

print("health status :", health.get("status"))
print("age_s         :", health.get("age_s"))
print("gpus          :", gpus.get("count"), "expected", gpus.get("expected_count"))
print("smart disks   :", ", ".join(sorted((smart.get("disks") or {}).keys())))
print("block devices :", ", ".join(disk.get("name", "?") for disk in snap.get("storage", {}).get("disks", [])))
print("filesystems   :", ", ".join(f.get("mountpoint", "?") for f in snap.get("storage", {}).get("filesystems", [])))
print("active faults :", faults.get("counts"))
for item in faults.get("active", []):
    print(f"  - {item['severity']:8s} {item['code']}: {item['message']}")
print("VERIFY OK")
PY
}

status() {
  systemctl --no-pager --full status dsv100-monitor.service || true
  local port
  port="$(port_from_config)"
  python3 - "$port" <<'PY'
import json, sys, urllib.request
try:
    with urllib.request.urlopen(f"http://127.0.0.1:{sys.argv[1]}/healthz", timeout=3) as rsp:
        print(json.dumps(json.load(rsp), indent=2))
except Exception as exc:
    print(f"health query failed: {exc}")
PY
}

uninstall() {
  require_root "$@"
  systemctl stop dsv100-monitor.service 2>/dev/null || true
  systemctl disable dsv100-monitor.service 2>/dev/null || true
  rm -f "$UNIT"
  systemctl daemon-reload
  if [ "${1:-}" = "--purge" ]; then
    rm -rf "$DEST" "$CONF_DIR" "$STATE_DIR"
    log "purged code, config and state"
  else
    log "removed unit; code/config/state left in $DEST $CONF_DIR $STATE_DIR"
  fi
}

case "${1:-}" in
  stage)      stage "$@" ;;
  install)    install_service "$@" ;;
  verify)     verify "$@" ;;
  all)        stage "$@"; install_service "$@"; verify "$@" ;;
  status)     status ;;
  uninstall)  uninstall "${@:2}" ;;
  *)
    sed -n '2,16p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
    exit 2
    ;;
esac
