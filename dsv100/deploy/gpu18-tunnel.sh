#!/bin/sh
# gpu18-tunnel: idempotently bring up the local forward to the gpu18 Inkling-2-Small server.
#
#   127.0.0.1:18044 (workstation) -> 127.0.0.1:18043 (gpu18 llama-server)
#
# Safe to run repeatedly: exits 0 when the port is already forwarded.

LOCAL_PORT="${LOCAL_PORT:-18044}"
REMOTE_PORT="${REMOTE_PORT:-18043}"
HOST="${HOST:-gpu18}"

if ss -ltn "sport = :${LOCAL_PORT}" 2>/dev/null | grep -q ":${LOCAL_PORT}"; then
  echo "already listening on 127.0.0.1:${LOCAL_PORT}"
  exit 0
fi

if ! ssh -o BatchMode=yes -o ConnectTimeout=10 "$HOST" true 2>/dev/null; then
  echo "error: cannot ssh to ${HOST}" >&2
  exit 1
fi

ssh -f -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=3 \
  -L "127.0.0.1:${LOCAL_PORT}:127.0.0.1:${REMOTE_PORT}" "$HOST"

for _ in 1 2 3 4 5 6 7 8 9 10; do
  if ss -ltn "sport = :${LOCAL_PORT}" 2>/dev/null | grep -q ":${LOCAL_PORT}"; then
    echo "tunnel up: 127.0.0.1:${LOCAL_PORT} -> ${HOST}:${REMOTE_PORT}"
    exit 0
  fi
  sleep 0.5
done

echo "error: tunnel did not come up on 127.0.0.1:${LOCAL_PORT}" >&2
exit 1
