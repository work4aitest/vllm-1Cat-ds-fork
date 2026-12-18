#!/bin/bash
set -e
docker build --network=none --pull=false \
  -f /opt/dsv100-images/vllm/Dockerfile \
  -t dsv100/vllm-sm70:2026-11-27 \
  /opt/dsv100-images/vllm/context
echo BUILD_DONE
docker images --format '{{.Repository}}:{{.Tag}} {{.Size}}' | grep vllm
