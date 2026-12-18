#!/bin/bash
set -e
docker import \
  --change 'ENV PATH=/opt/dsv100-engine/.venv-pp2/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin' \
  --change 'ENV CUDA_HOME=/usr/local/cuda' \
  --change 'ENV VLLM_WORKER_MULTIPROC_METHOD=spawn' \
  --change 'ENV HF_HUB_OFFLINE=1' \
  --change 'WORKDIR /opt/dsv100-engine/run-pp2' \
  --change 'EXPOSE 18042' \
  --change 'ENTRYPOINT ["/usr/local/bin/dsv100-serve"]' \
  /opt/dsv100-images/vllm-rootfs.tar dsv100/vllm-sm70:2026-11-27
echo IMPORT_DONE
