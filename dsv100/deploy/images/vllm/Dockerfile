# Custom 1Cat-vLLM SM70 runtime (DeepSeek-V4.1-Flash-1017, Qwen3.8-Flash-Next).
# Models are NOT baked in: mount /opt/dsv100-models at the same path, read-only.
FROM nvidia/cuda:12.8.1-base-ubuntu24.04

COPY usr/lib/x86_64-linux-gnu/ /usr/lib/x86_64-linux-gnu/
COPY opt/ /opt/
COPY entrypoint.sh /usr/local/bin/dsv100-serve

RUN chmod +x /usr/local/bin/dsv100-serve \
 && ln -sfn /opt/dsv100-models /opt/dsv100-engine/models \
 && ln -sfn /opt/dsv100-models/gguf /opt/dsv100-engine/engram

ENV PATH=/opt/dsv100-engine/.venv-pp2/bin:$PATH \
    CUDA_HOME=/usr/local/cuda \
    VLLM_WORKER_MULTIPROC_METHOD=spawn \
    HF_HUB_OFFLINE=1

WORKDIR /opt/dsv100-engine/run-pp2
EXPOSE 18042
ENTRYPOINT ["/usr/local/bin/dsv100-serve"]
