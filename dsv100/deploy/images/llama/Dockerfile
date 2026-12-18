# llama.cpp SM70 runtime (Inkling-2-Mini / Inkling-2-Small GGUF).
# Models are mounted at /opt/dsv100-models, not baked in.
FROM nvidia/cuda:12.8.1-base-ubuntu24.04

COPY usr/lib/x86_64-linux-gnu/ /usr/lib/x86_64-linux-gnu/
COPY usr/local/cuda/lib64/ /usr/local/cuda/lib64/
COPY opt/ /opt/
COPY entrypoint.sh /usr/local/bin/dsv100-llama

RUN chmod +x /usr/local/bin/dsv100-llama

ENV LD_LIBRARY_PATH=/opt/dsv100-engine/lib:/usr/local/cuda/lib64:/opt/dsv100-engine/llama.cpp/build/bin \
    HF_HUB_OFFLINE=1

WORKDIR /opt/dsv100-engine
EXPOSE 18043
ENTRYPOINT ["/usr/local/bin/dsv100-llama"]
