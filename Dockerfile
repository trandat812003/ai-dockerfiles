FROM vllm/vllm-openai:latest

USER root
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

# Khoa phien ban torch/vllm/transformers... cua image goc; cai them bitsandbytes + vllm-bnb-plugin
RUN python3 -m pip freeze \
        | grep -iE '^(vllm|torch|torchaudio|torchvision|transformers|tokenizers|xformers|flashinfer[-_a-z]*|triton|numpy)==' \
        > /tmp/constraints.txt \
    && python3 -m pip install --no-cache-dir -c /tmp/constraints.txt \
        "bitsandbytes>=0.46.1" \
        vllm-bnb-plugin \
        huggingface_hub \
        tqdm

COPY itn_llm.py start.sh /app/
RUN chmod +x /app/start.sh && mkdir -p /app/models

ENV MODELS_DIR=/app/models
ENV HF_XET_HIGH_PERFORMANCE=1

WORKDIR /data
ENTRYPOINT ["/app/start.sh"]
