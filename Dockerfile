FROM vllm/vllm-openai:latest

RUN apt-get update && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*
# nemo_text_processing cho semantic_wer.py; khoa phien ban torch/vllm... cua image goc
RUN python3 -m pip freeze \
        | grep -iE '^(vllm|torch|torchaudio|torchvision|transformers|tokenizers|xformers|triton|numpy)==' \
        > /tmp/constraints.txt \
    && python3 -m pip install --no-cache-dir -c /tmp/constraints.txt jiwer nemo_text_processing

COPY wer.py semantic_wer_llm_2.py start.sh analyze_errors.py /app/
RUN chmod +x /app/start.sh && mkdir -p /app/models
ENV MODELS_DIR=/app/models

WORKDIR /data
ENTRYPOINT ["/app/start.sh"]
