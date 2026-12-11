#!/bin/bash
# start.sh INPUT_FILE [--model google/gemma-4-31B-it] [-o OUTPUT] [--quant auto|bf16|fp8|bnb4|none] ...
# - Model: tim trong $MODELS_DIR/<ten_model>, chua co thi tu dong tai tu HuggingFace ve do.
# - Quant: mac dinh --quant auto (tu kiem tra VRAM GPU: du thi chay BF16, thieu thi tu quant FP8/INT4).
# - Output: khong truyen -o/--output thi mac dinh luu cung thu muc voi INPUT_FILE (<ten>_itn.<ext>).
set -e

if [ $# -lt 1 ] || [ "$1" = "-h" ] || [ "$1" = "--help" ]; then
    python3 /app/itn_llm.py --help
    exit 0
fi

MODELS_DIR=${MODELS_DIR:-/app/models}
INPUT=$1
MODEL="${ITN_DEFAULT_MODEL:-google/gemma-4-31B-it}"
ARGS=()
shift

while [ $# -gt 0 ]; do
    case $1 in
        --model) MODEL=$2; shift 2 ;;
        --model=*) MODEL=${1#*=}; shift ;;
        *) ARGS+=("$1"); shift ;;
    esac
done

# 1. Neu truyen duong dan thu muc model co san (vd /app/models/gemma-4-31B-it) -> dung luon
if [ -f "$MODEL/config.json" ]; then
    MODEL_PATH=$MODEL
else
    # Cho phep go tat ten model pho bien
    case "$MODEL" in
        */*) REPO="$MODEL" ;;
        gemma-*) REPO="google/$MODEL" ;;
        Qwen*) REPO="Qwen/$MODEL" ;;
        *) REPO="$MODEL" ;;
    esac

    MODEL_PATH="$MODELS_DIR/$(basename "$REPO")"
    if [ ! -f "$MODEL_PATH/config.json" ]; then
        echo "[start.sh] Khong thay $MODEL_PATH -> dang tai $REPO tu HuggingFace..."
        mkdir -p "$MODELS_DIR"
        python3 -c '
import os, sys
from huggingface_hub import snapshot_download
repo, local_dir = sys.argv[1], sys.argv[2]
token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
snapshot_download(repo_id=repo, local_dir=local_dir, token=token)
' "$REPO" "$MODEL_PATH"
    fi
fi

echo "[start.sh] Input : $INPUT"
echo "[start.sh] Model : $MODEL_PATH"

exec python3 /app/itn_llm.py "$INPUT" --model "$MODEL_PATH" "${ARGS[@]}"
