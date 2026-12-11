#!/bin/bash
# start.sh INPUT_CSV [tham so cho semantic_wer_llm.py]
# 1. semantic_wer_llm.py -> <ten>_semantic_llm.csv
#    (+ <ten>_semantic_llm_errors.csv: tung cum loi, loai, muc do)
# Model: tim trong $MODELS_DIR/<ten model>, khong co thi tai tu HuggingFace ve do.
set -e
[ $# -ge 1 ] || { echo "Usage: $0 INPUT_CSV [--model Qwen3.8-27B] [--tensor-parallel-size 2] ..."; exit 1; }

MODELS_DIR=${MODELS_DIR:-/app/models}
CSV=$1
MODEL="Qwen/Qwen3.5-9B"   # trung mac dinh cua semantic_wer_llm.py
TP=1
OUTPUT=
ARGS=()
shift
while [ $# -gt 0 ]; do
    case $1 in
        --model) MODEL=$2; shift 2 ;;
        --model=*) MODEL=${1#*=}; shift ;;
        --tensor-parallel-size) TP=$2; ARGS+=("$1" "$2"); shift 2 ;;
        --tensor-parallel-size=*) TP=${1#*=}; ARGS+=("$1"); shift ;;
        -o|--output) OUTPUT=$2; ARGS+=("$1" "$2"); shift 2 ;;
        --output=*) OUTPUT=${1#*=}; ARGS+=("$1"); shift ;;
        *) ARGS+=("$1"); shift ;;
    esac
done

# Duong dan co san (vd /app/models/Qwen3.8-27B) thi dung luon
if [ -f "$MODEL/config.json" ]; then
    MODEL_PATH=$MODEL
else
    # "Qwen3.8-27B" -> repo "Qwen/Qwen3.8-27B"; "org/ten" giu nguyen
    case $MODEL in */*) REPO=$MODEL ;; *) REPO=Qwen/$MODEL ;; esac
    MODEL_PATH=$MODELS_DIR/$(basename "$REPO")
    if [ ! -f "$MODEL_PATH/config.json" ]; then
        echo "Khong co $MODEL_PATH, tai $REPO tu HuggingFace..."
        python3 -c "import sys; from huggingface_hub import snapshot_download; snapshot_download(sys.argv[1], local_dir=sys.argv[2])" \
            "$REPO" "$MODEL_PATH"
    fi
fi
echo "Model: $MODEL_PATH"

python3 /app/semantic_wer_llm_2.py "$CSV" --model "$MODEL_PATH" "${ARGS[@]}"

