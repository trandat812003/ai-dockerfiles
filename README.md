# ITN LLM (vLLM + Auto-Quant)

## Làm gì
Tool CLI chạy trong Docker để chuyển text ASR dạng nói sang dạng viết (**ITN — Inverse Text Normalization**) bằng vLLM. Tự động chọn số GPU (`tensor_parallel_size`) và tự động chọn **BF16 / FP8 / INT4 (BitsAndBytes)** theo VRAM thực tế.

## Có những gì
- **Base**: `vllm/vllm-openai:latest` + `bitsandbytes` + `vllm-bnb-plugin` + `huggingface_hub` (`HF_XET_HIGH_PERFORMANCE=1`)
- **Scripts**: `itn_llm.py`, `start.sh`
- **Tính năng**:
  - Hỗ trợ `.csv`, `.tsv`, `.jsonl`, `.json`, `.txt` (tự dò cột text, thêm cột `itn_text`)
  - Không truyền `-o/--output` → tự lưu cùng chỗ file input (`<tên>_itn.<ext>`)
  - Hỗ trợ bất kỳ model HuggingFace nào (mặc định `google/gemma-4-31B-it`; khuyên dùng `Qwen/Qwen3.5-27B` nếu muốn chạy không cần `HF_TOKEN`)

## Cách dùng
```bash
# Build
docker build -t itn-llm:latest .

# Chạy (1 GPU tự quant INT4/FP8; 2 GPU tự chạy tp=2 BF16)
docker run --rm --gpus all   -v /path/to/models:/app/models   -v /path/to/data:/data   itn-llm:latest /data/input.csv --model Qwen/Qwen3.5-27B

# Chỉ định file output riêng (nếu cần)
docker run --rm --gpus all   -v /path/to/models:/app/models   -v /path/to/data:/data   itn-llm:latest /data/input.csv --model Qwen/Qwen3.5-27B -o /data/out/ket_qua.csv
```
