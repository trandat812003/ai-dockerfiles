# Semantic WER (ASR Error Analysis with vLLM)

## Làm gì
Tool CLI chấm **Semantic WER** cho ASR tiếng Việt: align `ref` và `predict` bằng Levenshtein (`rapidfuzz`), sau đó dùng LLM (vLLM) phân loại từng cụm lỗi và mức độ nghiêm trọng (`major` / `minor` / `ignore`) để tính lại WER theo nghĩa thực tế.

## Có những gì
- **Base**: `vllm/vllm-openai:latest` + `jiwer` + `nemo_text_processing`
- **Scripts**: `wer.py`, `semantic_wer_llm_2.py`, `analyze_errors.py`, `start.sh`
- **Output**:
  - `<tên>_semantic_llm.csv`: `wer_base`, `wer_sem`, mức độ lỗi từng câu
  - `<tên>_semantic_llm_errors.csv`: chi tiết từng cụm lỗi (`type`, `severity`, `reason`)

## Cách dùng
```bash
# Build
docker build -t semantic-wer:latest .

# Chạy trên file CSV (có cột ref và predict)
docker run --rm --gpus all   -v /path/to/models:/app/models   -v /path/to/data:/data   semantic-wer:latest /data/test.csv --model Qwen/Qwen3.5-9B

# Chạy trên 2 GPU với model lớn hơn
docker run --rm --gpus all   -v /path/to/models:/app/models   -v /path/to/data:/data   semantic-wer:latest /data/test.csv --model Qwen/Qwen3.5-27B --tensor-parallel-size 2
```
