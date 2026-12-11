# Speech & LLM Dockerfiles

Tổng hợp các Docker image cho công việc **ASR (Speech-to-Text), LLM (vLLM), Triton/TensorRT, ITN và đánh giá Semantic WER** — mỗi image nằm trên **1 branch riêng** kèm `Dockerfile` và `README.md` hướng dẫn chi tiết.

## Danh sách các branch

| Branch | Mục đích | Base Image |
|---|---|---|
| [`imagebase`](../../tree/imagebase) | Môi trường base JupyterLab + Code Server + Miniconda + NGC/MinIO/ngrok | `jupyter/scipy-notebook` |
| [`asr`](../../tree/asr) | Phát triển & test ASR streaming với NVIDIA NIM Nemotron + NeMo | `nvcr.io/nim/nvidia/nemotron-asr-streaming` |
| [`nemo`](../../tree/nemo) | Train / fine-tune / eval ASR bằng NVIDIA NeMo | `nvcr.io/nvidia/nemo:26.06` |
| [`riva`](../../tree/riva) | Convert model (`nemo2riva`) & test NVIDIA Riva Speech | `nvcr.io/nvidia/riva/riva-speech:2.19.0` |
| [`parakeet`](../../tree/parakeet) | Test nhanh NVIDIA NIM Parakeet 0.6B CTC (EN-US) | `nvcr.io/nim/nvidia/parakeet-0-6b-ctc-en-us` |
| [`tritonserver`](../../tree/tritonserver) | Chạy Triton Inference Server + `qwen-asr` + JupyterLab | `nvcr.io/nvidia/tritonserver:26.07-py3` |
| [`triton-tensorrt`](../../tree/triton-tensorrt) | Full-stack Triton + TensorRT + k2 / icefall / sherpa-onnx + Tailscale | `nvcr.io/nvidia/tritonserver:26.05-py3` |
| [`vllm`](../../tree/vllm) | Môi trường vLLM (Gemma 4 / Qwen 3.5) + Gemini/OpenAI API để xử lý dataset | `vllm/vllm-openai:latest` |
| [`itn-llm`](../../tree/itn-llm) | Tool CLI convert **ITN** bằng vLLM (tự động chọn GPU & auto-quant theo VRAM) | `vllm/vllm-openai:latest` |
| [`semantic-wer`](../../tree/semantic-wer) | Tool CLI chấm **Semantic WER** cho ASR tiếng Việt bằng vLLM | `vllm/vllm-openai:latest` |

## Cách dùng nhanh

```bash
# Chuyển sang branch chứa image cần build
git checkout <ten-branch>

# Xem hướng dẫn chi tiết và build trực tiếp
cat README.md
docker build -t <ten-branch>:latest .
```
