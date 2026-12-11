# Speech & LLM Dockerfiles (`main` = Imagebase)

Branch `main` chứa **Imagebase** (môi trường làm việc cơ bản JupyterLab + Code Server dùng trên RunAI / server Linux). Các Docker image chuyên dụng khác nằm trên từng **branch riêng** bên dưới.

## Imagebase (`main`)

### Làm gì
Môi trường làm việc base (JupyterLab + VS Code Web) dùng chung trên RunAI hoặc server Linux.

### Có những gì
- **Base**: `jupyter/scipy-notebook`
- **Dev tools**: Miniconda, `code-server` (mở ngay trong Jupyter Launcher), `uv`, `git`, `rsync`, `ffmpeg`, `htop`, `sudo` (passwordless), script `install-app`
- **Cloud / Infra CLI**: NVIDIA `ngc`, MinIO `mc`, `ngrok`

### Cách dùng
```bash
# Build
docker build -t imagebase:latest .

# Chạy (mở JupyterLab tại http://localhost:8888)
docker run --rm -p 8888:8888 -v $(pwd):/workspace imagebase:latest
```

---

## Các branch Docker khác

| Branch | Mục đích | Base Image |
|---|---|---|
| [`asr`](../../tree/asr) | Phát triển & test ASR streaming với NVIDIA NIM Nemotron + NeMo | `nvcr.io/nim/nvidia/nemotron-asr-streaming` |
| [`nemo`](../../tree/nemo) | Train / fine-tune / eval ASR bằng NVIDIA NeMo | `nvcr.io/nvidia/nemo:26.06` |
| [`riva`](../../tree/riva) | Convert model (`nemo2riva`) & test NVIDIA Riva Speech | `nvcr.io/nvidia/riva/riva-speech:2.19.0` |
| [`parakeet`](../../tree/parakeet) | Test nhanh NVIDIA NIM Parakeet 0.6B CTC (EN-US) | `nvcr.io/nim/nvidia/parakeet-0-6b-ctc-en-us` |
| [`tritonserver`](../../tree/tritonserver) | Chạy Triton Inference Server + `qwen-asr` + JupyterLab | `nvcr.io/nvidia/tritonserver:26.07-py3` |
| [`triton-tensorrt`](../../tree/triton-tensorrt) | Full-stack Triton + TensorRT + k2 / icefall / sherpa-onnx + Tailscale | `nvcr.io/nvidia/tritonserver:26.05-py3` |
| [`vllm`](../../tree/vllm) | Môi trường vLLM (Gemma 4 / Qwen 3.5) + Gemini/OpenAI API để xử lý dataset | `vllm/vllm-openai:latest` |
| [`itn-llm`](../../tree/itn-llm) | Tool CLI convert **ITN** bằng vLLM (tự động chọn GPU & auto-quant theo VRAM) | `vllm/vllm-openai:latest` |
| [`semantic-wer`](../../tree/semantic-wer) | Tool CLI chấm **Semantic WER** cho ASR tiếng Việt bằng vLLM | `vllm/vllm-openai:latest` |

```bash
# Chuyển sang branch cần build
git checkout <ten-branch>
docker build -t <ten-branch>:latest .
```
