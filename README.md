# Triton + TensorRT + k2/Icefall/Sherpa-ONNX

## Làm gì
Môi trường full-stack để tối ưu (TensorRT), benchmark (Triton SDK) và deploy ASR hiệu năng cao (k2, icefall, sherpa-onnx, Triton), có sẵn Tailscale để kết nối nội bộ.

## Có những gì
- **Base & SDK**: `tritonserver:26.05-py3` + Triton SDK (`perf_analyzer`, `genai-perf`, `model-analyzer`, `tritonclient`) + TensorRT Python bindings + `polygraphy`
- **ASR k2-fsa stack** (Python 3.12, có Jupyter kernel riêng `Python 3.12 (icefall + sherpa-onnx)`): `torch 2.11+cu130`, `torchaudio`, `k2`, `kaldifeat`, `lhotse`, `icefall`, `sherpa-onnx` (GPU), `librosa`, `soundfile`
- **Launchers cài sẵn**: `/start-triton.sh`, `/start-tailscale.sh` (`ts-up`), `/start-minio.sh`, `/start-ngrok.sh`
- **Dev & CLI**: Miniconda, JupyterLab + `code-server`, `ngc`, MinIO `mc`, `ngrok`, Tailscale, `uv`

## Cách dùng
```bash
# Build
docker build -t triton-tensorrt-k2:latest .

# Chạy JupyterLab
docker run --rm --gpus all -p 8888:8888 -p 8000-8002:8000-8002   -v /path/to/models:/models   triton-tensorrt-k2:latest

# Bên trong container: bật Triton hoặc Tailscale khi cần
/start-triton.sh /models
TS_AUTHKEY="tskey-auth-xxx" ts-up
```
