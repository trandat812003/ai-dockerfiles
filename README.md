# ASR — NVIDIA NIM Nemotron Streaming

## Làm gì
Môi trường phát triển, đánh giá và thử nghiệm ASR streaming dựa trên NVIDIA NIM Nemotron ASR.

## Có những gì
- **Base**: `nvcr.io/nim/nvidia/nemotron-asr-streaming:latest` (tắt auto-download NIM để vào Jupyter trực tiếp)
- **ASR / Audio**: Miniconda (Python 3.13), `nemo-toolkit[asr]`, `torch`, `torchaudio`, `nvidia-riva-client`, `jiwer`, `kaldialign`, `librosa`, `soundfile`, `ffmpeg`
- **Dev & CLI**: JupyterLab + `code-server`, `ngc`, MinIO `mc`, `ngrok`, `install-app`

## Cách dùng
```bash
# Build
docker build -t asr-nemotron:latest .

# Chạy
docker run --rm --gpus all -p 8888:8888 -v $(pwd):/workspace asr-nemotron:latest
```
