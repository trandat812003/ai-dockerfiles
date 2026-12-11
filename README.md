# NeMo ASR Workbench

## Làm gì
Môi trường train, fine-tune và evaluate model ASR với NVIDIA NeMo.

## Có những gì
- **Base**: `nvcr.io/nvidia/nemo:26.06`
- **ASR / Audio**: Miniconda, `nemo-toolkit[asr]`, `torch`, `torchaudio` (CUDA 13.2), `nvidia-riva-client`, `jiwer`, `kaldialign`, `librosa`, `soundfile`, `ffmpeg`
- **Dev & CLI**: JupyterLab + `code-server` (mở từ Launcher), `ngc`, MinIO `mc`, `ngrok`, `install-app`

## Cách dùng
```bash
# Build
docker build -t nemo-asr:latest .

# Chạy
docker run --rm --gpus all -p 8888:8888 -v $(pwd):/workspace nemo-asr:latest
```
