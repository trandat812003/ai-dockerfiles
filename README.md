# NVIDIA Riva Speech Workbench

## Làm gì
Môi trường làm việc với NVIDIA Riva Speech để convert model (`nemo2riva`) và test dịch vụ ASR Riva.

## Có những gì
- **Base**: `nvcr.io/nvidia/riva/riva-speech:2.19.0`
- **Speech**: Miniconda, `nemo2riva`, `ffmpeg`
- **Dev & CLI**: JupyterLab + `code-server`, `ngc`, MinIO `mc`, `ngrok`, `install-app`

## Cách dùng
```bash
# Build
docker build -t riva-speech:latest .

# Chạy
docker run --rm --gpus all -p 8888:8888 -v $(pwd):/workspace riva-speech:latest
```
