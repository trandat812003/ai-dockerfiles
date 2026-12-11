FROM nvcr.io/nvidia/tritonserver:26.05-py3-sdk AS triton-sdk
FROM nvcr.io/nvidia/tensorrt:26.05-py3 AS tensorrt

FROM nvcr.io/nvidia/tritonserver:26.05-py3

USER root

# Keep root home consistent with runtime shell expansion (~)
RUN mkdir -p /home/jovyan/.ssh /root \
    && chmod 700 /home/jovyan/.ssh \
    && ln -sfn /home/jovyan/.ssh /root/.ssh
ENV HOME=/home/jovyan

# --- Triton SDK: Performance Analyzer, GenAI-Perf, Model Analyzer, client libs ---
# Binaries
COPY --from=triton-sdk /usr/local/bin/perf_analyzer /usr/local/bin/perf_analyzer
COPY --from=triton-sdk /usr/local/bin/genai-perf /usr/local/bin/genai-perf
COPY --from=triton-sdk /usr/local/bin/model-analyzer /usr/local/bin/model-analyzer
# Python packages
COPY --from=triton-sdk /usr/local/lib/python3.12/dist-packages/perf_analyzer /usr/local/lib/python3.12/dist-packages/perf_analyzer
COPY --from=triton-sdk /usr/local/lib/python3.12/dist-packages/perf_analyzer-2.60.0.dist-info /usr/local/lib/python3.12/dist-packages/perf_analyzer-2.60.0.dist-info
COPY --from=triton-sdk /usr/local/lib/python3.12/dist-packages/genai_perf /usr/local/lib/python3.12/dist-packages/genai_perf
COPY --from=triton-sdk /usr/local/lib/python3.12/dist-packages/genai_perf-0.0.16.post1.dist-info /usr/local/lib/python3.12/dist-packages/genai_perf-0.0.16.post1.dist-info
COPY --from=triton-sdk /usr/local/lib/python3.12/dist-packages/model_analyzer /usr/local/lib/python3.12/dist-packages/model_analyzer
COPY --from=triton-sdk /usr/local/lib/python3.12/dist-packages/triton_model_analyzer-1.54.0.dist-info /usr/local/lib/python3.12/dist-packages/triton_model_analyzer-1.54.0.dist-info
COPY --from=triton-sdk /usr/local/lib/python3.12/dist-packages/tritonclient /usr/local/lib/python3.12/dist-packages/tritonclient
COPY --from=triton-sdk /usr/local/lib/python3.12/dist-packages/tritonclient-2.69.0.dist-info /usr/local/lib/python3.12/dist-packages/tritonclient-2.69.0.dist-info
COPY --from=triton-sdk /usr/local/lib/python3.12/dist-packages/tritonclientutils /usr/local/lib/python3.12/dist-packages/tritonclientutils
# C++ client libraries, headers, and example binaries
COPY --from=triton-sdk /workspace/install /workspace/install

# Include TensorRT Python bindings from the TensorRT image.
# (trtexec, libnvinfer*, cuDNN, and all CUDA libs are already present in the Triton base image.)
COPY --from=tensorrt /usr/local/lib/python3.12/dist-packages/tensorrt /usr/local/lib/python3.12/dist-packages/tensorrt
COPY --from=tensorrt /usr/local/lib/python3.12/dist-packages/tensorrt-10.16.1.11.dist-info /usr/local/lib/python3.12/dist-packages/tensorrt-10.16.1.11.dist-info
# Polygraphy (TensorRT graph debug/inspection tool)
RUN PIP_CONFIG_FILE=/dev/null pip install --no-cache-dir -i https://pypi.org/simple polygraphy
# CUDA Python bindings (cuda.bindings, cuda.core, cuda.pathfinder)
COPY --from=tensorrt /usr/local/lib/python3.12/dist-packages/cuda /usr/local/lib/python3.12/dist-packages/cuda
COPY --from=tensorrt /usr/local/lib/python3.12/dist-packages/cuda_bindings-13.2.0.dist-info /usr/local/lib/python3.12/dist-packages/cuda_bindings-13.2.0.dist-info
COPY --from=tensorrt /usr/local/lib/python3.12/dist-packages/cuda_core-0.7.0.dist-info /usr/local/lib/python3.12/dist-packages/cuda_core-0.7.0.dist-info
COPY --from=tensorrt /usr/local/lib/python3.12/dist-packages/cuda_pathfinder-1.5.4.dist-info /usr/local/lib/python3.12/dist-packages/cuda_pathfinder-1.5.4.dist-info
COPY --from=tensorrt /usr/local/lib/python3.12/dist-packages/cuda_python-13.2.0.dist-info /usr/local/lib/python3.12/dist-packages/cuda_python-13.2.0.dist-info
COPY --from=tensorrt /usr/local/lib/python3.12/dist-packages/cuda_toolkit-13.2.1.dist-info /usr/local/lib/python3.12/dist-packages/cuda_toolkit-13.2.1.dist-info
COPY --from=tensorrt /usr/local/lib/python3.12/dist-packages/nvidia_cuda_cccl-13.2.75.dist-info /usr/local/lib/python3.12/dist-packages/nvidia_cuda_cccl-13.2.75.dist-info
COPY --from=tensorrt /usr/local/lib/python3.12/dist-packages/nvidia_cuda_nvrtc-13.2.78.dist-info /usr/local/lib/python3.12/dist-packages/nvidia_cuda_nvrtc-13.2.78.dist-info
COPY --from=tensorrt /usr/local/lib/python3.12/dist-packages/nvidia_cuda_runtime-13.2.75.dist-info /usr/local/lib/python3.12/dist-packages/nvidia_cuda_runtime-13.2.75.dist-info
# Numba CUDA backend
COPY --from=tensorrt /usr/local/lib/python3.12/dist-packages/numba_cuda /usr/local/lib/python3.12/dist-packages/numba_cuda
COPY --from=tensorrt /usr/local/lib/python3.12/dist-packages/numba_cuda-0.30.1.dist-info /usr/local/lib/python3.12/dist-packages/numba_cuda-0.30.1.dist-info
COPY --from=tensorrt /usr/local/lib/python3.12/dist-packages/_numba_cuda_redirector.pth /usr/local/lib/python3.12/dist-packages/_numba_cuda_redirector.pth
COPY --from=tensorrt /usr/local/lib/python3.12/dist-packages/_numba_cuda_redirector.py /usr/local/lib/python3.12/dist-packages/_numba_cuda_redirector.py

# Install system dependencies
RUN mkdir -p /var/lib/apt/lists/partial \
    && apt-get update && apt-get install -y --no-install-recommends \
    htop \
    ffmpeg \
    build-essential \
    git \
    curl \
    wget \
    unzip \
    rsync \
    sudo \
    cmake \
    libsndfile1 \
    sox \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# --- k2-fsa stack: icefall + sherpa-onnx (installed into system Python 3.12 used by Triton) ---
# Versions chosen so prebuilt CUDA 13.0 / cp312 wheels exist for every package.
# torchaudio stops at 2.11, so torch is pinned to 2.11.0 to keep the stack consistent.
ARG TORCH_VERSION=2.11.0
ARG K2_VERSION=1.24.4.dev20260625+cuda13.0.torch2.11.0
ARG KALDIFEAT_VERSION=1.25.5.dev20260626+cpu.torch2.11.0
ARG SHERPA_ONNX_VERSION=2.0.1+cuda13.cudnn9.onnxruntime1.28.2
ENV PIP_BREAK_SYSTEM_PACKAGES=1

# PyTorch + k2 + kaldifeat + lhotse
RUN PIP_CONFIG_FILE=/dev/null /usr/bin/python3 -m pip install --no-cache-dir \
        -i https://pypi.org/simple \
        --extra-index-url https://download.pytorch.org/whl/cu130 \
        torch==${TORCH_VERSION}+cu130 torchaudio==${TORCH_VERSION}+cu130 \
    && PIP_CONFIG_FILE=/dev/null /usr/bin/python3 -m pip install --no-cache-dir \
        -i https://pypi.org/simple \
        -f https://k2-fsa.github.io/k2/cuda.html \
        -f https://csukuangfj.github.io/kaldifeat/cpu.html \
        k2==${K2_VERSION} kaldifeat==${KALDIFEAT_VERSION} \
        lhotse soundfile librosa

# icefall (source kept at /opt/icefall, importable via PYTHONPATH)
RUN git clone --depth 1 https://github.com/k2-fsa/icefall.git /opt/icefall \
    && PIP_CONFIG_FILE=/dev/null /usr/bin/python3 -m pip install --no-cache-dir \
        -i https://pypi.org/simple \
        -r /opt/icefall/requirements.txt
ENV PYTHONPATH=/opt/icefall:${PYTHONPATH}

# sherpa-onnx (GPU wheel for CUDA 13 + cuDNN 9; source kept at /opt/sherpa-onnx for scripts/examples)
RUN git clone --depth 1 https://github.com/k2-fsa/sherpa-onnx.git /opt/sherpa-onnx \
    && PIP_CONFIG_FILE=/dev/null /usr/bin/python3 -m pip install --no-cache-dir \
        -i https://pypi.org/simple \
        -f https://k2-fsa.github.io/sherpa/onnx/cuda.html \
        "sherpa-onnx==${SHERPA_ONNX_VERSION}"

# Sanity check the stack at build time
RUN /usr/bin/python3 -c "import torch, torchaudio, k2, kaldifeat, lhotse, sherpa_onnx, icefall; \
print('torch', torch.__version__, '| k2', k2.__dev_version__, '| sherpa-onnx', sherpa_onnx.__version__)"

# Install ngrok
RUN curl -fsSL https://ngrok-agent.s3.amazonaws.com/ngrok.asc \
        | tee /etc/apt/trusted.gpg.d/ngrok.asc >/dev/null \
    && echo "deb https://ngrok-agent.s3.amazonaws.com buster main" \
        | tee /etc/apt/sources.list.d/ngrok.list \
    && apt-get update \
    && apt-get install -y ngrok \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# Install NVIDIA NGC CLI
RUN wget -qO /tmp/ngccli.zip https://ngc.nvidia.com/downloads/ngccli_cat_linux.zip \
    && unzip -q /tmp/ngccli.zip -d /tmp \
    && mv /tmp/ngc-cli /opt/ngc-cli \
    && ln -sf /opt/ngc-cli/ngc /usr/local/bin/ngc \
    && rm -rf /tmp/ngccli.zip /tmp/ngc-cli

# Install MinIO client (mc)
RUN curl -fsSL https://dl.min.io/aistor/mc/release/linux-amd64/mc \
        -o /usr/local/bin/mc \
    && chmod +x /usr/local/bin/mc

# Install Tailscale (official apt repo for Ubuntu 24.04 noble)
RUN curl -fsSL https://pkgs.tailscale.com/stable/ubuntu/noble.noarmor.gpg \
        -o /usr/share/keyrings/tailscale-archive-keyring.gpg \
    && curl -fsSL https://pkgs.tailscale.com/stable/ubuntu/noble.tailscale-keyring.list \
        -o /etc/apt/sources.list.d/tailscale.list \
    && apt-get update \
    && apt-get install -y --no-install-recommends tailscale \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /var/run/tailscale \
    && chmod 777 /var/run/tailscale

# --- App launchers, kept next to /start.sh: /start-tailscale.sh, /start-minio.sh, /start-ngrok.sh, /start-triton.sh ---
# Each one starts its app in the background (log in /tmp/<app>.log) and is safe to re-run.

# /start-tailscale.sh (alias: ts-up): start tailscaled in userspace networking (no NET_ADMIN / /dev/net/tun needed)
# and join the tailnet. Outbound to other tailnet machines goes through the SOCKS5/HTTP proxy on localhost:1055.
#   TS_AUTHKEY    auth key (tskey-auth-...); without it, the first run prints a login URL
#   TS_HOSTNAME   machine name on the tailnet (default: $RUNAI_JOB_NAME or container hostname)
#   TS_STATE_DIR  where the node identity is kept (default: ~/.tailscale; mount it to skip re-login)
#   TS_EXTRA_ARGS extra flags for `tailscale up`, e.g. "--advertise-tags=tag:gpu"
COPY <<'EOF' /start-tailscale.sh
#!/usr/bin/env bash
set -e
STATE_DIR="${TS_STATE_DIR:-$HOME/.tailscale}"
SOCK=/var/run/tailscale/tailscaled.sock
mkdir -p "$STATE_DIR"
if ! pgrep -x tailscaled >/dev/null; then
  setsid nohup tailscaled --tun=userspace-networking --statedir="$STATE_DIR" --socket="$SOCK" \
    --socks5-server=localhost:1055 --outbound-http-proxy-listen=localhost:1055 \
    >/tmp/tailscaled.log 2>&1 &
  for _ in $(seq 50); do [[ -S "$SOCK" ]] && break; sleep 0.2; done
fi
tailscale up ${TS_AUTHKEY:+--auth-key="$TS_AUTHKEY"} \
  --hostname="${TS_HOSTNAME:-${RUNAI_JOB_NAME:-$(hostname)}}" \
  --ssh --accept-dns=false ${TS_EXTRA_ARGS:-} "$@"
echo "Tailscale IP: $(tailscale ip -4)"
EOF

# /start-minio.sh [endpoint access_key secret_key]: register the MinIO/S3 server as an mc alias and list its buckets.
#   MINIO_ENDPOINT, MINIO_ACCESS_KEY, MINIO_SECRET_KEY  (or pass them as arguments)
#   MINIO_ALIAS   alias name used with mc, e.g. `mc ls minio/bucket` (default: minio)
COPY <<'EOF' /start-minio.sh
#!/usr/bin/env bash
set -e
ENDPOINT="${1:-${MINIO_ENDPOINT:-}}"
ACCESS_KEY="${2:-${MINIO_ACCESS_KEY:-}}"
SECRET_KEY="${3:-${MINIO_SECRET_KEY:-}}"
ALIAS="${MINIO_ALIAS:-minio}"
if [[ -z "$ENDPOINT" || -z "$ACCESS_KEY" || -z "$SECRET_KEY" ]]; then
  echo "Usage: $0 <endpoint> <access_key> <secret_key>"
  echo "   or: set MINIO_ENDPOINT, MINIO_ACCESS_KEY, MINIO_SECRET_KEY"
  exit 1
fi
mc alias set "$ALIAS" "$ENDPOINT" "$ACCESS_KEY" "$SECRET_KEY"
echo "Buckets on '$ALIAS':"
mc ls "$ALIAS"
EOF

# /start-ngrok.sh [port]: expose a local port through ngrok and print the public URL (default: 8888 = JupyterLab).
#   NGROK_AUTHTOKEN   ngrok authtoken (only needed once; it is saved to the ngrok config)
#   NGROK_BASIC_AUTH  "user:password" to protect the URL; strongly recommended, Jupyter runs without a token
COPY <<'EOF' /start-ngrok.sh
#!/usr/bin/env bash
set -e
PORT="${1:-${NGROK_PORT:-8888}}"
if pgrep -x ngrok >/dev/null; then
  echo "ngrok is already running (free plan allows one agent); current tunnels:"
  curl -s http://127.0.0.1:4040/api/tunnels | grep -oE '"public_url":"[^"]*"|"addr":"[^"]*"' | cut -d'"' -f4 | paste - -
  exit 0
fi
if [[ -n "${NGROK_AUTHTOKEN:-}" ]]; then
  ngrok config add-authtoken "$NGROK_AUTHTOKEN" >/dev/null
fi
ARGS=()
if [[ -n "${NGROK_BASIC_AUTH:-}" ]]; then
  POLICY=/tmp/ngrok-policy.yml
  printf 'on_http_request:\n  - actions:\n      - type: basic-auth\n        config:\n          credentials:\n            - "%s"\n' \
    "$NGROK_BASIC_AUTH" > "$POLICY"
  chmod 600 "$POLICY"
  ARGS+=(--traffic-policy-file "$POLICY")
else
  echo "WARNING: NGROK_BASIC_AUTH is not set, anyone with the URL can reach port $PORT"
fi
setsid nohup ngrok http "$PORT" "${ARGS[@]}" --log=stdout > "/tmp/ngrok-$PORT.log" 2>&1 &
for _ in $(seq 50); do
  URL="$(curl -s http://127.0.0.1:4040/api/tunnels | grep -o '"public_url":"[^"]*"' | head -1 | cut -d'"' -f4)"
  [[ -n "$URL" ]] && break
  sleep 0.2
done
if [[ -z "$URL" ]]; then
  echo "ngrok did not come up, see /tmp/ngrok-$PORT.log:"
  tail -5 "/tmp/ngrok-$PORT.log"
  exit 1
fi
echo "ngrok URL for port $PORT: $URL"
EOF

# /start-triton.sh [model_repository]: start tritonserver and wait until it is ready.
#   TRITON_MODEL_REPO   model repository (default: /models)
#   TRITON_EXTRA_ARGS   extra tritonserver flags, e.g. "--model-control-mode=explicit --load-model=asr"
COPY <<'EOF' /start-triton.sh
#!/usr/bin/env bash
set -e
MODEL_REPO="${1:-${TRITON_MODEL_REPO:-/models}}"
if pgrep -x tritonserver >/dev/null; then
  echo "tritonserver is already running (log: /tmp/tritonserver.log)"
  exit 0
fi
if [[ ! -d "$MODEL_REPO" ]]; then
  echo "Model repository '$MODEL_REPO' does not exist. Usage: $0 <model_repository>"
  exit 1
fi
setsid nohup tritonserver --model-repository="$MODEL_REPO" ${TRITON_EXTRA_ARGS:-} > /tmp/tritonserver.log 2>&1 &
for _ in $(seq 300); do
  if curl -sf http://127.0.0.1:8000/v2/health/ready >/dev/null; then
    echo "tritonserver is ready: HTTP :8000, gRPC :8001, metrics :8002 (log: /tmp/tritonserver.log)"
    exit 0
  fi
  pgrep -x tritonserver >/dev/null || break
  sleep 1
done
echo "tritonserver is not ready, see /tmp/tritonserver.log:"
tail -20 /tmp/tritonserver.log
exit 1
EOF

RUN chmod +x /start-tailscale.sh /start-minio.sh /start-ngrok.sh /start-triton.sh \
    && ln -sf /start-tailscale.sh /usr/local/bin/ts-up

# Install Miniconda
RUN wget -qO /tmp/miniconda.sh https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh \
    && bash /tmp/miniconda.sh -b -p /opt/miniconda \
    && rm -f /tmp/miniconda.sh \
    && /opt/miniconda/bin/conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main \
    && /opt/miniconda/bin/conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r \
    && /opt/miniconda/bin/conda clean -afy

ENV PATH=/opt/miniconda/bin:${PATH}
ENV LD_LIBRARY_PATH=/workspace/install/lib:${LD_LIBRARY_PATH}

# Triton DALI wheel can shadow pip/conda optree with an incomplete module layout.
RUN printf '%s\n' '#!/usr/bin/env bash' \
    'if [[ -n "${PYTHONPATH:-}" ]]; then' \
    '  export PYTHONPATH="${PYTHONPATH//\/opt\/tritonserver\/backends\/dali\/wheel\/dali:}"' \
    '  export PYTHONPATH="${PYTHONPATH//:\/opt\/tritonserver\/backends\/dali\/wheel\/dali/}"' \
    '  export PYTHONPATH="${PYTHONPATH#/opt/tritonserver/backends/dali/wheel/dali}"' \
    'fi' \
    > /etc/profile.d/clean-pythonpath.sh \
    && chmod 644 /etc/profile.d/clean-pythonpath.sh

# Enable `conda activate` for interactive shells without per-user `conda init`
RUN printf '%s\n' 'source /opt/miniconda/etc/profile.d/conda.sh' > /etc/profile.d/conda.sh \
    && chmod 644 /etc/profile.d/conda.sh \
        && if ! grep -qxF 'source /opt/miniconda/etc/profile.d/conda.sh' /etc/bash.bashrc; then \
                 echo 'source /opt/miniconda/etc/profile.d/conda.sh' >> /etc/bash.bashrc; \
             fi \
        && if ! grep -qxF 'conda activate base >/dev/null 2>&1 || true' /etc/bash.bashrc; then \
                 echo 'conda activate base >/dev/null 2>&1 || true' >> /etc/bash.bashrc; \
             fi

# Ensure conda TOS cache is writable regardless of runtime user
RUN mkdir -p /root/.cache/conda-anaconda-tos /home/jovyan/.cache/conda-anaconda-tos \
    && chmod -R 777 /root/.cache/conda-anaconda-tos /home/jovyan/.cache/conda-anaconda-tos

# Install code-server
RUN curl -fsSL https://code-server.dev/install.sh | bash -e

# Install helper script for installing additional apps
RUN printf '#!/usr/bin/env bash\nset -e\nif [ "$#" -eq 0 ]; then\n  echo "Usage: install-app <apt-package> [more-packages...]"\n  exit 1\nfi\nmkdir -p /var/lib/apt/lists/partial\napt-get update\napt-get install -y "$@"\n' > /usr/local/bin/install-app \
    && chmod +x /usr/local/bin/install-app

# Install JupyterLab + server proxy + code-server proxy
# Use conda to install packages (more reliable for environment setup)
RUN /opt/miniconda/bin/conda install -y -q \
    six \
    python-dateutil \
    jupyterlab \
    jupyter-server-proxy \
    && /opt/miniconda/bin/pip install --no-cache-dir jupyter-codeserver-proxy uv \
    && /opt/miniconda/bin/jupyter server extension enable --sys-prefix jupyter_server_proxy \
    && /opt/miniconda/bin/conda clean -afy

# Expose system Python 3.12 (with torch/k2/icefall/sherpa-onnx) as a Jupyter kernel
RUN PIP_CONFIG_FILE=/dev/null /usr/bin/python3 -m pip install --no-cache-dir -i https://pypi.org/simple ipykernel \
    && /usr/bin/python3 -m ipykernel install --prefix /opt/miniconda --name k2-icefall \
        --display-name "Python 3.12 (icefall + sherpa-onnx)" --env PYTHONPATH /opt/icefall

# Configure notebook checkpoints to use a different directory
RUN mkdir -p /etc/jupyter /tmp/jupyter_checkpoints \
    && printf "c.FileCheckpoints.checkpoint_dir = '/tmp/jupyter_checkpoints'\n" > /etc/jupyter/jupyter_server_config.py \
    && printf "c.FileCheckpoints.checkpoint_dir = '/tmp/jupyter_checkpoints'\n" > /etc/jupyter/jupyter_notebook_config.py

# Start script to keep Dockerfile CMD short
RUN printf '#!/usr/bin/env bash\nset -e\nexport HOME=/home/jovyan\nif [[ -n "${PYTHONPATH:-}" ]]; then\n  export PYTHONPATH="${PYTHONPATH//\/opt\/tritonserver\/backends\/dali\/wheel\/dali:}"\n  export PYTHONPATH="${PYTHONPATH//:\/opt\/tritonserver\/backends\/dali\/wheel\/dali/}"\n  export PYTHONPATH="${PYTHONPATH#/opt/tritonserver/backends/dali/wheel/dali}"\nfi\nsource /opt/miniconda/etc/profile.d/conda.sh\nconda activate base\nif [[ -n "${TS_AUTHKEY:-}" || -f "${TS_STATE_DIR:-$HOME/.tailscale}/tailscaled.state" ]]; then\n  (/start-tailscale.sh > /tmp/ts-up.log 2>&1 &)\nfi\nif [[ -n "${MINIO_ENDPOINT:-}" ]]; then\n  /start-minio.sh > /tmp/minio.log 2>&1 || true\nfi\nBASE_URL="/${RUNAI_PROJECT:-}/${RUNAI_JOB_NAME:-}"\nBASE_URL="$(echo "$BASE_URL" | sed "s#//*#/#g")"\nexec jupyter lab --ip=0.0.0.0 --port=8888 --no-browser --allow-root --ServerApp.base_url="$BASE_URL" --ServerApp.root_dir=/ --ServerApp.token=""\n' \
    > /start.sh \
    && chmod +x /start.sh

# Set entrypoint (short form, open from /)
CMD ["/start.sh"]
