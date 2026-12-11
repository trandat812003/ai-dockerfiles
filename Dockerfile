FROM nvcr.io/nim/nvidia/nemotron-asr-streaming:latest

# Ensure package installation works even if base image defaults to non-root user
USER root

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
	htop \
	ffmpeg \
	build-essential \
	git \
	curl \
	wget \
	unzip \
	sudo \
	&& apt-get clean \
	&& rm -rf /var/lib/apt/lists/*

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

# Install Miniconda
RUN wget -qO /tmp/miniconda.sh https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh \
	&& bash /tmp/miniconda.sh -b -p /opt/miniconda \
	&& rm -f /tmp/miniconda.sh \
	&& /opt/miniconda/bin/conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main \
	&& /opt/miniconda/bin/conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r \
	&& /opt/miniconda/bin/conda clean -afy \
	&& /opt/miniconda/bin/conda init bash \
	&& /opt/miniconda/bin/conda init zsh

ENV PATH=/opt/miniconda/bin:${PATH}
ENV PIP_CONFIG_FILE=/dev/null
ENV PIP_INDEX_URL=https://pypi.org/simple
ENV PIP_EXTRA_INDEX_URL=https://pypi.ngc.nvidia.com
ENV NIM_SKIP_MODEL_DOWNLOAD=true

# numba (pulled by librosa) does not support Python 3.14 yet.
# Pin the base conda interpreter to Python 3.13 to keep ASR deps installable.
RUN /opt/miniconda/bin/conda install -y python=3.13 pip setuptools wheel \
	&& /opt/miniconda/bin/conda clean -afy

# Ensure conda TOS cache is writable regardless of runtime user
RUN mkdir -p /root/.cache/conda-anaconda-tos /home/jovyan/.cache/conda-anaconda-tos \
	&& chmod -R 777 /root/.cache/conda-anaconda-tos /home/jovyan/.cache/conda-anaconda-tos

# Install code-server
RUN curl -fsSL https://code-server.dev/install.sh | sh

# Install helper script for installing additional apps
RUN printf '#!/usr/bin/env bash\nset -e\nif [ "$#" -eq 0 ]; then\n  echo "Usage: install-app <apt-package> [more-packages...]"\n  exit 1\nfi\napt-get update\napt-get install -y "$@"\n' > /usr/local/bin/install-app \
	&& chmod +x /usr/local/bin/install-app

# Install JupyterLab + server proxy + code-server proxy
RUN /opt/miniconda/bin/pip install --no-cache-dir \
    -i https://pypi.org/simple \
    --extra-index-url https://download.pytorch.org/whl/cu132 \
    jupyterlab \
    jupyter-server-proxy \
    jupyter-codeserver-proxy \
    numpy pandas nvidia-riva-client jiwer librosa soundfile \
    "nemo-toolkit[asr]" \
    torch torchaudio \
    kaldialign \
 && jupyter server extension enable --sys-prefix jupyter_server_proxy

# Configure notebook checkpoints to use a different directory
RUN mkdir -p /etc/jupyter /tmp/jupyter_checkpoints \
	&& printf "c.FileCheckpoints.checkpoint_dir = '/tmp/jupyter_checkpoints'\n" > /etc/jupyter/jupyter_server_config.py \
	&& printf "c.FileCheckpoints.checkpoint_dir = '/tmp/jupyter_checkpoints'\n" > /etc/jupyter/jupyter_notebook_config.py

# Start script to keep Dockerfile CMD short
RUN printf '#!/usr/bin/env bash\nset -e\nunset PYTHONHOME\nunset PYTHONPATH\nBASE_URL="/${RUNAI_PROJECT:-}/${RUNAI_JOB_NAME:-}"\nBASE_URL="$(echo "$BASE_URL" | sed "s#//*#/#g")"\nexec /opt/miniconda/bin/jupyter lab --ip=0.0.0.0 --port=8888 --no-browser --allow-root --ServerApp.base_url="$BASE_URL" --ServerApp.root_dir=/ --ServerApp.token=""\n' \
	> /start.sh \
	&& chmod +x /start.sh

# Override entrypoint to skip NIM startup
ENTRYPOINT ["/start.sh"]