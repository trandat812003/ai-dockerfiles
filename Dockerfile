FROM jupyter/scipy-notebook

# Switch to root to install system packages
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
    rsync \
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

# Install Miniconda and make it the default conda
RUN wget -qO /tmp/miniconda.sh https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh \
    && bash /tmp/miniconda.sh -b -p /opt/miniconda \
    && rm -f /tmp/miniconda.sh \
    && /opt/miniconda/bin/conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main \
    && /opt/miniconda/bin/conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r \
    && /opt/miniconda/bin/conda clean -afy \
    && chown -R ${NB_UID}:${NB_GID} /opt/miniconda

# Install code-server
RUN curl -fsSL https://code-server.dev/install.sh | sh

ENV PATH=/opt/miniconda/bin:${PATH}

# Enable `conda activate` for interactive shells without per-user `conda init`
RUN printf '%s\n' 'source /opt/miniconda/etc/profile.d/conda.sh' > /etc/profile.d/conda.sh \
        && chmod 644 /etc/profile.d/conda.sh \
        && if ! grep -qxF 'source /opt/miniconda/etc/profile.d/conda.sh' /etc/bash.bashrc; then \
                 echo 'source /opt/miniconda/etc/profile.d/conda.sh' >> /etc/bash.bashrc; \
             fi \
        && if ! grep -qxF 'conda activate base >/dev/null 2>&1 || true' /etc/bash.bashrc; then \
                 echo 'conda activate base >/dev/null 2>&1 || true' >> /etc/bash.bashrc; \
             fi

# Ensure conda TOS cache is writable for the runtime user
RUN mkdir -p /home/jovyan/.cache/conda-anaconda-tos \
    && chown -R ${NB_UID}:${NB_GID} /home/jovyan/.cache

# Grant jovyan sudo access without password so additional apps can be installed later
RUN usermod -aG sudo jovyan \
    && echo "jovyan ALL=(ALL) NOPASSWD:ALL" >> /etc/sudoers \
    && mkdir -p /home/jovyan/.config/code-server \
    && printf '#!/usr/bin/env bash\nset -e\nif [ "$#" -eq 0 ]; then\n  echo "Usage: install-app <apt-package> [more-packages...]"\n  exit 1\nfi\nsudo mkdir -p /var/lib/apt/lists/partial\nsudo apt-get update\nsudo apt-get install -y "$@"\n' > /usr/local/bin/install-app \
    && chmod +x /usr/local/bin/install-app \
    && chown -R ${NB_UID}:${NB_GID} /home/jovyan/.config \
    && printf 'export HOME=/home/jovyan\ncd /home/jovyan\n' > /etc/profile.d/00-jovyan-home.sh \
    && chmod +x /etc/profile.d/00-jovyan-home.sh

# Start script to keep Dockerfile CMD short
RUN printf '#!/usr/bin/env bash\nset -e\nsource /opt/miniconda/etc/profile.d/conda.sh\nconda activate base\nBASE_URL="/${RUNAI_PROJECT:-}/${RUNAI_JOB_NAME:-}"\nBASE_URL="$(echo "$BASE_URL" | sed "s#//*#/#g")"\nexec jupyter lab --ip=0.0.0.0 --port=8888 --no-browser --allow-root --ServerApp.base_url="$BASE_URL" --ServerApp.root_dir=/ --ServerApp.token=""\n' \
    > /start.sh \
    && chmod +x /start.sh

# Switch back to jovyan (default jupyter user)
USER ${NB_UID}

# Install jupyter-server-proxy and jupyter-codeserver-proxy for launcher icon
# Must use /opt/conda/bin/pip — Jupyter runs from /opt/conda, not Miniconda
RUN /opt/conda/bin/pip install --no-cache-dir \
    jupyter-server-proxy \
    jupyter-codeserver-proxy \
    uv \
    && /opt/conda/bin/jupyter server extension enable --sys-prefix jupyter_server_proxy


ENV HOME=/home/jovyan

# Set entrypoint (shell form so env vars are expanded at runtime)
# CMD start-notebook.sh \
#     --NotebookApp.base_url=/${RUNAI_PROJECT}/${RUNAI_JOB_NAME} \
#     --NotebookApp.token=''

# Configure notebook checkpoints to use a different directory
RUN mkdir -p /etc/jupyter /tmp/jupyter_checkpoints \
    && printf "c.FileCheckpoints.checkpoint_dir = '/tmp/jupyter_checkpoints'\n" > /etc/jupyter/jupyter_server_config.py \
    && printf "c.FileCheckpoints.checkpoint_dir = '/tmp/jupyter_checkpoints'\n" > /etc/jupyter/jupyter_notebook_config.py



# Set entrypoint (short form, open from /)
CMD ["/start.sh"]
