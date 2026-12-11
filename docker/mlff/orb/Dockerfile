# ==============================================================================
# PHASE 1: BASE OS & CORE ENV [STATIC - MODIFIABLE (ONLY BASE IMAGE)]
# ==============================================================================
FROM nvidia/cuda:12.1.1-runtime-ubuntu22.04

ENV LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    DEBIAN_FRONTEND=noninteractive \
    PATH=/opt/conda/bin:$PATH

# ==============================================================================
# PHASE 2: SYSTEM DEPENDENCIES [DYNAMIC - MODIFIABLE]
# ==============================================================================
# CVE remediation: --only-upgrade patches packages already present in this image.
# linux-libc-dev shows up here (unlike the other runtime-based MLFF images) because
# g++ below pulls in libc6-dev, which depends on it. It ships kernel UAPI headers used
# at compile time only — the container runs on the host's actual kernel, so these CVEs
# describe header definitions, not executing kernel code. Low-risk to bump.
RUN apt-get update --fix-missing && \
    apt-get install -y --only-upgrade \
    dirmngr gnupg gnupg-l10n gnupg-utils gnupg2 gpg gpg-agent \
    gpg-wks-client gpg-wks-server gpgconf gpgsm gpgv \
    libssl3 openssl linux-libc-dev && \
    apt-get install -y \
    wget bzip2 ca-certificates \
    libglib2.0-0 libxext6 libsm6 libxrender1 \
    git mercurial subversion curl vim nano \
    g++ && \
    apt-get clean && rm -rf /var/lib/apt/lists/*

# ==============================================================================
# PHASE 3: PACKAGE MANAGER & SHELL [STATIC - ONLY MODIFY ENV VARS BELOW]
# ==============================================================================
ENV CONDA_ENV="orb" \
    PYTHON_VERSION="3.12"

RUN curl -L -o /tmp/miniforge.sh https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh && \
    bash /tmp/miniforge.sh -b -p /opt/conda && \
    rm /tmp/miniforge.sh && \
    ln -s /opt/conda/etc/profile.d/conda.sh /etc/profile.d/conda.sh && \
    /opt/conda/bin/conda config --set always_yes yes && \
    /opt/conda/bin/conda clean -afy

RUN /opt/conda/bin/conda create -n ${CONDA_ENV} python=${PYTHON_VERSION} -y

SHELL ["/bin/bash", "--login", "-c"]
RUN echo ". /opt/conda/etc/profile.d/conda.sh" >> ~/.bashrc && \
    echo "conda activate ${CONDA_ENV}" >> ~/.bashrc

# ==============================================================================
# PHASE 4: CORE FLYTE DEPENDENCIES [STATIC - NON-MODIFIABLE]
# ==============================================================================
RUN /opt/conda/envs/${CONDA_ENV}/bin/pip install --no-cache-dir -U flytekit flytekitplugins-pod

# ==============================================================================
# PHASE 5: SCIENTIFIC DEPENDENCIES [DYNAMIC - MODIFIABLE]
# ==============================================================================
RUN /opt/conda/bin/conda install -n ${CONDA_ENV} -y -c conda-forge \
    numpy pandas scikit-learn scipy \
    ase phonopy phono3py jarvis-tools \
    h5py plotly ruamel.yaml elastic && \
    /opt/conda/bin/conda clean -afy

ENV PIP_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cu121

# NOTE: torch==2.4.1+cu121 is not flagged in this fix guide, but it is the exact version
# flagged CRITICAL (CVE-2025-32434) in every other MLFF image on this base. Left unchanged
# here since the fix guide didn't list it — do not treat its absence as confirmation the
# image is unaffected; re-check on the next scan.
RUN /opt/conda/envs/${CONDA_ENV}/bin/pip install --no-cache-dir torch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1 --index-url https://download.pytorch.org/whl/cu121 && \
    for i in 1 2 3 4 5; do \
      /opt/conda/envs/${CONDA_ENV}/bin/pip install --no-cache-dir torch-scatter torch-sparse torch-geometric -f https://data.pyg.org/whl/torch-2.4.0+cu121.html && break || { echo "data.pyg.org attempt $i failed, retrying in 15s..."; sleep 15; }; \
    done
RUN /opt/conda/envs/${CONDA_ENV}/bin/pip install --no-cache-dir pymatgen intermat torch-dftd pynanoflann orb-models

RUN /opt/conda/envs/${CONDA_ENV}/bin/pip install --no-cache-dir mp-api

# CVE remediation: force patched versions of this image's flagged transitive dependencies.
# Placed last so nothing installed above can silently pull these back down. cryptography is
# already newer here (48.0.1) than the other images but still needs to clear 50.0.0 to close
# CVE-2026-69247. PyJWT/setuptools/urllib3/GitPython aren't in this image's finding list, so
# they're intentionally left out here (see the fix guide's own "smallest compatible change"
# instruction) — add them if a future scan flags them.
RUN /opt/conda/envs/${CONDA_ENV}/bin/pip install --no-cache-dir --upgrade \
    "aiohttp>=3.14.3" \
    "cryptography>=50.0.0" \
    "msgpack>=1.2.1" \
    "pillow>=12.3.0" \
    "pyasn1>=0.6.4" \
    "pymdown-extensions>=11.0.1"

# RUN /opt/conda/envs/${CONDA_ENV}/bin/pip install --no-cache-dir git+https://github.com/MDIL-SNU/SevenNet.git git+https://github.com/microsoft/mattersim.git

# RUN /opt/conda/envs/${CONDA_ENV}/bin/pip install --no-cache-dir "setuptools>=68.0" "e3nn==0.5.1"

# ==============================================================================
# PHASE 6: DOMAIN-SPECIFIC BUILDS & PATCHES [DYNAMIC - MODIFIABLE]
# ==============================================================================
# RUN find /opt/conda/envs/${CONDA_ENV}/lib/python${PYTHON_VERSION}/site-packages/nvalchemiops -name "*.py" -exec sed -i '/from __future__ import annotations/d' {} + && \
#     sed -i "s/-> D3Parameters/-> 'D3Parameters'/g" /opt/conda/envs/${CONDA_ENV}/lib/python${PYTHON_VERSION}/site-packages/nvalchemiops/torch/interactions/dispersion/_dftd3.py    

# ==============================================================================
# PHASE 7: PATHS & FLYTE METADATA [DYNAMIC - MODIFIABLE]
# ==============================================================================
# RUN ln -sf /opt/conda/envs/${CONDA_ENV}/bin/pyflyte* /usr/local/bin/ 2>/dev/null || true

ENV PATH="/opt/conda/envs/${CONDA_ENV}/bin:$PATH" \
        CONDA_DEFAULT_ENV=${CONDA_ENV} \
        CONDA_PREFIX=/opt/conda/envs/${CONDA_ENV} 

ARG tag
ENV FLYTE_INTERNAL_IMAGE=$tag

# ==============================================================================
# PHASE 8: WORKSPACE & CODE INGESTION [STATIC - NON-MODIFIABLE]
# ==============================================================================
RUN mkdir -p /workspace
WORKDIR /workspace
COPY Dockerfile .
ENV PYTHONPATH="/workspace"

# ==============================================================================
# PHASE 9: ENTRYPOINT & METADATA [STATIC STRUCTURE - DYNAMIC LABELS]
# ==============================================================================
RUN echo '#!/bin/bash' > /entrypoint.sh && \
    echo 'set -e' >> /entrypoint.sh && \
    echo 'source /opt/conda/etc/profile.d/conda.sh' >> /entrypoint.sh && \
    echo "conda activate ${CONDA_ENV}" >> /entrypoint.sh && \
    echo 'exec "$@"' >> /entrypoint.sh && \
    chmod +x /entrypoint.sh

ENTRYPOINT ["/entrypoint.sh"]
CMD ["bash"]

# ==============================================================================
# PHASE 10: METADATA [DYNAMIC - MODIFY LABELS AS NEEDED]
# ==============================================================================
LABEL description="MLFF ORB container with CUDA 12.1 and Flyte" \
      maintainer="Souvik" \
      version="stable"
