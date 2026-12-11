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
RUN apt-get update --fix-missing && \
    apt-get install -y --only-upgrade \
    dirmngr gnupg gnupg-l10n gnupg-utils gnupg2 gpg gpg-agent \
    gpg-wks-client gpg-wks-server gpgconf gpgsm gpgv \
    libssl3 openssl && \
    apt-get install -y \
    wget bzip2 ca-certificates \
    libglib2.0-0 libxext6 libsm6 libxrender1 \
    git mercurial subversion curl vim nano && \
    apt-get clean && rm -rf /var/lib/apt/lists/*

# ==============================================================================
# PHASE 3: PACKAGE MANAGER & SHELL [STATIC - ONLY MODIFY ENV VARS BELOW]
# ==============================================================================
ENV CONDA_ENV="mace" \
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

# torch pinned at 2.4.1+cu121 — see CVE remediation notes below.
# CVE-2025-32434 (fixed in torch 2.6.0) is DEFERRED: PyTorch does not publish +cu121 wheels for
# torch>=2.6.0 (the cu121 index tops out at 2.5.x), and this base image / the full torchvision,
# torchaudio, torch-scatter, torch-sparse, torch-geometric, torch-dftd, mace-torch, pymatgen stack
# below is built against cu121. Bumping torch requires a coordinated base-image + full-stack
# revision, tracked separately. Exploitability here is reduced: the mace calculator path in
# tasks/utils/mlff_calculator_utils.py calls mace.calculators.mace_mp(model=size, ...) with no
# externally supplied checkpoint — weight loading is internal to the mace-torch package's own
# bundled/downloaded pretrained MACE-MP models, the same pattern as chgnet. This does not close
# the CVE (mace-torch's own internal torch.load call is outside this repo and unverified), but
# there is no code path here where an attacker-influenced file reaches torch.load, unlike the
# uma/nequip calculator paths in the same file, which do accept a FlyteFile checkpoint.
RUN /opt/conda/envs/${CONDA_ENV}/bin/pip install --no-cache-dir torch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1 --index-url https://download.pytorch.org/whl/cu121 && \
    /opt/conda/envs/${CONDA_ENV}/bin/pip install --no-cache-dir torch-scatter torch-sparse torch-geometric -f https://data.pyg.org/whl/torch-2.4.0+cu121.html

RUN /opt/conda/envs/${CONDA_ENV}/bin/pip install --no-cache-dir pymatgen intermat torch-dftd pynanoflann mace-torch

RUN /opt/conda/envs/${CONDA_ENV}/bin/pip install --no-cache-dir mp-api

# CVE remediation: force patched versions of flytekit's/the scientific stack's transitive
# dependencies. Placed last in the pip chain so nothing installed above can silently pull
# these back down. GitPython is flytekit-side (source/version tracking), not part of the
# scientific stack — 15 findings across GHSA-2f96.../GHSA-wvpp..., all closed by 3.1.58.
RUN /opt/conda/envs/${CONDA_ENV}/bin/pip install --no-cache-dir --upgrade \
    "GitPython>=3.1.58" \
    "PyJWT>=2.13.0" \
    "aiohttp>=3.14.3" \
    "cryptography>=50.0.0" \
    "msgpack>=1.2.1" \
    "pillow>=12.3.0" \
    "pyasn1>=0.6.4" \
    "pymdown-extensions>=11.0.1" \
    "urllib3>=2.7.0" \
    "setuptools>=78.1.1"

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
LABEL description="MLFF MACE container with CUDA 12.1 and Flyte" \
      maintainer="Souvik" \
      version="stable"
