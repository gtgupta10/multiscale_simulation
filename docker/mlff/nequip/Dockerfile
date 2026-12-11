# ==============================================================================
# PHASE 1: BASE OS & CORE ENV
# devel image (was runtime) — required for AOTInductor CUDA compilation
# ==============================================================================
FROM nvidia/cuda:12.4.1-devel-ubuntu22.04

ENV LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    DEBIAN_FRONTEND=noninteractive \
    PATH=/opt/conda/bin:$PATH

# ==============================================================================
# PHASE 2: SYSTEM DEPENDENCIES
# ==============================================================================
# CVE remediation: --only-upgrade patches packages already present in this image.
# linux-libc-dev is pulled in transitively (this is a -devel image; libc6-dev, needed
# to compile the AOTInductor/CUDA extensions below, depends on it). It ships kernel
# UAPI headers used at compile time only — the container runs on the host's actual
# kernel, so these ~317 CVEs describe header definitions, not executing kernel code.
# Low-risk to bump; closes the large majority of this image's findings.
RUN apt-get update --fix-missing && \
    apt-get install -y --only-upgrade \
    dirmngr gnupg gnupg-l10n gnupg-utils gnupg2 gpg gpg-agent \
    gpg-wks-client gpg-wks-server gpgconf gpgsm gpgv \
    libssl3 openssl linux-libc-dev && \
    apt-get install -y \
    wget bzip2 ca-certificates \
    libglib2.0-0 libxext6 libsm6 libxrender1 \
    git mercurial subversion curl vim nano && \
    apt-get clean && rm -rf /var/lib/apt/lists/*

# ==============================================================================
# PHASE 3: PACKAGE MANAGER & SHELL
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
# PHASE 5: SCIENTIFIC DEPENDENCIES
# ==============================================================================
RUN /opt/conda/bin/conda install -n ${CONDA_ENV} -y -c conda-forge \
    numpy pandas scikit-learn scipy \
    ase phonopy phono3py jarvis-tools \
    h5py plotly ruamel.yaml elastic && \
    /opt/conda/bin/conda clean -afy

# torch is already 2.6.0+cu124 here — this closes CVE-2025-32434, which is deferred in the
# other MLFF images (chgnet/mace/matgl/mattersim) because their cu121 base can't take torch
# >=2.6.0. No change needed on this line.
RUN /opt/conda/envs/${CONDA_ENV}/bin/pip install --no-cache-dir \
    torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 \
    --index-url https://download.pytorch.org/whl/cu124

RUN /opt/conda/envs/${CONDA_ENV}/bin/pip install --no-cache-dir \
    pymatgen intermat torch-dftd pynanoflann \
    git+https://github.com/mir-group/nequip.git

RUN /opt/conda/envs/${CONDA_ENV}/bin/pip install --no-cache-dir mp-api

# CVE remediation: force patched versions of flytekit's/the scientific stack's transitive
# dependencies. Placed last in the pip chain so nothing installed above can silently pull
# these back down. hydra-core is pulled in by nequip's own config system.
RUN /opt/conda/envs/${CONDA_ENV}/bin/pip install --no-cache-dir --upgrade \
    "hydra-core>=1.3.4" \
    "PyJWT>=2.13.0" \
    "aiohttp>=3.14.3" \
    "cryptography>=50.0.0" \
    "msgpack>=1.2.1" \
    "pillow>=12.3.0" \
    "pyasn1>=0.6.4" \
    "pymdown-extensions>=11.0.1" \
    "urllib3>=2.7.0" \
    "setuptools>=78.1.1"

# ==============================================================================
# PHASE 6: DOMAIN-SPECIFIC BUILDS & PATCHES [DYNAMIC - MODIFIABLE]
# ==============================================================================

# ==============================================================================
# PHASE 7: PATHS & FLYTE METADATA
# ==============================================================================
RUN ln -sf /opt/conda/envs/${CONDA_ENV}/bin/pyflyte* /usr/local/bin/ 2>/dev/null || true

ENV PATH="/opt/conda/envs/${CONDA_ENV}/bin:$PATH" \
    CONDA_DEFAULT_ENV=${CONDA_ENV} \
    CONDA_PREFIX=/opt/conda/envs/${CONDA_ENV}

ARG tag
ENV FLYTE_INTERNAL_IMAGE=$tag

# ==============================================================================
# PHASE 8: WORKSPACE & CODE INGESTION [STATIC - NON-MODIFIABLE]
# ==============================================================================
RUN mkdir -p /workspace /models
WORKDIR /workspace
COPY Dockerfile .
# COPY compiled_model.nequip.pt2 /models/
ENV PYTHONPATH="/workspace"

# ==============================================================================
# PHASE 9: ENTRYPOINT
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
# PHASE 10: METADATA
# ==============================================================================
LABEL description="NequIP container with CUDA 12.4, PyTorch 2.6, and Flyte" \
      maintainer="Souvik" \
      version="stable"
