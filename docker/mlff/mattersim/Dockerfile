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
ENV CONDA_ENV="mattersim" \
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
# torchaudio, torch-scatter, torch-sparse, torch-geometric, torch-dftd, mattersim, pymatgen stack
# below is built against cu121. Bumping torch requires a coordinated base-image + full-stack
# revision, tracked separately. Exploitability: mattersim's calculator path in
# tasks/utils/mlff_calculator_utils.py calls MatterSimCalculator(load_path="MatterSim-v1.0.0-5M.pth",
# device=...) — a package-bundled checkpoint name, not an externally supplied FlyteFile — same
# no-external-checkpoint pattern as chgnet/mace/matgl. mattersim's own internal torch.load call is
# outside this repo and unverified.

RUN /opt/conda/envs/${CONDA_ENV}/bin/pip install --no-cache-dir torch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1 --index-url https://download.pytorch.org/whl/cu121 && \
    for i in 1 2 3 4 5; do \
      /opt/conda/envs/${CONDA_ENV}/bin/pip install --no-cache-dir torch-scatter torch-sparse torch-geometric -f https://data.pyg.org/whl/torch-2.4.0+cu121.html && break || { echo "data.pyg.org attempt $i failed, retrying in 15s..."; sleep 15; }; \
    done

RUN /opt/conda/envs/${CONDA_ENV}/bin/pip install --no-cache-dir pymatgen intermat torch-dftd pynanoflann mattersim

# mattersim's own install above has no upper pin on its torch requirement, so pip's resolver
# silently bumps torch/torchvision/torchaudio past the 2.4.1/cu121 pin set above (confirmed
# empirically: ended up at torch 2.14.0+cu130 in a built image). That newer torch triggers a
# C-extension JIT/codegen path mattersim/torch.compile needs at runtime, which this runtime-only
# CUDA base has no compiler for ("Failed to find C compiler"), and reopens CVE-2025-32434. Re-pin
# immediately after the mattersim install so nothing downstream can silently re-bump it again.
RUN /opt/conda/envs/${CONDA_ENV}/bin/pip install --no-cache-dir torch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1 --index-url https://download.pytorch.org/whl/cu121

RUN /opt/conda/envs/${CONDA_ENV}/bin/pip install --no-cache-dir mp-api

# CVE remediation: force patched versions of flytekit's/the scientific stack's transitive
# Python dependencies. Placed last in the pip chain so nothing installed above can silently
# pull these back down. GitPython is flytekit-side (source/version tracking) — 15 findings,
# all closed by 3.1.58.
#
# NOT YET ADDRESSED: ~30 findings in this image are in Go-language components
# (go-git, go-billy, golang.org/x/crypto, golang.org/x/net, golang.org/x/text,
# google.golang.org/grpc, and the Go stdlib itself — detected by the scanner's "gobinary"
# analyzer). No RUN step in this Dockerfile installs anything Go-related, and the scan
# report's HTML template does not record which binary these were found in (conda-pkg and
# node-pkg both show clean). Until that binary is identified, no fix can be applied here
# without risking an unrelated or ineffective change. See the chat response for how to
# locate it.
# setuptools ceiling <82: confirmed empirically that setuptools 82.0.0 removed pkg_resources
# entirely (81.0.0 still has it); some deps (e.g. uma via fairchem-core) import pkg_resources
# at runtime and crash with ModuleNotFoundError if it is upgraded past that line.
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
    "setuptools>=78.1.1,<82"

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
LABEL description="MLFF MatterSim container with CUDA 12.1 and Flyte" \
      maintainer="Souvik" \
      version="stable"

# --- non-root runtime (Trivy DS-0002) ----------------------------------
# Appended at EOF on purpose: every layer above stays a cache hit, so a
# rebuild reuses the existing scientific stack byte-for-byte (verified:
# the patched image's lower layer digests are identical to the pristine
# image's). Install prefixes (/opt/conda, /opt/LUNAR, ...) stay root-owned
# 755 -- they are read-only at runtime and a recursive chown would
# duplicate gigabytes into a new layer. Only writable paths are reassigned.
ENV HOME=/home/matter \
    MPLCONFIGDIR=/home/matter/.config/matplotlib \
    XDG_CACHE_HOME=/home/matter/.cache \
    HF_HOME=/home/matter/.cache/huggingface \
    TORCH_HOME=/home/matter/.cache/torch

RUN groupadd -g 1000 matter \
 && useradd -u 1000 -g 1000 -m -d /home/matter -s /bin/bash matter \
 && mkdir -p /home/matter/.cache /home/matter/.config/matplotlib

RUN mkdir -p /workspace /root \
 && chown -R 1000:1000 /workspace /home/matter /root

USER 1000:1000
