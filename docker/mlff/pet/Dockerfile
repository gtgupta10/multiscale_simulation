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
ENV CONDA_ENV="petmad" \
    PYTHON_VERSION="3.11"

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

# torch pinned at 2.5.1+cu121 — see CVE remediation notes below.
# CVE-2025-32434 (fixed in torch 2.6.0) is DEFERRED: PyTorch does not publish +cu121 wheels for
# torch>=2.6.0 (the cu121 index tops out at 2.5.x). Exploitability: the pet calculator path in
# tasks/utils/mlff_calculator_utils.py calls UPETCalculator(model=model, version=version, ...)
# with no externally supplied checkpoint.
RUN /opt/conda/envs/${CONDA_ENV}/bin/pip install --no-cache-dir torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121 && \
    /opt/conda/envs/${CONDA_ENV}/bin/pip install --no-cache-dir torch-scatter torch-sparse torch-geometric -f https://data.pyg.org/whl/torch-2.5.0+cu121.html

RUN /opt/conda/envs/${CONDA_ENV}/bin/pip install --no-cache-dir pymatgen intermat torch-dftd pynanoflann && \
    /opt/conda/envs/${CONDA_ENV}/bin/pip install --no-cache-dir "upet==0.2.6"
# upet PINNED at 0.2.6, not left unpinned. Verified via direct source comparison:
# upet>=0.2.0,<=0.2.6 requires metatrain>=2026.3.1,<2026.4, which computes PET's per-atom
# neighbor count with torch.bincount(centers, minlength=num_nodes) — this works.
# upet==0.3.0 (what an unpinned install resolves to) requires metatrain>=2026.4,<2026.5.
# metatrain 2026.4 rewrote that computation to a scatter_add_ call with a dtype bug —
# confirmed by diffing metatrain/pet/modules/structures.py between the two PyPI releases.
# Do not remove this pin without confirming metatrain has fixed the scatter_add_ dtype bug.

RUN /opt/conda/envs/${CONDA_ENV}/bin/pip install --no-cache-dir mp-api

# CVE remediation: force patched versions of this image's flagged transitive dependencies.
RUN /opt/conda/envs/${CONDA_ENV}/bin/pip install --no-cache-dir --upgrade \
    "aiohttp>=3.14.3" \
    "cryptography>=50.0.0" \
    "msgpack>=1.2.1" \
    "pillow>=12.3.0" \
    "pyasn1>=0.6.4" \
    "pymdown-extensions>=11.0.1"

# ==============================================================================
# PHASE 6: DOMAIN-SPECIFIC BUILDS & PATCHES [DYNAMIC - MODIFIABLE]
# ==============================================================================
# nvalchemiops ships two conflicting requirements across its own files:
#   - batch_cell_list.py uses @torch.library.custom_op, whose schema inference needs real
#     torch.Tensor class objects in annotations, not the lazy strings that
#     `from __future__ import annotations` produces (this is the infer_schema ValueError).
#   - _compiled_pair_fn.py relies on `from __future__ import annotations` to allow a forward
#     self-reference (CompiledPairFn used inside its own class body) — removing it there causes
#     NameError: name 'CompiledPairFn' is not defined.
# Fix: only strip the future-annotations import from files that actually declare a custom_op.
RUN NVOPS_DIR="/opt/conda/envs/${CONDA_ENV}/lib/python${PYTHON_VERSION}/site-packages/nvalchemiops" && \
    grep -rl "torch.library.custom_op" "$NVOPS_DIR" --include="*.py" | \
    xargs -r sed -i '/from __future__ import annotations/d' && \
    sed -i "s/-> D3Parameters/-> 'D3Parameters'/g" "$NVOPS_DIR/torch/interactions/dispersion/_dftd3.py"

# ==============================================================================
# PHASE 7: PATHS & FLYTE METADATA [DYNAMIC - MODIFIABLE]
# ==============================================================================
# RUN ln -sf /opt/conda/envs/${CONDA_ENV}/bin/pyflyte* /usr/local/bin/ 2>/dev/null || true

ARG HF_TOKEN
ENV PATH="/opt/conda/envs/${CONDA_ENV}/bin:$PATH" \
        CONDA_DEFAULT_ENV=${CONDA_ENV} \
        CONDA_PREFIX=/opt/conda/envs/${CONDA_ENV} \
        HF_TOKEN=${HF_TOKEN}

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
LABEL description="MLFF PET-MAD container with CUDA 12.1 and Flyte" \
      maintainer="Souvik" \
      version="stable"
