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
# build-essential (gcc/g++) is required at RUNTIME, not just build time: fairchem's
# pretrained_mlip.load_predict_unit() defaults to InferenceSettings "default"
# (compile=True), which routes through torch._dynamo/inductor -> Triton, and Triton
# JIT-compiles a small C driver shim on first use (both the CUDA backend's
# CudaUtils() and the CPU inductor C++ wrapper need a compiler on PATH). Without it:
# "torch._inductor.exc.InductorError: RuntimeError: Failed to find C compiler."
# Confirmed empirically: this runtime-only CUDA base never had one installed.
RUN apt-get update --fix-missing && \
    apt-get install -y --only-upgrade \
    dirmngr gnupg gnupg-l10n gnupg-utils gnupg2 gpg gpg-agent \
    gpg-wks-client gpg-wks-server gpgconf gpgsm gpgv \
    libssl3 openssl && \
    apt-get install -y \
    wget bzip2 ca-certificates build-essential \
    libglib2.0-0 libxext6 libsm6 libxrender1 \
    git mercurial subversion curl vim nano && \
    apt-get clean && rm -rf /var/lib/apt/lists/*

# ==============================================================================
# PHASE 3: PACKAGE MANAGER & SHELL [STATIC - ONLY MODIFY ENV VARS BELOW]
# ==============================================================================
ENV CONDA_ENV="uma" \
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
    h5py plotly ruamel.yaml elastic \
    matplotlib seaborn && \
    /opt/conda/bin/conda clean -afy

ENV PIP_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cu121

# NOTE: torch==2.4.1+cu121 is not flagged in this fix guide, but it is the exact version
# flagged CRITICAL (CVE-2025-32434) in every other MLFF image on this base — and unlike
# those images, the uma calculator path in tasks/utils/mlff_calculator_utils.py DOES pass
# an externally supplied checkpoint (a FlyteFile pulled from
# gs://YOUR_BUCKET/UMA_checkpoint_files/...) into pretrained_mlip.load_predict_unit,
# which reaches torch.load. The "no external checkpoint reaches torch.load" mitigation used
# to justify deferring torch elsewhere does NOT apply here. Left unchanged only because it's
# not in this scan's findings — treat this as a priority to confirm on the next scan, not as
# evidence the image is safe.
RUN /opt/conda/envs/${CONDA_ENV}/bin/pip install --no-cache-dir torch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1 --index-url https://download.pytorch.org/whl/cu121 && \
    for i in 1 2 3 4 5; do \
      /opt/conda/envs/${CONDA_ENV}/bin/pip install --no-cache-dir torch-scatter torch-sparse torch-geometric -f https://data.pyg.org/whl/torch-2.4.0+cu121.html && break || { echo "data.pyg.org attempt $i failed, retrying in 15s..."; sleep 15; }; \
    done
RUN /opt/conda/envs/${CONDA_ENV}/bin/pip install --no-cache-dir pymatgen intermat torch-dftd pynanoflann fairchem-core

RUN /opt/conda/envs/${CONDA_ENV}/bin/pip install --no-cache-dir mp-api

# CVE remediation: force patched versions of this image's flagged transitive dependencies.
# Placed last so nothing installed above can silently pull these back down.
#
# ray: bumped to close CVE-2026-57516. VERIFIED this does NOT fix the jackson-core/
# jackson-databind/httpcore5 findings below — those are bundled in ray/jars/ray_dist.jar
# (Ray's optional Java worker fat jar) and are byte-identical between ray 2.55.0 and 2.56.0
# (confirmed by extracting and diffing both wheels' bundled pom.properties). This is a
# TEST CAREFULLY item: re-run the affected Flyte tasks after this bump, not just pip check.
#
# NOT YET ADDRESSED — DEFERRED:
#  - jackson-core, jackson-databind (x2), httpcore5: vendored inside ray's Java worker JAR,
#    unfixed as of ray 2.56.0. No pip-level fix exists. Mitigation: this image never invokes
#    Ray's Java cross-language worker (fairchem-core uses ray for Python-only distributed
#    compute), so the JVM these classes run in is never started — verify this with a repo
#    grep for `job_config`/Java options on any `ray.init(...)` call before relying on it.
#    Future remediation: track upstream Ray issue for a jackson/httpcore bump, or explore
#    stripping ray/jars/ray_dist.jar post-install if Java worker support is confirmed unused.
#  - go-git, go-billy, golang.org/x/crypto, golang.org/x/net, golang.org/x/text, grpc, stdlib:
#    detected by the scanner's gobinary analyzer. Directly checked ray's two native binaries
#    (gcs_server, raylet) for Go buildinfo — both are plain C++ ELF binaries, ruled out as the
#    source. Origin still unidentified; same open item as an earlier third-party MatterSim image.
# setuptools ceiling <82: confirmed empirically that setuptools 82.0.0 removed pkg_resources
# entirely (81.0.0 still has it); some deps (e.g. uma via fairchem-core) import pkg_resources
# at runtime and crash with ModuleNotFoundError if it is upgraded past that line.
RUN /opt/conda/envs/${CONDA_ENV}/bin/pip install --no-cache-dir --upgrade \
    "GitPython>=3.1.58" \
    "PyJWT>=2.13.0" \
    "aiohttp>=3.14.3" \
    "cryptography>=50.0.0" \
    "hydra-core>=1.3.4" \
    "msgpack>=1.2.1" \
    "pillow>=12.3.0" \
    "pyasn1>=0.6.4" \
    "pymdown-extensions>=11.0.1" \
    "ray>=2.56.0" \
    "setuptools>=78.1.1,<82" \
    "starlette>=1.3.1" \
    "tornado>=6.5.6" \
    "urllib3>=2.7.0"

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
RUN mkdir -p /workspace /models
WORKDIR /workspace
COPY Dockerfile .
# COPY UMA_checkpoint_files_uma-m-1p1.pt /models/
# COPY UMA_checkpoint_files_uma-s-1p2.pt /models/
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
LABEL description="MLFF UMA container with CUDA 12.1 and Flyte" \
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
