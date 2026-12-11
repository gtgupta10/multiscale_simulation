# ==============================================================================
# PHASE 1: BASE OS & CORE ENV [STATIC - MODIFIABLE only to switch CUDA vs CPU base images]
# ==============================================================================
# FROM nvidia/cuda:12.1.1-devel-ubuntu22.04
FROM ubuntu:22.04

ENV LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    DEBIAN_FRONTEND=noninteractive \
    PATH=/opt/conda/bin:$PATH

# ==============================================================================
# PHASE 2: SYSTEM DEPENDENCIES [DYNAMIC - MODIFIABLE]
# ==============================================================================
RUN apt-get update --fix-missing && \
    apt-get upgrade -y && \
    apt-get install -y \
    wget bzip2 ca-certificates \
    libglib2.0-0 libxext6 libsm6 libxrender1 \
    git build-essential gfortran \
    libopenmpi-dev openmpi-bin \
    libfftw3-dev libscalapack-openmpi-dev \
    libblas-dev liblapack-dev \
    curl vim nano && \
    apt-get clean && rm -rf /var/lib/apt/lists/*

# ==============================================================================
# PHASE 3: PACKAGE MANAGER & SHELL [STATIC - ONLY MODIFY ENV VARS BELOW]
# ==============================================================================
ENV CONDA_ENV="qe-ml" \
    PYTHON_VERSION="3.10"

RUN curl -L -o /tmp/miniforge.sh https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh && \
    bash /tmp/miniforge.sh -b -p /opt/conda && \
    rm /tmp/miniforge.sh && \
    ln -s /opt/conda/etc/profile.d/conda.sh /etc/profile.d/conda.sh && \
    /opt/conda/bin/conda config --set always_yes yes && \
    /opt/conda/bin/conda clean -afy

# ── Security fixes: base conda install (separate from the qe-ml env below) ──
# The Miniforge base env ships its own setuptools/msgpack, plus a rattler-based
# tool (pyo3/quinn-proto Rust crates) used internally by conda itself. conda
# update pulls a newer conda build if conda-forge has published one with patched
# crates; if the pyo3/quinn-proto findings persist after rebuild, they need to be
# DEFERRED with justification (upstream conda packaging, not our dependency).
RUN /opt/conda/bin/conda update -n base -c conda-forge conda -y && \
    /opt/conda/bin/pip install --no-cache-dir -U "setuptools>=78.1.1" "msgpack>=1.2.1" && \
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
    numpy scipy pandas matplotlib \
    ase spglib phonopy phono3py pymatgen jarvis-tools elastic \
    h5py scikit-learn && \
    /opt/conda/bin/conda clean -afy

# ==============================================================================
# PHASE 6: DOMAIN-SPECIFIC BUILDS & PATCHES [DYNAMIC - MODIFIABLE]
# ==============================================================================
ENV QE_VERSION=7.3.1

RUN cd /tmp && \
    wget https://gitlab.com/QEF/q-e/-/archive/qe-${QE_VERSION}/q-e-qe-${QE_VERSION}.tar.gz && \
    tar -xzf q-e-qe-${QE_VERSION}.tar.gz && \
    cd q-e-qe-${QE_VERSION} && \
    ./configure --prefix=/opt/qe && \
    make -j$(nproc) pw ph pp neb && \
    make install && \
    rm -rf /tmp/q-e-qe-${QE_VERSION}*

# ==============================================================================
# PHASE 7: PATHS & FLYTE METADATA [DYNAMIC - MODIFIABLE]
# ==============================================================================
ENV PATH="/opt/qe/bin:/opt/conda/envs/${CONDA_ENV}/bin:$PATH" \
    CONDA_DEFAULT_ENV=${CONDA_ENV} \
    CONDA_PREFIX=/opt/conda/envs/${CONDA_ENV} \
    OMP_NUM_THREADS=1

# THE FLYTE CONDA FIX: Force system-level calls to use the Conda environment
RUN ln -sf /opt/conda/envs/${CONDA_ENV}/bin/python /usr/local/bin/python && \
    ln -sf /opt/conda/envs/${CONDA_ENV}/bin/python3 /usr/local/bin/python3 && \
    ln -sf /opt/conda/envs/${CONDA_ENV}/bin/pyflyte* /usr/local/bin/ 2>/dev/null || true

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
# PHASE 9: ENTRYPOINT & METADATA [STATIC - NON-MODIFIABLE]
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
LABEL description="Lean Quantum ESPRESSO container with ASE" \
      maintainer="Prudhvi" \
      version="stablev2"


# Quantum ESPRESSO is organized into folders. Here is what those commands actually trigger:
#
# pw: Builds the core Plane-Wave DFT suite (gives you pw.x).
#
# ph: Builds the entire PHonon suite. This includes ph.x (to calculate the phonons), but it also includes q2r.x, dynmat.x, and yes, matdyn.x (to calculate phonon dispersions).
#
# pp: Builds the entire Post-Processing suite (gives you pp.x, projwfc.x, bands.x, dos.x, etc.).
#
# neb: Builds the Nudged Elastic Band suite (neb.x, path_int.x).
#
# What else might you need for future tasks?
# If you ever want to do Car-Parrinello Molecular Dynamics, you would add cp to that make command.
# If you want to calculate Time-Dependent DFT (excited states/optics), you would add tddfpt.
# If you want to compute X-Ray absorption, you add xspectra.
# But honestly, pw ph pp neb covers 95% of all computational materials science tasks!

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
