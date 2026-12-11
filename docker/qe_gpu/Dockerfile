# ==============================================================================
# PHASE 1: BASE OS & CORE ENV (NVIDIA HPC SDK)
# ==============================================================================
FROM nvcr.io/nvidia/nvhpc:24.11-devel-cuda_multi-ubuntu22.04

ENV LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    DEBIAN_FRONTEND=noninteractive \
    PATH=/opt/conda/bin:$PATH

# ==============================================================================
# PHASE 2: SYSTEM DEPENDENCIES
# ==============================================================================
# This base image is a pinned NVIDIA NGC snapshot (24.11) that hasn't been
# rebuilt since — apt-get upgrade catches it back up to current Ubuntu security
# patches (dirmngr/gnupg*, git-man, libssl3, linux-libc-dev, openssl, etc.).
RUN apt-get update --fix-missing && \
    apt-get upgrade -y && \
    apt-get install -y --no-install-recommends \
    wget bzip2 ca-certificates \
    libglib2.0-0 libxext6 libsm6 libxrender1 \
    curl vim nano git pkg-config && \
    apt-get clean && rm -rf /var/lib/apt/lists/*

# ==============================================================================
# PHASE 3: PACKAGE MANAGER (CONDA)
# ==============================================================================
ENV CONDA_ENV="qe-ml" \
    PYTHON_VERSION="3.11"

RUN curl -L -o /tmp/miniforge.sh https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh && \
    bash /tmp/miniforge.sh -b -p /opt/conda && \
    rm /tmp/miniforge.sh && \
    ln -s /opt/conda/etc/profile.d/conda.sh /etc/profile.d/conda.sh && \
    /opt/conda/bin/conda config --set always_yes yes && \
    /opt/conda/bin/conda clean -afy

# ── Security fixes: base conda install (separate from the qe-ml env below) ──
# The Miniforge base env ships its own setuptools/msgpack, plus a rattler-based
# solver plugin; that plugin is removed in Phase 6, once the conda installs are done.
RUN /opt/conda/bin/conda update -n base -c conda-forge conda -y && \
    /opt/conda/bin/pip install --no-cache-dir -U "setuptools>=78.1.1" "msgpack>=1.2.1" && \
    /opt/conda/bin/conda clean -afy

RUN /opt/conda/bin/conda create -n ${CONDA_ENV} python=${PYTHON_VERSION} pip -y

SHELL ["/bin/bash", "--login", "-c"]
RUN echo ". /opt/conda/etc/profile.d/conda.sh" >> ~/.bashrc && \
    echo "conda activate ${CONDA_ENV}" >> ~/.bashrc

# ==============================================================================
# PHASE 4: CORE FLYTE DEPENDENCIES
# ==============================================================================
RUN /opt/conda/envs/${CONDA_ENV}/bin/pip install --no-cache-dir -U flytekit flytekitplugins-pod

# ==============================================================================
# PHASE 5: SCIENTIFIC DEPENDENCIES
# ==============================================================================
RUN /opt/conda/bin/conda install -n ${CONDA_ENV} -y -c conda-forge \
    numpy scipy pandas matplotlib \
    ase spglib phonopy phono3py pymatgen jarvis-tools elastic \
    h5py scikit-learn && \
    /opt/conda/bin/conda clean -afy

# ── Security fixes: pin transitive deps up to patched versions (CVE remediation) ──
# TEST CAREFULLY: verify flytekit/pymatgen/phonopy still import and Flyte tasks
# run after this — pillow is also managed by conda via matplotlib. pillow 13
# needs Python 3.11+. pip is upgraded because it vendors its own certifi.
RUN /opt/conda/envs/${CONDA_ENV}/bin/pip install --no-cache-dir -U pip && \
    /opt/conda/envs/${CONDA_ENV}/bin/pip install --no-cache-dir -U \
    "pyjwt>=2.13.0" \
    "aiohttp>=3.14.3" \
    "cryptography>=50.0.0" \
    "pillow>=13.0.0" \
    "brotli>=1.2.1" \
    "pyasn1>=0.6.4" \
    "urllib3>=2.7.0" \
    "tornado>=6.5.6" \
    "msgpack>=1.2.1" \
    "pymdown-extensions>=11.0.1" \
    "setuptools>=78.1.1"

# ==============================================================================
# PHASE 6: DOMAIN-SPECIFIC BUILDS (QE GPU COMPILED FROM SOURCE)
# ==============================================================================
ENV QE_VERSION="7.3.1"

# Configure with NVHPC compiler
RUN cd /tmp && \
    wget https://github.com/QEF/q-e/archive/qe-${QE_VERSION}.tar.gz && \
    tar -xzf qe-${QE_VERSION}.tar.gz && \
    cd q-e-qe-${QE_VERSION} && \
    ./configure \
        --enable-openmp \
        --enable-parallel \
        --with-scalapack=yes \
        --with-cuda=yes \
        --with-cuda-cc=all \
        --with-cuda-runtime=11.8 \
        --with-cuda-mpi=yes \
        --prefix=/opt/qe && \
    make -j$(nproc) pw ph pp neb && \
    make install && \
    rm -rf /tmp/q-e*

# ── Security fixes: remove what only the build needed (CVE remediation) ──
# conda-rattler-solver / py-rattler: optional solver plugin carrying a vulnerable
#   Rust zip crate; the libmamba solver and `conda activate` do not use it.
# profilers: NVIDIA Nsight tools with a Go stdlib v1.22.3 binary; pw.x never loads them.
# linux-libc-dev: kernel headers with no Ubuntu fix, needed only to compile. This
#   leaves libc6-dev's dependency unmet, so run no apt-get install after this line.
RUN /opt/conda/bin/conda remove -n base --force -y conda-rattler-solver py-rattler && \
    rm -rf /opt/nvidia/hpc_sdk/Linux_x86_64/24.11/profilers && \
    dpkg --purge --force-depends linux-libc-dev

# ==============================================================================
# PHASE 7: PATHS & FLYTE METADATA
# ==============================================================================
ENV PATH="/opt/qe/bin:/opt/nvidia/hpc_sdk/Linux_x86_64/24.11/compilers/bin:/opt/conda/envs/${CONDA_ENV}/bin:$PATH" \
    LD_LIBRARY_PATH="/opt/nvidia/hpc_sdk/Linux_x86_64/24.11/compilers/lib:/usr/local/cuda/lib64:$LD_LIBRARY_PATH" \
    CONDA_DEFAULT_ENV=${CONDA_ENV} \
    CONDA_PREFIX=/opt/conda/envs/${CONDA_ENV} \
    OMP_NUM_THREADS=1

RUN ln -sf /opt/conda/envs/${CONDA_ENV}/bin/python /usr/local/bin/python && \
    ln -sf /opt/conda/envs/${CONDA_ENV}/bin/python3 /usr/local/bin/python3 && \
    ln -sf /opt/conda/envs/${CONDA_ENV}/bin/pyflyte* /usr/local/bin/ 2>/dev/null || true

# K8s GPU & MPI Safe Mode
ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    OMPI_ALLOW_RUN_AS_ROOT=1 \
    OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1 \
    OMPI_MCA_btl="tcp,self" \
    OMPI_MCA_pml="ob1"

ARG tag
ENV FLYTE_INTERNAL_IMAGE=$tag

# ==============================================================================
# PHASE 8: WORKSPACE
# ==============================================================================
RUN mkdir -p /workspace
WORKDIR /workspace
COPY Dockerfile .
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
LABEL description="Source-Compiled GPU Quantum ESPRESSO with NVHPC & Flyte" \
      maintainer="Prudhvi" \
      version="stable-gpu-src"
