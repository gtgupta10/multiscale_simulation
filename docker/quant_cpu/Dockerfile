# ==============================================================================
# PHASE 1: BASE OS & CORE ENV [STATIC]
# ==============================================================================
# For GPU support, swap to: nvidia/cuda:12.1.1-devel-ubuntu22.04
FROM ubuntu:22.04

ENV LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    DEBIAN_FRONTEND=noninteractive \
    PATH=/opt/conda/bin:$PATH

# ==============================================================================
# PHASE 2: SYSTEM DEPENDENCIES [DYNAMIC]
# ==============================================================================
RUN apt-get update --fix-missing && \
    apt-get upgrade -y && \
    apt-get install -y \
    wget bzip2 ca-certificates \
    libglib2.0-0 libxext6 libsm6 libxrender1 \
    git build-essential gfortran \
    libopenmpi-dev openmpi-bin \
    libfftw3-dev \
    libblas-dev liblapack-dev \
    curl vim nano && \
    apt-get clean && rm -rf /var/lib/apt/lists/*

# ==============================================================================
# PHASE 3: PACKAGE MANAGER & SHELL [STATIC]
# ==============================================================================
ENV CONDA_ENV="quantum-ml" \
    PYTHON_VERSION="3.10"

RUN curl -L -o /tmp/miniforge.sh \
    https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh && \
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
# PHASE 4: CORE FLYTE DEPENDENCIES [STATIC]
# ==============================================================================
RUN /opt/conda/envs/${CONDA_ENV}/bin/pip install --no-cache-dir -U \
    flytekit \
    flytekitplugins-pod

# ==============================================================================
# PHASE 5: QUANTUM CHEMISTRY STACK [DYNAMIC]
# ==============================================================================
# Core numerics + plotting
RUN /opt/conda/bin/conda install -n ${CONDA_ENV} -y -c conda-forge \
    numpy scipy pandas matplotlib \
    h5py scikit-learn && \
    /opt/conda/bin/conda clean -afy

# PySCF — quantum chemistry engine (HF, DFT, CASSCF, NEVPT2, CCSD)
RUN /opt/conda/envs/${CONDA_ENV}/bin/pip install --no-cache-dir \
    pyscf==2.6.0

# OpenFermion — fermionic/qubit operators and Jordan-Wigner mapping
# openfermionpyscf — PySCF integral bridge for OpenFermion
RUN /opt/conda/envs/${CONDA_ENV}/bin/pip install --no-cache-dir \
    openfermion==1.6.1 \
    openfermionpyscf==0.5

# PennyLane — quantum circuit simulator and VQE optimizer
# pennylane-lightning — fast C++ backend (lightning.qubit)
# autoray<0.7: PennyLane 0.38 requires >=0.6.11 but autoray 0.7 removed
# NumpyMimic, causing AttributeError at import time. Cap at <0.7 to stay safe.
RUN /opt/conda/envs/${CONDA_ENV}/bin/pip install --no-cache-dir \
    "autoray>=0.6.11,<0.7" \
    "pennylane==0.38.0" \
    "pennylane-lightning==0.38.0"

# ── Security fixes: pin transitive deps up to patched versions (CVE remediation) ──
# TEST CAREFULLY: pillow is also managed by conda via matplotlib — confirm the
# summary dashboard figure (step 06) still renders correctly after this bump.
RUN /opt/conda/envs/${CONDA_ENV}/bin/pip install --no-cache-dir -U \
    "aiohttp>=3.14.3" \
    "cryptography>=50.0.0" \
    "pillow>=12.3.0" \
    "pyasn1>=0.6.4" \
    "msgpack>=1.2.1"

# ==============================================================================
# PHASE 5B: QPIAI QUANTUM SDK [DYNAMIC]
# ==============================================================================
# QpiAI Quantum SDK — used by matterv1_quantum_pes_qpiai_sdk.py for step 04
# (uccsd_ansatz + VQESolver, run against QpiAI-QSV-Local or QpiAI-Indus-1).
# NOTE: verify the exact package name / index-url against QpiAI's own install
# docs before building — this assumes it is published as "qpiai-quantum" on
# PyPI. If it instead lives on a private index, add --index-url/--extra-index-url
# (and any auth token) here.
RUN /opt/conda/envs/${CONDA_ENV}/bin/pip install --no-cache-dir \
    qpiai-quantum

# PennyLane/pennylane-lightning above are kept only for the original
# matterv1_quantum_pes.py (PennyLane-based VQE). They are unused by the
# QpiAI SDK version and can be dropped once that file is fully retired.

# ==============================================================================
# PHASE 6: PATH & FLYTE CONDA FIX [STATIC]
# ==============================================================================
ENV PATH="/opt/conda/envs/${CONDA_ENV}/bin:$PATH" \
    CONDA_DEFAULT_ENV=${CONDA_ENV} \
    CONDA_PREFIX=/opt/conda/envs/${CONDA_ENV} \
    OMP_NUM_THREADS=1 \
    PYTHONPATH="/workspace"

# Force system Python to point to the conda environment
RUN ln -sf /opt/conda/envs/${CONDA_ENV}/bin/python  /usr/local/bin/python  && \
    ln -sf /opt/conda/envs/${CONDA_ENV}/bin/python3 /usr/local/bin/python3 && \
    ln -sf /opt/conda/envs/${CONDA_ENV}/bin/pyflyte* /usr/local/bin/ 2>/dev/null || true

ARG tag
ENV FLYTE_INTERNAL_IMAGE=$tag

# ==============================================================================
# PHASE 7: WORKSPACE & ENTRYPOINT [STATIC]
# ==============================================================================
RUN mkdir -p /workspace
WORKDIR /workspace
COPY Dockerfile .

RUN echo '#!/bin/bash' > /entrypoint.sh && \
    echo 'set -e' >> /entrypoint.sh && \
    echo 'source /opt/conda/etc/profile.d/conda.sh' >> /entrypoint.sh && \
    echo "conda activate ${CONDA_ENV}" >> /entrypoint.sh && \
    echo 'exec "$@"' >> /entrypoint.sh && \
    chmod +x /entrypoint.sh

ENTRYPOINT ["/entrypoint.sh"]
CMD ["bash"]

# ==============================================================================
# PHASE 8: METADATA [DYNAMIC]
# ==============================================================================
LABEL description="Quantum VQE pipeline: PySCF + OpenFermion + PennyLane + QpiAI Quantum SDK" \
      maintainer="matterv1" \
      version="2.0" \
      task="matterv1_quantum"

# ==============================================================================
# PACKAGE NOTES
# ==============================================================================
# pyscf        — HF, DFT-PBE, CASSCF, NEVPT2, CCSD (steps 01, 02, 03)
# openfermion  — InteractionOperator, jordan_wigner transform (step 03 active-space Hamiltonian)
# openfermionpyscf — molecular integral pipeline between pyscf and openfermion
# qpiai-quantum — uccsd_ansatz + VQESolver, run on QpiAI-QSV-Local (free sim) or
#                 QpiAI-Indus-1 (QPU hardware) — step 04 in matterv1_quantum_pes_qpiai_sdk.py
# pennylane    — UCCSD ansatz, AdamOptimizer, QNode, device simulation — step 04
#                in the original matterv1_quantum_pes.py only
# pennylane-lightning — C++ simulator backend for lightning.qubit (faster than default.qubit)
# scipy        — COBYLA, L-BFGS-B, Nelder-Mead polishing optimizers (original file, step 04 phase 2)
# matplotlib   — summary dashboard figure (step 06)
#
# GPU variant: replace FROM line with nvidia/cuda:12.1.1-devel-ubuntu22.04
# and add: pip install pennylane-lightning[gpu] custatevec-cu12
