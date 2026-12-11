# ─────────────────────────────────────────────────────────────────────────────
# Image: guptag13/slab:v5
# ─────────────────────────────────────────────────────────────────────────────
FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get upgrade -y \
    && apt-get install -y --no-install-recommends \
    python3.10 python3.10-dev python3-pip \
    git curl ca-certificates \
    libopenblas-dev liblapack-dev \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3.10 /usr/bin/python3 \
    && ln -sf /usr/bin/python3 /usr/bin/python

# ── Python dependencies ───────────────────────────────────────────────────────
RUN pip install --no-cache-dir \
    "flytekit==1.16.14" \
    flytekitplugins-pod \
    ase \
    spglib \
    numpy \
    mp-api \
    pymatgen

# ── Security fixes: pin transitive deps up to patched versions (CVE remediation) ──
# TEST CAREFULLY: verify flytekit/pymatgen still import and Flyte tasks run after this.
RUN pip install --no-cache-dir -U \
    "pyjwt>=2.13.0" \
    "aiohttp>=3.14.3" \
    "cryptography>=50.0.0" \
    "pillow>=12.3.0" \
    "pyasn1>=0.6.4" \
    "urllib3>=2.7.0" \
    "msgpack>=1.2.1"

# ── Workflow code ─────────────────────────────────────────────────────────────
#WORKDIR /app
#COPY matter_surftest.py /app/

#ENV PYTHONPATH="/app"
#ENV OMP_NUM_THREADS=1

#ENTRYPOINT []
#CMD ["/bin/bash"]
