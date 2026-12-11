# Image: matter-flyte-tasks/reducer_cpu
# One light image for every reducer: the small tasks that turn other tasks' results into a
# workflow's answer. Python, flytekit and the common scientific libraries only; no engines.
# A reducer that needs one more package: add it here and publish a new tag. A reducer that
# needs an engine (pw.x, LAMMPS, ...) runs on that engine's image instead.
# Build from this folder:  docker build -t <registry>/reducer_cpu:<tag> dockerfiles/reducer_cpu
FROM python:3.11-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# flytekit as registered (common/dev/register.sh); the others as in qe_cpu:v2.
RUN pip install --upgrade "pip>=25.3" "setuptools>=78.1.1" \
 && pip install \
      "flytekit==1.16.23" \
      "numpy==2.2.6" \
      "scipy==1.15.3" \
      "pandas==2.2.3" \
      "ase==3.29.0" \
      "matplotlib==3.10.9" \
 && rm -rf /usr/local/lib/python3.11/ensurepip/_bundled

# Non-root. Fast registration unpacks the task code into /root, so that folder is the user's.
ENV HOME=/home/matter \
    MPLCONFIGDIR=/home/matter/.config/matplotlib \
    XDG_CACHE_HOME=/home/matter/.cache
RUN groupadd -g 1000 matter \
 && useradd -u 1000 -g 1000 -m -d /home/matter -s /bin/bash matter \
 && mkdir -p /workspace /root /home/matter/.cache /home/matter/.config/matplotlib \
 && chown -R 1000:1000 /workspace /root /home/matter
WORKDIR /workspace
COPY Dockerfile /workspace/Dockerfile
USER 1000:1000
