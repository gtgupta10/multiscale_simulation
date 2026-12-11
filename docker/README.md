# Docker images

One folder per image. The contents of each are in [../DEPENDENCIES.md](../DEPENDENCIES.md);
build and push instructions are in [../INSTALL.md](../INSTALL.md#2-build-and-push-the-images).

| Folder | Image | For |
|---|---|---|
| `qe_cpu/` | `qe_cpu:v2` | Quantum ESPRESSO 7.3.1 (CPU, MPI) |
| `qe_gpu/` | `qe_gpu:v2` | Quantum ESPRESSO 7.3.1 (GPU, NVIDIA HPC SDK) |
| `slab_cpu/` | `slab_cpu:v1` | structure builders (pymatgen, ASE, spglib, Materials Project) |
| `reducer_cpu/` | `reducer_cpu:v1` | reducers (numpy, scipy, pandas, matplotlib, ASE) |
| `quant_cpu/` | `quantsdk_cpu:v1` | quantum chemistry and circuits (PySCF, OpenFermion, PennyLane) |
| `mlff/<model>/` | `<model>:vN` | one image per force field: chgnet, mace, matgl, mattersim, nequip, orb, pet, sevennet, uma |

Notes:
- Each image keeps the Python stack in a conda environment and installs `flytekit` and
  `flytekitplugins-pod`.
- Images pin patched versions of common libraries for known CVEs. The comments in each
  Dockerfile give the reason for each pin.
- `mlff/pet` takes `HF_TOKEN` as a build argument to download its model. Pass it with
  `--build-arg` or a BuildKit secret, and never commit it.
- `mlff/uma` loads its checkpoint from a bucket you configure (`gs://YOUR_BUCKET/...` in the
  comments).
- `quant_cpu` also mentions an optional vendor quantum SDK used by an older task. It isn't
  needed for the VQD code in [../quantum](../quantum/matter-quantum-vqd/README.md).
