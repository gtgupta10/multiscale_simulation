# Dependencies

Every task runs in a Docker image built from [docker/](docker/). The code itself depends only
on what its image provides, plus the shared `utils` package ([INSTALL.md](INSTALL.md#5-the-utils-package)).

## Which task uses which image

| Task / workflow step | Image | GPU image |
|---|---|---|
| bulk, surface, defect builders; adsorbate placement | `slab_cpu:v1` | — |
| `pw_qe` (DFT), `neb_qe` (NEB) | `qe_cpu:v2` | `qe_gpu:v2` when `gpu_request >= 1` |
| `bands_qe` (band structure, DOS), work function | `qe_cpu:v2` | — |
| `opt_mlff` (MLFF optimisation) | the image of the chosen model (`mace:v2`, `uma:v3`, …) | the same image, CUDA |
| all reducers | `reducer_cpu:v1` | — |
| quantum (VQE, PES, VQD) | `quant_cpu` (`quantsdk_cpu:v1`) | — |
| workflows | no image of their own: each step runs in its task's image | |

## Images

| Image | Base | Main contents |
|---|---|---|
| `qe_cpu` | Ubuntu 22.04 | Quantum ESPRESSO **7.3.1** built from source (pw.x, pp.x, average.x, dos.x, projwfc.x, neb.x), Open MPI, conda env with ASE, pymatgen, flytekit |
| `qe_gpu` | NVIDIA HPC SDK 24.11 (CUDA) | Quantum ESPRESSO 7.3.1 built with GPU offload, same Python stack |
| `slab_cpu` | Ubuntu 22.04 | pymatgen, ASE, spglib, mp-api (Materials Project), flytekit **1.16.14** |
| `reducer_cpu` | python:3.11-slim | numpy 2.2.6, scipy 1.15.3, pandas 2.2.3, matplotlib 3.10.9, ASE 3.29.0, flytekit 1.16.23 |
| `quant_cpu` | Ubuntu 22.04 | PySCF 2.6.0, OpenFermion 1.6.1, openfermionpyscf 0.5, PennyLane 0.38.0 + Lightning 0.38.0 |
| `mlff/mace` | CUDA 12.1 runtime | PyTorch 2.4.1, e3nn 0.5.1, `mace-torch`, pymatgen, torch-dftd |
| `mlff/uma` | CUDA 12.1 runtime | PyTorch 2.4.1, `fairchem-core` (UMA), hydra-core |
| `mlff/chgnet` | CUDA 12.1 runtime | PyTorch 2.4.1, `chgnet` |
| `mlff/orb` | CUDA 12.1 runtime | PyTorch 2.4.1, `orb-models` |
| `mlff/matgl` | CUDA 12.1 runtime | `matgl` |
| `mlff/mattersim` | CUDA 12.1 runtime | `mattersim` |
| `mlff/sevennet` | CUDA 12.1 runtime | `sevenn` |
| `mlff/nequip` | CUDA 12.4 devel | NequIP (compiled) |
| `mlff/pet` | CUDA 12.1 runtime | `upet` 0.2.6 (needs a Hugging Face token at build time) |

Every image also pins patched versions of common libraries (cryptography, urllib3, aiohttp,
pillow, setuptools, …) for known CVEs; the comments in each Dockerfile say why.

## Python packages the code imports

| Package | Where |
|---|---|
| `flytekit` | everywhere (`@task`, `@dynamic`, `@workflow`, `FlyteFile`, `FlyteDirectory`) |
| `ase` | builders, DFT tasks, MLFF, reducers |
| `pymatgen`, `spglib` | builders |
| `mp_api` | bulk and surface builders (Materials Project) |
| `numpy`, `scipy`, `matplotlib` | most tasks and reducers |
| `torch` + the model package | `opt_mlff` |
| `defusedxml` (optional) | `bands_qe` (reads pw.x XML; falls back to the standard library) |
| `pyscf`, `openfermion`, `pennylane`, `pennylane-lightning` | quantum module |

## External programs

Quantum ESPRESSO 7.3.1: `pw.x` (SCF, relax, bands, nscf), `pp.x` and `average.x` (work
function), `dos.x` and `projwfc.x` (DOS), `neb.x` (NEB). Pseudopotentials (UPF files) are
supplied per run through the `pseudopotentials_map` input, or from `pseudo_dir`.

## Developer tools

[requirements-dev.txt](requirements-dev.txt): flytekit for registering and launching, and
pytest and ruff for tests and lint.
