# Installation and running

This walks through running the tasks and workflows on your own Flyte cluster: a local Flyte
sandbox is enough to try them.

## 0. What you need

| Tool | Why | Version used |
|---|---|---|
| Docker | build the task images, run tasks locally | 24+ |
| Python | `pyflyte` to register and launch | 3.11 |
| flytekit | the Flyte SDK the tasks are written with | 1.16 |
| flytectl | start a local Flyte sandbox | latest |
| A container registry | the cluster pulls task images from it | any (GHCR, Docker Hub, Artifact Registry, …) |
| NVIDIA GPU + driver (optional) | GPU Quantum ESPRESSO and MLFF images | CUDA 12.1+ |

## 1. Python environment for registering and launching

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
```

## 2. Build and push the images

Each task runs in its own image (see [DEPENDENCIES.md](DEPENDENCIES.md)). Build the ones you
need and push them to your registry:

```bash
export REGISTRY=ghcr.io/your-name            # your registry
docker build -t $REGISTRY/matter-flyte-tasks/qe_cpu:v2      docker/qe_cpu
docker build -t $REGISTRY/matter-flyte-tasks/slab_cpu:v1    docker/slab_cpu
docker build -t $REGISTRY/matter-flyte-tasks/reducer_cpu:v1 docker/reducer_cpu
docker build -t $REGISTRY/matter-flyte-tasks/mace:v2        docker/mlff/mace
docker push  $REGISTRY/matter-flyte-tasks/qe_cpu:v2          # and the others
```

`qe_cpu` compiles Quantum ESPRESSO 7.3.1 from source and takes a while. `qe_gpu` needs the
NVIDIA HPC SDK base image. The PET image takes a Hugging Face token as a build argument
(`--build-arg HF_TOKEN=...`), never baked into a layer.

The code names its images `REGISTRY/matter-flyte-tasks/<image>:<tag>`. Point them at your
registry once:

```bash
grep -rl "REGISTRY/matter-flyte-tasks" tasks reducers workflows \
  | xargs sed -i "s#REGISTRY/matter-flyte-tasks#$REGISTRY/matter-flyte-tasks#g"
```

## 3. A Flyte cluster

The quickest is the local sandbox (a small Kubernetes cluster in Docker):

```bash
flytectl demo start
export FLYTECTL_CONFIG=~/.flyte/config-sandbox.yaml
```

On a real cluster, use its config file instead. GPU tasks need nodes with GPUs. Tasks ask for
their CPU, memory, GPU and disk through their `cpu_request`, `mem_request`, `gpu_request` and
`ephemeral_storage_request` inputs.

## 4. Secrets

Copy [.env.example](.env.example) to `.env` and fill in what you use. Never commit `.env`;
`.gitignore` excludes it.

| Variable | Used by | When |
|---|---|---|
| `MP_API_KEY` | bulk and surface builders | only for Materials Project sources |
| `HF_TOKEN` | PET image build | only when building that image |
| `QOS_API_KEY` | matter-quantum | only for the quantum cloud backends; the local simulator needs none |

On a cluster, give these to the task pods as Kubernetes or Flyte secrets rather than plain
environment variables.

## 5. The `utils` package

The tasks import a shared helper package, `utils`, from the platform they were written for. It
isn't in this repository. Put a package of that name next to the tasks (on `PYTHONPATH`, and
in the registration bundle) that provides:

| Module | Used for |
|---|---|
| `utils.task_errors` | `raise_user_error(code, message)` and `USER_ERROR_MARKER`: input errors shown to the user |
| `utils.task_logging` | `get_task_logger(name)` |
| `utils.resources` | `build_user_resources(cpu, mem, gpu, storage)` → Flyte `Resources` |
| `utils.recovery` | termination handling: a pod template with a grace period, saving partial results on abort |
| `utils.process_logging`, `utils.process_control` | run a program with its output streamed to the log; stop its child processes |
| `utils.qe_pw_input_classes`, `utils.qe_pw_input_utils` | Quantum ESPRESSO input dataclasses (`QE_CONTROL_Parameters`, `QE_SYSTEM_Parameters`, `QEKpoints`, …) and their conversion to ASE settings |
| `utils.qe_calculator_utils`, `utils.qe_recovery` | pseudopotential lookup, the ASE QE calculator, stopping pw.x cleanly |
| `utils.mlff_calculator_utils`, `utils.ase_logging` | load MLFF calculators and structures; log ASE optimizer steps |

The quantum module ([quantum/matter-quantum-vqd](quantum/matter-quantum-vqd/README.md)) doesn't
need `utils`.

## 6. Register

Register a task or workflow together with its dependencies. For example, the band-structure
task:

```bash
pyflyte register --project flytesnacks --domain development \
  --version v1 tasks/dft/band_structure utils
```

A workflow also needs every task and reducer it calls to be registered: the workflow file
imports them. For the surface work-function workflow, those are the bulk and surface
builders, `pw_qe`, `surfacetermination_reduce` and the work-function task.

## 7. Run

From the command line:

```bash
pyflyte run --remote tasks/dft/pw_qe/matterv1_pw_qe.py pw_qe_dyn \
  --calculation_mode scf --element Si --crystal_structure diamond --lattice_parameter 5.43
```

Or open the Flyte console (`http://localhost:30080` on the sandbox) and launch from there.
`tools/flyte_run_status.py <execution-id>` prints every step of a run with its phase and
duration.

The JSON files in [forms/](forms/README.md) describe every input (types, defaults, limits,
help text). A front end can render them as forms, and they're a good reference for what to
pass.

## 8. Try a task locally, without a cluster

Every task can run in its own image on your machine. Mount the task folder and `utils`:

```bash
docker run -it --rm -v "$PWD/tasks/dft/band_structure":/workspace \
  -v "$PWD/utils":/utils -w /workspace \
  $REGISTRY/matter-flyte-tasks/qe_cpu:v2 \
  bash -c 'export PYTHONPATH=$PYTHONPATH:/; python matterv1_bands_qe.py --help'
```

## 9. Tests

`tests/data/tasks/<task>/cases.py` and `tests/data/workflows/<workflow>/cases.py` list each
task's test cases: inputs, fixtures and the expected outcome (success, or a named user error).
See [tests/README.md](tests/README.md). The quantum module has its own pytest suite
(`quantum/matter-quantum-vqd/code/tests`).
