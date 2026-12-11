# Materials simulation workflows on Flyte

Tasks and workflows I wrote for a materials-science platform built on [Flyte](https://flyte.org).
They automate common computational-materials studies: building crystal and surface structures,
running plane-wave DFT with [Quantum ESPRESSO](https://www.quantum-espresso.org), screening with
machine-learned force fields, and computing excited states with a variational quantum algorithm.

Each **task** is one containerised step: a Python file with a Flyte `@task` and a `@dynamic`
wrapper that sets its CPU, memory and GPU. Each **workflow** chains tasks into a study and uses
small **reducer** tasks to combine their results. Every task and workflow also has a **form**: a
JSON description of its inputs that the platform renders as a web form.

## What's here

### Workflows

| Workflow | What it computes | Steps |
|---|---|---|
| [Surface energy + work function](workflows/README.md#surface-energy-and-work-function) | Surface energy of every termination of a crystal plane, and the work function of the most stable one | bulk → DFT vc-relax → slabs → N × DFT relax → pick termination → SCF → work function |
| [Adsorption-site screening](workflows/README.md#adsorption-site-screening) | The most stable site for a molecule on a surface: MLFF screen of every site, DFT check of the best | slab → place on ontop/bridge/hollow sites → MLFF relax all → rank → top-k DFT → DFT ranking |
| [Cutoff convergence](workflows/README.md#plane-wave-cutoff-convergence) | The plane-wave cutoff (ecutwfc) at which the energy per atom stops changing | N × DFT SCF in parallel → convergence analysis |
| [k-point convergence](workflows/README.md#k-point-convergence) | The Monkhorst-Pack mesh at which the energy per atom stops changing | N × DFT SCF in parallel → convergence analysis |

### Tasks

| Area | Task | What it does |
|---|---|---|
| Structure building | [bulk builder](tasks/README.md#bulk-structure-builder) | A bulk crystal from an element, a prototype, Materials Project, a spacegroup or coordinates |
| | [surface builder](tasks/README.md#surface-slab-builder) | Surface slabs (every termination) cleaved along a Miller plane |
| | [defect builder](tasks/README.md#point-defect-builder) | Vacancies, substitutions and interstitials |
| | [adsorbate placement](tasks/README.md#adsorbate-placement) | A molecule placed on every distinct site of a slab or a nanoparticle |
| DFT (Quantum ESPRESSO) | [pw_qe](tasks/README.md#plane-wave-dft-pw_qe) | scf, nscf, relax, vc-relax, bands, dos with pw.x |
| | [bands_qe](tasks/README.md#band-structure-dos-and-band-gap-bands_qe) | Band structure, density of states (total and projected) and band gap |
| | [work function](tasks/README.md#work-function) | Work function = vacuum level − Fermi energy, from an SCF |
| | [neb_qe](tasks/README.md#transition-states-neb_qe) | Reaction barriers by nudged elastic band (climbing image) |
| Machine-learned force fields | [opt_mlff](tasks/README.md#mlff-geometry-optimisation-opt_mlff) | Geometry optimisation with MACE, UMA, CHGNet, ORB, MatterSim, SevenNet, … |
| Quantum computing | [run_vqd](quantum/matter-quantum-vqd/README.md) | Ground and excited electronic states (singlets and triplets) by variational quantum deflation |
| Reducers | [10 reducers](reducers/README.md) | Convergence analysis, surface energy, site ranking, phase diagram, … |

## How it fits together

```mermaid
flowchart LR
    form["Form (JSON)<br/>forms/"] --> platform["Platform UI"]
    platform -->|launch| flyte["Flyte"]
    subgraph flyte_cluster["Flyte on Kubernetes"]
        wf["Workflow<br/>workflows/"] --> t1["Task pod<br/>tasks/"]
        wf --> r["Reducer pod<br/>reducers/"]
        t1 -.image.-> img["Docker images<br/>docker/"]
    end
    flyte --> wf
    t1 --> store[("Object storage:<br/>inputs, outputs, partial results")]
```

Every task:
- validates its inputs and stops with a clear, user-facing error code before doing any work;
- streams its log and, if it is aborted or times out, saves the partial results it has;
- picks its Docker image from the hardware asked for (for example the GPU build of Quantum
  ESPRESSO when `gpu_request >= 1`);
- has a table of test cases (`tests/`) that runs locally in the task's image and on a cluster.

## Repository layout

```
tasks/        Flyte tasks, one folder each (builders, DFT, MLFF)
workflows/    Flyte workflows that chain the tasks
reducers/     Small tasks that combine results inside workflows
forms/        JSON forms (input schemas) for every task and workflow
docker/       Dockerfiles for the task images (QE CPU/GPU, MLFF models, quantum, reducers)
tests/        Test cases and fixtures per task and workflow
quantum/      Excited states with VQD (variational quantum deflation)
tools/        Helper scripts (execution status)
```

## Getting started

- [INSTALL.md](INSTALL.md): build the images, set up Flyte, register and run a task or a workflow.
- [DEPENDENCIES.md](DEPENDENCIES.md): what each image contains, and which task uses which image.

## Notes

- The code was written inside a larger platform. Tasks import a shared helper package, `utils`
  (logging, error codes, resources, recovery, Quantum ESPRESSO input classes), which is not
  part of this repository. [INSTALL.md](INSTALL.md#the-utils-package) lists what it has to
  provide.
- Image names use the placeholder `REGISTRY/matter-flyte-tasks/...`. Replace `REGISTRY` with
  your own container registry ([INSTALL.md](INSTALL.md#2-build-and-push-the-images)).
- No credentials are stored here. The Materials Project key, Hugging Face token and quantum
  service key are read from environment variables ([.env.example](.env.example)).
