# Workflows

A workflow is a static `@workflow`, the entry point that the platform and `pyflyte run` call,
plus one or more `@dynamic` steps. The `@dynamic` steps are needed wherever the number of
parallel jobs is known only at run time (how many terminations, sites or scan points). The
workflow files contain no computation: anything that combines results is a
[reducer](../reducers/README.md) task.

Every workflow:
- checks its scan or study settings before starting any expensive job;
- passes one set of hardware inputs (`cpu_request`, `mem_request`, `gpu_request`,
  `ephemeral_storage_request`) to its heavy steps, while reducers run on a small fixed size;
- keeps going when one parallel branch fails where that makes sense (a failed termination or
  scan point is reported and skipped), and fails with a named error when too few succeed.

Forms: [../forms/workflows](../forms/workflows). Test cases: [../tests/data/workflows](../tests/data/workflows).

---

## Surface energy and work function

`wf_surface_workfunction/matterv1_wf_surface_workfunction.py` · entry `surface_workfunction_wf`

Surface energy of every termination of a crystal plane, and the work function of the most
stable one.

```mermaid
flowchart TD
    A[builder_bulk_dyn<br/>bulk crystal] --> B[pw_qe_dyn<br/>vc-relax]
    B -->|relaxed bulk| C[builder_surface_dyn<br/>every termination of the plane]
    C --> D1[pw_qe_dyn relax<br/>termination 1]
    C --> D2[pw_qe_dyn relax<br/>termination 2]
    C --> D3[pw_qe_dyn relax<br/>termination N]
    D1 & D2 & D3 --> E[surfacetermination_reduce<br/>gamma per termination, pick the lowest]
    B -->|bulk energy| E
    E --> F[pw_qe_dyn scf<br/>best slab]
    F --> G[wf_postprocessing_wf_dyn<br/>work function]
```

- Surface energy γ = (E_slab − N·E_bulk/atom) / 2A, in J/m². Slabs are cut from the
  DFT-relaxed bulk, so slab and bulk share one lattice constant.
- One set of pseudopotentials and QE settings is used for bulk, slabs and SCF, so the energies
  are comparable. Only the k-meshes differ, and slab meshes always have kz = 1.
- Non-stoichiometric terminations get a γ but can't be chosen. Failed terminations are skipped.

**Outputs:** relaxed bulk, bulk energy per atom, γ for every termination (with a CSV), the best
termination and its slab, the work function (eV), and an interactive potential plot.

## Adsorption-site screening

`wf_adsorption_screening/matterv1_wf_adsorption_screening.py` · entry `adsorption_screening_wf`

The most stable site for a molecule on a surface: a fast MLFF screen of every site, then a DFT
check of the best few.

```mermaid
flowchart TD
    A[builder_surface_dyn<br/>one slab] --> P[place_sites_dyn]
    P --> S1[adsorbate on every ontop site]
    P --> S2[every bridge site]
    P --> S3[every hollow site]
    S1 & S2 & S3 --> M[opt_mlff_dyn<br/>relax every candidate in one job]
    M --> R[adssiterank_reduce<br/>rank by MLFF energy, keep top k]
    R --> Q1[pw_qe_dyn scf<br/>site 1]
    R --> Q2[pw_qe_dyn scf<br/>site k]
    Q1 & Q2 --> D[adssitedft_reduce<br/>DFT ranking, gap, MLFF/DFT agreement]
```

- All candidates are the same slab with the same molecule, so energy differences are
  site-preference energies (ΔE = E − E_min). No gas-phase or clean-slab reference is needed.
- DFT single points run at the MLFF geometries, trading the last bit of accuracy for speed.
  The workflow reports the best site's gap to the runner-up and whether DFT agrees with the
  MLFF's choice.

**Outputs:** best site and its structure, MLFF and DFT rankings with ΔE, the gap, MLFF/DFT
agreement, and per-site results (CSV).

## Plane-wave cutoff convergence

`wf_ecutoff_con_dft/matterv1_wf_ecutoff_con_dft.py` · entry `ecutoff_con_dft_wf`

```mermaid
flowchart LR
    I[start, end, step<br/>of ecutwfc] --> D{{ecutoff_con_dft_dyn}}
    D --> P1[pw_qe scf<br/>cutoff 1]
    D --> P2[pw_qe scf<br/>cutoff 2]
    D --> P3[pw_qe scf<br/>cutoff N]
    P1 & P2 & P3 --> R[ecutoff_reduce<br/>energy per atom vs cutoff]
```

Runs one SCF per cutoff in parallel, at a fixed k-mesh, with ecutrho = dual × ecutwfc. It
recommends the first cutoff after which every change in energy per atom stays below the
threshold (meV/atom). Scans of 2 to 20 points. A cutoff is recommended only if it and every
cutoff above it succeeded.

**Outputs:** cutoffs, energies per atom, changes, a convergence JSON, the recommended cutoffs,
and an archive of all runs.

## k-point convergence

`wf_kpoint_con_dft/matterv1_wf_kpoint_con_dft.py` · entry `kpoint_con_dft_wf`

The same pattern for Monkhorst-Pack meshes: a kx = ky range, or a list. Slabs are detected
automatically (more than 8 Å of vacuum along c) and get kz = 1. `kpointconv_reduce` recommends
the first mesh after which the energy per atom is converged.

**Outputs:** meshes, energies per atom, changes, a convergence JSON, the recommended k-points,
and an archive.
