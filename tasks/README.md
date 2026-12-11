# Tasks

One folder per task. Each file holds a core `@task` and a `@dynamic` wrapper, `<name>_dyn`,
which reads `cpu_request`, `mem_request`, `gpu_request` and `ephemeral_storage_request`, then
starts the core task with those resources and the right image. Launch the `_dyn` entry point.

Every task shares the same lifecycle:
- **Input checks first.** Bad inputs stop the run before any computation, with a fixed error
  code (`INVALID_...`) and a message meant for the user.
- **Abort and timeout.** On SIGTERM the task stops its child processes cleanly and uploads
  the results it has so far (under `partial_results/`), within a grace period.
- **Checkpointing** (`checkpointing`, `checkpoint_interval_minutes`): off by default. When on,
  partial results are saved periodically.
- **Hardware:** the platform enforces the time limit; `timeout_minutes` is only logged.

The JSON form for each task, with every input, its type, default and limits, is in
[../forms/tasks](../forms/tasks).

---

## Structure building (`builders/`, image `slab_cpu`)

### Bulk structure builder
`builders/bulk_structure_builder/matterv1_builder_bulk.py` · entry `builder_bulk_dyn`

Builds one periodic bulk crystal from exactly one source:
- an element with a crystal type (fcc, bcc, hcp, sc, diamond), with lattice constants from a stored table;
- a binary or ternary prototype;
- a Materials Project ID (needs `MP_API_KEY`);
- a spacegroup with Wyckoff positions;
- fractional coordinates with a cell;
- an uploaded file.

It then applies an optional supercell and symmetry clean-up (spglib).

**Outputs:** structure file (CIF/POSCAR/xyz), formula, number of atoms, cell, spacegroup,
metadata.

### Surface slab builder
`builders/surface_slab_builder/matterv1_builder_surface.py` · entry `builder_surface_dyn`

Cleaves surface slabs along a Miller plane with pymatgen's `SlabGenerator`, with fallbacks,
from an element, a prototype, an uploaded bulk, Materials Project or the Crystallography Open
Database. Adds vacuum and an optional in-plane supercell, and writes **every termination**.

**Outputs:** primary slab and the other terminations, termination metadata, thickness, surface
area.

### Point-defect builder
`builders/point_defect_builder/matterv1_builder_defect.py` · entry `builder_defect_dyn`

Generates the symmetrically distinct vacancies and substitutions of a host structure, and
interstitials (at a given position, or automatically at Voronoi voids).

**Outputs:** one structure per defect, and a JSON of defect metadata.

### Adsorbate placement
`builders/adsorbate_placement_builder/matterv1_adsorbate_add_cluster.py` · entry `adsorbate_add_cluster_dyn`

Places a molecule on every distinct ontop, bridge or hollow site of a periodic slab, or of a
finite cluster or nanoparticle, which needs its own code path because a cluster has no single
surface normal. Height, orientation and an element filter are set by input.

**Outputs:** one structure per site, a manifest, a summary.

---

## DFT with Quantum ESPRESSO (`dft/`, image `qe_cpu`, GPU `qe_gpu`)

### Plane-wave DFT (`pw_qe`)
`dft/pw_qe/matterv1_pw_qe.py` · entry `pw_qe_dyn`

Runs pw.x through ASE: `scf`, `nscf`, `relax`, `vc-relax`, `bands` or `dos`. The input can be
a structure file, an element with a lattice, or an existing QE input. CONTROL, SYSTEM,
ELECTRONS, IONS and CELL settings, k-points and pseudopotentials are all inputs. MPI and
OpenMP parallelism come from `nproc`, `nk`, `nd` and `threads`.

**Outputs:** QE input and output, the outdir (to continue from), a results JSON (energy,
forces, convergence), and the relaxed structure for relax and vc-relax.

### Band structure, DOS and band gap (`bands_qe`)
`dft/band_structure/matterv1_bands_qe.py` · entry `bands_qe_dyn`

Starts from a finished `pw_qe` SCF (its outdir and input) and runs:
- `bands`: pw.x along a high-symmetry path. The path comes from the cell's Bravais lattice,
  or from the user (e.g. `GXWKGL`). 2D slabs get an in-plane path.
- `dos`: an nscf on a dense mesh with tetrahedra, then dos.x, and projwfc.x for the DOS
  projected on every element and orbital.

**Outputs:** band gap (eV), direct or indirect, Fermi energy, band-structure and DOS plots and
CSVs, projected DOS.

### Work function
`dft/work_function/matterv1_workfunction_qe.py` (with `parse_wf.py`) · entry `wf_postprocessing_wf_dyn`

From a slab SCF: pp.x writes the electrostatic potential, average.x averages it over planes
along z, and `parse_wf.py` finds the vacuum plateau. Work function Φ = V_vacuum − E_Fermi.

**Outputs:** work function (eV), an interactive plot of the planar-averaged potential, and the
JSON and text results.

### Transition states (`neb_qe`)
`dft/neb_qe/matterv1_neb_qe.py` · entry `neb_qe_dyn`

Nudged elastic band with neb.x, between relaxed initial and final states (their pw.x
outputs). Everything about the system (cell, species, pseudopotentials, cutoffs, k-points) is
read from those outputs. Climbing image, number of images, spring constants and path
optimiser are inputs.

**Outputs:** forward and backward barriers (eV), the NEB input and output, metadata.

---

## Machine-learned force fields (`mlff/`)

### MLFF geometry optimisation (`opt_mlff`)
`mlff/opt_mlff/matterv1_opt_mlff.py` · entry `opt_mlff_dyn`

Relaxes one structure, a list, or a folder with one MLFF: MACE, UMA, CHGNet, ORB, MatGL,
MatterSim, SevenNet, NequIP or PET. The image follows the model. Inputs: optimiser (BFGS,
FIRE, …), force threshold `fmax`, and an optional random displacement. Structures are a batch:
on abort, the finished ones are published and the one in progress is marked interrupted.

**Outputs:** optimised structures, final energies, trajectories, an energies table (JSON and
CSV).

---

## Quantum computing

The excited-states algorithm (VQD) is in [../quantum/matter-quantum-vqd](../quantum/matter-quantum-vqd/README.md).
