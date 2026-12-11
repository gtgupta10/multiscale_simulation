"""Surface energy of every termination of a crystal plane, and the work function of the most stable one.

Written 2026-11-21. Registered as matterv1_wf_surface_workfunction.surface_workfunction_wf.

Graph (a static @workflow for the bulk and the slabs, then one @dynamic, because the
number of slab relaxations is the number of terminations the surface builder finds):

    builder_bulk_dyn -- structure_file --> pw_qe_dyn (vc-relax)
      -- relaxed_structure --> builder_surface_dyn (every termination of the plane)
      -- primary_slab_file, additional_files --> surface_workfunction_dyn:
           N x pw_qe_dyn (relax, one per termination)
           surfacetermination_reduce   gamma = (E_slab - N * E_bulk_per_atom) / (2A) per
                                       termination; the lowest-gamma stoichiometric one
           pw_qe_dyn (scf on that relaxed slab)
           wf_postprocessing_wf_dyn    work function = vacuum level - Fermi energy

* Slabs are cut from the DFT-relaxed bulk, so the slab and the bulk reference share
  one lattice constant.
* One set of pseudopotentials and CONTROL / SYSTEM / ELECTRONS settings is used for
  the bulk, every slab and the SCF: the surface energy subtracts bulk from slab
  energies, which is only meaningful at identical settings. Only the k-meshes differ
  (bulk_qe_kpoints, slab_qe_kpoints). A slab mesh set by hand always gets kz = 1 (no
  periodicity normal to the surface); auto-detect picks a slab mesh by itself.
* surfacetermination_reduce runs before the SCF, not at the very end, because the SCF
  and the work function need its choice of termination (approved 2026-11-21, like
  qeconvsettings_reduce in wf_eosfit_dft). It reads the energy from each run's
  results metadata and the relaxed geometry from its pw.x output (relaxed_structure
  is optional and absent for a failed run). A failed termination is skipped; a
  non-stoichiometric one gets a gamma but cannot be chosen.
* Fixed: the slabs are cleaved from the relaxed bulk file (builder_surface's
  uploaded-bulk mode, miller_params) as 1x1 in-plane cells and written as CIF, every
  termination (a larger in-plane cell changes neither the surface energy nor the work
  function of a clean surface, only the cost; it is also the one builder input not
  exposed, because the build check cannot tell the bulk and slab SupercellOptions
  apart when both are workflow inputs); the QE
  structure always comes from the previous step (no uploaded QE input, no QE
  supercell, no continuation folder); QE output folders are named per step; the
  work-function step reads the SCF under pw.x's default prefix "pwscf" with the cell
  length of the chosen slab.

Hardware: one set of five inputs, named as in the tasks. cpu_request, mem_request,
gpu_request and ephemeral_storage_request go to every Quantum ESPRESSO step: the bulk
vc-relax, each slab relaxation and the SCF (gpu_request >= 1 selects the QE GPU image
in those wrappers). The work-function post-processing (pp.x, average.x) gets the same
cpu/mem/storage and gpu_request 0, because it runs on CPU only. The two builders get
no hardware arguments and keep their task defaults (bulk 1 CPU / 4 GiB / 1 GiB storage,
surface 2 CPU / 8 GiB / 1 GiB storage, no GPU); the reducer is a plain task on the
light reducer image with its own 1 CPU / 1 GiB. Defaults are pw_qe_dyn's.
timeout_minutes is the whole run's time limit, which the platform enforces, so it is
not forwarded to any task.

Depends on (staged by the builder):
- tasks/builder/bulk_structure_builder/matterv1_builder_bulk.py
- tasks/builder/surface_slab_builder/matterv1_builder_surface.py
- tasks/quantum_simulation/plane_wave_dft/dft_optimization/matterv1_pw_qe.py
- tasks/quantum_simulation/plane_wave_dft/dft_work_function/matterv1_workfunction_qe.py
- tasks/reducers/surfacetermination_reduce (surfaceenergy_reduce's gamma formula, restated)

# For Registration (from the repository root)
common/dev/build_workflow.sh workflows/wf_surface_workfunction/matterv1_wf_surface_workfunction.py
"""

import dataclasses
import os
import re
from typing import Dict, List, NamedTuple, Optional

from flytekit import dynamic, workflow
from flytekit.types.file import FlyteFile

from matterv1_builder_bulk import (
    BinaryParams, BulkOutputConfig, ManualFracParams, MPIDParams, PostProcessOptions,
    ShortcutParams, SpacegroupParams, SupercellOptions, builder_bulk_dyn,
)
from matterv1_builder_surface import MillerParams, SlabOutputConfig, builder_surface_dyn
from matterv1_builder_surface import SupercellOptions as SlabSupercellOptions
from matterv1_pw_qe import TASK_IMAGE as QE_IMAGE, pw_qe_dyn
from matterv1_surfacetermination_reduce import surfacetermination_reduce
from matterv1_workfunction_qe import wf_postprocessing_wf_dyn
from utils.qe_pw_input_classes import (
    QEKpoints, QE_CELL_Parameters, QE_CONTROL_Parameters, QE_ELECTRONS_Parameters,
    QE_IONS_Parameters, QE_SYSTEM_Parameters,
)
# pw_qe leaves CONTROL prefix unset, so pw.x writes its outdir as "pwscf".
QE_PREFIX = "pwscf"
SLAB_PREFIX = "slab"
_TERMINATION = re.compile(r"_t(\d+)$")


class SurfaceWorkfunctionOutput(NamedTuple):
    bulk_relaxed_structure: Optional[FlyteFile]
    bulk_energy_per_atom_eV: float
    termination_labels: List[str]
    surface_energies_J_m2: List[float]
    best_termination: str
    best_surface_energy_J_m2: float
    best_slab_structure: FlyteFile
    work_function_eV: float
    work_function_html: FlyteFile
    surface_energy_results: FlyteFile
    surface_energy_csv: FlyteFile
    scf_output_file: FlyteFile


# ---- graph code (input values only) ------------------------------------------
def _file_name(file: FlyteFile) -> str:
    source = getattr(file, "remote_source", None) or str(file.path)
    return os.path.splitext(os.path.basename(source))[0]


def _terminations(primary_slab_file: FlyteFile, additional_files: Dict[str, FlyteFile]) -> List[tuple]:
    """(label, CIF) of every termination, in the builder's order.

    builder_surface writes termination t of the plane as <prefix>_m<hkl>_t<t>.<fmt>:
    termination 0 is the primary preview file, every other one is in additional_files
    under '<label>_cif'.
    """
    labels = {}
    first = _file_name(primary_slab_file)
    labels[first if _TERMINATION.search(first) else f"{SLAB_PREFIX}_t0"] = primary_slab_file
    for key, file in additional_files.items():
        if key.endswith("_cif") and _TERMINATION.search(key[: -len("_cif")]):
            labels[key[: -len("_cif")]] = file
    return sorted(labels.items(), key=lambda item: int(_TERMINATION.search(item[0]).group(1))
                  if _TERMINATION.search(item[0]) else 0)


def _slab_kpoints(kpoints: Optional[QEKpoints]) -> Optional[QEKpoints]:
    """A slab mesh set by hand always has kz = 1; auto-detect and None pass through."""
    if kpoints is None or kpoints.auto_detect or kpoints.kz == 1:
        return kpoints
    return dataclasses.replace(kpoints, kz=1)


# The graph code only reads file names and builds dataclasses, but it imports the QE
# task module, so it runs in the QE image, which the slab relaxations pull anyway.
@dynamic(container_image=QE_IMAGE)
def surface_workfunction_dyn(
    primary_slab_file: FlyteFile,
    additional_files: Dict[str, FlyteFile],
    material_name: str,
    bulk_results_metadata: FlyteFile,
    bulk_output_file: FlyteFile,
    bulk_relaxed_structure: Optional[FlyteFile],
    cpu_request: str, mem_request: int, gpu_request: int, ephemeral_storage_request: int,
    pseudopotentials_map: Optional[Dict[str, str]],
    control_params: Optional[QE_CONTROL_Parameters],
    system_params: Optional[QE_SYSTEM_Parameters],
    electrons_params: Optional[QE_ELECTRONS_Parameters],
    slab_qe_kpoints: Optional[QEKpoints],
    ions_params: Optional[QE_IONS_Parameters],
    nproc: Optional[int], nk: Optional[int], nd: Optional[int], threads: Optional[int],
    plot_num: int,
    macroscopic_average_window: Optional[float],
    n_layers_estimated: Optional[int],
) -> SurfaceWorkfunctionOutput:
    """Relax every termination, rank them by surface energy, SCF and work function on the best.

    Every Quantum ESPRESSO call gets the user's cpu/mem/gpu/storage request; the
    post-processing the same without a GPU; the reducer keeps its own small resources.
    No timeout is forwarded.
    """
    terminations = _terminations(primary_slab_file, additional_files)
    qe = dict(
        pseudopotentials_map=pseudopotentials_map, qe_kpoints=_slab_kpoints(slab_qe_kpoints),
        control_params=control_params, system_params=system_params, electrons_params=electrons_params,
        nproc=nproc, nk=nk, nd=nd, threads=threads,
        cpu_request=cpu_request, mem_request=mem_request, gpu_request=gpu_request,
        ephemeral_storage_request=ephemeral_storage_request,
    )

    # ---- 1. relax every termination ----
    relaxed = [
        pw_qe_dyn(calculation_mode="relax", input_file=slab, ions_params=ions_params,
                  output_dir=f"./qe_output_relax_{label}", **qe)
        for label, slab in terminations
    ]

    # ---- 2. surface energies and the most stable termination ----
    ranked = surfacetermination_reduce(
        bulk_results_metadata=bulk_results_metadata,
        bulk_output_file=bulk_output_file,
        termination_labels=[label for label, _ in terminations],
        slab_results_metadata=[r.results_metadata for r in relaxed],
        slab_output_files=[r.output_file for r in relaxed],
        material_name=material_name,
    )

    # ---- 3. SCF on the most stable relaxed slab ----
    scf = pw_qe_dyn(calculation_mode="scf", input_file=ranked.best_slab_structure,
                    output_dir="./qe_output_scf_best_slab", **qe)

    # ---- 4. work function from that SCF ----
    wf = wf_postprocessing_wf_dyn(
        scf_outdir=scf.outdir, scf_pw_out=scf.output_file, scf_prefix=QE_PREFIX,
        cell_c_ang=ranked.best_cell_c_ang, plot_num=plot_num,
        macroscopic_average_window=macroscopic_average_window, n_layers_estimated=n_layers_estimated,
        nproc=nproc or 1,
        cpu_request=cpu_request, mem_request=mem_request, gpu_request=0,
        ephemeral_storage_request=ephemeral_storage_request,
    )
    return SurfaceWorkfunctionOutput(
        bulk_relaxed_structure=bulk_relaxed_structure,
        bulk_energy_per_atom_eV=ranked.bulk_energy_per_atom_eV,
        termination_labels=ranked.termination_labels,
        surface_energies_J_m2=ranked.surface_energies_J_m2,
        best_termination=ranked.best_termination,
        best_surface_energy_J_m2=ranked.best_surface_energy_J_m2,
        best_slab_structure=ranked.best_slab_structure,
        work_function_eV=wf.work_function_eV,
        work_function_html=wf.work_function_html,
        surface_energy_results=ranked.results_json,
        surface_energy_csv=ranked.results_csv,
        scf_output_file=scf.output_file,
    )


@workflow
def surface_workfunction_wf(
    # ---- page 1: bulk crystal (builder_bulk) ----
    shortcut: Optional[ShortcutParams] = None,
    binary: Optional[BinaryParams] = None,
    mp_id: Optional[MPIDParams] = None,
    spacegroup: Optional[SpacegroupParams] = None,
    manual_frac: Optional[ManualFracParams] = None,
    input_file: Optional[FlyteFile] = None,
    supercell: SupercellOptions = SupercellOptions(supercell="1,1,1", supercell_matrix=None),
    postprocess: PostProcessOptions = PostProcessOptions(
        primitive=False, standardise=True, sort_atoms=True, wrap=True, symprec=0.0001),
    out_config: BulkOutputConfig = BulkOutputConfig(output_prefix="structure", output_formats="cif"),
    # ---- page 2: surface slabs (builder_surface) ----
    miller_params: MillerParams = MillerParams(
        miller="1 1 1", min_slab_size=8.0, vacuum=15.0, center_slab=True, in_unit_planes=False,
        symmetrize=True, all_terminations=True, shift=None, max_normal_search=2, primitive=True,
        reorient_lattice=True),
    # ---- page 3: Quantum ESPRESSO (shared by the bulk, every slab and the SCF) ----
    pseudopotentials_map: Optional[Dict[str, str]] = None,
    control_params: Optional[QE_CONTROL_Parameters] = None,
    system_params: Optional[QE_SYSTEM_Parameters] = None,
    electrons_params: Optional[QE_ELECTRONS_Parameters] = None,
    bulk_qe_kpoints: Optional[QEKpoints] = None,
    slab_qe_kpoints: Optional[QEKpoints] = None,
    ions_params: Optional[QE_IONS_Parameters] = None,
    cell_params: Optional[QE_CELL_Parameters] = None,
    nproc: Optional[int] = None,
    nk: Optional[int] = None,
    nd: Optional[int] = None,
    threads: Optional[int] = None,
    # ---- page 4: work function (workfunction_qe) ----
    plot_num: int = 11,
    macroscopic_average_window: Optional[float] = None,
    n_layers_estimated: Optional[int] = None,
    # ---- page 5: hardware (one set; see the module docstring for where it goes) ----
    cpu_request: str = "2",
    mem_request: int = 8,
    gpu_request: int = 0,
    ephemeral_storage_request: int = 10,
    timeout_minutes: Optional[int] = None,
) -> SurfaceWorkfunctionOutput:
    """Build and relax a bulk crystal, rank every termination of a plane by surface energy, and compute the most stable one's work function.

    Args:
        shortcut: Element + crystal shortcut (used when the source is "shortcut").
        binary: Binary prototype (used when the source is "binary").
        mp_id: Materials Project ID (used when the source is "mp_id").
        spacegroup: Space group + Wyckoff positions (used when the source is "spacegroup").
        manual_frac: Manual cell + fractional positions (used when the source is "manual_frac").
        input_file: Uploaded bulk structure file (used when the source is "input_file").
        supercell: Supercell repetition or matrix applied to the built bulk cell.
        postprocess: Primitive / standardise / sort / wrap options after the bulk build.
        out_config: Output file prefix and formats of the built bulk structure.
        miller_params: Surface plane, slab thickness, vacuum and termination options.
        pseudopotentials_map: Pseudopotential file per element, for every calculation.
        control_params: CONTROL settings for every calculation.
        system_params: SYSTEM settings (cutoffs, smearing, spin) for every calculation.
        electrons_params: ELECTRONS settings for every calculation.
        bulk_qe_kpoints: k-mesh for the bulk relaxation.
        slab_qe_kpoints: k-mesh for the slab relaxations and the SCF; kz is always 1.
        ions_params: IONS settings for the slab relaxations.
        cell_params: CELL settings for the bulk relaxation (vc-relax).
        nproc: Parallel processes per calculation (also for the work-function post-processing).
        nk: k-point pools per calculation.
        nd: Linear-algebra groups per calculation.
        threads: Threads per process in each calculation.
        plot_num: Quantity extracted for the planar average (11 = total electrostatic potential).
        macroscopic_average_window: Averaging window in Å; empty = one interlayer spacing.
        n_layers_estimated: Number of atomic layers; empty = counted from the SCF output.
        cpu_request: CPU cores for each Quantum ESPRESSO calculation (bulk, slabs, SCF, work function).
        mem_request: Memory (GiB) for each Quantum ESPRESSO calculation.
        gpu_request: GPUs for each Quantum ESPRESSO calculation; 1 selects the GPU build of QE.
        ephemeral_storage_request: Scratch disk (GiB) for each Quantum ESPRESSO calculation.
        timeout_minutes: Time limit (minutes) for the whole run, enforced by the platform.
    """
    built = builder_bulk_dyn(
        shortcut=shortcut, binary=binary, mp_id=mp_id, spacegroup=spacegroup,
        manual_frac=manual_frac, input_file=input_file,
        supercell=supercell, postprocess=postprocess, out_config=out_config,
    )
    bulk = pw_qe_dyn(
        calculation_mode="vc-relax", input_file=built.structure_file,
        pseudopotentials_map=pseudopotentials_map, qe_kpoints=bulk_qe_kpoints,
        control_params=control_params, system_params=system_params, electrons_params=electrons_params,
        cell_params=cell_params,
        nproc=nproc, nk=nk, nd=nd, threads=threads,
        cpu_request=cpu_request, mem_request=mem_request, gpu_request=gpu_request,
        ephemeral_storage_request=ephemeral_storage_request,
        output_dir="./qe_output_bulk_vc_relax",
    )
    slabs = builder_surface_dyn(
        input_file=bulk.relaxed_structure, miller_params=miller_params,
        supercell=SlabSupercellOptions(nx=1, ny=1, supercell_matrix=None),
        out_config=SlabOutputConfig(output_prefix=SLAB_PREFIX, output_formats="cif", write_all_terminations=True),
    )
    return surface_workfunction_dyn(
        primary_slab_file=slabs.primary_slab_file,
        additional_files=slabs.additional_files,
        material_name=slabs.formula,
        bulk_results_metadata=bulk.results_metadata,
        bulk_output_file=bulk.output_file,
        bulk_relaxed_structure=bulk.relaxed_structure,
        cpu_request=cpu_request, mem_request=mem_request, gpu_request=gpu_request,
        ephemeral_storage_request=ephemeral_storage_request,
        pseudopotentials_map=pseudopotentials_map, control_params=control_params,
        system_params=system_params, electrons_params=electrons_params,
        slab_qe_kpoints=slab_qe_kpoints, ions_params=ions_params,
        nproc=nproc, nk=nk, nd=nd, threads=threads,
        plot_num=plot_num, macroscopic_average_window=macroscopic_average_window,
        n_layers_estimated=n_layers_estimated,
    )
