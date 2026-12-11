"""Parallel k-point convergence test for plane-wave DFT (Quantum ESPRESSO pw.x).

Builds a list of Monkhorst-Pack meshes (a kx=ky range, kz=1 for slabs, or a
custom list), runs one independent SCF calculation per mesh through
``pw_qe_dyn`` in parallel, then ``kpointconv_reduce`` compares the energies per
atom and recommends the first mesh after which every change stays below the
threshold. Returns the scanned meshes, energies per atom, energy changes, a
convergence JSON, the recommended k-points JSON and an archive of every run.

Graph (a static @workflow, then one @dynamic, because the number of SCF runs
depends on the scan inputs):

    kpoint_con_dft_dyn: N x pw_qe_dyn (scf, one per k-mesh) -> kpointconv_reduce

Entry points:
- kpoint_con_dft_wf: platform-facing workflow (the JSON's workflow_name).
- kpoint_con_dft_dyn: builds the parallel graph at run time.

* structure_type "auto" reads the uploaded structure with ASE while the graph is
  built and calls it a slab when the c direction holds more than 8 A of vacuum.
  A slab range scan uses kz = 1; a listed mesh is used as given.
* Fixed: calculation mode "scf"; the structure is the uploaded file (no uploaded QE
  input, no continuation folder, no IONS / CELL settings); QE output folders are
  named per mesh. Listed meshes are de-duplicated and run from sparsest to densest.
* Bad scan settings stop the run before any SCF starts, with the platform's user
  error marker: MISSING_STRUCTURE_INPUT, INVALID_STRUCTURE_INPUT,
  INVALID_STRUCTURE_TYPE, INVALID_SCAN_MODE, INVALID_KPOINT_SCAN (a mesh value below
  1, a range ending below its start, fewer than 2 or more than 20 meshes),
  INVALID_KPOINT_OFFSET.

Hardware: one set of five inputs, named as in the tasks. cpu_request, mem_request,
gpu_request and ephemeral_storage_request go to every SCF of the scan (gpu_request
>= 1 selects the QE GPU image); the reducer is a plain task on the light reducer
image with its own 1 CPU / 1 GiB. Defaults are pw_qe_dyn's. timeout_minutes is the
whole run's time limit, which the platform enforces, so it is not forwarded to any task.

Changed 2026-11-23 (brought to the workflow standard of wf_eosfit_dft; inputs and
outputs unchanged): scan settings are validated before any SCF (a range starting at
0 used to send a 0x0x0 mesh to pw.x; any number of SCFs could be launched; a
listed mesh could run twice), errors carry the user error marker instead of a bare
ValueError, and every input has an Args line.

Depends on (must be importable at registration):
- tasks/quantum_simulation/plane_wave_dft/dft_optimization/matterv1_pw_qe.py
- tasks/reducers/kpointconv_reduce/matterv1_kpointconv_reduce.py
- common/utils/qe_pw_input_classes.py

# For Registration (from the repository root; packs the tasks with common/utils)
common/dev/build_workflow.sh workflows/wf_kpoint_con_dft/matterv1_wf_kpoint_con_dft.py
"""

import logging
from typing import Dict, List, Optional

from flytekit import dynamic, workflow
from flytekit.types.directory import FlyteDirectory
from flytekit.types.file import FlyteFile

from matterv1_kpointconv_reduce import KPointConvergenceOutput, kpointconv_reduce
from matterv1_pw_qe import TASK_IMAGE as QE_IMAGE, pw_qe_dyn
from utils.qe_pw_input_classes import QEKpoints, QE_CONTROL_Parameters, QE_ELECTRONS_Parameters, QE_SYSTEM_Parameters
from utils.task_errors import raise_user_error

logger = logging.getLogger(__name__)

MAX_SCAN_POINTS = 20


# ---- graph code (input values only) ------------------------------------------
def _triple(value: str, code: str, what: str, minimum: int) -> tuple:
    try:
        parts = tuple(int(part.strip()) for part in str(value).split(","))
    except ValueError:
        parts = ()
    if len(parts) != 3 or any(part < minimum for part in parts):
        raise_user_error(logger, code, f"{what} must be three whole numbers 'a,b,c' of at least {minimum}.")
    return parts


def _build_meshes(
    scan_mode: str,
    structure_type: str,
    k_start: int,
    k_end: int,
    k_step: int,
    k_points_list: Optional[List[str]],
) -> List[tuple]:
    if scan_mode == "list":
        meshes = sorted({_triple(m, "INVALID_KPOINT_SCAN", "Each listed k-mesh", 1) for m in (k_points_list or [])},
                        key=lambda mesh: (mesh[0] * mesh[1] * mesh[2], mesh))
    elif scan_mode == "range":
        if not (k_start >= 1 and k_step >= 1 and k_end >= k_start):
            raise_user_error(logger, "INVALID_KPOINT_SCAN",
                             "The k-point range needs a start and step of at least 1 and an end not below the start.")
        meshes = [(k, k, 1 if structure_type == "slab" else k) for k in range(k_start, k_end + 1, k_step)]
    else:
        raise_user_error(logger, "INVALID_SCAN_MODE", "The k-point scan mode must be 'range' or 'list'.")
    if not 2 <= len(meshes) <= MAX_SCAN_POINTS:
        raise_user_error(logger, "INVALID_KPOINT_SCAN",
                         f"The k-point scan must have 2 to {MAX_SCAN_POINTS} different meshes; it has {len(meshes)}.")
    return meshes


def _detect_structure_type(atoms, vacuum_thr_A: float = 8.0) -> str:
    """Classify a structure as slab when the c direction contains a large vacuum gap."""
    import numpy as np

    c_len = float(np.linalg.norm(atoms.get_cell()[2]))
    frac_z = atoms.get_scaled_positions(wrap=True)[:, 2]
    span_z = (float(frac_z.max()) - float(frac_z.min())) * c_len
    return "slab" if c_len - span_z > vacuum_thr_A else "bulk"


# Graph construction reads the structure with ASE (structure_type="auto"), so it
# runs in the QE task image: it has ASE and is already pulled where QE runs.
@dynamic(container_image=QE_IMAGE)
def kpoint_con_dft_dyn(
    cpu_request: str = "2",
    mem_request: int = 8,
    gpu_request: int = 0,
    ephemeral_storage_request: int = 10,
    # Whole-run time limit, enforced by the platform; not forwarded to the SCF tasks.
    timeout_minutes: Optional[int] = None,
    input_file: Optional[FlyteFile] = None,
    supercell_size: Optional[str] = None,
    structure_type: str = "auto",
    scan_mode: str = "range",
    k_start: int = 2,
    k_end: int = 10,
    k_step: int = 2,
    k_points_list: Optional[List[str]] = None,
    koffset: str = "0,0,0",
    conv_thr_meV_per_atom: float = 1.0,
    nproc: int = 1,
    nk: Optional[int] = None,
    nd: Optional[int] = None,
    threads: Optional[int] = None,
    pseudopotentials_map: Optional[Dict[str, str]] = None,
    pseudo_dir: Optional[FlyteDirectory] = None,
    control_params: Optional[QE_CONTROL_Parameters] = None,
    system_params: Optional[QE_SYSTEM_Parameters] = None,
    electrons_params: Optional[QE_ELECTRONS_Parameters] = None,
    advanced_parameters: Optional[Dict[str, Dict]] = None,
) -> KPointConvergenceOutput:
    """Validate the scan, fan out one independently cached SCF per k-mesh, hand the results to the reducer.

    Every SCF gets the user's cpu/mem/gpu/storage request; the reducer keeps its own
    small resources. No timeout is forwarded.
    """
    # ---- refuse bad input before any calculation runs ----
    if input_file is None:
        raise_user_error(logger, "MISSING_STRUCTURE_INPUT", "Upload the structure file to scan.")
    if structure_type not in ("auto", "bulk", "slab"):
        raise_user_error(logger, "INVALID_STRUCTURE_TYPE", "The structure type must be 'auto', 'bulk' or 'slab'.")
    _triple(koffset, "INVALID_KPOINT_OFFSET", "The k-point offset", 0)
    effective_structure_type = structure_type
    if structure_type == "auto":
        from ase.io import read

        try:
            atoms = read(input_file.download())
        except Exception:
            raise_user_error(logger, "INVALID_STRUCTURE_INPUT",
                             "The uploaded structure could not be read to detect bulk or slab. "
                             "Check the file, or choose the structure type yourself.")
        effective_structure_type = _detect_structure_type(atoms)

    meshes = _build_meshes(scan_mode, effective_structure_type, k_start, k_end, k_step, k_points_list)

    # ---- one SCF per mesh ----
    runs = [
        pw_qe_dyn(
            cpu_request=cpu_request,
            mem_request=mem_request,
            gpu_request=gpu_request,
            ephemeral_storage_request=ephemeral_storage_request,
            calculation_mode="scf",
            qe_input_file=None,
            previous_outdir=None,
            input_file=input_file,
            supercell_size=supercell_size,
            nproc=nproc, nk=nk, nd=nd, threads=threads,
            pseudopotentials_map=pseudopotentials_map,
            pseudo_dir=pseudo_dir,
            qe_kpoints=QEKpoints(auto_detect=False, kx=kx, ky=ky, kz=kz, koffset=koffset),
            control_params=control_params,
            system_params=system_params,
            electrons_params=electrons_params,
            ions_params=None,
            cell_params=None,
            advanced_parameters=advanced_parameters,
            output_dir=f"./qe_output_kmesh_{index}_{kx}x{ky}x{kz}",
        )
        for index, (kx, ky, kz) in enumerate(meshes)
    ]
    return kpointconv_reduce(
        meshes=[f"{kx},{ky},{kz}" for kx, ky, kz in meshes],
        results_metadata=[r.results_metadata for r in runs],
        qe_input_files=[r.input_file for r in runs],
        qe_output_files=[r.output_file for r in runs],
        conv_thr_meV_per_atom=conv_thr_meV_per_atom,
        koffset=koffset,
        structure_type_used=effective_structure_type,
    )


@workflow
def kpoint_con_dft_wf(
    cpu_request: str = "2",
    mem_request: int = 8,
    gpu_request: int = 0,
    ephemeral_storage_request: int = 10,
    timeout_minutes: Optional[int] = None,
    input_file: Optional[FlyteFile] = None,
    supercell_size: Optional[str] = None,
    structure_type: str = "auto",
    scan_mode: str = "range",
    k_start: int = 2,
    k_end: int = 10,
    k_step: int = 2,
    k_points_list: Optional[List[str]] = None,
    koffset: str = "0,0,0",
    conv_thr_meV_per_atom: float = 1.0,
    nproc: int = 1,
    nk: Optional[int] = None,
    nd: Optional[int] = None,
    threads: Optional[int] = None,
    pseudopotentials_map: Optional[Dict[str, str]] = None,
    pseudo_dir: Optional[FlyteDirectory] = None,
    control_params: Optional[QE_CONTROL_Parameters] = None,
    system_params: Optional[QE_SYSTEM_Parameters] = None,
    electrons_params: Optional[QE_ELECTRONS_Parameters] = None,
    advanced_parameters: Optional[Dict[str, Dict]] = None,
) -> KPointConvergenceOutput:
    """Scan the k-point mesh in parallel SCF runs and recommend the converged one.

    Args:
        cpu_request: CPU cores for each SCF of the scan.
        mem_request: Memory (GiB) for each SCF of the scan.
        gpu_request: GPUs for each SCF of the scan; 1 selects the GPU build of QE.
        ephemeral_storage_request: Scratch disk (GiB) for each SCF of the scan.
        timeout_minutes: Time limit (minutes) for the whole run, enforced by the platform.
        input_file: Uploaded structure file (CIF / POSCAR / XSF), periodic.
        supercell_size: Optional repetition "nx,ny,nz" of the uploaded cell.
        structure_type: "auto" (detect from the vacuum), "bulk" or "slab" (range meshes with kz = 1).
        scan_mode: "range" (k x k x k, or k x k x 1 for slabs) or "list" (listed meshes).
        k_start: First k of the range scan.
        k_end: Last k of the range scan.
        k_step: Step of the range scan.
        k_points_list: Meshes "kx,ky,kz" for the list scan.
        koffset: Monkhorst-Pack offset "ox,oy,oz" for every mesh.
        conv_thr_meV_per_atom: Convergence threshold on the energy per atom (meV/atom).
        nproc: Parallel processes per SCF.
        nk: k-point pools per SCF.
        nd: Linear-algebra groups per SCF.
        threads: Threads per process in each SCF.
        pseudopotentials_map: Pseudopotential file per element, for every SCF.
        pseudo_dir: Optional folder of pseudopotential files.
        control_params: CONTROL settings for every SCF.
        system_params: SYSTEM settings for every SCF.
        electrons_params: ELECTRONS settings for every SCF.
        advanced_parameters: Extra namelist keys for every SCF.
    """
    return kpoint_con_dft_dyn(
        cpu_request=cpu_request,
        mem_request=mem_request,
        gpu_request=gpu_request,
        ephemeral_storage_request=ephemeral_storage_request,
        input_file=input_file,
        supercell_size=supercell_size,
        structure_type=structure_type,
        scan_mode=scan_mode,
        k_start=k_start,
        k_end=k_end,
        k_step=k_step,
        k_points_list=k_points_list,
        koffset=koffset,
        conv_thr_meV_per_atom=conv_thr_meV_per_atom,
        nproc=nproc,
        nk=nk,
        nd=nd,
        threads=threads,
        pseudopotentials_map=pseudopotentials_map,
        pseudo_dir=pseudo_dir,
        control_params=control_params,
        system_params=system_params,
        electrons_params=electrons_params,
        advanced_parameters=advanced_parameters,
    )
