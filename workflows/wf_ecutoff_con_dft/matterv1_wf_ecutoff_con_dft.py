"""Parallel plane-wave cutoff (ecutwfc) convergence test (Quantum ESPRESSO pw.x).

Builds the list of ecutwfc values from start, end and step (ecutrho = dual ratio
x ecutwfc), runs one independent SCF calculation per cutoff at a fixed k-mesh
through ``pw_qe_dyn`` in parallel, then ``ecutoff_reduce`` compares the energies
per atom and recommends the first cutoff after which every change stays below
the threshold. Returns the scanned cutoffs, energies per atom, energy changes,
a convergence JSON, the recommended cutoffs JSON and an archive of every run.

Graph (a static @workflow, then one @dynamic, because the number of SCF runs
depends on the scan inputs):

    ecutoff_con_dft_dyn: N x pw_qe_dyn (scf, one per cutoff, fixed k-mesh) -> ecutoff_reduce

Entry points:
- ecutoff_con_dft_wf: platform-facing workflow (the JSON's workflow_name).
- ecutoff_con_dft_dyn: builds the parallel graph at run time.

* Fixed: calculation mode "scf"; the structure is the uploaded file; QE output
  folders are named per cutoff. structure_type is recorded with the results only
  (it does not change the k-mesh). ions_params / cell_params reach pw_qe but have no
  effect in an SCF; they stay inputs so the form keeps its fields.
* Bad scan settings stop the run before any SCF starts, with the platform's user
  error marker: INVALID_CUTOFF_SCAN (start/step not above 0, end below start, fewer
  than 2 or more than 20 cutoffs), INVALID_DUAL, INVALID_FIXED_KMESH,
  INVALID_KPOINT_OFFSET.

Hardware: one set of five inputs, named as in the tasks. cpu_request, mem_request,
gpu_request and ephemeral_storage_request go to every SCF of the scan (gpu_request
>= 1 selects the QE GPU image); the reducer is a plain task on the light reducer
image with its own 1 CPU / 1 GiB. Defaults are pw_qe_dyn's. timeout_minutes is the
whole run's time limit, which the platform enforces, so it is not forwarded to any task.

Changed 2026-11-23 (brought to the workflow standard of wf_eosfit_dft; inputs and
outputs unchanged): scan settings are validated before any SCF (a zero or negative
step used to loop forever in the graph pod; a 0 cutoff or a k-mesh of 0 reached
pw.x; any number of SCFs could be launched), cutoffs are start + i*step rounded
instead of a running float sum, errors carry the user error marker instead of a
bare ValueError, the dynamic runs in the QE image, every SCF writes its own output
folder, and every input has an Args line.

Depends on (must be importable at registration):
- tasks/quantum_simulation/plane_wave_dft/dft_optimization/matterv1_pw_qe.py
- tasks/reducers/ecut_reduce/matterv1_ecut_reduce.py
- common/utils/qe_pw_input_classes.py

# For Registration (from the repository root; packs the tasks with common/utils)
common/dev/build_workflow.sh workflows/wf_ecutoff_con_dft/matterv1_wf_ecutoff_con_dft.py
"""

import dataclasses
import logging
from typing import Dict, List, Optional

from flytekit import dynamic, workflow
from flytekit.types.directory import FlyteDirectory
from flytekit.types.file import FlyteFile

from matterv1_ecut_reduce import EcutoffConvergenceOutput, ecutoff_reduce
from matterv1_pw_qe import TASK_IMAGE as QE_IMAGE, pw_qe_dyn
from utils.qe_pw_input_classes import (
    QEKpoints,
    QE_CELL_Parameters,
    QE_CONTROL_Parameters,
    QE_ELECTRONS_Parameters,
    QE_IONS_Parameters,
    QE_SYSTEM_Parameters,
)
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


def _cutoffs(start: float, end: float, step: float) -> List[float]:
    if not (start > 0 and step > 0 and end >= start):
        raise_user_error(logger, "INVALID_CUTOFF_SCAN",
                         "The cutoff scan needs a start and step above 0 and an end not below the start.")
    values = [round(start + i * step, 6) for i in range(int((end - start) / step + 1e-9) + 1)]
    if not 2 <= len(values) <= MAX_SCAN_POINTS:
        raise_user_error(logger, "INVALID_CUTOFF_SCAN",
                         f"The cutoff scan must have 2 to {MAX_SCAN_POINTS} cutoffs; it has {len(values)}.")
    return values


# The graph code imports the QE task module (and its dataclasses), so it runs in
# the QE image, which the scan pulls anyway.
@dynamic(container_image=QE_IMAGE)
def ecutoff_con_dft_dyn(
    input_file: FlyteFile,
    pseudopotentials_map: Dict[str, str],
    # Scan Settings
    start_ecutwfc: float = 30.0,
    end_ecutwfc: float = 100.0,
    step_ecutwfc: float = 10.0,
    dual_ratio: float = 8.0,
    conv_thr_meV_per_atom: float = 1.0,
    # Fixed K-point Section
    fixed_kmesh: str = "6,6,6",
    structure_type: str = "auto",
    koffset: str = "0,0,0",
    # Hardware Requirements
    cpu_request: str = "2",
    mem_request: int = 8,
    gpu_request: int = 0,
    ephemeral_storage_request: int = 10,
    # Whole-run time limit, enforced by the platform; not forwarded to the SCF tasks.
    timeout_minutes: Optional[int] = None,
    # Compute Settings
    nproc: int = 1,
    nk: Optional[int] = None,
    nd: Optional[int] = None,
    threads: Optional[int] = None,
    # Advanced Optional Inputs
    pseudo_dir: Optional[FlyteDirectory] = None,
    system_params: Optional[QE_SYSTEM_Parameters] = None,
    control_params: Optional[QE_CONTROL_Parameters] = None,
    electrons_params: Optional[QE_ELECTRONS_Parameters] = None,
    ions_params: Optional[QE_IONS_Parameters] = None,
    cell_params: Optional[QE_CELL_Parameters] = None,
    advanced_parameters: Optional[Dict[str, Dict]] = None,
) -> EcutoffConvergenceOutput:
    """Validate the scan, fan out one SCF per cutoff, and hand every result to the reducer.

    Every SCF gets the user's cpu/mem/gpu/storage request; the reducer keeps its own
    small resources. No timeout is forwarded.
    """
    # ---- refuse bad input before any calculation runs ----
    ecutwfcs = _cutoffs(start_ecutwfc, end_ecutwfc, step_ecutwfc)
    if not dual_ratio > 0:
        raise_user_error(logger, "INVALID_DUAL", "The charge-density to wavefunction cutoff ratio must be above 0.")
    kx, ky, kz = _triple(fixed_kmesh, "INVALID_FIXED_KMESH", "The fixed k-mesh", 1)
    _triple(koffset, "INVALID_KPOINT_OFFSET", "The k-point offset", 0)
    ecutrhos = [round(wfc * dual_ratio, 6) for wfc in ecutwfcs]

    qe_kpoints = QEKpoints(auto_detect=False, kx=kx, ky=ky, kz=kz, koffset=koffset)
    base_sys = system_params or QE_SYSTEM_Parameters()

    # ---- one SCF per cutoff ----
    runs = [
        pw_qe_dyn(
            cpu_request=cpu_request,
            mem_request=mem_request,
            gpu_request=gpu_request,
            ephemeral_storage_request=ephemeral_storage_request,
            calculation_mode="scf",
            input_file=input_file,
            pseudopotentials_map=pseudopotentials_map,
            pseudo_dir=pseudo_dir,
            qe_kpoints=qe_kpoints,
            system_params=dataclasses.replace(base_sys, ecutwfc=wfc, ecutrho=rho),
            control_params=control_params,
            electrons_params=electrons_params,
            ions_params=ions_params,
            cell_params=cell_params,
            advanced_parameters=advanced_parameters,
            nproc=nproc, nk=nk, nd=nd, threads=threads,
            output_dir=f"./qe_output_ecut_{index}_{wfc:g}Ry",
        )
        for index, (wfc, rho) in enumerate(zip(ecutwfcs, ecutrhos))
    ]

    return ecutoff_reduce(
        ecutwfcs=ecutwfcs,
        ecutrhos=ecutrhos,
        results_metadata=[r.results_metadata for r in runs],
        qe_input_files=[r.input_file for r in runs],
        qe_output_files=[r.output_file for r in runs],
        conv_thr_meV_per_atom=conv_thr_meV_per_atom,
        dual=dual_ratio,
        fixed_kmesh=fixed_kmesh,
        koffset=koffset,
        structure_type_used=structure_type,
    )


@workflow
def ecutoff_con_dft_wf(
    input_file: FlyteFile,
    pseudopotentials_map: Dict[str, str],
    start_ecutwfc: float = 30.0,
    end_ecutwfc: float = 100.0,
    step_ecutwfc: float = 10.0,
    dual_ratio: float = 8.0,
    conv_thr_meV_per_atom: float = 1.0,
    fixed_kmesh: str = "6,6,6",
    koffset: str = "0,0,0",
    structure_type: str = "auto",
    cpu_request: str = "2",
    mem_request: int = 8,
    gpu_request: int = 0,
    ephemeral_storage_request: int = 10,
    timeout_minutes: Optional[int] = None,
    nproc: int = 1,
    nk: Optional[int] = None,
    nd: Optional[int] = None,
    threads: Optional[int] = None,
    pseudo_dir: Optional[FlyteDirectory] = None,
    system_params: Optional[QE_SYSTEM_Parameters] = None,
    control_params: Optional[QE_CONTROL_Parameters] = None,
    electrons_params: Optional[QE_ELECTRONS_Parameters] = None,
    ions_params: Optional[QE_IONS_Parameters] = None,
    cell_params: Optional[QE_CELL_Parameters] = None,
    advanced_parameters: Optional[Dict[str, Dict]] = None,
) -> EcutoffConvergenceOutput:
    """Scan the plane-wave cutoff in parallel SCF runs and recommend the converged one.

    Args:
        input_file: Uploaded structure file (CIF / POSCAR / XSF), periodic.
        pseudopotentials_map: Pseudopotential file per element, for every SCF.
        start_ecutwfc: First wavefunction cutoff of the scan (Ry).
        end_ecutwfc: Last wavefunction cutoff of the scan (Ry).
        step_ecutwfc: Step of the cutoff scan (Ry).
        dual_ratio: Charge-density cutoff as a multiple of the wavefunction cutoff.
        conv_thr_meV_per_atom: Convergence threshold on the energy per atom (meV/atom).
        fixed_kmesh: k-mesh "kx,ky,kz" used for every cutoff (kz = 1 for slabs).
        koffset: Monkhorst-Pack offset "ox,oy,oz".
        structure_type: "auto", "bulk" or "slab"; recorded with the results.
        cpu_request: CPU cores for each SCF of the scan.
        mem_request: Memory (GiB) for each SCF of the scan.
        gpu_request: GPUs for each SCF of the scan; 1 selects the GPU build of QE.
        ephemeral_storage_request: Scratch disk (GiB) for each SCF of the scan.
        timeout_minutes: Time limit (minutes) for the whole run, enforced by the platform.
        nproc: Parallel processes per SCF.
        nk: k-point pools per SCF.
        nd: Linear-algebra groups per SCF.
        threads: Threads per process in each SCF.
        pseudo_dir: Optional folder of pseudopotential files.
        system_params: SYSTEM settings; the cutoffs are set by the scan.
        control_params: CONTROL settings for every SCF.
        electrons_params: ELECTRONS settings for every SCF.
        ions_params: IONS settings (no effect in an SCF).
        cell_params: CELL settings (no effect in an SCF).
        advanced_parameters: Extra namelist keys for every SCF.
    """
    return ecutoff_con_dft_dyn(
        input_file=input_file,
        pseudopotentials_map=pseudopotentials_map,
        start_ecutwfc=start_ecutwfc,
        end_ecutwfc=end_ecutwfc,
        step_ecutwfc=step_ecutwfc,
        dual_ratio=dual_ratio,
        conv_thr_meV_per_atom=conv_thr_meV_per_atom,
        fixed_kmesh=fixed_kmesh,
        koffset=koffset,
        cpu_request=cpu_request,
        mem_request=mem_request,
        gpu_request=gpu_request,
        ephemeral_storage_request=ephemeral_storage_request,
        nproc=nproc,
        nk=nk,
        nd=nd,
        structure_type=structure_type,
        threads=threads,
        pseudo_dir=pseudo_dir,
        system_params=system_params,
        control_params=control_params,
        electrons_params=electrons_params,
        ions_params=ions_params,
        cell_params=cell_params,
        advanced_parameters=advanced_parameters,
    )
