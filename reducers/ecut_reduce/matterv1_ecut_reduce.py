
"""Pure-Python reducer for the parallel energy cutoff convergence dynamic workflow.

A cutoff whose pw_qe run failed (its metadata says success: false, or it has no energy) is
not used: it is listed under failed_points in the convergence JSON and in the recommended
cutoffs JSON, and its files are still archived. A cutoff is recommended only if it and every
cutoff above it succeeded; if the highest cutoffs failed, or all of them did, the run fails
with CUTOFF_SCAN_FAILED, naming the failed cutoffs.
"""

import json
import logging
import os
import shutil
from typing import List, NamedTuple, Optional

from flytekit import Resources, task
from flytekit.types.directory import FlyteDirectory
from flytekit.types.file import FlyteFile

from utils.task_errors import raise_user_error

logger = logging.getLogger(__name__)


class EcutoffConvergenceOutput(NamedTuple):
    ecutwfcs: List[float]
    energies_per_atom_eV: List[float]
    delta_meV_per_atom: List[float]
    convergence_data: FlyteFile
    recommended_cutoffs: FlyteFile
    outputs_archive: FlyteDirectory


def _cutoff_list(points: List[dict], limit: int = 10) -> str:
    values = sorted(point["ecutwfc"] for point in points)
    shown = ", ".join(f"{value:g}" for value in values[:limit])
    more = f" and {len(values) - limit} more" if len(values) > limit else ""
    return f"{shown}{more} Ry"


def _analyse_ecutoff_convergence(points: List[dict], failed: List[dict], threshold: float) -> dict:
    """Find the smallest ecutwfc past which |dE/atom| stays below threshold for all remaining points.

    Only cutoffs above the highest failed one can be recommended, so a failed run never sits
    inside the converged range.
    """
    points = sorted(points, key=lambda point: point["ecutwfc"])
    failed = sorted(failed, key=lambda point: point["ecutwfc"])
    if not points and not failed:
        # The workflow never sends an empty scan: a wiring bug, not user input.
        raise ValueError("At least one cutoff result is required.")
    if not points:
        raise_user_error(logger, "CUTOFF_SCAN_FAILED",
                         f"Every cutoff of the scan failed ({_cutoff_list(failed)}), so no convergence "
                         "can be judged. Check the runs in the archive.")
    highest_failed = failed[-1]["ecutwfc"] if failed else None
    if highest_failed is not None and highest_failed >= points[-1]["ecutwfc"]:
        raise_user_error(logger, "CUTOFF_SCAN_FAILED",
                         f"The highest cutoffs of the scan failed ({_cutoff_list(failed)}), so convergence "
                         "cannot be judged at the top of the scan. Check those runs, or end the scan below them.")

    points[0]["delta_meV_per_atom"] = None
    for index in range(1, len(points)):
        points[index]["delta_meV_per_atom"] = abs(
            points[index]["energy_per_atom_eV"] - points[index - 1]["energy_per_atom_eV"]
        ) * 1000.0

    # The first successful cutoff above every failed one; deltas from there on compare
    # neighbours that both succeeded.
    start = 0 if highest_failed is None else next(
        index for index, point in enumerate(points) if point["ecutwfc"] > highest_failed)
    converged_index = None
    for index in range(start + 1, len(points)):
        remaining = [point["delta_meV_per_atom"] for point in points[index:]]
        if remaining and all(delta < threshold for delta in remaining):
            converged_index = index
            break

    recommended = points[converged_index] if converged_index is not None else points[-1]
    return {
        "points": points,
        "failed_points": failed,
        "recommended": recommended,
        "converged": converged_index is not None,
        "conv_thr_meV_per_atom": threshold,
    }


def _local_path(file: FlyteFile) -> str:
    download = getattr(file, "download", None)
    return download() if callable(download) else str(file)


def _local_path_if_any(file: FlyteFile) -> Optional[str]:
    """A failed run may not have left every file; archive what there is."""
    try:
        return _local_path(file)
    except Exception:  # noqa: BLE001
        return None


@task(
    container_image="REGISTRY/matter-flyte-tasks/reducer_cpu:v1",
    requests=Resources(cpu="1", mem="1Gi", gpu="0"),
    limits=Resources(cpu="1", mem="1Gi", gpu="0"),
)
def ecutoff_reduce(
    ecutwfcs: List[float],
    ecutrhos: List[float],
    results_metadata: List[FlyteFile],
    qe_input_files: List[FlyteFile],
    qe_output_files: List[FlyteFile],
    conv_thr_meV_per_atom: float = 1.0,
    dual: float = 8.0,
    fixed_kmesh: str = "6,6,6",
    koffset: str = "0,0,0",
    structure_type_used: str = "auto",
) -> EcutoffConvergenceOutput:
    """Combine parallel SCF metadata and recommend the first persistently converged energy cutoff."""
    
    if not (len(ecutwfcs) == len(ecutrhos) == len(results_metadata) == len(qe_input_files) == len(qe_output_files)):
        # The workflow builds these lists together: a mismatch is a wiring bug, not user input.
        raise ValueError(
            "ecutwfcs, ecutrhos, results_metadata, qe_input_files, and qe_output_files must have equal lengths."
        )

    points = []
    failed = []
    local_files = []

    for ecutwfc, ecutrho, metadata_file, qe_input_file, qe_output_file in zip(
        ecutwfcs, ecutrhos, results_metadata, qe_input_files, qe_output_files
    ):
        if ecutwfc <= 0 or ecutrho <= 0:
            raise_user_error(logger, "INVALID_CUTOFF_SCAN",
                             f"Cutoffs must be positive; got ecutwfc={ecutwfc:g} Ry, ecutrho={ecutrho:g} Ry.")

        metadata_path = _local_path(metadata_file)
        with open(metadata_path, encoding="utf-8") as stream:
            metadata = json.load(stream)

        energy = metadata.get("energy_eV")
        n_atoms = metadata.get("n_atoms")

        if metadata.get("success") is False or energy is None:
            failed.append({
                "ecutwfc": float(ecutwfc),
                "ecutrho": float(ecutrho),
                "error_code": metadata.get("error_code") or "NO_ENERGY",
                "error_message": metadata.get("error_message") or "The run reported no energy.",
            })
            local_files.append((ecutwfc, _local_path_if_any(qe_input_file),
                                _local_path_if_any(qe_output_file), metadata_path))
            continue

        if not isinstance(n_atoms, int) or n_atoms <= 0:
            # pw_qe writes n_atoms for every successful run: this is a wiring bug, not user input.
            raise ValueError(f"Metadata for cutoff {ecutwfc}Ry must contain a positive integer n_atoms.")

        local_files.append((ecutwfc, _local_path(qe_input_file), _local_path(qe_output_file), metadata_path))
        points.append({
            "ecutwfc": float(ecutwfc),
            "ecutrho": float(ecutrho),
            "energy_eV": float(energy),
            "energy_per_atom_eV": float(energy) / n_atoms,
        })

    # Run analysis
    analysis = _analyse_ecutoff_convergence(points, failed, conv_thr_meV_per_atom)
    work_dir = os.path.abspath("ecutoff_reduce_output")
    os.makedirs(work_dir, exist_ok=True)

    # Archive parallel inputs and outputs
    archive_dir = os.path.join(work_dir, "per_cutoff_outputs")
    os.makedirs(archive_dir, exist_ok=True)
    for ecutwfc, input_path, output_path, metadata_path in local_files:
        # The exact value (30.5 Ry -> ecut_30.5Ry), so close cutoffs never share a folder.
        cut_dir = os.path.join(archive_dir, f"ecut_{ecutwfc:g}Ry")
        os.makedirs(cut_dir, exist_ok=True)
        for source, name in ((input_path, "espresso.pwi"), (output_path, "espresso.pwo"),
                             (metadata_path, "results_metadata.json")):
            if source is not None and os.path.isfile(source):
                shutil.copy2(source, os.path.join(cut_dir, name))

    # Write out the convergence trajectory JSON
    data_path = os.path.join(work_dir, "ecutoff_convergence_data.json")
    with open(data_path, "w", encoding="utf-8") as stream:
        json.dump(
            {
                "points": analysis["points"],
                "failed_points": analysis["failed_points"],
                "structure_type_used": structure_type_used,
                "fixed_kmesh_used": {"kmesh": fixed_kmesh, "koffset": koffset},
                "dual": dual,
                "conv_thr_meV_per_atom": conv_thr_meV_per_atom
            }, 
            stream, 
            indent=2
        )

    # Write out the recommended cutoff JSON
    recommended = analysis["recommended"]
    recommended_payload = {
        "ecutwfc": recommended["ecutwfc"],
        "ecutrho": recommended["ecutrho"],
        "dual": dual,
        "fixed_kmesh_used": {"kmesh": fixed_kmesh, "koffset": koffset},
        "converged": analysis["converged"],
        "energy_per_atom_eV": recommended["energy_per_atom_eV"],
        "delta_meV_per_atom": recommended.get("delta_meV_per_atom"),
        "conv_thr_meV_per_atom": conv_thr_meV_per_atom,
        "failed_cutoffs": [point["ecutwfc"] for point in analysis["failed_points"]],
    }

    recommended_path = os.path.join(work_dir, "recommended_cutoffs.json")
    with open(recommended_path, "w", encoding="utf-8") as stream:
        json.dump(recommended_payload, stream, indent=2)

    analysed_points = analysis["points"]
    return EcutoffConvergenceOutput(
        ecutwfcs=[float(p["ecutwfc"]) for p in analysed_points],
        energies_per_atom_eV=[float(p["energy_per_atom_eV"]) for p in analysed_points],
        delta_meV_per_atom=[
            0.0 if p["delta_meV_per_atom"] is None else float(p["delta_meV_per_atom"])
            for p in analysed_points
        ],
        convergence_data=FlyteFile(data_path),
        recommended_cutoffs=FlyteFile(recommended_path),
        outputs_archive=FlyteDirectory(archive_dir),
    )
