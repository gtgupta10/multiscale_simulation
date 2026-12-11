"""Pure-Python reducer for the parallel k-point convergence dynamic workflow.

A mesh whose pw_qe run failed (its metadata says success: false, or it has no energy) is not
used: it is listed under failed_points in the convergence JSON and in the recommended
k-points JSON, and its files are still archived. A mesh is recommended only if it and every
denser mesh succeeded; if the densest meshes failed, or all of them did, the run fails with
KPOINT_SCAN_FAILED, naming the failed meshes.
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


class KPointConvergenceOutput(NamedTuple):
    k_meshes: List[str]
    energies_per_atom_eV: List[float]
    delta_meV_per_atom: List[float]
    convergence_data: FlyteFile
    recommended_kpoints: FlyteFile
    outputs_archive: FlyteDirectory


def _mesh_list(points: List[dict], limit: int = 10) -> str:
    names = [f"{p['kx']}x{p['ky']}x{p['kz']}" for p in sorted(points, key=lambda p: p["n_kpts_mesh"])]
    more = f" and {len(names) - limit} more" if len(names) > limit else ""
    return ", ".join(names[:limit]) + more


def _analyse_convergence(points: List[dict], failed: List[dict], threshold: float) -> dict:
    """Recommend the first mesh after which every change stays below the threshold.

    Only meshes denser than the densest failed one can be recommended, so a failed run never
    sits inside the converged range.
    """
    points = sorted(points, key=lambda point: point["n_kpts_mesh"])
    failed = sorted(failed, key=lambda point: point["n_kpts_mesh"])
    if not points and not failed:
        # The workflow never sends an empty scan: a wiring bug, not user input.
        raise ValueError("At least one k-point result is required.")
    if not points:
        raise_user_error(logger, "KPOINT_SCAN_FAILED",
                         f"Every mesh of the scan failed ({_mesh_list(failed)}), so no convergence can "
                         "be judged. Check the runs in the archive.")
    densest_failed = failed[-1]["n_kpts_mesh"] if failed else None
    if densest_failed is not None and densest_failed >= points[-1]["n_kpts_mesh"]:
        raise_user_error(logger, "KPOINT_SCAN_FAILED",
                         f"The densest meshes of the scan failed ({_mesh_list(failed)}), so convergence "
                         "cannot be judged at the top of the scan. Check those runs, or end the scan below them.")

    points[0]["delta_meV_per_atom"] = None
    for index in range(1, len(points)):
        points[index]["delta_meV_per_atom"] = abs(
            points[index]["energy_per_atom_eV"] - points[index - 1]["energy_per_atom_eV"]
        ) * 1000.0

    # The first successful mesh denser than every failed one; deltas from there on compare
    # neighbours that both succeeded.
    start = 0 if densest_failed is None else next(
        index for index, point in enumerate(points) if point["n_kpts_mesh"] > densest_failed)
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


# Plotly-based HTML generation is intentionally disabled. The reducer now
# returns numeric series that the platform renders with its `custom_plot`
# output widget, so the reducer image does not need Plotly.
#
# def _write_plot(analysis: dict, destination: str) -> None:
#     from plotly.subplots import make_subplots
#     import plotly.graph_objects as go
#
#     points = analysis["points"]
#     recommended = analysis["recommended"]
#     labels = [f"{p['kx']}×{p['ky']}×{p['kz']}" for p in points]
#     figure = make_subplots(
#         rows=1,
#         cols=2,
#         subplot_titles=("Energy per atom", "Successive energy change"),
#     )
#     figure.add_trace(
#         go.Scatter(
#             x=labels,
#             y=[p["energy_per_atom_eV"] for p in points],
#             mode="lines+markers",
#         ),
#         row=1,
#         col=1,
#     )
#     figure.add_trace(
#         go.Scatter(
#             x=labels[1:],
#             y=[p["delta_meV_per_atom"] for p in points[1:]],
#             mode="lines+markers",
#         ),
#         row=1,
#         col=2,
#     )
#     figure.add_hline(
#         y=analysis["conv_thr_meV_per_atom"],
#         line_dash="dash",
#         line_color="orange",
#         row=1,
#         col=2,
#     )
#     figure.update_layout(
#         title=(
#             "K-point convergence; recommended "
#             f"{recommended['kx']}×{recommended['ky']}×{recommended['kz']}"
#         ),
#         template="plotly_white",
#     )
#     figure.write_html(destination, include_plotlyjs="cdn", full_html=True)


@task(
    container_image="REGISTRY/matter-flyte-tasks/reducer_cpu:v1",
    requests=Resources(cpu="1", mem="1Gi", gpu="0"),
    limits=Resources(cpu="1", mem="1Gi", gpu="0"),
)
def kpointconv_reduce(
    meshes: List[str],
    results_metadata: List[FlyteFile],
    qe_input_files: List[FlyteFile],
    qe_output_files: List[FlyteFile],
    conv_thr_meV_per_atom: float = 1.0,
    koffset: str = "0,0,0",
    structure_type_used: str = "bulk",
) -> KPointConvergenceOutput:
    """Combine parallel SCF metadata and recommend the first persistently converged mesh."""
    if not (len(meshes) == len(results_metadata) == len(qe_input_files) == len(qe_output_files)):
        # The workflow builds these lists together: a mismatch is a wiring bug, not user input.
        raise ValueError(
            "meshes, results_metadata, qe_input_files, and qe_output_files must have equal lengths."
        )

    points = []
    failed = []
    local_files = []
    for mesh, metadata_file, qe_input_file, qe_output_file in zip(
        meshes, results_metadata, qe_input_files, qe_output_files
    ):
        try:
            parts = [int(value.strip()) for value in mesh.split(",")]
        except ValueError:
            parts = []
        if len(parts) != 3 or any(value <= 0 for value in parts):
            raise_user_error(logger, "INVALID_KPOINT_SCAN",
                             f"Invalid k-point mesh {mesh!r}; expected 'kx,ky,kz' with positive integers.")
        kx, ky, kz = parts
        metadata_path = _local_path(metadata_file)
        with open(metadata_path, encoding="utf-8") as stream:
            metadata = json.load(stream)
        energy = metadata.get("energy_eV")
        n_atoms = metadata.get("n_atoms")
        if metadata.get("success") is False or energy is None:
            failed.append({
                "kx": kx, "ky": ky, "kz": kz,
                "n_kpts_mesh": kx * ky * kz,
                "error_code": metadata.get("error_code") or "NO_ENERGY",
                "error_message": metadata.get("error_message") or "The run reported no energy.",
            })
            local_files.append((mesh, _local_path_if_any(qe_input_file),
                                _local_path_if_any(qe_output_file), metadata_path))
            continue
        if not isinstance(n_atoms, int) or n_atoms <= 0:
            # pw_qe writes n_atoms for every successful run: this is a wiring bug, not user input.
            raise ValueError(f"Metadata for mesh {mesh} must contain a positive integer n_atoms.")
        local_files.append((mesh, _local_path(qe_input_file), _local_path(qe_output_file), metadata_path))
        points.append({
            "kx": kx, "ky": ky, "kz": kz,
            "n_kpts_mesh": kx * ky * kz,
            "energy_eV": float(energy),
            "energy_per_atom_eV": float(energy) / n_atoms,
        })

    analysis = _analyse_convergence(points, failed, conv_thr_meV_per_atom)
    work_dir = os.path.abspath("kpointconv_reduce_output")
    os.makedirs(work_dir, exist_ok=True)

    archive_dir = os.path.join(work_dir, "per_mesh_outputs")
    os.makedirs(archive_dir, exist_ok=True)
    for mesh, input_path, output_path, metadata_path in local_files:
        mesh_dir = os.path.join(archive_dir, f"kmesh_{mesh.replace(',', 'x')}")
        os.makedirs(mesh_dir, exist_ok=True)
        for source, name in ((input_path, "espresso.pwi"), (output_path, "espresso.pwo"),
                             (metadata_path, "results_metadata.json")):
            if source is not None and os.path.isfile(source):
                shutil.copy2(source, os.path.join(mesh_dir, name))

    data_path = os.path.join(work_dir, "kpoint_convergence.json")
    with open(data_path, "w", encoding="utf-8") as stream:
        json.dump(analysis, stream, indent=2)

    recommended = analysis["recommended"]
    recommended_payload = {
        "auto_detect": False,
        "kx": recommended["kx"], "ky": recommended["ky"], "kz": recommended["kz"],
        "koffset": koffset,
        "converged": analysis["converged"],
        "structure_type_used": structure_type_used,
        "conv_thr_meV_per_atom": conv_thr_meV_per_atom,
        "failed_meshes": [f"{p['kx']},{p['ky']},{p['kz']}" for p in analysis["failed_points"]],
    }
    recommended_path = os.path.join(work_dir, "recommended_kpoints.json")
    with open(recommended_path, "w", encoding="utf-8") as stream:
        json.dump(recommended_payload, stream, indent=2)

    analysed_points = analysis["points"]
    return KPointConvergenceOutput(
        k_meshes=[f"{p['kx']}×{p['ky']}×{p['kz']}" for p in analysed_points],
        energies_per_atom_eV=[float(p["energy_per_atom_eV"]) for p in analysed_points],
        delta_meV_per_atom=[
            0.0 if p["delta_meV_per_atom"] is None else float(p["delta_meV_per_atom"])
            for p in analysed_points
        ],
        convergence_data=FlyteFile(data_path),
        recommended_kpoints=FlyteFile(recommended_path),
        outputs_archive=FlyteDirectory(archive_dir),
    )
