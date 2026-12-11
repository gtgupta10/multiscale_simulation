"""Converged Quantum ESPRESSO settings from the convergence reducers' recommendations.

A REDUCER task (common/dev/guides/workflow_rules.md §2.9), approved as an
adapter for the eosfit_dft workflow on 2026-10-27. ecutoff_reduce and
kpointconv_reduce write their recommendation as a JSON file; the next QE steps take
the cutoff inside QE_SYSTEM_Parameters and the mesh as QEKpoints. A workflow cannot
open a file or build a dataclass from results, so this task does it, once per
convergence stage:

* cutoff only (after the cutoff scan): the user's SYSTEM settings with the converged
  ecutwfc / ecutrho, for the k-point scan;
* cutoff + k-points (after the k-point scan): the same plus the converged mesh, for
  the relaxation and the E-V curve.

A scan that did not converge stops the run (the reducers themselves fall back to the
last point; the workflow's users asked for a stop instead).

# Registration: registered together with the workflow that calls it
# (common/dev/build_workflow.sh), or alone:
#   common/dev/register.sh tasks/reducers/qeconvsettings_reduce/matterv1_qeconvsettings_reduce.py
"""

import dataclasses
import json
import logging
import math
from typing import NamedTuple, Optional

from flytekit import Resources, task
from flytekit.types.file import FlyteFile

from utils.qe_pw_input_classes import QEKpoints, QE_SYSTEM_Parameters
from utils.task_errors import raise_user_error

logger = logging.getLogger(__name__)

# The QE image the E-V curve task already runs, so nothing new is pulled; the task
# itself is pure Python.
TASK_IMAGE = "REGISTRY/matter-flyte-tasks/reducer_cpu:v1"


class QEConvergedSettings(NamedTuple):
    system_params: QE_SYSTEM_Parameters  # user's SYSTEM settings with the converged cutoffs
    qe_kpoints: Optional[QEKpoints]      # converged mesh; None when no k-point recommendation is given
    ecutwfc_Ry: float                    # converged wavefunction cutoff (Ry)
    ecutrho_Ry: float                    # converged charge-density cutoff (Ry)
    kmesh: Optional[str]                 # converged mesh as "kx x ky x kz"; None without k-points


def _read(file: FlyteFile, what: str) -> dict:
    try:
        with open(file.download(), encoding="utf-8") as stream:
            data = json.load(stream)
    except (OSError, ValueError) as exc:
        raise_user_error(logger, "INVALID_RECOMMENDATION", f"The {what} recommendation could not be read ({type(exc).__name__}).")
    if not isinstance(data, dict):
        raise_user_error(logger, "INVALID_RECOMMENDATION", f"The {what} recommendation is not a JSON object.")
    return data


def _positive_number(data: dict, key: str, what: str) -> float:
    value = data.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise_user_error(logger, "INVALID_RECOMMENDATION", f"The {what} recommendation has no positive {key}.")
    return float(value)


def _positive_int(data: dict, key: str) -> int:
    value = data.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise_user_error(logger, "INVALID_RECOMMENDATION", f"The k-point recommendation has no whole {key} of at least 1.")
    return value


@task(
    container_image=TASK_IMAGE,
    requests=Resources(cpu="1", mem="1Gi"),
    limits=Resources(cpu="1", mem="1Gi"),
)
def qeconvsettings_reduce(
    system_params: QE_SYSTEM_Parameters,
    recommended_cutoffs: FlyteFile,
    recommended_kpoints: Optional[FlyteFile] = None,
    koffset: str = "0,0,0",
) -> QEConvergedSettings:
    """Apply the converged cutoff (and k-mesh) to the user's QE settings.

    Args:
        system_params: SYSTEM settings used in the convergence scans; every field but
            ecutwfc / ecutrho is kept.
        recommended_cutoffs: ecutoff_reduce's recommended_cutoffs JSON
            (ecutwfc, ecutrho in Ry, converged).
        recommended_kpoints: kpointconv_reduce's recommended_kpoints JSON (kx, ky, kz,
            converged); None after the cutoff scan, before the k-point scan.
        koffset: Monkhorst-Pack offset "ox,oy,oz" for the returned mesh.

    Returns:
        QEConvergedSettings: the updated SYSTEM settings, the mesh (or None), and the
        converged values as plain numbers for display.
    """
    cutoffs = _read(recommended_cutoffs, "cutoff")
    if cutoffs.get("converged") is not True:
        threshold = cutoffs.get("conv_thr_meV_per_atom")
        raise_user_error(
            logger, "CUTOFF_NOT_CONVERGED",
            f"The energy did not converge within {threshold} meV/atom over the cutoff scan. "
            "Extend the scan to higher cutoffs or loosen the threshold.")
    ecutwfc = _positive_number(cutoffs, "ecutwfc", "cutoff")
    ecutrho = _positive_number(cutoffs, "ecutrho", "cutoff")
    system = dataclasses.replace(system_params, ecutwfc=ecutwfc, ecutrho=ecutrho)
    logger.info("Converged cutoffs: ecutwfc=%s Ry, ecutrho=%s Ry.", ecutwfc, ecutrho)

    if recommended_kpoints is None:
        return QEConvergedSettings(system_params=system, qe_kpoints=None,
                                   ecutwfc_Ry=ecutwfc, ecutrho_Ry=ecutrho, kmesh=None)

    kpoints = _read(recommended_kpoints, "k-point")
    if kpoints.get("converged") is not True:
        threshold = kpoints.get("conv_thr_meV_per_atom")
        raise_user_error(
            logger, "KPOINTS_NOT_CONVERGED",
            f"The energy did not converge within {threshold} meV/atom over the k-point scan. "
            "Extend the scan to denser meshes or loosen the threshold.")
    kx, ky, kz = (_positive_int(kpoints, key) for key in ("kx", "ky", "kz"))
    logger.info("Converged k-mesh: %dx%dx%d (offset %s).", kx, ky, kz, koffset)
    return QEConvergedSettings(
        system_params=system,
        qe_kpoints=QEKpoints(auto_detect=False, kx=kx, ky=ky, kz=kz, koffset=koffset),
        ecutwfc_Ry=ecutwfc, ecutrho_Ry=ecutrho, kmesh=f"{kx}x{ky}x{kz}",
    )
