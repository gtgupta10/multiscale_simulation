"""matter-quantum: quantum circuits and quantum chemistry for Matter tasks.

Tasks import only from this module. Two levels:

* run circuits anywhere: ``get_backend``, ``Circuit``, ``PauliSum``, ``Backend.expectation``;
* chemistry: ``build_problem``, ``run_vqe``, ``run_pes``, ``run_vqd`` (excited states).

Nothing heavy runs at import time: PySCF, OpenFermion, PennyLane, SciPy and matplotlib are
imported when first used.
"""

from __future__ import annotations

__version__ = "0.3.0"

from . import errors, settings
from .algorithms.pes import PESResult, ScanPoint, run_pes, scan_distances
from .algorithms.vqd import VQDResult, VQDState, run_vqd
from .algorithms.vqe import VQEResult, energy_evaluation_budget, run_vqe
from .backends import BACKENDS, LOCAL, QOS_NOISY_SIMULATOR, QOS_QPU, Backend, Estimate, get_backend
from .billing import FILE_NAME as BILLING_FILE_NAME
from .billing import Billing
from .chemistry.molecules import BUILTIN_MOLECULES, Molecule, builtin_molecule
from .circuits.circuit import Circuit, Param
from .circuits.qasm import to_qasm
from .clock import Clock
from .errors import MatterQuantumError, StopRun
from .observables import PauliSum
from .problems import ANSATZ_H2, ANSATZ_UCCSD, Problem, build_problem


def public_qpus() -> list:
    """The QPU names users can choose (the forms list the same names)."""
    return list(settings.OFFERED_QPUS)


def qpu_status(qpu: str, client=None) -> dict:
    """What may be shown to users about a QPU before a run (no internal names)."""
    from .qos.client import QosClient
    from .qos.device import qpu_status as _status

    return _status(client or QosClient(), qpu).public()


__all__ = [
    "__version__", "errors", "settings",
    "BACKENDS", "LOCAL", "QOS_NOISY_SIMULATOR", "QOS_QPU", "Backend", "Estimate", "get_backend",
    "Billing", "BILLING_FILE_NAME", "Clock",
    "Molecule", "BUILTIN_MOLECULES", "builtin_molecule",
    "Circuit", "Param", "to_qasm", "PauliSum",
    "Problem", "build_problem", "ANSATZ_H2", "ANSATZ_UCCSD",
    "VQEResult", "run_vqe", "energy_evaluation_budget", "VQDResult", "VQDState", "run_vqd",
    "PESResult", "ScanPoint", "run_pes", "scan_distances",
    "MatterQuantumError", "StopRun", "public_qpus", "qpu_status",
]
