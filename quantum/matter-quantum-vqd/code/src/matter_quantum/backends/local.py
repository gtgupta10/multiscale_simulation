"""Local simulator: PennyLane-Lightning statevector in the task pod (exact, no shots).

Gradients use the adjoint method: one gradient costs about one energy evaluation
(acceptance test, design 5.1). More CPU threads do not speed it up below 20 qubits.
"""

from __future__ import annotations

import time
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from .. import errors, settings
from ..circuits.circuit import Circuit, Param
from ..observables import PauliSum
from .base import MODE_SIMULATOR, Backend, Estimate


class LocalBackend(Backend):
    mode = MODE_SIMULATOR
    exact = True
    optimizers = settings.LOCAL_OPTIMIZERS
    default_optimizer = settings.DEFAULT_LOCAL_OPTIMIZER

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._qnodes: Dict[Tuple[int, int], object] = {}
        self.last_evaluation_seconds = 0.0

    def check_problem(self, problem) -> None:
        if problem.n_qubits > settings.LOCAL_MAX_QUBITS:
            raise errors.MatterQuantumError(
                errors.TOO_MANY_QUBITS,
                f"{problem.n_qubits} qubits; the local simulator takes up to {settings.LOCAL_MAX_QUBITS}.")
        self.note_qubits(problem.n_qubits)

    def _qnode(self, circuit: Circuit, hamiltonian: PauliSum):
        key = (id(circuit), id(hamiltonian))
        if key not in self._qnodes:
            self._qnodes[key] = _build_qnode(circuit, hamiltonian)
        return self._qnodes[key]

    def energy(self, circuit, hamiltonian, theta) -> Estimate:
        self.check_time(self.last_evaluation_seconds)
        from pennylane import numpy as pnp

        started = time.perf_counter()
        value = float(self._qnode(circuit, hamiltonian)(pnp.array(np.asarray(theta, float), requires_grad=False)))
        self.last_evaluation_seconds = time.perf_counter() - started
        return Estimate(value)

    def energy_and_gradient(self, circuit, hamiltonian, theta) -> Tuple[Estimate, np.ndarray]:
        self.check_time(2.0 * self.last_evaluation_seconds)
        import pennylane as qml
        from pennylane import numpy as pnp

        qnode = self._qnode(circuit, hamiltonian)
        started = time.perf_counter()
        x = pnp.array(np.asarray(theta, float), requires_grad=True)
        value = float(qnode(x))
        gradient = np.asarray(qml.grad(qnode)(x), dtype=float).reshape(-1)
        self.last_evaluation_seconds = (time.perf_counter() - started) / 2.0
        return Estimate(value), gradient

    def state(self, circuit: Circuit, theta: Sequence[float]) -> np.ndarray:
        """The statevector (qubit 0 most significant); for checks and tests."""
        import pennylane as qml

        dev = qml.device("lightning.qubit", wires=circuit.n_qubits)

        @qml.qnode(dev)
        def run():
            _apply(circuit, np.asarray(theta, float))
            return qml.state()

        return np.asarray(run())

    def vqd_cost(self, n_qubits: int, n_electrons: int, rotations: Sequence, theta: Sequence[float],
                 hamiltonian: PauliSum, states: Sequence[np.ndarray], weight: float,
                 gradient: bool = False) -> Tuple[float, float, Optional[np.ndarray]]:
        """run_vqd's cost: (<H>, ``weight * sum_j |<states[j]|psi>|^2``, gradient of their sum or None).

        ``psi`` is Hartree-Fock followed by ``rotations`` (``circuits.ansatz.PauliRotation``, the
        same circuit as the gates), from the NumPy adjoint simulator in ``statevector.py``:
        Lightning cannot differentiate an overlap, and its gradient of a many-term Hamiltonian
        is too slow for VQD's many steps.
        """
        self.check_time((2.0 if gradient else 1.0) * self.last_evaluation_seconds)
        from .statevector import vqd_cost

        started = time.perf_counter()
        out = vqd_cost(n_qubits, n_electrons, rotations, theta, hamiltonian, states, weight, gradient=gradient)
        self.last_evaluation_seconds = (time.perf_counter() - started) / (2.0 if gradient else 1.0)
        return out


def _apply(circuit: Circuit, theta) -> None:
    import pennylane as qml

    for gate in circuit.gates:
        angle = gate.angle
        if isinstance(angle, Param):
            angle = angle.scale * theta[angle.index]
        w = gate.wires
        if gate.name == "x":
            qml.PauliX(w[0])
        elif gate.name == "h":
            qml.Hadamard(w[0])
        elif gate.name == "s":
            qml.S(w[0])
        elif gate.name == "sdg":
            qml.adjoint(qml.S)(w[0])
        elif gate.name == "cx":
            qml.CNOT(list(w))
        elif gate.name == "rz":
            qml.RZ(angle, w[0])
        elif gate.name == "ry":
            qml.RY(angle, w[0])
        else:  # pragma: no cover - Circuit.add refuses unknown gates
            raise ValueError(gate.name)


def _pennylane_hamiltonian(hamiltonian: PauliSum):
    import pennylane as qml

    paulis = {"X": qml.PauliX, "Y": qml.PauliY, "Z": qml.PauliZ}
    coeffs, ops = [hamiltonian.constant], [qml.Identity(0)]
    for term, coeff in hamiltonian.terms.items():
        coeffs.append(coeff)
        ops.append(qml.prod(*[paulis[p](q) for q, p in term]) if len(term) > 1 else paulis[term[0][1]](term[0][0]))
    return qml.Hamiltonian(coeffs, ops)


def _build_qnode(circuit: Circuit, hamiltonian: PauliSum):
    import pennylane as qml

    dev = qml.device("lightning.qubit", wires=circuit.n_qubits)
    observable = _pennylane_hamiltonian(hamiltonian)

    @qml.qnode(dev, diff_method="adjoint")
    def energy(theta):
        _apply(circuit, theta)
        return qml.expval(observable)

    return energy
