"""A small NumPy statevector simulator for Pauli-rotation circuits, with adjoint gradients.

Used by the local backend for run_vqd's cost, ``<H> + weight * sum_j |<phi_j|psi(theta)>|^2``,
and its gradient. Lightning cannot differentiate an overlap with a given state, and its
adjoint gradient of a Hamiltonian with hundreds of Pauli terms (LiH: about 0.6 s) is fine
for VQE's few dozen steps but too slow for VQD's many. Here the circuit is Hartree-Fock
followed by Pauli rotations exp(-i phi/2 P), exactly what ``circuits.ansatz`` turns into
gates; each rotation is one vectorised step, H is applied one group of terms (same flipped
qubits) at a time, and the adjoint method needs one forward and one backward pass.

Qubit 0 is the most significant bit, as everywhere in matter-quantum.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..circuits.ansatz import PauliRotation
from ..observables import PauliSum

Term = Tuple[Tuple[int, str], ...]


def _flip_mask(n_qubits: int, term: Term) -> int:
    flip = 0
    for qubit, pauli in term:
        if pauli in ("X", "Y"):
            flip |= 1 << (n_qubits - 1 - qubit)
    return flip


def _phase(n_qubits: int, term: Term, source: np.ndarray) -> np.ndarray:
    """phase[y] with (P psi)[y] = phase[y] * psi[source[y]]: P|x> = phase(x)|x ^ flip>, x = source[y]."""
    phase = np.ones(len(source), dtype=complex)
    for qubit, pauli in term:
        bit = (source >> (n_qubits - 1 - qubit)) & 1
        if pauli == "Z":
            phase *= np.where(bit, -1.0, 1.0)
        elif pauli == "Y":
            phase *= np.where(bit, -1j, 1j)
    return phase


@lru_cache(maxsize=4096)
def _pauli_action(n_qubits: int, term: Term) -> Tuple[np.ndarray, np.ndarray]:
    source = np.arange(2 ** n_qubits) ^ _flip_mask(n_qubits, term)
    phase = _phase(n_qubits, term, source)
    source.flags.writeable = False
    phase.flags.writeable = False
    return source, phase


def _times_pauli(psi: np.ndarray, n_qubits: int, term: Term) -> np.ndarray:
    source, phase = _pauli_action(n_qubits, term)
    return phase * psi[source]


class _Hamiltonian:
    """H psi as constant * psi + sum over flip masks of (summed phases) * psi[source]."""

    def __init__(self, hamiltonian: PauliSum) -> None:
        n = hamiltonian.n_qubits
        index = np.arange(2 ** n)
        groups: Dict[int, np.ndarray] = {}
        for term, coeff in hamiltonian.terms.items():
            flip = _flip_mask(n, term)
            source = index ^ flip
            groups[flip] = groups.get(flip, 0.0) + coeff * _phase(n, term, source)
        self.constant = hamiltonian.constant
        self.groups: List[Tuple[np.ndarray, np.ndarray]] = [(index ^ flip, phase) for flip, phase in groups.items()]

    def apply(self, psi: np.ndarray) -> np.ndarray:
        out = self.constant * psi
        for source, phase in self.groups:
            out += phase * psi[source]
        return out


_HAMILTONIANS: Dict[int, Tuple[PauliSum, _Hamiltonian]] = {}


def _prepared(hamiltonian: PauliSum) -> _Hamiltonian:
    key = id(hamiltonian)
    cached = _HAMILTONIANS.get(key)
    if cached is None or cached[0] is not hamiltonian:
        if len(_HAMILTONIANS) > 16:
            _HAMILTONIANS.clear()
        cached = (hamiltonian, _Hamiltonian(hamiltonian))
        _HAMILTONIANS[key] = cached
    return cached[1]


def _rotate(psi: np.ndarray, n_qubits: int, rotation: PauliRotation, angle: float,
            inverse: bool = False) -> np.ndarray:
    """exp(-i angle/2 P) psi, or its inverse."""
    c, s = np.cos(angle / 2.0), np.sin(angle / 2.0)
    if inverse:
        s = -s
    return c * psi - 1j * s * _times_pauli(psi, n_qubits, rotation.term)


def _angles(rotations: Sequence[PauliRotation], theta: Sequence[float]) -> np.ndarray:
    theta = np.asarray(theta, float)
    return np.array([r.scale * theta[r.index] for r in rotations])


def run(n_qubits: int, n_electrons: int, rotations: Sequence[PauliRotation], theta: Sequence[float]) -> np.ndarray:
    """The statevector: Hartree-Fock (qubits 0 .. n_electrons-1 set), then every rotation in order."""
    psi = np.zeros(2 ** n_qubits, dtype=complex)
    psi[sum(1 << (n_qubits - 1 - q) for q in range(n_electrons))] = 1.0
    for rotation, angle in zip(rotations, _angles(rotations, theta), strict=True):
        psi = _rotate(psi, n_qubits, rotation, angle)
    return psi


def _adjoint_gradient(n_qubits: int, rotations: Sequence[PauliRotation], theta: Sequence[float], psi: np.ndarray,
                      o_psi: np.ndarray) -> np.ndarray:
    """d<psi|O|psi>/dtheta, given psi and O psi (O Hermitian).

    Going back through the rotations, with lambda = R_{k+1}^+ ... R_N^+ O psi and psi_k the
    state after rotation k, rotation k (angle scale * theta_i, dR/dangle = -i/2 P R) adds
    2 Re <lambda| -i/2 P psi_k> * scale = scale * Im <lambda|P psi_k> to the derivative.
    """
    grad = np.zeros(len(theta))
    angles = _angles(rotations, theta)
    lam = o_psi
    for k in range(len(rotations) - 1, -1, -1):
        rotation = rotations[k]
        p_psi = _times_pauli(psi, n_qubits, rotation.term)
        grad[rotation.index] += rotation.scale * float(np.imag(np.vdot(lam, p_psi)))
        psi = _rotate(psi, n_qubits, rotation, angles[k], inverse=True)
        lam = _rotate(lam, n_qubits, rotation, angles[k], inverse=True)
    return grad


def vqd_cost(n_qubits: int, n_electrons: int, rotations: Sequence[PauliRotation], theta: Sequence[float],
             hamiltonian: PauliSum, states: Sequence[np.ndarray], weight: float,
             gradient: bool = False) -> Tuple[float, float, Optional[np.ndarray]]:
    """(<H>, weight * sum_j |<states[j]|psi>|^2, gradient of their sum or None)."""
    psi = run(n_qubits, n_electrons, rotations, theta)
    h_psi = _prepared(hamiltonian).apply(psi)
    energy = float(np.real(np.vdot(psi, h_psi)))
    targets = [np.asarray(s, dtype=complex).reshape(-1) for s in states]
    amplitudes = [np.vdot(phi, psi) for phi in targets]
    penalty = float(weight * sum(abs(a) ** 2 for a in amplitudes))
    if not gradient:
        return energy, penalty, None
    o_psi = h_psi
    for a, phi in zip(amplitudes, targets, strict=True):
        o_psi = o_psi + weight * a * phi
    return energy, penalty, _adjoint_gradient(n_qubits, rotations, theta, psi, o_psi)

