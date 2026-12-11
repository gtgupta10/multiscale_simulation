"""Reference energies: the exact energy in the active space (CASCI), what VQE aims for, and the
exact lowest states of the qubit Hamiltonian, what run_vqd aims for."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np

from ..observables import PauliSum
from .active_space import ActiveSpace
from .scf import HartreeFock


def exact_active_space_energy(hf: HartreeFock, active: ActiveSpace) -> float:
    from pyscf import mcscf

    cas = mcscf.CASCI(hf.mf, active.n_orbitals, active.n_electrons)
    cas.ncore = active.n_core
    cas.verbose = 0
    energy = cas.kernel()[0]
    return float(energy)


# ---------------------------------------------------------------- excited states (run_vqd)
# Spin orbitals are interleaved (qubit 2p = alpha, 2p+1 = beta) and qubit 0 is the most
# significant bit of a basis-state index, as in observables.py and hamiltonian.py.


def sector_indices(n_qubits: int, n_electrons: int) -> np.ndarray:
    """Basis states with ``n_electrons`` electrons and S_z = 0 (as many alpha as beta), ascending."""
    if n_electrons % 2:
        raise ValueError("S_z = 0 needs an even number of electrons")
    keep = []
    for index in range(2 ** n_qubits):
        bits = [(index >> (n_qubits - 1 - q)) & 1 for q in range(n_qubits)]
        if sum(bits[0::2]) == n_electrons // 2 and sum(bits[1::2]) == n_electrons // 2:
            keep.append(index)
    return np.asarray(keep, dtype=np.int64)


def sector_block(operator: PauliSum, indices: np.ndarray) -> np.ndarray:
    """The operator restricted to the basis states ``indices`` (dense, len(indices) square).

    Built term by term on the sector only, never as a 2^n matrix: X flips a bit, Y flips it
    with phase +i (|0>) or -i (|1>), Z gives -1 on |1>. Contributions that leave the sector
    are dropped; for an operator that conserves the sector (H, S^2) they cancel anyway.
    """
    n = operator.n_qubits
    position = {int(index): k for k, index in enumerate(indices)}
    block = operator.constant * np.eye(len(indices), dtype=complex)
    for term, coeff in operator.terms.items():
        flip = 0
        for qubit, pauli in term:
            if pauli in ("X", "Y"):
                flip |= 1 << (n - 1 - qubit)
        for col, index in enumerate(indices):
            row = position.get(int(index) ^ flip)
            if row is None:
                continue
            phase = 1.0 + 0j
            for qubit, pauli in term:
                bit = (int(index) >> (n - 1 - qubit)) & 1
                if pauli == "Z":
                    phase *= -1.0 if bit else 1.0
                elif pauli == "Y":
                    phase *= -1j if bit else 1j
            block[row, col] += coeff * phase
    return block


def s_squared_operator(n_qubits: int) -> PauliSum:
    """Total spin S^2 of ``n_qubits`` interleaved spin orbitals, as a Pauli sum."""
    from openfermion import jordan_wigner
    from openfermion import s_squared_operator as fermion_s_squared

    return PauliSum.from_openfermion(jordan_wigner(fermion_s_squared(n_qubits // 2)), n_qubits)


@dataclass
class SectorStates:
    """The lowest eigenstates of a Hamiltonian in the N-electron, S_z = 0 sector."""

    indices: np.ndarray            # the sector's basis states (full-register indices)
    energies: List[float]          # Hartree, ascending
    s_squared: List[float]         # <S^2> of each state
    hamiltonian_block: np.ndarray  # H on the sector
    s_squared_block: np.ndarray    # S^2 on the sector

    @property
    def size(self) -> int:
        return len(self.indices)

    def project(self, state: np.ndarray) -> np.ndarray:
        """A full-register state's amplitudes on the sector."""
        return np.asarray(state, dtype=complex).reshape(-1)[self.indices]

    def s_squared_of(self, state: np.ndarray) -> float:
        amplitudes = self.project(state)
        norm = float(np.real(np.vdot(amplitudes, amplitudes)))
        return float(np.real(np.vdot(amplitudes, self.s_squared_block @ amplitudes))) / max(norm, 1e-300)


def exact_sector_states(hamiltonian: PauliSum, n_electrons: int, n_states: int) -> SectorStates:
    """The ``n_states`` lowest states of ``hamiltonian`` with ``n_electrons`` and S_z = 0.

    The reference for run_vqd: the same qubit Hamiltonian, diagonalised exactly in the sector
    the UCCSD circuit stays in. Singlets and the M_s = 0 part of triplets both appear, as in
    PySCF's CASCI with ``nroots``.
    """
    indices = sector_indices(hamiltonian.n_qubits, n_electrons)
    h_block = sector_block(hamiltonian, indices)
    s2_block = sector_block(s_squared_operator(hamiltonian.n_qubits), indices)
    values, vectors = np.linalg.eigh(h_block)
    count = min(int(n_states), len(indices))
    s_squared = [float(np.real(np.vdot(vectors[:, k], s2_block @ vectors[:, k]))) for k in range(count)]
    return SectorStates(indices=indices, energies=[float(v) for v in values[:count]], s_squared=s_squared,
                        hamiltonian_block=h_block, s_squared_block=s2_block)
