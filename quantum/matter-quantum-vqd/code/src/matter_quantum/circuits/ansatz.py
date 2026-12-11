"""Ansatz circuits, always starting from Hartree-Fock (all angles 0 gives Hartree-Fock).

* ``uccsd``: unitary coupled cluster, singles and doubles, one Trotter step, one parameter per
  excitation, written as Pauli rotations (the construction the quantum task has used since its
  QpiAI SDK version; checked against an independent OpenFermion build to 1e-10 Ha).
* ``uccsd_with_spin_exchange``: ``uccsd`` followed by one spin-exchange rotation per pair of
  spatial orbitals (|p up, q down> <-> |q up, p down>). UCCSD's alpha and beta singles are
  independent rotations, so from Hartree-Fock it cannot make an open-shell singlet or the
  M_s = 0 triplet, only their 50/50 mixture; the exchange rotations can. Used by run_vqd.
* ``two_state``: ``cos(t)|a> + sin(t)|b>`` for two basis states a and b, with as many
  two-qubit gates as a and b differ in qubits, minus one. For H2 it is UCCSD exactly (H2's
  singles vanish by symmetry and its double excitation only mixes the two states).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

from .circuit import Circuit, Param


def uccsd_excitations(n_qubits: int, n_electrons: int) -> List[Tuple[int, ...]]:
    """Spin-conserving singles, then doubles (interleaved spin orbitals)."""
    occupied, virtual = range(n_electrons), range(n_electrons, n_qubits)
    singles = [(i, a) for i in occupied for a in virtual if i % 2 == a % 2]
    doubles = [(i, j, a, b)
               for i in occupied for j in occupied if j > i
               for a in virtual for b in virtual if b > a
               if (i % 2 == a % 2 and j % 2 == b % 2) or (i % 2 == b % 2 and j % 2 == a % 2)]
    return singles + doubles


def spin_exchange_excitations(n_qubits: int) -> List[Tuple[int, ...]]:
    """One per pair of spatial orbitals p < q: p alpha and q beta move to q alpha and p beta.

    Written as (i, j, a, b) for ``_generator``: a+_a a+_b a_j a_i with i = p alpha,
    j = q beta, a = q alpha, b = p beta. Keeps the electron number and S_z.
    """
    n_orbitals = n_qubits // 2
    return [(2 * p, 2 * q + 1, 2 * q, 2 * p + 1) for p in range(n_orbitals) for q in range(p + 1, n_orbitals)]


def _generator(excitation):
    from openfermion import FermionOperator

    if len(excitation) == 2:
        i, a = excitation
        return FermionOperator(((a, 1), (i, 0))) - FermionOperator(((i, 1), (a, 0)))
    i, j, a, b = excitation
    return (FermionOperator(((a, 1), (b, 1), (j, 0), (i, 0)))
            - FermionOperator(((i, 1), (j, 1), (b, 0), (a, 0))))


def uccsd(n_qubits: int, n_electrons: int) -> Circuit:
    """exp(theta_k (T_k - T_k^+)) for every excitation k, as Pauli rotations.

    The Jordan-Wigner terms i*c*P of one excitation commute, so each is a rotation
    exp(-i phi/2 P) with phi = -2 c theta_k: basis change into P's eigenbasis, a CNOT ladder,
    rz(phi) on the last qubit, the ladder and basis change undone.
    """
    return _excitation_circuit(n_qubits, n_electrons, uccsd_excitations(n_qubits, n_electrons))


def uccsd_with_spin_exchange(n_qubits: int, n_electrons: int) -> Circuit:
    """``uccsd``, then the spin-exchange rotations (parameters after UCCSD's, same order)."""
    excitations = uccsd_excitations(n_qubits, n_electrons) + spin_exchange_excitations(n_qubits)
    return _excitation_circuit(n_qubits, n_electrons, excitations)


@dataclass(frozen=True)
class PauliRotation:
    """exp(-i phi/2 P) with phi = scale * theta[index]; ``term`` is P as ((qubit, "X"|"Y"|"Z"), ...)."""

    term: Tuple[Tuple[int, str], ...]
    index: int
    scale: float


def excitation_rotations(excitations: Sequence[Tuple[int, ...]]) -> List[PauliRotation]:
    """The Pauli rotations of exp(theta_k (T_k - T_k^+)) for every excitation, in circuit order."""
    from openfermion import jordan_wigner

    rotations = []
    for index, excitation in enumerate(excitations):
        for term, coeff in sorted(jordan_wigner(_generator(excitation)).terms.items()):
            if term and abs(coeff) > 1e-12:
                rotations.append(PauliRotation(tuple(term), index, -2.0 * float(complex(coeff).imag)))
    return rotations


def vqd_rotations(n_qubits: int, n_electrons: int) -> List[PauliRotation]:
    """``uccsd_with_spin_exchange`` as Pauli rotations (after Hartree-Fock), for run_vqd's penalty."""
    return excitation_rotations(uccsd_excitations(n_qubits, n_electrons) + spin_exchange_excitations(n_qubits))


def _excitation_circuit(n_qubits: int, n_electrons: int, excitations: Sequence[Tuple[int, ...]]) -> Circuit:
    """Hartree-Fock, then exp(theta_k (T_k - T_k^+)) for every excitation, in order."""
    circuit = Circuit(n_qubits, n_params=len(excitations))
    for q in range(n_electrons):
        circuit.add("x", q)
    for rotation in excitation_rotations(excitations):
        _pauli_rotation(circuit, rotation.term, Param(rotation.index, rotation.scale))
    return circuit


def _pauli_rotation(circuit: Circuit, term, angle: Param) -> None:
    qubits = [q for q, _ in term]
    for q, p in term:
        if p == "X":
            circuit.add("h", q)
        elif p == "Y":
            circuit.add("sdg", q).add("h", q)
    for k in range(len(qubits) - 1):
        circuit.add("cx", qubits[k], qubits[k + 1])
    circuit.add("rz", qubits[-1], angle=angle)
    for k in reversed(range(len(qubits) - 1)):
        circuit.add("cx", qubits[k], qubits[k + 1])
    for q, p in term:
        if p == "X":
            circuit.add("h", q)
        elif p == "Y":
            circuit.add("h", q).add("s", q)


def two_state(a: Sequence[int], b: Sequence[int]) -> Circuit:
    """One-parameter circuit: |a> at theta = 0; cos(theta)|a> -/+ sin(theta)|b> in general."""
    if len(a) != len(b) or a == b:
        raise ValueError("two different bit strings of the same length are needed")
    n = len(a)
    differ = [q for q in range(n) if a[q] != b[q]]
    pivot, others = differ[0], differ[1:]
    circuit = Circuit(n, n_params=1)
    for q in range(n):
        if q in differ:
            continue
        if a[q]:
            circuit.add("x", q)
    if a[pivot]:
        circuit.add("x", pivot)
    for q in others:
        if a[q] ^ a[pivot]:
            circuit.add("x", q)
    circuit.add("ry", pivot, angle=Param(0, 2.0))
    for q in others:
        circuit.add("cx", pivot, q)
    return circuit
