# Excited states with VQD (variational quantum deflation)

My contribution to `matter-quantum`, a Python library that runs quantum-chemistry circuits
(VQE, potential-energy scans) for the platform's quantum tasks. I added **excited states**:
`run_vqd` finds the lowest `n_states` electronic states of a molecule, singlets and
triplets, on a statevector simulator, and checks every one against the exact answer.

> **What's here:** the files this feature added or changed (`code/`), the design document
> (`DESIGN.md`), and the feature's tests. The rest of the library is not included (problem
> building, VQE, backends, the quantum-cloud client), so `code/` doesn't run on its own. It's
> here to show the algorithm and its implementation.

## The method

State k minimises its energy plus a penalty for overlapping the states already found:

  C_k(θ) = ⟨ψ(θ)|H|ψ(θ)⟩ + β Σ_{j<k} |⟨ψ_j|ψ(θ)⟩|²

- **Circuit:** UCCSD followed by one *spin-exchange* rotation per pair of spatial orbitals.
  Plain UCCSD started from Hartree-Fock can only make the 50/50 mixture of an open-shell
  singlet and its M_s = 0 triplet. On H2 it gave ⟨S²⟩ = 1 and the average of the two
  energies. The extra rotations let it make each state on its own.
- **Starting points:** the lowest single excitations, as triplet-like and singlet-like
  combinations, then seeded random ones; `n_starts` per state.
- **Penalty:** by default β = max(1 Ha, 2 × the exact spread of the requested states). A β
  that's too small is reported in `result.warnings`.
- **Exact references:** the qubit Hamiltonian is diagonalised in the N-electron, S_z = 0
  sector, built term by term without a 2ⁿ × 2ⁿ matrix. Each state gets its exact energy,
  ⟨S²⟩, spin label and overlaps. Checked against PySCF CASCI.
- **Speed:** a NumPy simulator of Pauli-rotation circuits with an adjoint gradient computes
  energy, overlaps and their gradient together, in about 9 ms per evaluation on LiH (12
  qubits). PennyLane-Lightning's adjoint gradient took 0.3–0.6 s.

## Results (local simulator)

| Molecule | States | Result |
|---|---|---|
| H2 (4 qubits) | 4 | all exact: singlet, triplet, singlet, singlet |
| LiH (12 qubits) | 3 | ground state and first triplet exact (−7.8632, −7.7221 Ha) |

The result object also gives excitation energies (eV and nm) and the singlet-triplet gap.
`plots.plot_vqd_levels(result, path)` draws an energy-level diagram.

## Files

| File | |
|---|---|
| `code/src/matter_quantum/algorithms/vqd.py` | `run_vqd`, `VQDResult`, `VQDState`: the algorithm, input checks, warnings |
| `code/src/matter_quantum/backends/statevector.py` | NumPy Pauli-rotation simulator: energy, overlaps, adjoint gradient |
| `code/src/matter_quantum/circuits/ansatz.py` | spin-exchange excitations, `PauliRotation`, the VQD circuit |
| `code/src/matter_quantum/chemistry/references.py` | exact states in the particle-number / S_z sector, ⟨S²⟩ |
| `code/src/matter_quantum/backends/local.py` | `vqd_cost` on the local backend |
| `code/src/matter_quantum/plots.py` | energy-level diagram |
| `code/src/matter_quantum/settings.py` | VQD limits and defaults |
| `code/tests/test_vqd_local.py` | 30 tests: exact H2 and LiH states, the gradient against finite differences and against Lightning, spin labels, input checks |
| `code/README.md`, `code/CHANGELOG.md` | the library's README and changelog (v0.3.0) |
| `DESIGN.md` | the original design. Written before the spin-exchange circuit and the NumPy simulator, which were added after the first tests |

## Dependencies

Python 3.10+, numpy, scipy, PySCF 2.6, OpenFermion 1.6, openfermionpyscf 0.5, PennyLane 0.38
with Lightning, matplotlib. All of them are in the `quant_cpu` image
([../../docker/quant_cpu](../../docker/quant_cpu)).

## Tests

Run inside the full library, in the `quant_cpu` image:

```bash
pytest tests/test_vqd_local.py -q      # 30 passed in about 18 s
ruff check src tests
```
