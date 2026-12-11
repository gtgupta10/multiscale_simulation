# `run_vqd`: excited states for matter-quantum (design, v0.3.0)

Status: proposal for the matter-quantum maintainer. Purely additive: `run_vqe`, `run_pes`,
the backends and every existing test stay as they are.

## 1. What it adds

`mq.run_vqd(problem, backend, n_states=3, ...)` returns the lowest `n_states` electronic
states of a molecule's active space (the ground state and `n_states - 1` excited states)
by the variational quantum deflation method, with the exact energies of the same states as
the reference, each state's spin, and the excitation energies.

A new task in the backend (`quantum_vqd`, its own merge request after this one is tagged)
wraps it, as `quantum_vqe_energy` wraps `run_vqe`.

## 2. The method

State 0 is VQE: minimise `E(θ) = <ψ(θ)|H|ψ(θ)>`.

State k (k = 1 .. n_states - 1) minimises, with the same circuit,

    C_k(θ) = E(θ) + Σ_{j<k} β · |<ψ_j|ψ(θ)>|²

The penalty pushes the new state away from every state already found. If `β` is larger
than every gap `E_k - E_j`, the minimum of `C_k` is the k-th eigenstate (Higgott, Wang and
Brierley, Quantum 3, 156, 2019).

**What the circuit can reach.** `uccsd` starts from Hartree-Fock and conserves the electron
number and S_z. So VQD finds the states of the S_z = 0 sector, in energy order. That sector
holds the singlets and the M_s = 0 part of every triplet. For a closed-shell molecule the
first excited state is usually a triplet (T1), then a singlet (S1). Each state is labelled
from its ⟨S²⟩ (section 5), and the singlet-triplet gap is reported. That gap is the number
OLED (TADF) and photocatalysis users want.

## 3. Scope of v0.3.0

| | v0.3.0 | later |
|---|---|---|
| Backend | `local` only (exact statevector overlap) | QOS: overlap from a compute-uncompute circuit, sampled |
| Circuit | `uccsd` (`problem.ansatz == ANSATZ_UCCSD`) | other circuits |
| Qubits | up to `settings.VQD_MAX_QUBITS = 12` (dense projector and reference; every built-in molecule fits) | sparse, up to 20 |
| States | 2 .. `settings.VQD_MAX_STATES = 8`, and at most the size of the S_z = 0 sector | |

Refused with `MatterQuantumError` (all `user_facing`):
- a QOS backend: `NOT_ALLOWED_ON_QOS`, "Excited states run on the local simulator."
- an H2 reduced form (`problem.h2_qubits` set): `INVALID_SETTINGS`. The 1/2-qubit forms
  hold only two states and are not the full Hamiltonian.
- more than 12 qubits: `TOO_MANY_QUBITS`
- `n_states` outside 2 .. min(8, sector size): `INVALID_SETTINGS`, naming the sector size
- a `penalty_ha` that is not positive: `INVALID_SETTINGS`

## 4. API

```python
def run_vqd(problem: Problem, backend: Backend, *, n_states: int = 3,
            penalty_ha: Optional[float] = None, optimizer: Optional[str] = None,
            max_energy_evaluations: Optional[int] = None, n_starts: int = 3, seed: int = 7,
            on_progress: Optional[ProgressFn] = None,
            should_stop: Optional[Callable[[], bool]] = None) -> VQDResult
```

- `max_energy_evaluations`: the budget **per state and per start**, same limits as
  `run_vqe` (`energy_evaluation_budget`).
- `n_starts`: starting points per excited state (1 .. 5). State 0 starts at Hartree-Fock,
  like VQE. Excited state k tries the `n_starts` single excitations whose orbital-energy
  gap is smallest: the parameter of that excitation is set to π/4, all others 0. It keeps
  the start with the lowest final `C_k`. Deterministic, and no random starts are needed.
  If the excitations run out, the remaining starts are random, seeded with `seed`.
- `on_progress(step)`: as in `run_vqe`, plus `"state": k` and `"start": s`.
- `should_stop`, time limit, abort: as in `run_vqe`. A stop returns the finished states and
  `stopped_reason`, and never raises.

**Default penalty.** `β = max(1.0, 2 * (E_ref[n_states-1] - E_ref[0]))` Hartree, from the
exact sector energies of section 5. The exact spectrum is used only to size the penalty, so
that it is safely larger than every gap but not so large that optimization becomes stiff.
The user can override it with `penalty_ha`.

## 5. Reference states (exact, same Hamiltonian)

New `chemistry/references.py :: exact_sector_states(hamiltonian, n_electrons, n_states)`:
1. `H = hamiltonian.matrix()` (≤ 12 qubits, ≤ 4096 × 4096).
2. Keep the basis states with `n_electrons` set bits and as many even (α) as odd (β) set
   bits. These are the N-electron, S_z = 0 sector, with interleaved spin orbitals and qubit
   0 most significant, as in `observables.py`.
3. `numpy.linalg.eigh` on that block gives the lowest `n_states` energies and vectors.
4. `⟨S²⟩` of each state comes from `openfermion.s_squared_operator(n_orbitals)` →
   `jordan_wigner` → `PauliSum` → matrix. The same S² matrix labels the VQD states.

It is checked against PySCF CASCI with `nroots` (direct_spin1, which also returns the
M_s = 0 triplets) in the tests, to 1e-8 Ha.

Spin label from ⟨S²⟩ = S(S+1): 0 → singlet, 2 → triplet, 6 → quintet. A value further
than 0.1 from all of these is reported as "mixed". That happens when the penalty left the
state between two levels, and the result then carries a warning.

## 6. Local backend: one new method

The penalty needs `|<ψ_j|ψ(θ)>|²` and, for L-BFGS-B, its gradient. Add to `LocalBackend`:

```python
def penalised_energy_and_gradient(self, circuit, hamiltonian, theta, states, weight) -> Tuple[Estimate, np.ndarray]:
    """E(θ) + weight * Σ_j |<states[j]|ψ(θ)>|², and its gradient (adjoint method)."""
```

Implementation: the observable `H + weight * Σ_j |ψ_j⟩⟨ψ_j|` is given to PennyLane as one
`qml.Hermitian` matrix (dense, ≤ 12 qubits). Then the existing adjoint-gradient qnode
gives the value and the gradient in one pass, as for VQE. A matching
`penalised_energy(...)` serves the gradient-free optimizers.

**Spike before coding:** check on `quantsdk_cpu:v1` that `lightning.qubit` with
`diff_method="adjoint"` accepts a dense `qml.Hermitian` at 12 qubits, and how long one
evaluation takes for LiH/H2O/N2. Fallback: `default.qubit` with
`diff_method="backprop"`, or gradient-free optimizers only above 8 qubits.

The QOS backends do not get the method. That is the `NOT_ALLOWED_ON_QOS` check above.

## 7. Result

```python
@dataclass
class VQDState:
    index: int                      # 0 = ground state
    energy: Optional[float]         # Hartree
    exact_energy: float             # Hartree, section 5
    s_squared: Optional[float]
    spin: Optional[str]             # "singlet" | "triplet" | "quintet" | "mixed"
    exact_s_squared: float
    overlaps: List[float]           # |<ψ_j|ψ_k>|² with every earlier VQD state
    theta: List[float]
    n_evaluations: int              # all starts together
    best_start: int
    energies: List[float]           # cost per evaluation of the kept start
    converged: bool
    # properties: error_mha, within_chemical_accuracy

@dataclass
class VQDResult:
    states: List[VQDState]          # finished states only
    n_states_requested: int
    penalty_ha: float
    hf_energy: float
    optimizer: str
    backend: str
    n_qubits: int
    n_parameters: int
    sector_size: int
    stopped_reason: Optional[str] = None
    seconds: float = 0.0
    warnings: List[str] = field(default_factory=list)
    # properties:
    #   excitation_energies_ev      E_k - E_0 for k >= 1 (VQD and exact)
    #   excitation_wavelengths_nm   1239.84193 / ΔE_eV
    #   singlet_triplet_gap_ev      lowest singlet excited - lowest triplet, when both found
    def to_dict(self) -> dict: ...
```

Warnings (do not fail the run):
- an overlap above 1e-3 with an earlier state ("increase penalty_ha")
- the energy order broken (E_k < E_{k-1} - 1e-6)
- a "mixed" spin
- a state not within chemical accuracy of its exact energy

## 8. Time and budget

- Up-front check, like `_check_local_run_fits`: after the first timed evaluation, the
  planned work is `budget × (1 + (n_states - 1) × n_starts)` evaluations. It is refused
  with `RUN_TOO_LONG` if it cannot finish before the deadline.
- `backend.check_time` runs before every evaluation. A stop returns the states finished so
  far, `stopped_reason` set.

## 9. Plot

`plots.plot_vqd_levels(result, path)`: an energy-level diagram (VQD and exact side by side,
coloured by spin, with excitation energies in eV), in the style of `plot_vqe_convergence`.

## 10. Tests (`tests/test_vqd_local.py`, local simulator, no QOS)

| Test | Checks |
|---|---|
| `test_h2_all_sector_states` | H2 STO-3G, 4 qubits, n_states = 4 (the whole sector): energies equal `exact_sector_states` to 1e-6 Ha; spins triplet, singlet, singlet in order of the excited states |
| `test_reference_matches_pyscf_casci` | `exact_sector_states` equals CASCI `nroots` energies to 1e-8 Ha (H2, LiH) |
| `test_lih_three_states_within_chemical_accuracy` | LiH built-in: states 0-2 within 1.6 mHa; overlaps below 1e-3 |
| `test_every_optimizer_finds_h2_first_excited` | parametrised over `LOCAL_OPTIMIZERS` |
| `test_penalty_too_small_is_flagged` | penalty 0.01 Ha: a warning, not an exception |
| `test_refusals` | QOS backend, H2 reduced form, 14 qubits, n_states 1 and > sector: the error codes of section 3 |
| `test_stop_keeps_finished_states` | `should_stop` after state 1: two states, `stopped_reason` set |
| `test_time_limit_refuses_up_front` | fake clock, tiny deadline: `RUN_TOO_LONG` before state 0 |
| `test_seeded_runs_repeat` | same seed, same energies |
| `test_result_to_dict_is_json` | `json.dumps(result.to_dict())` works; wavelengths positive |

`run_vqe` and `run_pes` tests stay unchanged and must still pass.

## 11. Files

```
src/matter_quantum/algorithms/vqd.py        run_vqd, VQDResult, VQDState
src/matter_quantum/chemistry/references.py  + exact_sector_states, + s_squared_matrix
src/matter_quantum/backends/local.py        + penalised_energy(_and_gradient)
src/matter_quantum/plots.py                 + plot_vqd_levels
src/matter_quantum/settings.py              + VQD_MAX_QUBITS = 12, VQD_MAX_STATES = 8, VQD_MAX_STARTS = 5
src/matter_quantum/__init__.py              export run_vqd, VQDResult, VQDState
tests/test_vqd_local.py
README.md                                   one "Excited states" paragraph and the limits
CHANGELOG.md                                ## v0.3.0 (or Unreleased, as the maintainer prefers)
```

`__version__` goes to `0.3.0` only if the maintainer wants it in this MR. The README says
the maintainer merges and tags.

## 12. Open questions for the maintainer

1. Is a dense `qml.Hermitian` acceptable for v0.3.0 (≤ 12 qubits), or do you want sparse
   from the start?
2. Is the default penalty acceptable, given that it reads the exact spectrum only to size
   `β`? The alternative is a fixed 2 Ha.
3. Should the starting points come from single excitations (proposed) or be random?
4. Should the version bump and CHANGELOG heading be in this MR, or added by you when tagging?
