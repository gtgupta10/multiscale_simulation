# Changelog

## v0.3.0

- `run_vqd`: ground and excited states by variational quantum deflation (local simulator,
  full UCCSD, up to 12 qubits, 2 to 8 states). Each state has its spin (⟨S²⟩), the exact
  energy of the same state and its overlaps with earlier states; the result gives
  excitation energies (eV, nm) and the singlet-triplet gap. `plots.plot_vqd_levels`.
- `circuits.ansatz.uccsd_with_spin_exchange`: UCCSD then one spin-exchange rotation per
  orbital pair, the circuit run_vqd uses. Plain UCCSD reaches an open-shell singlet and the
  M_s = 0 triplet only as their 50/50 mixture. `uccsd` itself is unchanged.
- `chemistry.references.exact_sector_states`: the lowest states of a qubit Hamiltonian
  with a given electron number and S_z = 0, with ⟨S²⟩.
- `LocalBackend.vqd_cost`: run_vqd's energy, penalty and gradient, from a small NumPy
  adjoint simulator of Pauli-rotation circuits (`backends/statevector.py`); Lightning cannot
  differentiate an overlap, and its gradient of a many-term Hamiltonian was 70x slower on
  LiH. Final state energies still come from Lightning. `circuits.ansatz.PauliRotation`, `excitation_rotations`,
  `vqd_rotations`: the rotations the gates are built from.
- New settings `VQD_*`. Nothing existing changes.

## v0.2.1

Documentation only; no code change.

- README: how to use matter-quantum in a Matter task (backend and other repositories),
  how the package reaches tasks, and how to change and release it.
- README: table of open items on the QOS side (what the package does now and what changes
  when QOS settles each).

## v0.2.0

- QPU runs no longer use QOS sessions (QOS asked us not to for now): each job is submitted
  on its own. The session code stays, behind `settings.USE_SESSIONS` (off). Every job must
  still run on the same chip as the run's first job.
- Only `QPU1` can be chosen (`settings.OFFERED_QPUS`); `public_qpus()` lists it alone.
  Any other QPU is refused with `QPU_NOT_AVAILABLE` before anything is sent to QOS.

## v0.1.0

First release.

- Backends: local simulator (PennyLane-Lightning), QOS noisy simulator, QOS QPUs.
- QOS: checks before the first job (QPU listed, maintenance and worker for QPU runs, qubit
  and shot limits, a free compile, expected queue wait, run time against the time limit);
  one session per QPU run; time and queue-wait limits during the run; a failed job retried
  once; maintenance waited out and the job resubmitted once; abort cancels a queued job and
  waits up to 10 min for a running one; values outside [-1, 1] clipped.
- `qos_billing.json`: every job with its QPU or noisy-simulator time, rewritten after every
  change.
- Chemistry: built-in molecules, Hartree-Fock (PySCF), active space, qubit Hamiltonian,
  exact active-space energy; H2 on 1, 2 or 4 qubits (tapered).
- VQE with a choice of optimizer; potential energy scan; plots.
- Tests against a fake QOS; one live noisy-simulator contract test; an opt-in QPU test.
