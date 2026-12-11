# matter-quantum

Runs quantum circuits for Matter tasks on one of three backends, with the quantum chemistry
the quantum tasks need:

| Backend | What runs the circuit |
|---|---|
| `local` | PennyLane-Lightning statevector simulator inside the task pod (exact, no noise) |
| `qos_noisy_simulator` | The QOS simulator, which reproduces a chip's errors |
| `qos_qpu` | A real QPU through QOS |

Pure Python. Tasks get it in their registration bundle (no image rebuild); everything it
needs is already in the task image `quantsdk_cpu:v1`.

Contents: [Use](#use) · [Limits](#limits) · [Excited states](#excited-states) · [Open items on the QOS side](#open-items-on-the-qos-side) · [QOS key](#qos-key) ·
[Using it in a Matter task](#using-it-in-a-matter-task) ·
[Changing matter-quantum](#changing-matter-quantum) · [Tests](#tests)

## Use

```python
import matter_quantum as mq

problem = mq.build_problem(mq.builtin_molecule("H2"), h2_qubits=2)   # molecule -> Hamiltonian, ansatz
backend = mq.get_backend("qos_noisy_simulator", qpu="QPU1", shots=4000,
                         deadline=end_time, billing_file="qos_billing.json", task="my_task")
with backend:
    result = mq.run_vqe(problem, backend, on_progress=print)
    backend.billing.finish("succeeded")
print(result.energy, result.error_mha)
```

- `mq.run_pes(molecule, (i, j), distances, backend, ...)`: one VQE per distance.
- `mq.run_vqd(problem, backend, n_states=3)`: the lowest states, ground and excited, by
  variational quantum deflation (see [Excited states](#excited-states)).
- Any circuit: `backend.expectation(circuit, pauli_sum, theta)`.
- `qos_billing.json` is written when the run opens and after every QOS job.
- Errors are `mq.MatterQuantumError` with a fixed `code`; `user_facing` says whether the
  platform user can fix it. Clean stops (time limit, QPU busy, maintenance, abort) are not
  errors: results carry `stopped_reason`.
- `deadline` (epoch seconds): the run stops cleanly `settings.TIME_LIMIT_MARGIN_SECONDS`
  (120 s) before it and returns what it finished.

## Limits

- Local simulator: up to 20 qubits; optimizers L-BFGS-B (default), COBYLA, Nelder-Mead, SPSA.
- QOS backends: H2 only, on 1, 2 or 4 qubits; SPSA (default), COBYLA, Nelder-Mead; at most
  40 energy evaluations per VQE and 7 scan points.
- QPU: `QPU1` only (`settings.OFFERED_QPUS`). Jobs are submitted one by one, without a QOS
  session (`settings.USE_SESSIONS`, off at QOS's request); every job of a run must run on the
  same chip.
- Closed-shell molecules (multiplicity 1), elements H to Ar, STO-3G / 6-31G / cc-pVDZ.

## Excited states

`run_vqd` finds the `n_states` lowest states. Its circuit is UCCSD followed by one
spin-exchange rotation per pair of orbitals: plain UCCSD can only make the 50/50 mixture of
an open-shell singlet and triplet, never either one alone. Each excited state
minimises its energy plus `penalty_ha` times its overlap with every state already found.
The circuit keeps the electron number and S_z, so the states are the singlets and the
M_s = 0 triplets, in energy order. Each state carries its ⟨S²⟩ and spin label, the exact
energy of the same state (the qubit Hamiltonian diagonalised in that sector) and its
overlaps. The result also gives excitation energies (eV, nm) and the singlet-triplet gap.

- Local simulator only, full UCCSD only (not the H2 forms), up to 12 qubits, 2 to 8 states.
- `max_energy_evaluations` is per state and per starting point; `n_starts` (1 to 5)
  starting points per excited state, from the lowest single excitations.
- The default penalty is the larger of 1 Ha and twice the exact spread of the requested
  states. A penalty that is too small shows up in `result.warnings`.
- `plots.plot_vqd_levels(result, path)`: an energy-level diagram.

## Open items on the QOS side

Last checked 8 December 2026 (v0.2.0). Each item is something QOS has not settled yet; the
last column says what we change when it is. Keep this table current: update it in the same
merge request as the change.

| Item | What matter-quantum does now | What it means | When it changes |
|---|---|---|---|
| QPU time is only in a job's `/result/calibration` (`metadata.timing.qpu_runtime_sec`), not in `/result` | Reads it there, for succeeded jobs only (`QosClient.qpu_runtime_seconds`) | Correct today | When QOS moves it, the client must read the new place in a new version; until then billed QPU time reads 0 (logged as a warning) |
| QOS gives no time for noisy-simulator jobs | Bills the job's start-to-finish time from its timestamps (`time_source: job_timestamps`) | Close to, but not, QOS's own figure | Read QOS's field when it exists (new version) |
| A job ended by maintenance while running returns no time | Recorded with 0, like a job that never ran | Possible small under-billing | Re-check how such a job is reported once QOS changes it |
| QOS's average job time is not known | `settings.QOS_AVERAGE_JOB_SECONDS` = 60 s placeholder | The expected-queue-wait check before a run is rough | Set the real figure (new version) |
| Sessions | Off at QOS's request: `settings.USE_SESSIONS = False`, each job submitted on its own | Jobs of one run can wait behind other users' jobs | Turn on when QOS says sessions are safe. Expired sessions still show as open on QOS, so we always close our own |
| QPU2 | Not offered: `settings.OFFERED_QPUS = ("QPU1",)`, no QOS mapping | Users see QPU1 only | Add the mapping and offer it when QOS has it ready; forms list the same names in the same release |
| Matter's quota on QOS: one running job at a time (not enforced yet) | Nothing special; the queue-wait limit (`max_queue_wait_minutes`) protects runs | When enforced, concurrent Matter runs take turns | Nothing, unless users hit the queue-wait limit often |
| QOS's API has no versioning | All QOS calls are in `qos/client.py`; CI runs small live noisy-simulator jobs | A silent API change shows up as a red CI job | Fix the client, release a new version |

Each change is a new package version, then a merge request in every repository that uses it
moving its pin (see [Changing matter-quantum](#changing-matter-quantum)).

## QOS key

Deployment configuration, never a user input: `QOS_API_KEY` in the environment, else in the
`.env` file named by `QOS_ENV_FILE`, else in `./.env`. It is never logged or written out.

For a registered task the key comes from registration: `common/dev/register.sh` bakes the
repository's `.env` into the task, and CI uses the group's File variable `MATTER_TASK_ENV`.
So a new key means registering every task that uses QOS again. Anyone who can view the
registered task in Flyte can read the key; moving it to Flyte secrets is still to do.

## Using it in a Matter task

### How a task gets the package

- The repository holds matter-quantum as a git submodule at `matter-quantum/`, pinned to a
  release tag (`vX.Y.Z`).
- `bundle_packages.txt` at the repository root lists `matter-quantum/src/matter_quantum`.
  `common/dev/register.sh` (matter-common v3.6.0 or later) and CI registration copy every
  listed package into each task's bundle next to `utils/`, so the task does
  `import matter_quantum`.
- A new matter-quantum version needs no image rebuild. The task image must already have the
  package's dependencies: numpy, scipy, PySCF, OpenFermion, openfermionpyscf, PennyLane,
  PennyLane-Lightning, requests, matplotlib (`quantsdk_cpu:v1` has them all). A new
  third-party dependency in matter-quantum means a new image for the tasks that use it.

### A new task in the backend repository

The backend already has the submodule and the `bundle_packages.txt` line: nothing to set up.
Follow the backend's new-task playbook (P13 in `common/dev/guides/agent_playbooks.md`) and
copy the pattern of the two quantum tasks, which are the reference implementation:
`tasks/quantum_simulation/quantum_computing/quantum_vqe_energy/` and `.../quantum_pes_scan/`.

1. **Thread limits, then the import, both inside the task function.** Task rules allow only
   stdlib, flytekit and `utils` at module level. Pip-wheel OpenBLAS sizes its thread pool
   from the node's cores, not the pod's: on a 2-CPU pod on a 32-core node it runs about 9x
   slower. QOS backends need 1 thread.

   ```python
   from utils.process_logging import build_thread_limited_env

   @task(...)
   def my_quantum_task(..., nproc: int = 1, timeout_minutes: int = 60) -> MyOutput:
       os.environ.update(build_thread_limited_env(nproc))   # before numpy, PySCF, PennyLane load
       import matter_quantum as mq
   ```

2. **The backend, with the run's deadline and the billing file.**

   ```python
   backend = mq.get_backend(
       "qos_noisy_simulator",                 # or "local", "qos_qpu"
       qpu="QPU1", shots=4000,
       deadline=time.time() + 60 * timeout_minutes,
       billing_file=billing_path, task="my_quantum_task",
       on_billing_update=uploader.request)    # called after every rewrite of the file
   ```

3. **A `qos_billing` output** (a `FlyteFile`, `qos_billing.json`) in every task that can use
   QOS: the platform bills QOS runs from it. It must reach the partial results after every
   rewrite and on every failure (user errors included) and abort: bind `qos_billing` in the
   task's `RecoverySession` and copy `_BillingUploader` and `_finish_billing` from the VQE
   task.
4. **Errors.** A `MatterQuantumError` with `user_facing` true becomes
   `raise_user_error(logger, err.code, message)`; any other is re-raised (the VQE task's
   `_user_errors`). Clean stops are not errors: return what was measured, with
   `stopped_reason`.
5. **Abort.** Pass `backend.abort` as the `stop_callback` of `recovery.running_engine(...)`:
   it marks the billing file aborted and cancels a queued QOS job.
6. **Resources.** QOS modes run on a small fixed pod (1 CPU, 2 GiB); only the local
   simulator uses the CPU and memory the user asks for.
7. **Form.** Offer only `mq.public_qpus()` (today `QPU1`), never internal chip names.
8. **Test cases.** QPU cases carry the opt-in `qos` mark, so they never run unless asked.
   Noisy-simulator cases are billed QOS jobs: keep them tiny (H2, 1 qubit, a few
   evaluations).

### A task in another repository

For analysis-platform or a new repository in the group:

1. Use matter-common v3.6.0 or later (the `common/` submodule and the CI include tag).
2. Add the submodule at a release tag:

   ```bash
   git submodule add ../matter-quantum.git matter-quantum
   git -C matter-quantum checkout v0.2.0
   git add .gitmodules matter-quantum
   ```

3. Add `bundle_packages.txt` at the repository root:

   ```text
   # Tasks that import matter_quantum.
   matter-quantum/src/matter_quantum
   ```

4. Use a task image with the dependencies listed above.
5. Put `QOS_API_KEY` in the repository's `.env` for local registration; CI takes it from the
   group's `MATTER_TASK_ENV`.
6. Bring over the backend's test tooling (in its `tests/`); other repositories don't have it
   yet:
   - the local tier mounts each listed package next to `utils/`
     (`_lib/local_runner.py`, `bundle_package_mounts`);
   - a unit test that the pin is a release tag (`unit/test_bundle_packages.py`);
   - a moved pin re-tests the tasks that import the package (`_lib/affected.py`).
7. From there, the steps of the previous section apply unchanged.

Not checked yet: a task of another repository registered by the backend through
`external/` (which repository's `bundle_packages.txt` ships the package then).

## Changing matter-quantum

1. Branch from `main`; merge request into `main`. CI runs the unit tests against a fake QOS,
   a live noisy-simulator test (a few small billed jobs), Sonar, Trivy and Semgrep.
2. Add a `CHANGELOG.md` entry and set `__version__` in `src/matter_quantum/__init__.py` to
   the new version: patch for a fix, minor for something new that keeps working code
   working, major for a breaking change (say what each task must change). Anything public
   gets a deprecation warning for at least one minor release before it is removed.
3. A maintainer merges and tags `vX.Y.Z` on the merge commit. A published tag never moves;
   a mistake gets a new version. `common/` is matter-common at the tag the CI file names.
4. Every repository that uses it moves its pin in a merge request into `dev` (by hand for
   now; matter-common's bump bot will do it later):

   ```bash
   git -C matter-quantum fetch --tags
   git -C matter-quantum checkout vX.Y.Z
   git add matter-quantum
   ```

   The backend's CI then re-tests every task that imports `matter_quantum`.
5. That repository's normal release takes it to the platform.

Rules inside the package: tasks import only from `matter_quantum`; only `qos/` talks to QOS;
no matter-common imports; nothing heavy runs at import time.

What is expected to change on the QOS side, and what we change then:
[Open items on the QOS side](#open-items-on-the-qos-side).

## Tests

```bash
cd tests && python -m pytest          # fake QOS; the live noisy-simulator test runs when a key is set
python -m pytest --run-qpu test_qpu.py   # one real QPU run (paid): only with the go-ahead
```

In CI the live noisy-simulator test reads the group's `MATTER_TASK_ENV` file; without it the
test fails.
