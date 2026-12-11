"""VQD: the lowest few electronic states (ground and excited) by variational quantum deflation.

State 0 is VQE. Each excited state k minimises, with the same UCCSD circuit,

    C_k(theta) = E(theta) + beta * sum_{j<k} |<psi_j|psi(theta)>|^2

so it is pushed away from every state already found (Higgott, Wang and Brierley, Quantum 3,
156, 2019). With beta above every gap E_k - E_j, the minimum is the k-th eigenstate.

The circuit conserves the electron number and S_z, so the states are those of the S_z = 0
sector in energy order: singlets and the M_s = 0 part of triplets. Each state is labelled
from <S^2>, and the singlet-triplet gap is reported.

The circuit is UCCSD followed by one spin-exchange rotation per orbital pair (UCCSD alone
only reaches the 50/50 mixture of an open-shell singlet and triplet). Local simulator only
(the overlap is exact from the statevector), full UCCSD problems only, up to
``settings.VQD_MAX_QUBITS``. The reference is the same qubit Hamiltonian diagonalised exactly
in that sector. A stop (time limit, abort, caller) returns the finished states, flagged with
``stopped_reason``; it never raises for that.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np

from .. import errors, settings
from ..backends.base import Backend
from ..chemistry.references import SectorStates, exact_sector_states
from ..circuits.ansatz import uccsd_excitations, uccsd_with_spin_exchange, vqd_rotations
from ..optimizers import minimize
from ..problems import ANSATZ_UCCSD, Problem
from .vqe import energy_evaluation_budget

ProgressFn = Callable[[dict], None]

HARTREE_TO_EV = 27.211386245988
EV_NM = 1239.84193                     # wavelength (nm) = EV_NM / energy (eV)
_SPINS = ((0.0, "singlet"), (2.0, "triplet"), (6.0, "quintet"))


@dataclass
class VQDState:
    index: int                       # 0 = ground state
    energy: Optional[float]          # Hartree, <H> at theta (no penalty)
    exact_energy: float              # Hartree, the same state of the exact spectrum
    s_squared: Optional[float]
    spin: Optional[str]              # "singlet", "triplet", "quintet" or "mixed"
    exact_s_squared: float
    exact_spin: str
    overlaps: List[float]            # |<psi_j|psi_k>|^2 with every earlier state
    theta: List[float]
    n_evaluations: int               # every start together
    best_start: int
    energies: List[float] = field(default_factory=list)   # cost per evaluation, kept start
    converged: bool = False

    @property
    def error_mha(self) -> Optional[float]:
        return None if self.energy is None else 1000.0 * (self.energy - self.exact_energy)

    @property
    def within_chemical_accuracy(self) -> Optional[bool]:
        e = self.error_mha
        return None if e is None else abs(e) <= 1000.0 * settings.CHEMICAL_ACCURACY_HA

    def to_dict(self) -> dict:
        out = asdict(self)
        out.update(error_mha=self.error_mha, within_chemical_accuracy=self.within_chemical_accuracy)
        return out


@dataclass
class VQDResult:
    states: List[VQDState]           # finished states, in order
    n_states_requested: int
    penalty_ha: float
    hf_energy: float
    exact_energies: List[float]      # the requested number of exact states
    exact_spins: List[str]
    optimizer: str
    backend: str
    n_qubits: int
    n_parameters: int
    sector_size: int
    stopped_reason: Optional[str] = None
    seconds: float = 0.0
    warnings: List[str] = field(default_factory=list)

    @property
    def complete(self) -> bool:
        return self.stopped_reason is None and len(self.states) == self.n_states_requested

    @property
    def excitations(self) -> List[dict]:
        """Every excited state against the ground state: energy (eV) and wavelength (nm)."""
        if not self.states or self.states[0].energy is None:
            return []
        ground = self.states[0]
        out = []
        for state in self.states[1:]:
            vqd = None if state.energy is None else (state.energy - ground.energy) * HARTREE_TO_EV
            exact = (state.exact_energy - ground.exact_energy) * HARTREE_TO_EV
            out.append({"state": state.index, "spin": state.spin, "vqd_ev": vqd, "exact_ev": exact,
                        "vqd_nm": _wavelength(vqd), "exact_nm": _wavelength(exact)})
        return out

    @property
    def singlet_triplet_gap_ev(self) -> Optional[dict]:
        """Lowest excited singlet minus lowest triplet (eV), when both were found."""
        def lowest(spin, energies, spins):
            values = [e for k, (e, s) in enumerate(zip(energies, spins, strict=True)) if k > 0 and s == spin]
            return min(values) if values else None

        found = self.states
        vqd_s = lowest("singlet", [s.energy for s in found], [s.spin for s in found])
        vqd_t = lowest("triplet", [s.energy for s in found], [s.spin for s in found])
        exact = self.exact_energies[:len(found)]
        exact_s = lowest("singlet", exact, self.exact_spins[:len(found)])
        exact_t = lowest("triplet", exact, self.exact_spins[:len(found)])
        if exact_s is None or exact_t is None:
            return None
        vqd = None if vqd_s is None or vqd_t is None else (vqd_s - vqd_t) * HARTREE_TO_EV
        return {"vqd_ev": vqd, "exact_ev": (exact_s - exact_t) * HARTREE_TO_EV}

    def to_dict(self) -> dict:
        out = asdict(self)
        out["states"] = [s.to_dict() for s in self.states]
        out.update(complete=self.complete, excitations=self.excitations,
                   singlet_triplet_gap_ev=self.singlet_triplet_gap_ev)
        return out


def run_vqd(problem: Problem, backend: Backend, *, n_states: int = 3, penalty_ha: Optional[float] = None,
            optimizer: Optional[str] = None, max_energy_evaluations: Optional[int] = None,
            n_starts: int = 3, seed: int = 7, on_progress: Optional[ProgressFn] = None,
            should_stop: Optional[Callable[[], bool]] = None) -> VQDResult:
    """The ``n_states`` lowest states of ``problem`` on ``backend`` (the local simulator, opened by the caller).

    ``max_energy_evaluations``: per state and per start (limits as in run_vqe).
    ``n_starts``: starting points per excited state (state 0 starts at Hartree-Fock).
    ``penalty_ha``: beta; default ``max(VQD_MIN_PENALTY_HA, 2 x the exact spread of the
    requested states)``, so it is safely above every gap without making the cost stiff.
    """
    started = time.monotonic()
    _check_backend_and_problem(problem, backend)
    optimizer = optimizer or backend.default_optimizer
    if optimizer not in backend.optimizers:
        raise errors.MatterQuantumError(
            errors.INVALID_SETTINGS,
            f"Optimizer '{optimizer}' is not offered on the {backend.mode} backend; "
            f"choose one of {', '.join(backend.optimizers)}.")
    if isinstance(n_starts, bool) or not isinstance(n_starts, int) or not 1 <= n_starts <= settings.VQD_MAX_STARTS:
        raise errors.MatterQuantumError(
            errors.INVALID_SETTINGS, f"The starting points per state must be 1 to {settings.VQD_MAX_STARTS}.")
    budget = energy_evaluation_budget(backend, max_energy_evaluations)

    n_electrons = problem.active_space.n_electrons
    reference = exact_sector_states(problem.hamiltonian, n_electrons, settings.VQD_MAX_STATES)
    limit = min(settings.VQD_MAX_STATES, reference.size)
    if isinstance(n_states, bool) or not isinstance(n_states, int) or not 2 <= n_states <= limit:
        raise errors.MatterQuantumError(
            errors.INVALID_SETTINGS,
            f"The number of states must be 2 to {limit} (this active space has {reference.size} "
            f"states with S_z = 0; at most {settings.VQD_MAX_STATES} are computed).")
    exact = reference.energies[:n_states]
    if penalty_ha is None:
        penalty_ha = max(settings.VQD_MIN_PENALTY_HA, 2.0 * (exact[-1] - exact[0]))
    if isinstance(penalty_ha, bool) or not isinstance(penalty_ha, (int, float)) \
            or not math.isfinite(penalty_ha) or penalty_ha <= 0:
        raise errors.MatterQuantumError(errors.INVALID_SETTINGS, "The penalty must be a positive number (Hartree).")
    penalty_ha = float(penalty_ha)

    # One evaluation is kept for SPSA's final measurement, as in run_vqe.
    optimizer_budget = budget - 1 if optimizer == "SPSA" else budget
    runs = 1 + (n_states - 1) * n_starts     # optimizations: one for state 0, n_starts per excited state
    # UCCSD alone reaches open-shell singlets and M_s = 0 triplets only as their 50/50 mixture;
    # the spin-exchange rotations after it can separate them (ansatz.py).
    circuit, hamiltonian = uccsd_with_spin_exchange(problem.n_qubits, n_electrons), problem.hamiltonian
    rotations = vqd_rotations(problem.n_qubits, n_electrons)      # the same circuit, for the penalty
    n_params = circuit.n_params
    starts = _starting_points(problem, n_params, n_starts, seed)

    result = VQDResult(
        states=[], n_states_requested=n_states, penalty_ha=penalty_ha, hf_energy=problem.hf_energy,
        exact_energies=exact, exact_spins=[_spin_label(v) for v in reference.s_squared[:n_states]],
        optimizer=optimizer, backend=backend.mode, n_qubits=problem.n_qubits, n_parameters=n_params,
        sector_size=reference.size)
    found_states: List[np.ndarray] = []
    first_evaluation = {"done": False}

    for k in range(n_states):
        state_starts = [np.zeros(n_params)] if k == 0 else starts
        best = None
        evaluations = 0
        for s, start in enumerate(state_starts):
            run = _optimize(backend, circuit, rotations, n_electrons, hamiltonian, start, found_states,
                            penalty_ha, optimizer, optimizer_budget, seed, should_stop, on_progress, k, s,
                            budget, first_evaluation, runs, problem)
            evaluations += run["n_evaluations"]
            if run["stopped_reason"] is not None:
                result.stopped_reason = run["stopped_reason"]
                break
            if best is None or run["cost"] < best["cost"]:
                best = dict(run, start=s)
        if result.stopped_reason is not None or best is None:
            break
        try:
            state = _finish_state(backend, circuit, hamiltonian, best, found_states, reference, k, evaluations)
        except errors.StopRun as stop:
            result.stopped_reason = stop.reason
            break
        found_states.append(np.asarray(backend.state(circuit, best["theta"]), dtype=complex))
        result.states.append(state)

    result.warnings = _warnings(result)
    result.seconds = time.monotonic() - started
    return result


# ---------------------------------------------------------------- pieces


def _check_backend_and_problem(problem: Problem, backend: Backend) -> None:
    if not backend.exact or not hasattr(backend, "vqd_cost"):
        raise errors.MatterQuantumError(
            errors.NOT_ALLOWED_ON_QOS, "Excited states run on the local simulator only.")
    if problem.ansatz != ANSATZ_UCCSD or problem.h2_qubits is not None:
        raise errors.MatterQuantumError(
            errors.INVALID_SETTINGS,
            "Excited states need the full UCCSD circuit; the reduced H2 forms hold only two states.")
    if problem.n_qubits > settings.VQD_MAX_QUBITS:
        raise errors.MatterQuantumError(
            errors.TOO_MANY_QUBITS,
            f"{problem.n_qubits} qubits; excited states run on up to {settings.VQD_MAX_QUBITS} qubits "
            f"({settings.VQD_MAX_QUBITS // 2} active orbitals).")
    backend.check_problem(problem)


def _starting_points(problem: Problem, n_params: int, n_starts: int, seed: int) -> List[np.ndarray]:
    """Starts for an excited state: the lowest single excitations, then random points.

    For each spatial excitation i -> a (smallest orbital-index gap first, i.e. HOMO -> LUMO
    first) two starts: a triplet-like (alpha +pi/4, beta -pi/4) and a singlet-like
    (alpha +pi/4, beta +pi/4) mixture with Hartree-Fock. Deterministic; random starts
    (seeded) only when the excitations run out.
    """
    n_qubits, n_electrons = problem.n_qubits, problem.active_space.n_electrons
    excitations = uccsd_excitations(n_qubits, n_electrons)
    singles = {exc: k for k, exc in enumerate(excitations) if len(exc) == 2}
    pairs = []
    for (i, a), k_alpha in singles.items():
        if i % 2 == 0 and (i + 1, a + 1) in singles:
            pairs.append(((a // 2 - i // 2, -(i // 2), a // 2), k_alpha, singles[(i + 1, a + 1)]))
    pairs.sort()
    starts: List[np.ndarray] = []
    for _, k_alpha, k_beta in pairs:
        for sign in (-1.0, 1.0):
            theta = np.zeros(n_params)
            theta[k_alpha], theta[k_beta] = math.pi / 4, sign * math.pi / 4
            starts.append(theta)
    rng = np.random.default_rng(seed)
    while len(starts) < n_starts:
        starts.append(rng.uniform(-math.pi / 2, math.pi / 2, n_params))
    return starts[:n_starts]


def _optimize(backend, circuit, rotations, n_electrons, hamiltonian, start, found_states, penalty, optimizer,
              optimizer_budget, seed, should_stop, on_progress, k, s, budget, first_evaluation, runs,
              problem) -> dict:
    """Minimise the VQD cost from ``start``: theta = start + delta, the optimizer moves delta from 0."""
    start = np.asarray(start, float)

    def cost(delta):
        energy, value, _ = backend.vqd_cost(circuit.n_qubits, n_electrons, rotations, start + delta, hamiltonian,
                                            found_states, penalty)
        return energy + value, 0.0

    def cost_and_gradient(delta):
        energy, value, grad = backend.vqd_cost(circuit.n_qubits, n_electrons, rotations, start + delta,
                                               hamiltonian, found_states, penalty, gradient=True)
        return energy + value, 0.0, grad

    best: Dict[str, Optional[float]] = {"cost": None}

    def on_evaluation(count, value, std_error):
        if not first_evaluation["done"]:
            first_evaluation["done"] = True
            _check_run_fits(backend, optimizer, optimizer_budget, runs, problem)
        best["cost"] = value if best["cost"] is None else min(best["cost"], value)
        if on_progress is not None:
            on_progress({"state": k, "start": s, "evaluation": count, "cost": value,
                         "best_cost": best["cost"], "budget": budget})

    opt = minimize(optimizer, circuit.n_params, energy=cost,
                   energy_and_gradient=cost_and_gradient if optimizer == "L-BFGS-B" else None,
                   max_evaluations=optimizer_budget, should_stop=should_stop,
                   on_evaluation=on_evaluation, seed=seed)
    stopped = opt.stopped_reason
    final_cost = opt.energy
    n_evaluations = opt.n_evaluations
    if final_cost is None and stopped is None:
        try:     # SPSA ends on a point it has not evaluated
            final_cost, _ = cost(opt.theta)
            opt.energies.append(final_cost)
            n_evaluations += 1
        except errors.StopRun as stop:
            stopped = stop.reason
    return {"theta": start + opt.theta, "cost": final_cost if final_cost is not None else math.inf,
            "energies": opt.energies, "n_evaluations": n_evaluations, "converged": opt.converged,
            "stopped_reason": stopped}


def _finish_state(backend, circuit, hamiltonian, best, found_states, reference: SectorStates, k: int,
                  evaluations: int) -> VQDState:
    theta = np.asarray(best["theta"], float)
    energy = backend.energy(circuit, hamiltonian, theta).value
    psi = np.asarray(backend.state(circuit, theta), dtype=complex)
    s_squared = reference.s_squared_of(psi)
    overlaps = [float(abs(np.vdot(phi, psi)) ** 2) for phi in found_states]
    return VQDState(
        index=k, energy=float(energy), exact_energy=reference.energies[k], s_squared=s_squared,
        spin=_spin_label(s_squared), exact_s_squared=reference.s_squared[k],
        exact_spin=_spin_label(reference.s_squared[k]), overlaps=overlaps, theta=[float(t) for t in theta],
        n_evaluations=evaluations, best_start=int(best["start"]), energies=list(best["energies"]),
        converged=bool(best["converged"]))


def _check_run_fits(backend: Backend, optimizer: str, budget: int, runs: int, problem: Problem) -> None:
    """After the first (timed) evaluation: refuse a run that cannot finish in its time limit.

    As run_vqe: a gradient run usually converges in a few dozen steps (each about two
    evaluations long, plus the penalty's gradient); a gradient-free run may use its budget.
    """
    per_evaluation = getattr(backend, "last_evaluation_seconds", 0.0)
    per_run = min(budget, 30) * 2 if optimizer == "L-BFGS-B" else budget
    planned = per_run * runs
    needed = per_evaluation * planned
    if needed > backend.seconds_left():
        raise errors.MatterQuantumError(
            errors.RUN_TOO_LONG,
            f"About {needed / 60:.0f} min needed ({problem.n_qubits} qubits, {runs} optimizations, {planned} "
            f"evaluations of {per_evaluation:.1f} s) but only {max(0.0, backend.seconds_left()) / 60:.0f} min "
            "are left: ask for fewer states, starting points or evaluations, or a longer time limit.")


def _spin_label(s_squared: Optional[float]) -> Optional[str]:
    if s_squared is None:
        return None
    for value, label in _SPINS:
        if abs(s_squared - value) <= settings.VQD_SPIN_TOLERANCE:
            return label
    return "mixed"


def _wavelength(energy_ev: Optional[float]) -> Optional[float]:
    return None if energy_ev is None or energy_ev <= 0 else EV_NM / energy_ev


def _warnings(result: VQDResult) -> List[str]:
    out = []
    for state in result.states:
        if any(o > settings.VQD_OVERLAP_WARNING for o in state.overlaps):
            out.append(f"State {state.index} overlaps an earlier state by {max(state.overlaps):.1e}: "
                       "increase the penalty.")
        if state.spin == "mixed":
            out.append(f"State {state.index} has <S^2> = {state.s_squared:.2f}, between spin states: "
                       "it may mix two levels; increase the penalty or the evaluations.")
        if state.within_chemical_accuracy is False:
            out.append(f"State {state.index} is {state.error_mha:.1f} mHa from the exact energy.")
    energies = [s.energy for s in result.states]
    for k in range(1, len(energies)):
        if energies[k] < energies[k - 1] - 1e-6:
            out.append(f"State {k} is below state {k - 1}: an earlier state was not the lowest one; "
                       "increase the evaluations or the starting points.")
    return out
