"""run_vqd on the local simulator: excited states against the exact spectrum of the same Hamiltonian."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest

import matter_quantum as mq
from matter_quantum import errors, settings
from matter_quantum.chemistry.references import exact_sector_states, sector_indices

ACCURACY_MHA = 1000.0 * settings.CHEMICAL_ACCURACY_HA


@pytest.fixture(scope="module")
def h2_vqd(h2_problems):
    with mq.get_backend("local") as backend:
        return mq.run_vqd(h2_problems["uccsd"], backend, n_states=4)


@pytest.fixture(scope="module")
def lih_vqd(lih_problem):
    with mq.get_backend("local") as backend:
        return mq.run_vqd(lih_problem, backend, n_states=3)


def test_sector_is_the_states_with_equal_alpha_and_beta_electrons():
    # 2 orbitals, 2 electrons: alpha in one of 2 orbitals, beta in one of 2 -> 4 states
    indices = sector_indices(4, 2)
    assert len(indices) == 4
    assert int("1100", 2) in indices            # Hartree-Fock: qubits 0 and 1 (alpha, beta of orbital 0)
    assert int("1010", 2) not in indices        # two alpha electrons: S_z = 1


def test_vqd_circuit_is_uccsd_then_one_exchange_per_orbital_pair():
    from matter_quantum.circuits.ansatz import spin_exchange_excitations, uccsd, uccsd_with_spin_exchange

    for n_qubits, n_electrons in ((4, 2), (8, 4)):
        plain = uccsd(n_qubits, n_electrons)
        vqd = uccsd_with_spin_exchange(n_qubits, n_electrons)
        n_orbitals = n_qubits // 2
        assert vqd.n_params == plain.n_params + n_orbitals * (n_orbitals - 1) // 2
        assert vqd.gates[:len(plain.gates)] == plain.gates          # UCCSD untouched, exchange after it
    assert spin_exchange_excitations(4) == [(0, 3, 2, 1)]           # 0 up, 1 down -> 1 up, 0 down


def test_uccsd_alone_mixes_the_h2_triplet_and_singlet(h2_problems, monkeypatch):
    """Why run_vqd adds the exchange rotations: plain UCCSD finds <S^2> = 1 for H2's states 1 and 2."""
    from matter_quantum.algorithms import vqd as vqd_module
    from matter_quantum.circuits.ansatz import excitation_rotations, uccsd, uccsd_excitations

    # Both views of the circuit: the gates (energy) and the rotations (penalty).
    monkeypatch.setattr(vqd_module, "uccsd_with_spin_exchange", uccsd)
    monkeypatch.setattr(vqd_module, "vqd_rotations", lambda n, e: excitation_rotations(uccsd_excitations(n, e)))
    with mq.get_backend("local") as backend:
        result = mq.run_vqd(h2_problems["uccsd"], backend, n_states=2)
    assert result.states[1].s_squared == pytest.approx(1.0, abs=0.05)
    assert result.states[1].spin == "mixed" and result.warnings


def test_reference_matches_pyscf_casci(h2_problems, lih_problem):
    from pyscf import fci, mcscf

    from matter_quantum.chemistry.scf import run_hartree_fock

    for problem in (h2_problems["uccsd"], lih_problem):
        active = problem.active_space
        hf = run_hartree_fock(problem.molecule)
        cas = mcscf.CASCI(hf.mf, active.n_orbitals, active.n_electrons)
        cas.ncore = active.n_core
        cas.fcisolver = fci.direct_spin1.FCI(hf.mf.mol)   # singlets and M_s = 0 triplets
        cas.fcisolver.nroots = 4
        cas.verbose = 0
        casci = sorted(cas.kernel()[0])
        ours = exact_sector_states(problem.hamiltonian, active.n_electrons, 4)
        assert ours.energies == pytest.approx(casci, abs=1e-8)
        assert ours.energies[0] == pytest.approx(problem.exact_energy, abs=1e-8)


def test_h2_finds_the_whole_sector(h2_vqd):
    result = h2_vqd
    assert result.complete and result.sector_size == 4 and len(result.states) == 4
    for state in result.states:
        assert state.energy == pytest.approx(state.exact_energy, abs=1e-6)
        assert all(o < 1e-6 for o in state.overlaps)
        assert state.spin == state.exact_spin
    assert [s.spin for s in result.states] == ["singlet", "triplet", "singlet", "singlet"]
    assert result.warnings == []


def test_h2_excitations_and_singlet_triplet_gap(h2_vqd):
    excitations = h2_vqd.excitations
    assert [e["state"] for e in excitations] == [1, 2, 3]
    for e in excitations:
        assert e["vqd_ev"] == pytest.approx(e["exact_ev"], abs=1e-4)
        assert e["vqd_nm"] == pytest.approx(1239.84193 / e["vqd_ev"])
    gap = h2_vqd.singlet_triplet_gap_ev
    assert gap["vqd_ev"] == pytest.approx(gap["exact_ev"], abs=1e-4) and gap["exact_ev"] > 0


def test_lih_three_states_within_chemical_accuracy(lih_vqd):
    assert lih_vqd.complete
    for state in lih_vqd.states:
        assert abs(state.error_mha) <= ACCURACY_MHA, (state.index, state.error_mha)
        assert all(o < settings.VQD_OVERLAP_WARNING for o in state.overlaps)
        assert state.spin == state.exact_spin
    energies = [s.energy for s in lih_vqd.states]
    assert energies == sorted(energies)


@pytest.mark.parametrize("optimizer", ["COBYLA", "Nelder-Mead"])
def test_gradient_free_optimizers_find_the_h2_first_excited_state(h2_problems, optimizer):
    with mq.get_backend("local") as backend:
        result = mq.run_vqd(h2_problems["uccsd"], backend, n_states=2, optimizer=optimizer,
                            max_energy_evaluations=600)
    assert result.optimizer == optimizer
    assert result.states[1].energy == pytest.approx(result.states[1].exact_energy, abs=1e-3)


def test_rotations_and_gates_are_the_same_circuit(lih_problem):
    """The penalty's NumPy simulator (Pauli rotations) and Lightning (gates) give the same state."""
    from matter_quantum.backends import statevector
    from matter_quantum.circuits.ansatz import uccsd_with_spin_exchange, vqd_rotations

    n_qubits, n_electrons = lih_problem.n_qubits, lih_problem.active_space.n_electrons
    circuit = uccsd_with_spin_exchange(n_qubits, n_electrons)
    rotations = vqd_rotations(n_qubits, n_electrons)
    theta = np.random.default_rng(5).uniform(-1.0, 1.0, circuit.n_params)
    with mq.get_backend("local") as backend:
        lightning = backend.state(circuit, theta)
    numpy_state = statevector.run(n_qubits, n_electrons, rotations, theta)
    assert abs(np.vdot(lightning, numpy_state)) == pytest.approx(1.0, abs=1e-10)   # equal up to a global phase


def test_vqd_cost_matches_lightning_and_finite_differences(lih_problem):
    """The NumPy cost: energy as Lightning's, penalty from the overlaps, exact gradient."""
    from matter_quantum.circuits.ansatz import uccsd_with_spin_exchange, vqd_rotations

    n_qubits, n_electrons = lih_problem.n_qubits, lih_problem.active_space.n_electrons
    hamiltonian = lih_problem.hamiltonian
    circuit = uccsd_with_spin_exchange(n_qubits, n_electrons)
    rotations = vqd_rotations(n_qubits, n_electrons)
    rng = np.random.default_rng(3)
    theta = rng.uniform(-0.5, 0.5, circuit.n_params)
    with mq.get_backend("local") as backend:
        others = [backend.state(circuit, rng.uniform(-0.5, 0.5, circuit.n_params)) for _ in range(2)]
        psi = backend.state(circuit, theta)
        lightning_energy = backend.energy(circuit, hamiltonian, theta).value

        def total(t):
            energy, penalty, _ = backend.vqd_cost(n_qubits, n_electrons, rotations, t, hamiltonian, others, 2.0)
            return energy + penalty

        energy, penalty, grad = backend.vqd_cost(n_qubits, n_electrons, rotations, theta, hamiltonian, others, 2.0,
                                                 gradient=True)
        assert energy == pytest.approx(lightning_energy, abs=1e-10)
        assert penalty == pytest.approx(2.0 * sum(abs(np.vdot(o, psi)) ** 2 for o in others), abs=1e-10)
        step = 1e-6
        for k in range(circuit.n_params):
            plus, minus = theta.copy(), theta.copy()
            plus[k] += step
            minus[k] -= step
            assert grad[k] == pytest.approx((total(plus) - total(minus)) / (2 * step), abs=1e-6)


def test_too_small_a_penalty_is_reported_not_raised(h2_problems):
    with mq.get_backend("local") as backend:
        result = mq.run_vqd(h2_problems["uccsd"], backend, n_states=3, penalty_ha=0.01)
    assert result.penalty_ha == 0.01
    assert result.warnings     # the excited states collapse towards the ground state


def test_qos_backends_are_refused(qos_backend, h2_problems):
    with qos_backend() as backend, pytest.raises(errors.MatterQuantumError) as info:
        mq.run_vqd(h2_problems[4], backend)
    assert info.value.code == errors.NOT_ALLOWED_ON_QOS


@pytest.mark.parametrize("form", [1, 2, 4])
def test_reduced_h2_forms_are_refused(h2_problems, form):
    with mq.get_backend("local") as backend, pytest.raises(errors.MatterQuantumError) as info:
        mq.run_vqd(h2_problems[form], backend)
    assert info.value.code == errors.INVALID_SETTINGS


def test_more_than_the_vqd_qubit_limit_is_refused(lih_problem):
    big = replace(lih_problem, hamiltonian=replace(lih_problem.hamiltonian, n_qubits=settings.VQD_MAX_QUBITS + 2))
    with mq.get_backend("local") as backend, pytest.raises(errors.MatterQuantumError) as info:
        mq.run_vqd(big, backend)
    assert info.value.code == errors.TOO_MANY_QUBITS


@pytest.mark.parametrize("kwargs", [
    {"n_states": 1}, {"n_states": 5}, {"n_states": True}, {"penalty_ha": 0.0}, {"penalty_ha": float("nan")},
    {"n_starts": 0}, {"n_starts": settings.VQD_MAX_STARTS + 1}, {"optimizer": "BFGS"},
    {"max_energy_evaluations": 1},
])
def test_bad_settings_are_refused(h2_problems, kwargs):
    with mq.get_backend("local") as backend, pytest.raises(errors.MatterQuantumError) as info:
        mq.run_vqd(h2_problems["uccsd"], backend, **kwargs)
    assert info.value.code == errors.INVALID_SETTINGS
    if "n_states" in kwargs and kwargs["n_states"] == 5:
        assert "4 states" in info.value.message


def test_a_stop_keeps_the_finished_states(lih_problem):
    seen = set()

    def progress(step):
        seen.add(step["state"])

    with mq.get_backend("local") as backend:
        result = mq.run_vqd(lih_problem, backend, n_states=3, on_progress=progress,
                            should_stop=lambda: 2 in seen)
    assert result.stopped_reason == errors.STOPPED_BY_CALLER and not result.complete
    assert [s.index for s in result.states] == [0, 1]


def test_a_run_that_cannot_fit_its_time_limit_is_refused(lih_problem):
    from matter_quantum.backends.local import LocalBackend

    with LocalBackend(deadline=None) as backend:
        backend.deadline = backend.clock.time() + settings.TIME_LIMIT_MARGIN_SECONDS + 0.5
        with pytest.raises(errors.MatterQuantumError) as info:
            mq.run_vqd(lih_problem, backend, optimizer="COBYLA", max_energy_evaluations=5000, n_states=4)
    assert info.value.code == errors.RUN_TOO_LONG


def test_seeded_runs_repeat(h2_problems):
    runs = []
    for _ in range(2):
        with mq.get_backend("local") as backend:
            result = mq.run_vqd(h2_problems["uccsd"], backend, n_states=2, n_starts=3, seed=11)
        runs.append([s.energy for s in result.states])
    assert runs[0] == runs[1]


def test_result_is_json_and_plots(h2_vqd, tmp_path):
    from matter_quantum.plots import plot_vqd_levels

    data = json.loads(json.dumps(h2_vqd.to_dict()))
    assert data["complete"] and len(data["states"]) == 4 and data["states"][0]["within_chemical_accuracy"]
    path = plot_vqd_levels(h2_vqd, str(tmp_path / "levels.png"))
    assert open(path, "rb").read(8) == b"\x89PNG\r\n\x1a\n"
