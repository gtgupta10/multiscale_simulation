"""surfacetermination_reduce -- surface energy of every termination and the most stable one.

Fixtures are the two files pw_qe returns per run: results metadata (results_metadata.json
shape: success, n_atoms, energy_eV) and a pw.x output trimmed to the lines ASE reads
(cell, positions, one total energy). Energies are chosen so gamma is round:

* Cu: bulk -1000 eV/atom (1-atom fcc cell, a = 3.61 A). Cu(111) 1x1, A = 5.643065 A^2.
  t0: 4 layers, E = 4(-1000) + 2A(0.08)  -> gamma 0.08 eV/A^2 = 1.281744 J/m^2
  t1: 5 layers, E = 5(-1000) + 2A(0.06)  -> gamma 0.06 eV/A^2 = 0.961308 J/m^2 (most stable)
  t2: relaxation failed (success false)   -> skipped, listed as failed
* NaCl: bulk -1000 eV per NaCl pair (-500 eV/atom). NaCl(100), A = 13.773961 A^2.
  t0: Na2Cl2, gamma 0.05 eV/A^2 (stoichiometric)
  t1: Na2Cl, gamma 0.01 eV/A^2 -- lower, but not the bulk stoichiometry, so not chosen.
(1 eV/A^2 = 16.0218 J/m^2, surfaceenergy_reduce's constant.)
"""

import math

from _lib.cases import Fixture

CORE = "surfacetermination_reduce"
ENTRYPOINT = "surfacetermination_reduce"
FLYTE = {"timeout_minutes": 15}

J = 16.0218  # J/m^2 per eV/A^2

CU = {
    "bulk_results_metadata": Fixture("cu_bulk.json"),
    "bulk_output_file": Fixture("cu_bulk.pwo"),
    "termination_labels": ["slab_m111_t0", "slab_m111_t1"],
    "slab_results_metadata": [Fixture("cu_t0.json"), Fixture("cu_t1.json")],
    "slab_output_files": [Fixture("cu_t0.pwo"), Fixture("cu_t1.pwo")],
    "material_name": "Cu",
}
CU_WITH_FAILED = {
    **CU,
    "termination_labels": [*CU["termination_labels"], "slab_m111_t2"],
    "slab_results_metadata": [*CU["slab_results_metadata"], Fixture("cu_t2_failed.json")],
    "slab_output_files": [*CU["slab_output_files"], Fixture("cu_t2_failed.pwo")],
}
NACL = {
    "bulk_results_metadata": Fixture("nacl_bulk.json"),
    "bulk_output_file": Fixture("nacl_bulk.pwo"),
    "termination_labels": ["slab_m100_t0", "slab_m100_t1"],
    "slab_results_metadata": [Fixture("nacl_t0.json"), Fixture("nacl_t1.json")],
    "slab_output_files": [Fixture("nacl_t0.pwo"), Fixture("nacl_t1.pwo")],
    "material_name": "NaCl",
}


def _close(a, b, tol=1e-4):
    return math.isclose(a, b, abs_tol=tol)


def check_cu(result):
    assert result.value("termination_labels") == ["slab_m111_t0", "slab_m111_t1"]
    gammas = result.value("surface_energies_J_m2")
    assert _close(gammas[0], 0.08 * J) and _close(gammas[1], 0.06 * J), gammas
    assert result.value("best_termination") == "slab_m111_t1"
    assert _close(result.value("best_surface_energy_eV_A2"), 0.06, 1e-6)
    assert _close(result.value("best_surface_energy_J_m2"), 0.06 * J)
    assert _close(result.value("bulk_energy_per_atom_eV"), -1000.0, 1e-9)
    assert 20.0 < result.value("best_cell_c_ang") < 30.0, "5 layers + 15 A vacuum"
    assert "Cu" in result.text("best_slab_structure")
    assert result.text("results_csv").splitlines()[0].startswith("Termination,")


def check_failed_skipped(result):
    check_cu(result)
    data = result.json("results_json")
    assert [f["termination"] for f in data["failed_terminations"]] == ["slab_m111_t2"]
    assert len(data["terminations"]) == 2


def check_nacl(result):
    data = result.json("results_json")
    flags = {t["termination"]: t["stoichiometric"] for t in data["terminations"]}
    assert flags == {"slab_m100_t0": True, "slab_m100_t1": False}, flags
    assert result.value("best_termination") == "slab_m100_t0", "lower gamma but Na-rich: not chosen"
    assert _close(result.value("best_surface_energy_eV_A2"), 0.05, 1e-6)
    assert len(result.value("surface_energies_J_m2")) == 2, "the Na-rich slab still gets a gamma"


CASES = {
    "cu111_two_terminations": {
        "about": "Two Cu(111) slabs: gamma 0.08 and 0.06 eV/A^2; the second is the most stable.",
        "inputs": CU,
        "expect": {"outputs": ["best_termination", "best_slab_structure", "best_cell_c_ang", "results_json"]},
        "check": check_cu,
    },
    "failed_termination_skipped": {
        "about": "A termination whose relaxation failed is skipped and listed, the others still ranked.",
        "inputs": CU_WITH_FAILED,
        "tiers": ("local",),
        "expect": {"outputs": ["best_termination"]},
        "check": check_failed_skipped,
    },
    "non_stoichiometric_not_chosen": {
        "about": "A Na-rich NaCl termination with a lower gamma is reported but not chosen.",
        "inputs": NACL,
        "tiers": ("local",),
        "expect": {"outputs": ["best_termination"]},
        "check": check_nacl,
    },
    "bulk_relaxation_failed": {
        "about": "Without a bulk energy there is no reference: stop.",
        "inputs": {**CU, "bulk_results_metadata": Fixture("cu_bulk_failed.json")},
        "tiers": ("local",),
        "expect": {"error_code": "BULK_RELAXATION_FAILED"},
    },
    "no_valid_termination": {
        "about": "Every termination failed: nothing to choose.",
        "inputs": {**CU, "termination_labels": ["slab_m111_t2"],
                   "slab_results_metadata": [Fixture("cu_t2_failed.json")],
                   "slab_output_files": [Fixture("cu_t2_failed.pwo")]},
        "tiers": ("local",),
        "expect": {"error_code": "NO_VALID_TERMINATION"},
    },
    "list_mismatch": {
        "about": "Each termination needs its label, metadata and output file.",
        "inputs": {**CU, "termination_labels": ["slab_m111_t0"]},
        "tiers": ("local",),
        "expect": {"error_code": "TERMINATION_LIST_MISMATCH"},
    },
}
