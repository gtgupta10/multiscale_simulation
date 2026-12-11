"""adssitedft_reduce -- rank the MLFF's top sites with DFT single points.

Fixtures: CIFs of CO on Pt(111) at fcc / hcp / bridge / ontop sites, and pw_qe
results metadata with hand-chosen energies (eV):

    scf_fcc -2000.50   scf_hcp -2000.45   scf_hcp_lower -2000.60   scf_bridge -2000.20
    scf_failed: success false

The MLFF order handed in is fcc, hcp, bridge (dE_MLFF 0, 0.03, 0.15).
"""

import math

from _lib.cases import Fixture

CORE = "adssitedft_reduce"
ENTRYPOINT = "adssitedft_reduce"
FLYTE = {"timeout_minutes": 15}

FCC, HCP, BRIDGE = ("ads_CO_hollow-any_site0_h2.00_vertical", "ads_CO_hollow-any_site1_h2.00_vertical",
                    "ads_CO_bridge-any_site0_h2.00_vertical")
TOP = {
    "top_labels": [FCC, HCP, BRIDGE],
    "top_ml_delta_eV": [0.0, 0.03, 0.15],
    "top_structures": [Fixture("fcc.cif"), Fixture("hcp.cif"), Fixture("bridge.cif")],
}


def _scf(*names):
    return {"scf_results_metadata": [Fixture(f"scf_{n}.json") for n in names]}


def check_agree(result):
    assert result.value("dft_ranked_labels") == [FCC, HCP, BRIDGE]
    assert [round(d, 6) for d in result.value("dft_delta_eV")] == [0.0, 0.05, 0.3]
    assert result.value("best_site") == FCC and result.value("ml_dft_agree") is True
    assert math.isclose(result.value("best_gap_eV"), 0.05, abs_tol=1e-9)
    assert "Pt" in result.text("best_site_structure")
    data = result.json("results_json")
    assert data["mlff_best_site"] == FCC and data["failed_sites"] == []
    assert result.text("results_csv").splitlines()[0] == "DFT_Rank,Site,E_DFT_eV,dE_DFT_eV,dE_MLFF_eV"


def check_disagree(result):
    assert result.value("best_site") == HCP and result.value("ml_dft_agree") is False
    assert math.isclose(result.value("best_gap_eV"), 0.10, abs_tol=1e-9)


def check_failed_skipped(result):
    assert result.value("dft_ranked_labels") == [HCP, BRIDGE]
    assert result.value("best_site") == HCP and result.value("ml_dft_agree") is False, \
        "the MLFF's best failed in DFT, so the two cannot agree"
    assert result.json("results_json")["failed_sites"] == [FCC]


def check_single(result):
    assert result.value("best_site") == FCC and result.value("best_gap_eV") is None
    assert result.value("ml_dft_agree") is True


CASES = {
    "dft_agrees_with_mlff": {
        "about": "DFT keeps the MLFF order: fcc best, hcp 0.05 eV and bridge 0.30 eV above.",
        "inputs": {**TOP, **_scf("fcc", "hcp", "bridge")},
        "expect": {"outputs": ["best_site", "best_site_structure", "ml_dft_agree", "results_json"]},
        "check": check_agree,
    },
    "dft_disagrees": {
        "about": "DFT puts hcp 0.10 eV below fcc: reported as a disagreement.",
        "inputs": {**TOP, **_scf("fcc", "hcp_lower", "bridge")},
        "tiers": ("local",),
        "expect": {"outputs": ["best_site"]},
        "check": check_disagree,
    },
    "failed_scf_skipped": {
        "about": "The MLFF's best site failed in DFT: skipped, listed, and no agreement.",
        "inputs": {**TOP, **_scf("failed", "hcp", "bridge")},
        "tiers": ("local",),
        "expect": {"outputs": ["best_site"]},
        "check": check_failed_skipped,
    },
    "single_site": {
        "about": "One site checked: it is the best, with no runner-up gap.",
        "inputs": {"top_labels": [FCC], "top_ml_delta_eV": [0.0], "top_structures": [Fixture("fcc.cif")],
                   **_scf("fcc")},
        "tiers": ("local",),
        "expect": {"outputs": ["best_site"]},
        "check": check_single,
    },
    "all_scf_failed": {
        "about": "No DFT energy at all: stop.",
        "inputs": {"top_labels": [FCC], "top_ml_delta_eV": [0.0], "top_structures": [Fixture("fcc.cif")],
                   **_scf("failed")},
        "tiers": ("local",),
        "expect": {"error_code": "DFT_SCF_FAILED"},
    },
    "list_mismatch": {
        "about": "Each checked site needs its label, MLFF energy, structure and DFT result.",
        "inputs": {**TOP, **_scf("fcc", "hcp")},
        "tiers": ("local",),
        "expect": {"error_code": "SITE_LIST_MISMATCH"},
    },
}
