"""adssiterank_reduce -- rank adsorption sites by MLFF energy, pick the k most stable.

Fixtures: mlff_out/ is opt_mlff's optimized_structures folder for CO on Pt(111) 2x2x3
(<site>_optimized.cif, real ASE structures); mlff_out_missing_one/ lacks the second
hollow site's CIF. Energies (eV) are chosen by hand:

    ontop  -100.10   bridge -100.30   hollow site0 -100.45   hollow site1 -100.42

so the ranking is hollow0 (dE 0), hollow1 (0.03), bridge (0.15), ontop (0.35).
"""

import math

from _lib.cases import Fixture

CORE = "adssiterank_reduce"
ENTRYPOINT = "adssiterank_reduce"
FLYTE = {"timeout_minutes": 15}

ONTOP = "ads_CO_ontop-any_site0_h2.00_vertical"
BRIDGE = "ads_CO_bridge-any_site0_h2.00_vertical"
HOLLOW0 = "ads_CO_hollow-any_site0_h2.00_vertical"
HOLLOW1 = "ads_CO_hollow-any_site1_h2.00_vertical"
LABELS = [ONTOP, BRIDGE, HOLLOW0, HOLLOW1]
ENERGIES = {ONTOP: -100.10, BRIDGE: -100.30, HOLLOW0: -100.45, HOLLOW1: -100.42}
BASE = {"site_labels": LABELS, "final_energies": ENERGIES,
        "optimized_structures": Fixture("mlff_out", kind="dir")}


def _all_close(got, want):
    return len(got) == len(want) and all(math.isclose(g, w, abs_tol=1e-9) for g, w in zip(got, want))


def check_top_two(result):
    assert result.value("ranked_labels") == [HOLLOW0, HOLLOW1, BRIDGE, ONTOP]
    assert _all_close(result.value("ml_delta_eV"), [0.0, 0.03, 0.15, 0.35]), result.value("ml_delta_eV")
    assert _all_close(result.value("ml_energies_eV"), [-100.45, -100.42, -100.30, -100.10])
    assert result.value("top_labels") == [HOLLOW0, HOLLOW1]
    assert _all_close(result.value("top_ml_delta_eV"), [0.0, 0.03])
    files = result.value("top_structures")
    # Each tier hands list outputs back differently (file object, host path, remote URI): compare names.
    names = [str(getattr(f, "path", f)).replace("\\", "/").rsplit("/", 1)[-1] for f in files]
    assert names == [f"{HOLLOW0}_mlff.cif", f"{HOLLOW1}_mlff.cif"], f"the two most stable relaxed CIFs, in order: {names}"
    rows = result.text("ml_ranking_csv").splitlines()
    assert rows[0] == "Rank,Site,E_MLFF_eV,dE_MLFF_eV,Checked_with_DFT" and len(rows) == 5
    assert rows[2].endswith(",True") and rows[3].endswith(",False"), "only the top 2 marked for DFT"


def check_capped(result):
    assert len(result.value("top_labels")) == 4 and len(result.value("top_structures")) == 4


CASES = {
    "rank_four_sites_top_two": {
        "about": "Four CO/Pt(111) sites ranked by MLFF energy; the two hollow sites go on to DFT.",
        "inputs": {**BASE, "top_k": 2},
        "expect": {"outputs": ["ranked_labels", "top_labels", "top_structures", "ml_ranking_csv"]},
        "check": check_top_two,
    },
    "top_k_capped": {
        "about": "Asking for more sites than exist checks every site.",
        "inputs": {**BASE, "top_k": 10},
        "tiers": ("local",),
        "expect": {"outputs": ["top_labels"]},
        "check": check_capped,
    },
    "top_k_zero": {
        "about": "At least one site must go on to DFT.",
        "inputs": {**BASE, "top_k": 0},
        "tiers": ("local",),
        "expect": {"error_code": "INVALID_TOP_K"},
    },
    "missing_energy": {
        "about": "A site without an MLFF energy stops the ranking instead of dropping out of it.",
        "inputs": {**BASE, "final_energies": {k: v for k, v in ENERGIES.items() if k != BRIDGE}},
        "tiers": ("local",),
        "expect": {"error_code": "MISSING_SITE_ENERGY"},
    },
    "missing_structure": {
        "about": "A site without a relaxed structure stops the ranking.",
        "inputs": {**BASE, "optimized_structures": Fixture("mlff_out_missing_one", kind="dir")},
        "tiers": ("local",),
        "expect": {"error_code": "MISSING_SITE_STRUCTURE"},
    },
}
