"""adsorption_screening_wf -- MLFF screen of every adsorption site, DFT single points on the best.

builder_surface_dyn -> place_sites_dyn: 3 x adsorbate_add_cluster_dyn (ontop, bridge, hollow)
-> adsorption_screening_dyn: opt_mlff_dyn -> adssiterank_reduce -> k x pw_qe_dyn (scf)
-> adssitedft_reduce.

Local tier (free): every task is faked; both dynamics' graph code runs for real.
The placement fake returns sites the way the task names them (one ontop, one bridge,
two hollow sites, files <tag>.cif), so the cases check that every site reaches the
one MLFF job, that the ranking reducer gets their names, and that the DFT step runs
once per selected site on the reducer's files (mlff_top_<i>.cif, in rank order).
Default fake files are named <task>__<output>__<n>.
Hardware: one set of five inputs. The MLFF job and every DFT single point get the
user's cpu/mem/gpu/storage; the surface builder and the placements keep their
defaults; the reducers get none; timeout_minutes reaches no task (hardware_routing).
Flyte tier (paid): CO on Pt(111), a 1x1 slab >= 4 A thick (full CO coverage: unphysical,
but every site type exists and each SCF has ~4 atoms), mace-small on CPU with a loose
0.1 eV/A threshold, only the most stable site checked with one 25 Ry SCF on a 4x4x1 mesh
(local-TF mixing, conv_thr 1e-5), 2 CPUs / 4 GiB / 2 GiB storage like the other passing
cases (8 GiB pods waited for a node). Kept small on purpose:
the CI job runs every touched case within 2 h (a 2x2 slab of 6 A did not finish in 120 min,
a 1x1 slab of 6 A not in 60 min, 2026-12-07; 4 A with 2 SCFs and 8 GiB not in 80 min,
2026-12-08). The two-site path is covered by the local cases.
Vacuum 15 A on purpose: with 10 A the builder writes the bottom Pt layer at fractional
z = 1.0, adsorbate_add_cluster then takes it for the top surface and puts C inside the slab
(C-Pt 0.4-1.6 A), and opt_mlff (no step limit) never converges. Checked locally: with
4 A / 15 A every site has C-Pt >= 1.90 A.
"""

from _lib.cases import Fixture

MODULE = "matterv1_wf_adsorption_screening"
WORKFLOW = "adsorption_screening_wf"
FLYTE = {"timeout_minutes": 80}


def _file(name):
    return Fixture(name, make=lambda p: p.write_text(f"fake structure {name}\n", encoding="utf-8"))


SITES = {
    "ontop": ["ads_CO_ontop-any_site0_h2.00_vertical"],
    "bridge": ["ads_CO_bridge-any_site0_h2.00_vertical"],
    "hollow": ["ads_CO_hollow-any_site0_h2.00_vertical", "ads_CO_hollow-any_site1_h2.00_vertical"],
}
ALL = [tag for tags in SITES.values() for tag in tags]


def _placement(kwargs, index):
    site_type = kwargs["ads_params"].site_type
    return {"all_structure_files": {tag: _file(f"{tag}.cif") for tag in SITES[site_type]},
            "n_structures": len(SITES[site_type])}


def _rank(kwargs, index):
    k = min(kwargs["top_k"], len(kwargs["site_labels"]))
    order = sorted(kwargs["site_labels"])
    return {"ranked_labels": order, "top_labels": order[:k], "top_ml_delta_eV": [0.1 * i for i in range(k)],
            "top_structures": [_file(f"mlff_top_{i}.cif") for i in range(k)]}


LOCAL = {"fakes": {
    "builder_surface_dyn": {"primary_slab_file": _file("slab_m111_t0.cif")},
    "adsorbate_add_cluster_dyn": _placement,
    "adssiterank_reduce": _rank,
}}

PSEUDOS = {"Pt": "Pt.pbe-n-rrkjus_psl.1.0.0.UPF", "C": "C.pbe-n-kjpaw_psl.1.0.0.UPF",
           "O": "O.pbe-n-kjpaw_psl.1.0.0.UPF"}
SYSTEM = {"ecutwfc": 25.0, "ecutrho": 200.0, "occupations": "smearing", "smearing": "mv",
          "degauss": 0.02, "input_dft": None, "vdw_corr": None, "nspin": 1,
          "lda_plus_u": False, "Hubbard_U": None, "advanced_parameters": None}
SMALL = {
    "shortcut_params": {"element": "Pt", "crystal": "fcc", "miller": "1 1 1", "min_slab_size": 4.0, "vacuum": 15.0},
    "supercell": {"nx": 1, "ny": 1, "supercell_matrix": None},
    "adsorbate": "CO", "height": "1.9",
    "calculator_type": "mace-small", "fmax": 0.1,
    "top_k": 1,
    "pseudopotentials_map": PSEUDOS,
    "system_params": SYSTEM,
    "electrons_params": {"conv_thr": 1e-5, "mixing_beta": 0.3, "mixing_mode": "local-TF",
                         "electron_maxstep": 100, "diagonalization": "david", "advanced_parameters": None},
    "qe_kpoints": {"auto_detect": False, "kx": 4, "ky": 4, "kz": 1, "koffset": "0,0,0"},
    "cpu_request": "2", "mem_request": 4, "ephemeral_storage_request": 2,
}


# ---- local checks over the recorded calls ----------------------------------
def _name(file):
    return str(getattr(file, "remote_source", None) or file.path).replace("\\", "/").rsplit("/", 1)[-1]


def placements(calls):
    assert [c["ads_params"].site_type for c in calls] == ["ontop", "bridge", "hollow"]
    for c in calls:
        p = c["ads_params"]
        assert (p.adsorbate, p.height, p.geometry, p.all_symmetric_sites, p.combine_into_single_structure) == \
            ("CO", "1.9", "slab", True, False), p
        assert _name(c["slab_file"]) == "slab_m111_t0.cif", "every placement uses the built slab"
        assert c["out_config"].output_formats == "cif"


def one_mlff_job(calls):
    (c,) = calls
    assert [_name(f) for f in c["input_files"]] == [f"{tag}.cif" for tag in ALL], "every site in one job"
    assert (c["calculator_type"], c["device"], c["fmax"]) == ("mace-small", "cpu", 0.1)


def ranking(top_k):
    def check(calls):
        (c,) = calls
        assert c["site_labels"] == ALL and c["top_k"] == top_k
        assert _name(c["optimized_structures"]) == "opt_mlff_dyn__optimized_structures__0"
    return check


def dft_points(k):
    def check(calls):
        assert len(calls) == k, len(calls)
        assert [_name(c["input_file"]) for c in calls] == [f"mlff_top_{i}.cif" for i in range(k)], \
            "one SCF per selected site, on the ranking's files, in rank order"
        assert all(c["calculation_mode"] == "scf" and c["pseudopotentials_map"] == PSEUDOS for c in calls)
        assert len({c["output_dir"] for c in calls}) == k
    return check


def final_reducer(k):
    def check(calls):
        (c,) = calls
        assert [_name(f) for f in c["scf_results_metadata"]] == [f"pw_qe_dyn__results_metadata__{i}" for i in range(k)]
        assert [_name(f) for f in c["top_structures"]] == [f"mlff_top_{i}.cif" for i in range(k)]
    return check


USER_HW = {"cpu_request": "3", "mem_request": 5, "gpu_request": 1, "ephemeral_storage_request": 3}


def user_hardware(n):
    def check(calls):
        assert len(calls) == n, len(calls)
        for i, c in enumerate(calls):
            got = {f: c.get(f, "<not given>") for f in USER_HW}
            assert got == USER_HW, (i, got)
            assert c.get("timeout_minutes") is None, (i, "timeout_minutes forwarded")
    return check


def no_hardware(calls):
    for c in calls:
        assert not set(c) & {*USER_HW, "timeout_minutes"}, sorted(c)


NO_COMPUTE = {"opt_mlff_dyn": 0, "pw_qe_dyn": 0}


# ---- Flyte checks over real outputs -----------------------------------------
def check_pt_co(result):
    ml = result.value("ml_ranked_sites")
    assert len(ml) >= 3, f"at least one ontop, bridge and hollow site, got {ml}"
    ml_d = result.value("ml_delta_eV")
    assert ml_d[0] == 0 and all(b >= a for a, b in zip(ml_d, ml_d[1:])), ml_d
    dft = result.value("dft_ranked_sites")
    assert dft == ml[:1], (dft, ml[:1])
    assert result.value("best_site") == dft[0]
    d = result.value("dft_delta_eV")
    assert d[0] == 0 and all(x >= 0 for x in d), d
    gap = result.value("best_gap_eV")
    assert gap is None, f"one site checked, so no gap: {gap}"
    assert result.value("ml_dft_agree") is True, "one site: DFT and MLFF pick the same"
    assert result.file("best_site_structure").stat().st_size > 0


CASES = {
    "pt111_co_cheap": {
        "about": "CO on Pt(111): every site placed, one MLFF job, the most stable checked with DFT.",
        "inputs": SMALL,
        "expect": {
            "outputs": ["best_site", "ml_dft_agree", "best_site_structure", "ml_ranked_sites"],
            "calls": {
                "builder_surface_dyn": 1,
                "adsorbate_add_cluster_dyn": placements,
                "opt_mlff_dyn": one_mlff_job,
                "adssiterank_reduce": ranking(1),
                "pw_qe_dyn": dft_points(1),
                "adssitedft_reduce": final_reducer(1),
            },
        },
        "check": check_pt_co,
    },
    "top_k_capped": {
        "about": "Asking for more DFT checks than there are sites checks every site once.",
        "inputs": {**SMALL, "top_k": 10},
        "tiers": ("local",),
        "expect": {"calls": {"pw_qe_dyn": dft_points(len(ALL)), "adssitedft_reduce": final_reducer(len(ALL))}},
    },
    "top_k_zero": {
        "about": "At least one site must be checked with DFT: refused before the MLFF job.",
        "inputs": {**SMALL, "top_k": 0},
        "tiers": ("local",),
        "expect": {"error_code": "INVALID_TOP_K", "calls": NO_COMPUTE},
    },
    "hardware_routing": {
        "about": "The one hardware set reaches the MLFF job and every DFT single point; the builders "
                 "keep their defaults, the reducers get none, no task gets the timeout.",
        "inputs": {**SMALL, **USER_HW, "top_k": 2, "device": "cuda", "timeout_minutes": 45},
        "tiers": ("local",),
        "expect": {"calls": {
            "builder_surface_dyn": no_hardware,
            "adsorbate_add_cluster_dyn": no_hardware,
            "opt_mlff_dyn": user_hardware(1),
            "pw_qe_dyn": user_hardware(2),
            "adssiterank_reduce": no_hardware,
            "adssitedft_reduce": no_hardware,
        }},
    },
}
