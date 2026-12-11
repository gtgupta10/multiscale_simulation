"""ecutoff_con_dft_wf -- parallel plane-wave cutoff convergence scan (pw_qe fan-out + reducer).

The quick case is the team's former workflows/wf_ecutoff_con_dft/test.json: Si, cutoffs
30..50 Ry step 10 at a dual of 8, a fixed 2x2x2 k-mesh, a 1 meV/atom threshold.

Local tier (free): the workflow's graph code runs with pw_qe_dyn and the reducer
faked, so the cases check the scan it builds -- which cutoffs, in which order, and
what the reducer receives. Cases marked tiers=("local",) cost nothing.

Added 2026-11-23 with the input validation: every bad scan setting stops with its
user error code before any SCF node is created (a zero step used to loop forever in
the graph pod), at most 20 cutoffs, cutoffs computed as start + i*step without
float drift, and one output folder per cutoff.
"""

from _lib.cases import Fixture

MODULE = "matterv1_wf_ecutoff_con_dft"
WORKFLOW = "ecutoff_con_dft_wf"
FLYTE = {"timeout_minutes": 60}

QE_SETTINGS = {
    "system_params": {
        "ecutwfc": 20.0, "ecutrho": 160.0, "occupations": "smearing", "smearing": "mp",
        "degauss": 0.02, "input_dft": None, "vdw_corr": None, "nspin": 1,
        "lda_plus_u": False, "Hubbard_U": None, "advanced_parameters": None,
    },
    "control_params": {
        "restart_mode": "from_scratch", "wf_collect": True, "tstress": True, "tprnfor": True,
        "verbosity": "low", "etot_conv_thr": 0.0001, "forc_conv_thr": 0.001,
        "advanced_parameters": None,
    },
    "electrons_params": {
        "conv_thr": 0.0001, "mixing_beta": 0.3, "mixing_mode": "plain",
        "electron_maxstep": 100, "diagonalization": "david", "advanced_parameters": None,
    },
}


def scf_cutoffs(*want, kmesh=(2, 2, 2), dual=8.0):
    """expect.calls check: one SCF node per cutoff, in this order, ecutrho = dual * ecutwfc."""
    def check(calls):
        got = [c["system_params"].ecutwfc for c in calls]
        assert got == list(want), got
        assert [c["system_params"].ecutrho for c in calls] == [w * dual for w in want]
        assert all(c["calculation_mode"] == "scf" for c in calls)
        assert all((c["qe_kpoints"].kx, c["qe_kpoints"].ky, c["qe_kpoints"].kz) == kmesh for c in calls)
        assert len({c["output_dir"] for c in calls}) == len(calls), "output_dir must differ per cutoff"
    return check


def reduced(*cutoffs, dual=8.0):
    def check(calls):
        (call,) = calls
        assert call["ecutwfcs"] == list(cutoffs), call["ecutwfcs"]
        assert call["ecutrhos"] == [c * dual for c in cutoffs], call["ecutrhos"]
        assert len(call["results_metadata"]) == len(cutoffs)
    return check


def check_scan(result):
    cutoffs = result.value("ecutwfcs")
    energies = result.value("energies_per_atom_eV")
    deltas = result.value("delta_meV_per_atom")
    assert len(cutoffs) == len(energies) == 3, (cutoffs, energies)  # 30, 40, 50 Ry
    assert all(isinstance(e, float) for e in energies), energies
    assert len(deltas) == len(cutoffs), deltas
    assert result.text("recommended_cutoffs").strip()
    assert result.file("convergence_data").stat().st_size > 0
    assert result.uri("outputs_archive").startswith(("gs://", "s3://"))


QUICK = {
    "cpu_request": "1", "mem_request": 4, "gpu_request": 0,
    "input_file": Fixture("pw_qe/Si.cif", shared=True),
    "pseudopotentials_map": {"Si": "Si.pbe-n-kjpaw_psl.1.0.0.UPF"},
    "start_ecutwfc": 30.0, "end_ecutwfc": 50.0, "step_ecutwfc": 10.0, "dual_ratio": 8.0,
    "conv_thr_meV_per_atom": 1.0, "fixed_kmesh": "2,2,2", "koffset": "0,0,0", "nproc": 1,
    **QE_SETTINGS,
}


NO_SCF = {"pw_qe_dyn": 0, "ecutoff_reduce": 0}


CASES = {
    "quick_si_cutoff_scan": {
        "about": "The team's quick inputs: Si, 30..50 Ry step 10, dual 8, 2x2x2 k-mesh.",
        "inputs": QUICK,
        "expect": {
            "outputs": ["convergence_data", "recommended_cutoffs", "outputs_archive"],
            "calls": {
                "pw_qe_dyn": scf_cutoffs(30.0, 40.0, 50.0),
                "ecutoff_reduce": reduced(30.0, 40.0, 50.0),
            },
        },
        "check": check_scan,
    },
    "dual_sets_the_charge_cutoff": {
        "about": "ecutrho follows the dual ratio for every cutoff.",
        "inputs": {**QUICK, "dual_ratio": 4.0},
        "tiers": ("local",),
        "expect": {"calls": {"pw_qe_dyn": scf_cutoffs(30.0, 40.0, 50.0, dual=4.0),
                             "ecutoff_reduce": reduced(30.0, 40.0, 50.0, dual=4.0)}},
    },
    "fixed_kmesh_is_used_for_every_point": {
        "about": "The fixed k-mesh is the same for every cutoff.",
        "inputs": {**QUICK, "fixed_kmesh": "4,4,4"},
        "tiers": ("local",),
        "expect": {"calls": {"pw_qe_dyn": scf_cutoffs(30.0, 40.0, 50.0, kmesh=(4, 4, 4))}},
    },
    "bad_kmesh_is_rejected": {
        "about": "A k-mesh without three integers fails before any SCF node is created.",
        "inputs": {**QUICK, "fixed_kmesh": "2,2"},
        "tiers": ("local",),
        "expect": {"error_code": "INVALID_FIXED_KMESH", "calls": NO_SCF},
    },
    "zero_kmesh_is_rejected": {
        "about": "A k-mesh with a 0 never reaches pw.x.",
        "inputs": {**QUICK, "fixed_kmesh": "2,2,0"},
        "tiers": ("local",),
        "expect": {"error_code": "INVALID_FIXED_KMESH", "calls": NO_SCF},
    },
    "zero_step_is_rejected": {
        "about": "A zero step stops at once (it used to loop forever while building the scan).",
        "inputs": {**QUICK, "step_ecutwfc": 0.0},
        "tiers": ("local",),
        "expect": {"error_code": "INVALID_CUTOFF_SCAN", "calls": NO_SCF},
    },
    "negative_step_is_rejected": {
        "about": "A negative step stops at once.",
        "inputs": {**QUICK, "step_ecutwfc": -10.0},
        "tiers": ("local",),
        "expect": {"error_code": "INVALID_CUTOFF_SCAN", "calls": NO_SCF},
    },
    "end_below_start_is_rejected": {
        "about": "A scan ending below its start stops before any SCF.",
        "inputs": {**QUICK, "end_ecutwfc": 20.0},
        "tiers": ("local",),
        "expect": {"error_code": "INVALID_CUTOFF_SCAN", "calls": NO_SCF},
    },
    "zero_start_is_rejected": {
        "about": "A cutoff of 0 Ry never reaches pw.x.",
        "inputs": {**QUICK, "start_ecutwfc": 0.0},
        "tiers": ("local",),
        "expect": {"error_code": "INVALID_CUTOFF_SCAN", "calls": NO_SCF},
    },
    "single_cutoff_is_rejected": {
        "about": "One cutoff cannot show convergence.",
        "inputs": {**QUICK, "end_ecutwfc": 30.0},
        "tiers": ("local",),
        "expect": {"error_code": "INVALID_CUTOFF_SCAN", "calls": NO_SCF},
    },
    "too_many_cutoffs_are_rejected": {
        "about": "More than 20 cutoffs (here 28: 30..300 step 10) is refused before any paid SCF.",
        "inputs": {**QUICK, "end_ecutwfc": 300.0},
        "tiers": ("local",),
        "expect": {"error_code": "INVALID_CUTOFF_SCAN", "calls": NO_SCF},
    },
    "twenty_cutoffs_are_allowed": {
        "about": "Exactly 20 cutoffs (30..220 step 10) is the limit and runs.",
        "inputs": {**QUICK, "end_ecutwfc": 220.0},
        "tiers": ("local",),
        "expect": {"calls": {"pw_qe_dyn": 20}},
    },
    "fractional_step_has_no_float_drift": {
        "about": "A 0.1 Ry step gives 30.0, 30.1, 30.2, 30.3 exactly (a running sum gave 30.200000000000003).",
        "inputs": {**QUICK, "end_ecutwfc": 30.3, "step_ecutwfc": 0.1},
        "tiers": ("local",),
        "expect": {"calls": {"ecutoff_reduce": lambda calls: calls[0]["ecutwfcs"] == [30.0, 30.1, 30.2, 30.3]}},
    },
    "bad_dual_is_rejected": {
        "about": "The density-cutoff ratio must be positive.",
        "inputs": {**QUICK, "dual_ratio": 0.0},
        "tiers": ("local",),
        "expect": {"error_code": "INVALID_DUAL", "calls": NO_SCF},
    },
    "bad_koffset_is_rejected": {
        "about": "The k-point offset must be three whole numbers.",
        "inputs": {**QUICK, "koffset": "0,0"},
        "tiers": ("local",),
        "expect": {"error_code": "INVALID_KPOINT_OFFSET", "calls": NO_SCF},
    },
}
