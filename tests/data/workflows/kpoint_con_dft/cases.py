"""kpoint_con_dft_wf -- parallel k-point convergence scan (pw_qe fan-out + reducer).

Pilot table for the workflow tier. The quick case is the team's existing
workflows/wf_kpoint_con_dft/test_inputs_quick.json, unchanged: Si diamond,
meshes 2..6 step 2, a loose 5 meV/atom threshold.

Note: the workflow imports matterv1_kpointconv_reduce, a reducer task that lives
in tasks/reducers/kpointconv_reduce/ (legacy code, not yet migrated to the
production template).

Local tier (free): the workflow's graph code runs with pw_qe_dyn and the reducer
faked, so the cases check the scan it builds -- which meshes, in which order,
and what the reducer receives. Cases marked tiers=("local",) cost nothing.

Added 2026-11-23 with the input validation: every bad scan setting stops with its
user error code before any SCF node is created (a range starting at 0 used to send
a 0x0x0 mesh to pw.x), at most 20 meshes, listed duplicates run once.
"""

from _lib.cases import Fixture

MODULE = "matterv1_wf_kpoint_con_dft"
WORKFLOW = "kpoint_con_dft_wf"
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


def _meshes(calls):
    return [(c["qe_kpoints"].kx, c["qe_kpoints"].ky, c["qe_kpoints"].kz) for c in calls]


def scf_meshes(*want):
    """expect.calls check: one SCF node per mesh, in this order, each a plain SCF."""
    def check(calls):
        assert _meshes(calls) == list(want), _meshes(calls)
        assert all(c["calculation_mode"] == "scf" for c in calls)
        assert len({c["output_dir"] for c in calls}) == len(calls), "output_dir must differ per mesh"
    return check


def reduced(*meshes, structure_type):
    def check(calls):
        (call,) = calls
        assert call["meshes"] == list(meshes), call["meshes"]
        assert len(call["results_metadata"]) == len(meshes)
        assert call["structure_type_used"] == structure_type
    return check


def check_scan(result):
    meshes = result.value("k_meshes")
    energies = result.value("energies_per_atom_eV")
    deltas = result.value("delta_meV_per_atom")
    assert len(meshes) == len(energies) == 3, (meshes, energies)  # k = 2, 4, 6
    assert all(isinstance(e, float) for e in energies), energies
    assert len(deltas) == len(meshes), deltas
    assert result.text("recommended_kpoints").strip()
    assert result.file("convergence_data").stat().st_size > 0
    assert result.uri("outputs_archive").startswith(("gs://", "s3://"))


QUICK = {
    "cpu_request": "1", "mem_request": 4, "gpu_request": 0,
    "input_file": Fixture("pw_qe/Si.cif", shared=True),
    "structure_type": "bulk", "scan_mode": "range",
    "k_start": 2, "k_end": 6, "k_step": 2, "koffset": "0,0,0",
    "conv_thr_meV_per_atom": 5.0, "nproc": 1,
    "pseudopotentials_map": {"Si": "Si.pbe-n-kjpaw_psl.1.0.0.UPF"},
    **QE_SETTINGS,
}


NO_SCF = {"pw_qe_dyn": 0, "kpointconv_reduce": 0}
UNREADABLE = Fixture("not_a_structure.cif",
                     make=lambda p: p.write_text("this is not a crystal structure\n", encoding="utf-8"))


CASES = {
    "quick_si_range_scan": {
        "about": "The team's quick inputs: Si diamond, k 2..6 step 2, 5 meV/atom.",
        "inputs": QUICK,
        "expect": {
            "outputs": ["convergence_data", "recommended_kpoints", "outputs_archive"],
            "calls": {
                "pw_qe_dyn": scf_meshes((2, 2, 2), (4, 4, 4), (6, 6, 6)),
                "kpointconv_reduce": reduced("2,2,2", "4,4,4", "6,6,6", structure_type="bulk"),
            },
        },
        "check": check_scan,
    },
    "slab_meshes_keep_kz_1": {
        "about": "A slab scan never samples k along the vacuum direction.",
        "inputs": {**QUICK, "structure_type": "slab"},
        "tiers": ("local",),
        "expect": {"calls": {
            "pw_qe_dyn": scf_meshes((2, 2, 1), (4, 4, 1), (6, 6, 1)),
            "kpointconv_reduce": reduced("2,2,1", "4,4,1", "6,6,1", structure_type="slab"),
        }},
    },
    "list_mode_sorted_by_density": {
        "about": "An explicit mesh list runs one node per mesh, densest last.",
        "inputs": {**QUICK, "scan_mode": "list", "k_points_list": ["6,6,6", "2,2,2", "4,4,2"]},
        "tiers": ("local",),
        "expect": {"calls": {"pw_qe_dyn": scf_meshes((2, 2, 2), (4, 4, 2), (6, 6, 6))}},
    },
    "auto_detects_bulk": {
        "about": "structure_type='auto' builds Si with ASE at graph time and finds bulk.",
        "inputs": {**QUICK, "structure_type": "auto"},
        "tiers": ("local",),
        "expect": {"calls": {"kpointconv_reduce": reduced("2,2,2", "4,4,4", "6,6,6",
                                                          structure_type="bulk")}},
    },
    "empty_range_is_rejected": {
        "about": "k_end below k_start fails before any SCF node is created.",
        "inputs": {**QUICK, "k_start": 6, "k_end": 2},
        "tiers": ("local",),
        "expect": {"error_code": "INVALID_KPOINT_SCAN", "calls": NO_SCF},
    },
    "zero_start_is_rejected": {
        "about": "A range starting at 0 never sends a 0x0x0 mesh to pw.x.",
        "inputs": {**QUICK, "k_start": 0},
        "tiers": ("local",),
        "expect": {"error_code": "INVALID_KPOINT_SCAN", "calls": NO_SCF},
    },
    "zero_step_is_rejected": {
        "about": "A zero step stops before any SCF.",
        "inputs": {**QUICK, "k_step": 0},
        "tiers": ("local",),
        "expect": {"error_code": "INVALID_KPOINT_SCAN", "calls": NO_SCF},
    },
    "too_many_meshes_are_rejected": {
        "about": "More than 20 meshes (here 25: k 1..25) is refused before any paid SCF.",
        "inputs": {**QUICK, "k_start": 1, "k_end": 25, "k_step": 1},
        "tiers": ("local",),
        "expect": {"error_code": "INVALID_KPOINT_SCAN", "calls": NO_SCF},
    },
    "single_mesh_is_rejected": {
        "about": "One mesh cannot show convergence.",
        "inputs": {**QUICK, "k_start": 4, "k_end": 4},
        "tiers": ("local",),
        "expect": {"error_code": "INVALID_KPOINT_SCAN", "calls": NO_SCF},
    },
    "listed_duplicates_run_once": {
        "about": "A mesh listed twice (with different spacing) runs once.",
        "inputs": {**QUICK, "scan_mode": "list", "k_points_list": ["4,4,4", "2,2,2", "4, 4, 4"]},
        "tiers": ("local",),
        "expect": {"calls": {"pw_qe_dyn": scf_meshes((2, 2, 2), (4, 4, 4))}},
    },
    "listed_zero_mesh_is_rejected": {
        "about": "A listed mesh with a 0 is refused.",
        "inputs": {**QUICK, "scan_mode": "list", "k_points_list": ["2,2,0", "4,4,4"]},
        "tiers": ("local",),
        "expect": {"error_code": "INVALID_KPOINT_SCAN", "calls": NO_SCF},
    },
    "bad_scan_mode_is_rejected": {
        "about": "Only range and list scans exist.",
        "inputs": {**QUICK, "scan_mode": "auto"},
        "tiers": ("local",),
        "expect": {"error_code": "INVALID_SCAN_MODE", "calls": NO_SCF},
    },
    "bad_structure_type_is_rejected": {
        "about": "The structure type is auto, bulk or slab.",
        "inputs": {**QUICK, "structure_type": "wire"},
        "tiers": ("local",),
        "expect": {"error_code": "INVALID_STRUCTURE_TYPE", "calls": NO_SCF},
    },
    "bad_koffset_is_rejected": {
        "about": "The k-point offset must be three whole numbers.",
        "inputs": {**QUICK, "koffset": "0,0"},
        "tiers": ("local",),
        "expect": {"error_code": "INVALID_KPOINT_OFFSET", "calls": NO_SCF},
    },
    "missing_structure_is_rejected": {
        "about": "Without an uploaded structure nothing can be scanned.",
        "inputs": {**QUICK, "input_file": None},
        "tiers": ("local",),
        "expect": {"error_code": "MISSING_STRUCTURE_INPUT", "calls": NO_SCF},
    },
    "unreadable_structure_for_auto_is_rejected": {
        "about": "Auto-detection on a file ASE cannot read stops with a user error, not a traceback.",
        "inputs": {**QUICK, "structure_type": "auto", "input_file": UNREADABLE},
        "tiers": ("local",),
        "expect": {"error_code": "INVALID_STRUCTURE_INPUT", "calls": NO_SCF},
    },
}
