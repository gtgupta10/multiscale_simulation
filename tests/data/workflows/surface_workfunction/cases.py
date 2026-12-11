"""surface_workfunction_wf -- bulk build + vc-relax, every termination relaxed, surface energies, work function.

builder_bulk_dyn -> pw_qe_dyn (vc-relax) -> builder_surface_dyn -> surface_workfunction_dyn:
N x pw_qe_dyn (relax) -> surfacetermination_reduce -> pw_qe_dyn (scf) -> wf_postprocessing_wf_dyn.

Local tier (free): every task is faked and the dynamic's graph code runs for real.
The surface-builder fake returns three terminations the way the task names them
(slab_m111_t0.cif as the primary file; slab_m111_t1_cif, slab_m111_t2_cif and one
non-CIF file in additional_files), so the cases can check that each termination is
relaxed once, in order, and that only CIFs are used. The reducer fake reports a
recognisable cell length (23.5 A) to show it reaches the work-function step. Default
fake files are named <task>__<output>__<n>: the slab builder must receive pw_qe call
0's relaxed structure, the SCF the reducer's chosen slab.
Hardware: one set of five inputs. Every QE step gets the user's cpu/mem/gpu/storage,
the work-function step the same without a GPU; the builders keep their defaults, the
reducer gets none, and timeout_minutes reaches no task -- see hardware_routing.
Flyte tier (paid): Al fcc shortcut, Al(111) slab >= 6 A thick with 10 A vacuum, 25 Ry
cutoff, 4x4x4 bulk and 4x4x1 slab meshes, 2 CPUs / 4 GiB / 2 GiB storage. Kept small on
purpose: the CI job runs every touched case within 2 h.
"""

import math

from _lib.cases import Fixture

MODULE = "matterv1_wf_surface_workfunction"
WORKFLOW = "surface_workfunction_wf"
FLYTE = {"timeout_minutes": 60}


def _slab(name):
    return Fixture(name, make=lambda p: p.write_text(f"fake slab {name}\n", encoding="utf-8"))


THREE_TERMINATIONS = {
    "builder_surface_dyn": {
        "primary_slab_file": _slab("slab_m111_t0.cif"),
        "additional_files": {
            "slab_m111_t2_cif": _slab("slab_m111_t2.cif"),
            "slab_m111_t1_cif": _slab("slab_m111_t1.cif"),
            "slab_m111_t1_extxyz": _slab("slab_m111_t1.extxyz"),
        },
        "formula": "Al3",
    },
    "surfacetermination_reduce": {"best_cell_c_ang": 23.5, "best_termination": "slab_m111_t1"},
}
LOCAL = {"fakes": THREE_TERMINATIONS}

PSEUDOS = {"Al": "Al.pbe-n-kjpaw_psl.1.0.0.UPF"}
SYSTEM = {"ecutwfc": 25.0, "ecutrho": 200.0, "occupations": "smearing", "smearing": "mv",
          "degauss": 0.02, "input_dft": None, "vdw_corr": None, "nspin": 1,
          "lda_plus_u": False, "Hubbard_U": None, "advanced_parameters": None}
BULK_K = {"auto_detect": False, "kx": 4, "ky": 4, "kz": 4, "koffset": "0,0,0"}
SLAB_K = {"auto_detect": False, "kx": 4, "ky": 4, "kz": 1, "koffset": "0,0,0"}
MILLER = {"miller": "1 1 1", "min_slab_size": 6.0, "vacuum": 10.0, "center_slab": True,
          "in_unit_planes": False, "symmetrize": True, "all_terminations": True, "shift": None,
          "max_normal_search": 2, "primitive": True, "reorient_lattice": True}
SMALL = {
    "shortcut": {"element": "Al", "crystal": "fcc", "alat": None, "alat_c": None},
    "miller_params": MILLER,
    "pseudopotentials_map": PSEUDOS,
    "system_params": SYSTEM,
    "bulk_qe_kpoints": BULK_K,
    "slab_qe_kpoints": SLAB_K,
    "cpu_request": "2", "mem_request": 4, "ephemeral_storage_request": 2,
}
LABELS = ["slab_m111_t0", "slab_m111_t1", "slab_m111_t2"]
N_QE = 1 + len(LABELS) + 1          # bulk vc-relax, one relax per termination, SCF


# ---- local checks over the recorded calls ----------------------------------
def _name(file):
    return str(getattr(file, "remote_source", None) or file.path).replace("\\", "/").rsplit("/", 1)[-1]


def _mesh(call):
    k = call.get("qe_kpoints")
    return None if k is None else (k.auto_detect, k.kx, k.ky, k.kz)


def qe_graph(calls):
    assert len(calls) == N_QE, len(calls)
    bulk, relaxes, scf = calls[0], calls[1:-1], calls[-1]
    assert bulk["calculation_mode"] == "vc-relax"
    assert _name(bulk["input_file"]) == "builder_bulk_dyn__structure_file__0"
    assert [c["calculation_mode"] for c in relaxes] == ["relax"] * len(LABELS)
    assert [_name(c["input_file"]) for c in relaxes] == [f"{label}.cif" for label in LABELS], \
        "one relaxation per CIF termination, in termination order"
    assert len({c["output_dir"] for c in calls}) == N_QE, "every QE step writes its own folder"
    assert scf["calculation_mode"] == "scf"
    assert _name(scf["input_file"]) == "surfacetermination_reduce__best_slab_structure__0", \
        "the SCF runs on the reducer's chosen slab"
    assert all(c["pseudopotentials_map"] == PSEUDOS for c in calls), "one set of pseudopotentials"
    assert {c["system_params"].ecutwfc for c in calls} == {25.0}, "one cutoff for bulk and slabs"


def meshes(bulk_mesh, slab_mesh):
    def check(calls):
        assert _mesh(calls[0]) == bulk_mesh, _mesh(calls[0])
        assert {_mesh(c) for c in calls[1:]} == {slab_mesh}, {_mesh(c) for c in calls[1:]}
    return check


def slab_builder(calls):
    (c,) = calls
    assert _name(c["input_file"]) == "pw_qe_dyn__relaxed_structure__0", "slabs are cut from the relaxed bulk"
    assert c["miller_params"].miller == "1 1 1" and c["miller_params"].vacuum == 10.0
    assert c["out_config"].output_formats == "cif" and c["out_config"].write_all_terminations


def reducer(calls):
    (c,) = calls
    assert c["termination_labels"] == LABELS, c["termination_labels"]
    assert [_name(f) for f in c["slab_results_metadata"]] == \
        [f"pw_qe_dyn__results_metadata__{i}" for i in (1, 2, 3)]
    assert [_name(f) for f in c["slab_output_files"]] == [f"pw_qe_dyn__output_file__{i}" for i in (1, 2, 3)]
    assert _name(c["bulk_results_metadata"]) == "pw_qe_dyn__results_metadata__0"
    assert _name(c["bulk_output_file"]) == "pw_qe_dyn__output_file__0"
    assert c["material_name"] == "Al3"


def work_function(nproc):
    def check(calls):
        (c,) = calls
        assert _name(c["scf_outdir"]) == f"pw_qe_dyn__outdir__{N_QE - 1}"
        assert _name(c["scf_pw_out"]) == f"pw_qe_dyn__output_file__{N_QE - 1}"
        assert c["scf_prefix"] == "pwscf"
        assert c["cell_c_ang"] == 23.5, "the chosen slab's cell length reaches pp.x/average.x"
        assert c["nproc"] == nproc and c["gpu_request"] == 0
    return check


# The user's hardware: every value differs from every task default, so a leak shows.
USER_HW = {"cpu_request": "3", "mem_request": 5, "gpu_request": 1, "ephemeral_storage_request": 3}


def user_hardware(n_calls):
    def check(calls):
        assert len(calls) == n_calls, len(calls)
        for i, c in enumerate(calls):
            got = {f: c.get(f, "<not given>") for f in USER_HW}
            assert got == USER_HW, (i, got)
            assert c.get("timeout_minutes") is None, (i, "timeout_minutes forwarded")
    return check


def wf_hardware(calls):
    (c,) = calls
    got = {f: c.get(f) for f in USER_HW}
    assert got == {**USER_HW, "gpu_request": 0}, got
    assert c.get("timeout_minutes") is None


def builder_defaults(calls):
    """The builders are given no hardware: they run with their own task defaults."""
    for c in calls:
        assert not set(c) & {*USER_HW, "timeout_minutes"}, sorted(c)


def no_hardware(calls):
    for c in calls:
        assert not set(c) & {*USER_HW, "timeout_minutes"}, sorted(c)


# ---- Flyte checks over real outputs -----------------------------------------
def check_al(result):
    labels, gammas = result.value("termination_labels"), result.value("surface_energies_J_m2")
    assert labels and len(labels) == len(gammas), (labels, gammas)
    assert result.value("best_termination") in labels
    gamma = result.value("best_surface_energy_J_m2")
    assert 0.3 < gamma < 1.6, f"Al(111) surface energy {gamma} J/m^2 (PBE ~0.7-0.8, exp. ~1.1)"
    phi = result.value("work_function_eV")
    assert 3.5 < phi < 5.0, f"Al(111) work function {phi} eV (PBE ~4.0-4.2, exp. ~4.24)"
    assert result.value("bulk_energy_per_atom_eV") < 0
    assert result.file("best_slab_structure").stat().st_size > 0
    assert result.file("work_function_html").stat().st_size > 0
    assert math.isfinite(gamma) and math.isfinite(phi)


CASES = {
    "al111_cheap": {
        "about": "Al: bulk vc-relax, Al(111) terminations relaxed and ranked, work function of the best.",
        "inputs": SMALL,
        "expect": {
            "outputs": ["best_termination", "best_surface_energy_J_m2", "work_function_eV", "best_slab_structure"],
            "calls": {
                "builder_bulk_dyn": 1,
                "pw_qe_dyn": lambda calls: qe_graph(calls) or meshes((False, 4, 4, 4), (False, 4, 4, 1))(calls),
                "builder_surface_dyn": slab_builder,
                "surfacetermination_reduce": reducer,
                "wf_postprocessing_wf_dyn": work_function(1),
            },
        },
        "check": check_al,
    },
    "slab_kz_set_to_one": {
        "about": "A hand-set slab mesh with kz > 1 runs with kz = 1; the bulk mesh is untouched.",
        "inputs": {**SMALL, "slab_qe_kpoints": {**SLAB_K, "kx": 5, "ky": 5, "kz": 5}},
        "tiers": ("local",),
        "expect": {"calls": {"pw_qe_dyn": meshes((False, 4, 4, 4), (False, 5, 5, 1))}},
    },
    "auto_detected_meshes_pass_through": {
        "about": "Auto-detect meshes reach the QE steps unchanged (the task picks bulk / slab meshes).",
        "inputs": {**SMALL, "bulk_qe_kpoints": None,
                   "slab_qe_kpoints": {"auto_detect": True, "kx": 6, "ky": 6, "kz": 6, "koffset": "0,0,0"}},
        "tiers": ("local",),
        "expect": {"calls": {"pw_qe_dyn": meshes(None, (True, 6, 6, 6))}},
    },
    "single_termination": {
        "about": "A plane with one termination: one relaxation, labelled from the builder's file name.",
        "inputs": SMALL,
        "tiers": ("local",),
        "local": {"fakes": {
            "builder_surface_dyn": {"primary_slab_file": _slab("slab_m100_t0.cif"), "additional_files": {},
                                    "formula": "Al2"},
            "surfacetermination_reduce": {"best_cell_c_ang": 23.5},
        }},
        "expect": {"calls": {
            "pw_qe_dyn": 3,
            "surfacetermination_reduce": lambda calls: calls[0]["termination_labels"] == ["slab_m100_t0"],
        }},
    },
    "hardware_routing": {
        "about": "The one hardware set reaches every QE step (bulk, slabs, SCF) and pp.x without a GPU; "
                 "builders keep their defaults, the reducer gets none, no task gets the timeout.",
        "inputs": {**SMALL, **USER_HW, "timeout_minutes": 45, "nproc": 2},
        "tiers": ("local",),
        "expect": {"calls": {
            "builder_bulk_dyn": builder_defaults,
            "builder_surface_dyn": builder_defaults,
            "pw_qe_dyn": user_hardware(N_QE),
            "surfacetermination_reduce": no_hardware,
            "wf_postprocessing_wf_dyn": lambda calls: wf_hardware(calls) or work_function(2)(calls),
        }},
    },
}
