"""bands_qe -- band structure, DOS and band gap from a finished pw.x SCF. Cases for both tiers.

Every case starts from the shared Si SCF run (tests/data/shared/qe/scf_si_for_workfunction:
2-atom diamond Si, PBE PAW, 20 Ry, 1x1x1 k-mesh) and ``si_scf.pwi``, an input
that matches it (same prefix, structure, pseudopotential and cutoffs). The SCF is
deliberately coarse, so the cases check that the routes run and the outputs are
consistent, not the value of the silicon gap. Each success case finishes in
well under a minute on 2 cores. The aborts run a dense DOS mesh so pw.x is still
busy: ``pytest local --task bands_qe -m lifecycle``.
"""

import math

from _lib.cases import Fixture


CORE = "bands_qe"
ENTRYPOINT = "bands_qe_dyn"

WRAPPER_ONLY = {"cpu_request", "mem_request", "gpu_request", "ephemeral_storage_request"}

LOCAL = {"env": {"OMP_NUM_THREADS": "1"}}

RESOURCES = {"cpu_request": "2", "mem_request": 4, "ephemeral_storage_request": 2, "gpu_request": 0}
SCF_OUTDIR = Fixture("qe/scf_si_for_workfunction/outdir", kind="dir", shared=True)
SCF_INPUT = Fixture("si_scf.pwi")
RECOVERY_METADATA = "job_metadata/results_metadata.json"
# Diamond (FCC) standard path from the lattice.
FCC_PATH = "GXWKGLUWLK,UX"


def _inputs(**changes):
    """The smallest useful run: 30 k-points along the path, a 4x4x4 DOS mesh."""
    base = {
        **RESOURCES,
        "scf_outdir": SCF_OUTDIR,
        "scf_input_file": SCF_INPUT,
        "calculation": "bands_and_dos",
        "bands_params": {"npoints": 30},
        "dos_params": {"kmesh": "4,4,4", "delta_e_eV": 0.05, "projected": True},
        "nproc": 2,
    }
    base.update(changes)
    return base


def _success(about, expect, check=None, **changes):
    return {"about": about, "inputs": _inputs(**changes), "expect": expect, "check": check or check_bands}


def _error(about, code, **changes):
    return {"about": about, "inputs": _inputs(**changes), "expect": {"error_code": code}}


def _wrapper_error(about, code, **changes):
    return {**_error(about, code, **changes), "tiers": ("flyte",)}


# --------------------------------------------------------------------------
# checks
# --------------------------------------------------------------------------
def _assert_gap(meta, result):
    """The returned gap agrees with the metadata and is physically sensible."""
    assert meta["gap_type"] in ("direct", "indirect", "metal", "unknown"), meta["gap_type"]
    if meta["gap_type"] == "metal":
        assert meta["band_gap_eV"] == 0.0, meta
    elif meta["gap_type"] in ("direct", "indirect"):
        assert 0.0 < meta["band_gap_eV"] < 20.0, meta
    assert math.isfinite(meta["fermi_energy_eV"]), meta
    assert meta["scf"]["nelec"] == 8.0, meta["scf"]
    assert meta["nbnd"] >= 8, meta  # 4 occupied + at least 4 empty


def check_bands(result):
    """Every requested route ran: its plot, CSV and metadata series exist and agree."""
    want = result.expect
    meta = result.json("job_metadata")
    assert meta["success"] is True, meta
    assert "error_code" not in meta, meta
    assert meta["calculation"] == want["calculation"], meta
    assert meta["qe_prefix"] == "pwscf" and meta["n_atoms"] == 2, meta
    _assert_gap(meta, result)
    if "nbnd" in want:
        assert meta["nbnd"] == want["nbnd"], meta

    if want["calculation"] in ("bands", "bands_and_dos"):
        bs = meta["band_structure"]
        assert bs["path"] == want.get("path", FCC_PATH), bs["path"]
        assert bs["npoints"] == len(bs["k_distance"]) == len(bs["kpoints_crystal"]), bs["npoints"]
        assert abs(bs["npoints"] - want.get("npoints", 30)) <= 2, bs["npoints"]
        assert all(b >= a for a, b in zip(bs["k_distance"], bs["k_distance"][1:]))
        bands = bs["spin_channels"][0]["bands_eV"]
        assert len(bands) == meta["nbnd"], len(bands)
        assert all(len(band) == bs["npoints"] and all(math.isfinite(e) for e in band) for band in bands)
        assert bs["special_points"]["labels"][0] == "Γ", bs["special_points"]
        assert "<svg" in result.text("band_structure_plot")
        csv_lines = result.text("band_structure_csv").strip().splitlines()
        assert csv_lines[0].startswith("k_distance,k1,k2,k3,label,band_1"), csv_lines[0]
        assert len(csv_lines) == bs["npoints"] + 1, len(csv_lines)
    else:
        assert "band_structure" not in meta, sorted(meta)
        assert not result.has("band_structure_plot")
        assert not result.has("band_structure_csv")

    if want["calculation"] in ("dos", "bands_and_dos"):
        dos = meta["dos"]
        assert dos["kmesh"] == want.get("kmesh", [4, 4, 4]), dos["kmesh"]
        assert len(dos["energy_eV"]) == len(dos["dos"]) > 10, len(dos["energy_eV"])
        assert all(v >= 0 for v in dos["dos"]), "negative DOS"
        assert max(dos["dos"]) > 0, "the DOS is zero everywhere"
        # Integrated DOS at the top of the energy range counts every computed state.
        assert dos["integrated_dos"][-1] > 0, dos["integrated_dos"][-1]
        assert "<svg" in result.text("dos_plot")
        assert result.text("dos_csv").startswith("energy_eV,dos,integrated_dos")
        if want.get("projected", True):
            pdos = meta["pdos"]
            assert "Si_s" in pdos["projections"] and "Si_p" in pdos["projections"], sorted(pdos["projections"])
            assert len(pdos["total"]) == len(pdos["energy_eV"]), len(pdos["total"])
            assert result.text("pdos_csv").startswith("energy_eV,total,Si_")
        else:
            assert "pdos" not in meta, sorted(meta)
            assert not result.has("pdos_csv")
    else:
        assert "dos" not in meta, sorted(meta)
        assert not result.has("dos_plot")
        assert not result.has("pdos_csv")

    if result.tier == "local":
        assert "[ENGINE]" in result.logs  # engine output streamed live
        files = sorted(path.name for path in result.dir("qe_files").iterdir())
        if want["calculation"] != "dos":
            assert {"bands.in", "bands.out"} <= set(files), files
        if want["calculation"] != "bands":
            assert {"nscf.in", "nscf.out", "dos.in", "dos.out", "dos.dat"} <= set(files), files
        if not want.get("checkpointing"):
            assert not result.published(), "a successful run must publish no recovery output"


def check_engine_failure(result):
    """pw.x stopped after starting: the run succeeds with QE_RUN_FAILED and returns its files."""
    meta = result.json("job_metadata")
    assert meta["success"] is False, meta
    assert meta["error_code"] == "QE_RUN_FAILED", meta
    assert meta["error_message"], meta
    assert "band_structure" not in meta, sorted(meta)
    assert not result.has("band_structure_plot")
    if result.tier == "local":
        bands_out = result.dir("qe_files") / "bands.out"
        assert bands_out.is_file() and bands_out.stat().st_size > 0


def check_recovered(result):
    """Recovered QE inputs and output after an abort during the DOS mesh calculation."""
    nscf_in = result.partial_bytes("qe_files/nscf.in")
    assert nscf_in and b"tetrahedra_opt" in nscf_in, "qe_files/nscf.in was not recovered"
    nscf_out = result.partial_bytes("qe_files/nscf.out")
    assert nscf_out and b"Band Structure Calculation" in nscf_out, "nscf.out lacks the nscf start"
    if result.tier == "local":
        # dos.x never started, so neither the DOS nor its plot exists.
        assert not (result.partial_root / "dos_plot").exists()
        assert not (result.partial_root / "dos_csv").exists()


# --------------------------------------------------------------------------
# cases
# --------------------------------------------------------------------------
# A dense mesh keeps pw.x busy in the nscf step past every abort point.
LIFECYCLE_INPUTS = _inputs(calculation="dos", dos_params={"kmesh": "40,40,40", "projected": False})
TERMINATED = {
    "success": False,
    "error_code": "TASK_TERMINATED",
    "termination_signal": 15,
    "interrupted_stage": "nscf_calculation",
    "n_atoms": 2,
    "calculation": "dos",
    "qe_prefix": "pwscf",
}

CASES = {
    # --- success routes --------------------------------------------------
    "bands_and_dos_default": _success(
        "Band structure along the standard FCC path, then DOS and projected DOS; the default route.",
        {"calculation": "bands_and_dos"},
        timeout_minutes=30,
    ),
    "bands_only_custom_path": _success(
        "Band structure only, along a user path with a jump between segments.",
        {"calculation": "bands", "path": "GXW,LG", "npoints": 40},
        calculation="bands", bands_params={"kpath": "GXW,LG", "npoints": 40},
    ),
    "dos_only_without_projection": _success(
        "DOS only with the default mesh (twice the SCF mesh: 2x2x2) and no projwfc.x.",
        {"calculation": "dos", "kmesh": [2, 2, 2], "projected": False},
        calculation="dos", dos_params={"projected": False},
    ),
    "explicit_nbnd": _success(
        "A user band count above the automatic one.",
        {"calculation": "bands", "nbnd": 12},
        calculation="bands", nbnd=12,
    ),
    "checkpointing_on": _success(
        "A successful run with periodic checkpointing enabled still returns the final files.",
        {"calculation": "bands_and_dos", "checkpointing": True},
        checkpointing=True, checkpoint_interval_minutes=1,
    ),

    # --- engine failures -------------------------------------------------
    "bands_engine_failure_returns_files": {
        "about": "More bands than plane waves stop pw.x after it started; the run succeeds with "
                 "QE_RUN_FAILED. (Verify on the local tier: relies on pw.x rejecting nbnd 400 here.)",
        "inputs": _inputs(calculation="bands", nbnd=400),
        "expect": {},
        "check": check_engine_failure,
    },

    # --- structured user errors (core task validates; both tiers) ----------
    "missing_scf_outdir": _error(
        "The SCF output folder is required.", "MISSING_SCF_OUTDIR", scf_outdir=None,
    ),
    "missing_scf_input_file": _error(
        "The SCF input file is required.", "MISSING_SCF_INPUT_FILE", scf_input_file=None,
    ),
    "scf_outdir_without_save_folder": _error(
        "A folder without a <prefix>.save folder is not a pw.x output.",
        "INVALID_SCF_OUTDIR", scf_outdir=Fixture("outdir_without_save", kind="dir"),
    ),
    "unreadable_scf_input": _error(
        "A file that is not a pw.x input is a user error.",
        "INVALID_SCF_INPUT_FILE", scf_input_file=Fixture("not_an_input.pwi"),
    ),
    "relax_input_rejected": _error(
        "A relaxation input holds the starting geometry, so it is rejected.",
        "SCF_INPUT_NOT_SCF", scf_input_file=Fixture("si_relax.pwi"),
    ),
    "gamma_scf_rejected": _error(
        "An SCF run with K_POINTS gamma cannot be continued.",
        "UNSUPPORTED_SCF_KPOINTS", scf_input_file=Fixture("si_gamma.pwi"),
    ),
    "input_from_another_run": _error(
        "An input with a different number of atoms than the SCF output is rejected.",
        "SCF_FILES_MISMATCH", scf_input_file=Fixture("si_one_atom.pwi"),
    ),
    "pseudopotential_not_in_outdir": _error(
        "A pseudopotential named in the input but absent from the .save folder is rejected.",
        "MISSING_PSEUDOPOTENTIALS", scf_input_file=Fixture("si_other_pseudo.pwi"),
    ),
    "unknown_special_point": _error(
        "A special point the FCC lattice does not have.",
        "INVALID_KPATH", bands_params={"kpath": "GQZ", "npoints": 30},
    ),
    "malformed_kpath": _error(
        "Path text with characters other than letters, digits and commas.",
        "INVALID_KPATH", bands_params={"kpath": "G-X", "npoints": 30},
    ),
    "too_few_path_points": _error(
        "The path needs at least 20 k-points.",
        "INVALID_BANDS_PARAMETERS", bands_params={"npoints": 5},
    ),
    "invalid_dos_mesh": _error(
        "The DOS mesh needs three whole numbers.",
        "INVALID_DOS_PARAMETERS", dos_params={"kmesh": "8,8"},
    ),
    "invalid_dos_step": _error(
        "The DOS energy step must be from 0.001 to 1 eV.",
        "INVALID_DOS_PARAMETERS", dos_params={"kmesh": "4,4,4", "delta_e_eV": 5.0},
    ),
    "nbnd_below_occupied": _error(
        "A band count that does not reach the conduction band (Si has 4 occupied bands).",
        "INVALID_NBND", nbnd=4,
    ),
    "invalid_process_count": _error(
        "MPI processes must be a positive whole number.",
        "INVALID_PARALLEL_SETTINGS", nproc=0,
    ),
    "invalid_checkpoint_interval": _error(
        "The checkpoint interval must be a whole number of at least 1 minute.",
        "INVALID_CHECKPOINT_SETTINGS", checkpointing=True, checkpoint_interval_minutes=0,
    ),

    # --- structured user errors only the @dynamic wrapper raises -----------
    "gpu_requested": _wrapper_error(
        "The task runs on CPU only; a GPU request is rejected before any pod starts.",
        "INVALID_RESOURCE_REQUEST", gpu_request=1,
    ),
    "processes_times_threads_above_cores": _wrapper_error(
        "MPI processes times threads above the requested CPUs is rejected.",
        "INVALID_RESOURCE_REQUEST", nproc=2, threads=2,
    ),

    # --- lifecycle: abort the DOS mesh calculation, check what survives -----
    "manual_abort": {
        "about": "A user abort during the nscf step stops pw.x cleanly and publishes the QE files.",
        "group": "lifecycle",
        "inputs": LIFECYCLE_INPUTS,
        "abort": {"source": "manual", "after_log": "Band Structure Calculation",
                  "process": "pw.x", "after_seconds": 90},
        "expect": {
            "exit_code": 143,
            "logs": ["Received signal 15", "Requested a clean QE stop"],
            "partial": {RECOVERY_METADATA: TERMINATED},
        },
        "check": check_recovered,
    },
    "backend_timeout_abort": {
        "about": "The platform aborts at T=1 min while pw.x computes the DOS mesh.",
        "group": "lifecycle",
        "inputs": {**LIFECYCLE_INPUTS, "timeout_minutes": 1},
        "abort": {"source": "backend_timeout", "after_log": "Band Structure Calculation",
                  "process": "pw.x", "timeout_minutes": 1},
        "expect": {
            "exit_code": 143,
            "partial": {RECOVERY_METADATA: TERMINATED},
        },
        "check": check_recovered,
    },
}
