"""
Work Function Post-Processing — Flyte Workflow
===============================================

Takes the completed pw.x SCF output (outdir + prefix) and runs the
remaining work-function pipeline end to end:

    Work function  Phi = V_vacuum - E_Fermi

Required QE calculation chain (this module covers steps 2-4 only):
-------------------------------------------------------------------
  [SCF already done by matterv1_pw_qe]
  2. pp.x       ->  electrostatic potential (v_bare + v_H + v_xc)
  3. average.x  ->  planar-average potential -> vacuum level
  4. parse_wf.py ->  extract Phi = V_vac - E_Fermi + interactive plot

Inputs expected from the upstream SCF task
------------------------------------------
  * scf_outdir   -- path to the SCF outdir (the ./tmp folder written by pw.x)
  * scf_prefix   -- QE prefix used in the SCF run (must match what pw.x wrote)
  * scf_pw_out   -- the pw.x stdout file (contains 'the Fermi energy is ...')
  * cell_angstrom-- c-axis length of the slab in Angstrom (for average.x)

Features
--------
* runs pp.x (via mpirun) and average.x itself -- no separate run script,
  this task is the whole post-processing pipeline
* parse_wf.py (sibling module, imported directly) turns the raw pp.x/
  average.x output into work_function_result.txt/json and a self-contained
  interactive HTML plot -- no shelling out to a script
* macroscopic averaging window auto-set from cell_angstrom / n_layers
  or overridden by macroscopic_average_window
* full Flyte task / dynamic-workflow integration with resource overrides
* local CLI testing via argparse (no Flyte cluster needed, still runs
  pp.x/average.x -- they must be on PATH)

Production lifecycle
--------------------
* Inputs added (all optional, default None): timeout_minutes (logged only;
  the platform backend owns the run-time limit), checkpointing (periodic
  saving of partial results, disabled by default) and
  checkpoint_interval_minutes (minutes between saves when it is on).
* Output added: job_metadata (pp_metadata.json), written on every run with
  ``success`` and, on failure or abort, ``error_code``.
* Termination recovery: on manual or backend abort (SIGTERM) pp.x/average.x
  are stopped and the inputs, logs, results and job_metadata written so far
  are uploaded to ``partial_results/<execution_id>/<node_id>/<output_name>/``.

# For Local Testing with Docker (run from this task's folder)
docker run -it --rm \
  -v $(pwd):/workspace \
  -v "$(git rev-parse --show-toplevel)/common/utils":/utils \
  -w /workspace \
  REGISTRY/matter-flyte-tasks/qe_cpu:v2 \
  /bin/bash -c 'export PYTHONPATH=$PYTHONPATH:/; exec /bin/bash'

# Then inside the container:
python matterv1_workfunction_qe.py --scf-outdir <outdir> --scf-pw-out <espresso.pwo> \
  --scf-prefix pwscf --cell-c <c in Angstrom>

# For Registration (from the repository root; packs the task with common/utils)
common/dev/register.sh tasks/quantum_simulation/plane_wave_dft/dft_work_function/matterv1_workfunction_qe.py
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, ContextManager, NamedTuple, Optional

from flytekit import task, dynamic, Resources
from flytekit.types.directory import FlyteDirectory
from flytekit.types.file import FlyteFile

from utils.process_logging import run_streaming_command
from utils.resources import build_user_resources
from utils.task_errors import USER_ERROR_MARKER, raise_user_error
from utils.task_logging import get_task_logger
# ==================== MATTER TERMINATION RECOVERY: IMPORTS START ====================
from utils.process_control import terminate_descendants
from utils.recovery import (
    DEFAULT_TERMINATION_GRACE_SECONDS,
    RecoverySession,
    termination_grace_pod_template,
    write_json_atomically,
)
# ==================== MATTER TERMINATION RECOVERY: IMPORTS END ======================


logger = get_task_logger()


# ----------------------------------------------------------
# Flyte resources
# ----------------------------------------------------------

_RESOURCES = Resources(cpu="2", mem="8Gi", gpu="0")
TASK_IMAGE = "REGISTRY/matter-flyte-tasks/qe_cpu:v2"

# The only executables this task may launch through pp_exe / average_exe.
_ALLOWED_PP_EXECUTABLES = frozenset({"pp.x"})
_ALLOWED_AVERAGE_EXECUTABLES = frozenset({"average.x"})
_SCF_PREFIX_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
_ENGINE_NAME = "QE post-processing"


# ==========================================================
# Input dataclasses
# ==========================================================

@dataclass
class PPParameters:
    """
    Parameters for the pp.x post-processing step.

    plot_num=11 selects the total electrostatic potential
    (v_bare + v_Hartree + v_xc), which is the correct quantity
    for identifying the vacuum level in a work-function calculation.
    """

    plot_num: int = 11  # 11 = total electrostatic potential (v_bare + v_H + v_xc)


@dataclass
class AverageParameters:
    """
    Parameters for the average.x planar/macroscopic averaging step.

    macroscopic_average_window
        Averaging window in Angstrom.  Should equal one interlayer spacing.
        If None, auto-computed as  cell_c_angstrom / n_layers_estimated.
        Provide an explicit value when auto-detection is unreliable
        (e.g. disordered slabs, very thin films).

    n_layers_estimated
        Number of atomic layers.  Used only when
        macroscopic_average_window is None.  If None, the code parses
        the pw.x output file to count distinct z-planes (0.5 Angstrom tolerance).
    """

    macroscopic_average_window: Optional[float] = None  # Angstrom; None = auto
    n_layers_estimated: Optional[int] = None            # None = parse from pw.x out


@dataclass
class WFPostOutputConfig:
    """Output file and directory settings."""

    output_prefix: str = "wf"       # should match the SCF prefix
    output_dir:    str = "wf_pp"    # directory where all outputs are written
    write_metadata: bool = True


# ==========================================================
# Output schema
# ==========================================================

class WFPostOutput(NamedTuple):

    pp_input:              FlyteFile   # pp.x input file (pp.in)
    average_input:          FlyteFile   # average.x input file (average.in)
    pp_output:              FlyteFile   # pp.x stdout (pp.out)
    average_output:          FlyteFile   # average.x stdout (average.out)
    work_function_result:   FlyteFile   # work_function_result.txt
    work_function_html:     FlyteFile   # interactive Chart.js plot of V(z)

    work_function_eV:       float       # Phi -- exposed directly for downstream chaining
    metadata:                dict        # echo of key settings + results for downstream tasks
    job_metadata:            FlyteFile   # pp_metadata.json: settings, results and run status


# ==========================================================
# Helpers -- parse cell geometry from pw.x output
# ==========================================================

def _parse_cell_c_from_pwout(pw_out_text: str) -> Optional[float]:
    """
    Extract the c-axis lattice parameter (Angstrom) from pw.x stdout.

    pw.x prints:
        lattice parameter (alat)  =   X.XXXX  a.u.
        ...
        a(3) = (  0.0000,  0.0000,  Z.ZZZZ )
    We read alat (Bohr) and a(3) z-component (in alat units) -> c in Angstrom.
    """
    BOHR_TO_ANG = 0.529177

    alat_m = re.search(
        r"lattice parameter \(alat\)\s*=\s*([\d.]+)\s+a\.u\.", pw_out_text
    )
    a3_m = re.search(
        r"a\(3\)\s*=\s*\(\s*[\d.\-]+\s*,\s*[\d.\-]+\s*,\s*([\d.\-]+)\s*\)",
        pw_out_text,
    )

    if alat_m and a3_m:
        alat_bohr = float(alat_m.group(1))
        a3_z      = float(a3_m.group(1))          # in alat units
        return abs(a3_z) * alat_bohr * BOHR_TO_ANG

    return None


def _parse_n_layers_from_pwout(pw_out_text: str) -> Optional[int]:
    """
    Rough layer count from the ATOMIC_POSITIONS block in pw.x stdout.
    Counts distinct z-planes with 0.5 Angstrom tolerance.
    Returns None if the block cannot be parsed.
    """
    # pw.x echoes atomic positions in Angstrom in the output
    pos_block = re.search(
        r"ATOMIC_POSITIONS\s*\(\w+\)(.*?)(?=\n\s*\n|\Z)",
        pw_out_text,
        re.DOTALL,
    )
    if not pos_block:
        return None

    z_vals = []
    for line in pos_block.group(1).splitlines():
        parts = line.split()
        if len(parts) >= 4:
            try:
                z_vals.append(float(parts[3]))
            except ValueError:
                pass

    if not z_vals:
        return None

    z_sorted = sorted(z_vals)
    layers   = [z_sorted[0]]
    for z in z_sorted[1:]:
        if z - layers[-1] > 0.5:
            layers.append(z)
    return len(layers)


# ==========================================================
# Input file writers
# ==========================================================

def _write_pp_input(run_dir: Path, prefix: str, scf_outdir: str, params: PPParameters) -> Path:
    """
    Write pp.x input to extract the total electrostatic potential.

    plot_num=11 -> v_bare + v_Hartree + v_xc
    This is the correct potential for identifying the vacuum level.

    Points pp.x at the SCF outdir so it reads the converged charge density
    produced by the upstream pw.x run.
    """
    text = f"""&INPUTPP
  prefix      = '{prefix}'
  outdir      = '{scf_outdir}'
  filplot     = '{prefix}.v_tot'
  plot_num    = {params.plot_num}
/

&PLOT
  nfile             = 1
  filepp(1)         = '{prefix}.v_tot'
  weight(1)         = 1.0
  iflag             = 3
  output_format     = 6
  fileout           = '{prefix}.v_tot.cube'
/
"""
    path = run_dir / "pp.in"
    path.write_text(text)
    return path


def _write_average_input(
    run_dir: Path,
    prefix: str,
    cell_c_ang: float,
    n_layers: int,
    params: AverageParameters,
) -> Path:
    """
    Write average.x input for planar and macroscopic averaging.

    average.x reads the filplot written by pp.x and produces
    the z-averaged potential in avg.dat.
    """
    BOHR_PER_ANG = 1.0 / 0.529177

    c_bohr = cell_c_ang * BOHR_PER_ANG

    if params.macroscopic_average_window is not None:
        window_bohr = params.macroscopic_average_window * BOHR_PER_ANG
    else:
        window_bohr = c_bohr / max(n_layers, 1)

    text = f"""1
{prefix}.v_tot
1.0
{int(round(c_bohr))}
3
{window_bohr:.4f}
"""
    path = run_dir / "average.in"
    path.write_text(text)
    return path


# ==========================================================
# Executable runner -- actually runs pp.x / average.x
# ==========================================================

def _run_executable(
    run_dir: Path,
    exe: str,
    input_file: Path,
    output_filename: str,
    nproc: Optional[int] = None,
) -> Path:
    """
    Runs `[mpirun -np nproc] exe -inp input_file` inside run_dir, streaming
    the combined stdout/stderr live to the log and to output_filename.

    QE post-processing tools read their namelist from the file named by
    ``-inp`` exactly as they read it from stdin (verified byte-identical
    pp.x and average.x results), so no shell redirection is needed.

    mpirun is used only when nproc > 1 AND mpirun is on PATH. If mpirun is
    absent the executable is run serially with a warning -- avoids a hard
    crash on containers that have QE but no MPI runtime.
    """
    use_mpi = nproc and nproc > 1 and shutil.which("mpirun") is not None
    if nproc and nproc > 1 and not shutil.which("mpirun"):
        logger.warning("mpirun was not found; running %s serially.", exe)
    cmd = (["mpirun", "-np", str(nproc)] if use_mpi else []) + [exe, "-inp", input_file.name]
    output_path = run_dir / output_filename
    # Task containers run as root, which Open MPI refuses without these two
    # flags (the pw.x calculator sets the same ones).
    env = (
        {**os.environ, "OMPI_ALLOW_RUN_AS_ROOT": "1", "OMPI_ALLOW_RUN_AS_ROOT_CONFIRM": "1"}
        if use_mpi
        else None
    )

    logger.info("Running %s.", exe)
    returncode = run_streaming_command(
        cmd,
        logger,
        cwd=str(run_dir.resolve()),
        env=env,
        check=False,
        output_path=str(output_path.resolve()),
    )

    if returncode != 0:
        tail = output_path.read_text()[-2000:]
        raise RuntimeError(
            f"'{exe}' exited with code {returncode}. Last output:\n{tail}"
        )

    return output_path


# ==========================================================
# Core pipeline -- shared by the Flyte task and the local CLI
# ==========================================================

def _postprocess(
    scf_outdir_path: str,
    scf_pw_out_path: str,
    scf_prefix: str,
    cell_c_ang: float,
    pp_params: PPParameters,
    avg_params: AverageParameters,
    out_config: WFPostOutputConfig,
    nproc: int,
    pp_exe: str,
    average_exe: str,
    engine_guard: Callable[[], ContextManager] = contextlib.nullcontext,
    on_stage: Callable[[str, str], None] = lambda _event, _stage: None,
) -> dict:
    """Runs the full pp.x -> average.x -> parse_wf.py pipeline and returns a dict
    of every output path plus the resolved work-function values.

    ``engine_guard`` wraps each external executable (the Flyte task passes the
    recovery session's managed-engine context); ``on_stage`` receives
    ("start"|"done", stage) events so the task can record progress.
    """
    from parse_wf import compute_work_function

    pw_out_text = Path(scf_pw_out_path).read_text()

    prefix  = scf_prefix
    run_dir = Path(out_config.output_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    # -- resolve n_layers for average.x window --
    n_layers = avg_params.n_layers_estimated
    if n_layers is None:
        n_layers = _parse_n_layers_from_pwout(pw_out_text)
        if n_layers is None:
            logger.warning(
                "Could not read atomic positions from the pw.x output to "
                "estimate the number of layers. Using 1 (window = c)."
            )
            n_layers = 1

    # -- optional: cross-check cell_c from pw.x output --
    cell_c_parsed = _parse_cell_c_from_pwout(pw_out_text)
    if cell_c_parsed is not None:
        diff = abs(cell_c_parsed - cell_c_ang)
        if diff > 0.5:
            logger.warning(
                "Supplied cell_c_ang (%.3f A) differs from the pw.x output "
                "(%.3f A) by %.3f A. Using the supplied value.",
                cell_c_ang, cell_c_parsed, diff,
            )

    # -- write pp.x / average.x inputs --
    pp_file  = _write_pp_input(run_dir, prefix, scf_outdir_path, pp_params)
    avg_file = _write_average_input(run_dir, prefix, cell_c_ang, n_layers, avg_params)

    # -- run pp.x (parallel) then average.x (serial), matching QE convention --
    on_stage("start", "pp")
    with engine_guard():
        pp_out  = _run_executable(run_dir, pp_exe, pp_file, "pp.out", nproc=nproc)
    on_stage("done", "pp")

    on_stage("start", "average")
    with engine_guard():
        avg_out = _run_executable(run_dir, average_exe, avg_file, "average.out")
    on_stage("done", "average")

    avg_dat = run_dir / "avg.dat"
    if not avg_dat.exists():
        raise RuntimeError(
            f"average.x did not produce '{avg_dat}'. Check {avg_out} for errors."
        )

    # -- parse Fermi/vacuum/Phi and build result.txt/json + interactive HTML --
    on_stage("start", "work_function")
    wf_result = compute_work_function(
        pw_out_path=scf_pw_out_path,
        avg_out_path=str(avg_dat),
        prefix=prefix,
        out_dir=str(run_dir),
    )

    meta = {
        "scf_prefix":              prefix,
        "scf_outdir":              scf_outdir_path,
        "scf_pw_out":              scf_pw_out_path,
        "cell_c_angstrom":         cell_c_ang,
        "n_layers_used":           n_layers,
        "plot_num":                pp_params.plot_num,
        "macroscopic_window_ang":  avg_params.macroscopic_average_window,
        "e_fermi_eV":              wf_result["e_fermi_eV"],
        "v_vacuum_eV":             wf_result["v_vacuum_eV"],
        "work_function_eV":        wf_result["work_function_eV"],
    }

    if out_config.write_metadata:
        with open(run_dir / "pp_metadata.json", "w") as f:
            json.dump(meta, f, indent=2)
    on_stage("done", "work_function")

    return {
        "pp_input":             pp_file,
        "average_input":        avg_file,
        "pp_output":            pp_out,
        "average_output":       avg_out,
        "work_function_result": Path(wf_result["result_txt"]),
        "work_function_html":   Path(wf_result["plot_html"]),
        "work_function_eV":     wf_result["work_function_eV"],
        "metadata":             meta,
    }


# ==========================================================
# Input validation (structured user errors, before recovery is armed)
# ==========================================================

def _is_whole_number(value, minimum: int) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= minimum


def _is_positive_number(value) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value > 0
    )


def _validate_checkpoint_settings(checkpointing, checkpoint_interval_minutes) -> None:
    """Reject malformed checkpoint inputs before the recovery session exists."""

    if checkpointing is not None and not isinstance(checkpointing, bool):
        raise_user_error(
            logger, "INVALID_CHECKPOINT_SETTINGS",
            "checkpointing must be true or false.",
        )
    if checkpointing and checkpoint_interval_minutes is not None and not _is_whole_number(
        checkpoint_interval_minutes, 1
    ):
        raise_user_error(
            logger, "INVALID_CHECKPOINT_SETTINGS",
            "checkpoint_interval_minutes must be a whole number of at least 1.",
        )


def _validate_scf_inputs(scf_outdir, scf_pw_out, scf_prefix, cell_c_ang) -> None:
    if scf_outdir is None or scf_pw_out is None or scf_prefix is None or cell_c_ang is None:
        raise_user_error(
            logger, "MISSING_SCF_INPUT",
            "Provide the SCF output folder, the pw.x output file, the SCF prefix and the cell c length.",
        )
    if not isinstance(scf_prefix, str) or _SCF_PREFIX_PATTERN.fullmatch(scf_prefix) is None:
        raise_user_error(
            logger, "INVALID_SCF_PREFIX",
            "The SCF prefix must be the plain name used by pw.x, using letters, digits, '.', '_' or '-'.",
        )
    if not _is_positive_number(cell_c_ang):
        raise_user_error(
            logger, "INVALID_CELL_LENGTH",
            "The cell c length must be a positive number of Angstrom.",
        )


def _validate_settings(pp_params, avg_params, out_config, nproc, pp_exe, average_exe) -> None:
    if not _is_whole_number(getattr(pp_params, "plot_num", None), 0):
        raise_user_error(
            logger, "INVALID_PP_SETTINGS",
            "plot_num must be a whole number of at least 0.",
        )
    window = getattr(avg_params, "macroscopic_average_window", None)
    n_layers = getattr(avg_params, "n_layers_estimated", None)
    if window is not None and not _is_positive_number(window):
        raise_user_error(
            logger, "INVALID_AVERAGE_SETTINGS",
            "The macroscopic averaging window must be a positive number of Angstrom.",
        )
    if n_layers is not None and not _is_whole_number(n_layers, 1):
        raise_user_error(
            logger, "INVALID_AVERAGE_SETTINGS",
            "The estimated number of layers must be a whole number of at least 1.",
        )
    output_dir = getattr(out_config, "output_dir", None)
    if (
        not isinstance(output_dir, str)
        or not output_dir.strip()
        or os.path.isabs(output_dir)
        or ".." in Path(output_dir).parts
    ):
        raise_user_error(
            logger, "INVALID_OUTPUT_SETTINGS",
            "The output folder must be a relative folder name inside the run folder.",
        )
    if not _is_whole_number(nproc, 1):
        raise_user_error(
            logger, "INVALID_PARALLEL_SETTINGS",
            "The number of pp.x processes must be a whole number of at least 1.",
        )
    if pp_exe not in _ALLOWED_PP_EXECUTABLES or average_exe not in _ALLOWED_AVERAGE_EXECUTABLES:
        raise_user_error(
            logger, "INVALID_EXECUTABLE",
            "Only pp.x and average.x can be used for this calculation.",
        )


def _validate_downloaded_scf(scf_outdir_path: str, scf_pw_out_path: str, scf_prefix: str) -> None:
    from parse_wf import parse_fermi

    if not os.path.isdir(os.path.join(scf_outdir_path, f"{scf_prefix}.save")):
        raise_user_error(
            logger, "SCF_PREFIX_MISMATCH",
            "The SCF output folder has no data for the given prefix. Use the prefix of the pw.x run that wrote it.",
        )
    try:
        pw_out_text = Path(scf_pw_out_path).read_text()
    except (OSError, UnicodeDecodeError):
        raise_user_error(
            logger, "INVALID_SCF_OUTPUT",
            "The pw.x output file could not be read as text.",
        )
    try:
        parse_fermi(pw_out_text)
    except ValueError:
        raise_user_error(
            logger, "MISSING_FERMI_ENERGY",
            "The pw.x output file has no Fermi energy. Use the output of a finished SCF run with smearing.",
        )


def _preflight_executables(*executables: str) -> None:
    """A missing QE tool is an image defect, not a user error."""

    missing = [exe for exe in executables if shutil.which(exe) is None]
    if missing:
        raise RuntimeError(f"Required executable(s) not found on PATH: {', '.join(missing)}")


# ==========================================================
# Flyte task
# ==========================================================

@task(
    container_image=TASK_IMAGE,
    requests=_RESOURCES,
)
def wf_postprocessing(

    scf_outdir:   Optional[FlyteDirectory],  # the ./tmp directory from pw.x
    scf_pw_out:   Optional[FlyteFile],       # pw.x stdout file (contains E_Fermi)
    scf_prefix:   Optional[str],             # QE prefix used in the SCF run
    cell_c_ang:   Optional[float],           # c-axis length of the slab in Angstrom

    pp_params:    PPParameters,
    avg_params:   AverageParameters,
    out_config:   WFPostOutputConfig,

    nproc:        int = 1,
    pp_exe:       str = "pp.x",
    average_exe:  str = "average.x",

    # ==================== MATTER TERMINATION RECOVERY: INPUT START ====================
    timeout_minutes: Optional[int] = None,  # Logged only; the platform backend owns the limit
    checkpointing: Optional[bool] = None,
    checkpoint_interval_minutes: Optional[int] = None,
    # ==================== MATTER TERMINATION RECOVERY: INPUT END ======================

) -> WFPostOutput:
    """
    Runs pp.x + average.x on a completed SCF run and computes the work
    function, end to end -- no separate run script, this task is the whole
    post-processing pipeline.

    Parameters
    ----------
    scf_outdir   : Optional folder (required in practice) pointing to the pw.x
                   outdir (typically called ./tmp in the SCF task).
    scf_pw_out   : Optional file (required in practice): the pw.x stdout.
    scf_prefix   : Optional str (required in practice): QE prefix (e.g. "wf",
                   "cu_slab") -- must match what pw.x used.
    cell_c_ang   : Optional float (required in practice): c-axis lattice
                   parameter in Angstrom.
                   A missing SCF input fails with MISSING_SCF_INPUT.
    pp_params    : pp.x settings (plot_num etc.).
    avg_params   : average.x settings (window, n_layers).
    out_config   : output directory and prefix for this task's files.
    nproc        : MPI ranks for pp.x. average.x always runs serially.
    pp_exe       : pp.x executable name; only "pp.x" is accepted.
    average_exe  : average.x executable name; only "average.x" is accepted.
    timeout_minutes : Optional int, default None. Logged only.
    checkpointing   : Optional bool, default None (disabled).
    checkpoint_interval_minutes : Optional int, default None (60 when
                   checkpointing is on).
    """

    _validate_checkpoint_settings(checkpointing, checkpoint_interval_minutes)
    _validate_scf_inputs(scf_outdir, scf_pw_out, scf_prefix, cell_c_ang)
    _validate_settings(pp_params, avg_params, out_config, nproc, pp_exe, average_exe)

    # ==================== MATTER TERMINATION RECOVERY: SESSION START ====================
    run_dir = Path(out_config.output_dir).resolve()
    metadata_path = run_dir / "pp_metadata.json"
    progress = {"stage": "setup", "completed_stages": []}

    def _write_recovery_metadata(error_code: str, message: str, **extra) -> None:
        run_dir.mkdir(parents=True, exist_ok=True)
        write_json_atomically(
            str(metadata_path),
            {
                "scf_prefix": scf_prefix,
                "success": False,
                "error_code": error_code,
                "error_message": message,
                "interrupted_stage": progress["stage"],
                "completed_stages": list(progress["completed_stages"]),
                **extra,
            },
        )

    def _before_termination(signum: int) -> None:
        _write_recovery_metadata(
            "TASK_TERMINATED",
            "The calculation was stopped before completion. "
            "The files produced so far have been saved.",
            termination_signal=signum,
        )

    def _on_stage(event: str, stage: str) -> None:
        if event == "start":
            progress["stage"] = stage
            return
        progress["completed_stages"].append(stage)
        logger.info("Stage %s completed.", stage)
        if recovery.checkpointing and stage != "work_function":
            _write_recovery_metadata(
                "TASK_IN_PROGRESS",
                "The calculation was still running when this checkpoint was saved.",
            )

    recovery = RecoverySession(
        output_type=WFPostOutput,
        logger=logger,
        termination_recovery=True,
        checkpointing=checkpointing,
        checkpoint_interval_minutes=checkpoint_interval_minutes,
        before_termination=_before_termination,
    )
    recovery.install_termination_handlers()
    # timeout_minutes is logged only. The platform backend owns runtime T and
    # aborts after T; the fixed pod grace then covers recovery uploads.
    logger.info("Requested runtime limit (timeout_minutes): %s", timeout_minutes)
    # ==================== MATTER TERMINATION RECOVERY: SESSION END ======================

    try:
        # -- download Flyte-managed inputs --
        scf_outdir.download()
        scf_pw_out.download()
        _validate_downloaded_scf(scf_outdir.path, scf_pw_out.path, scf_prefix)
        _preflight_executables(pp_exe, average_exe)

        # ==================== MATTER TERMINATION RECOVERY: OUTPUT BINDING START ====================
        # Keys are the exact NamedTuple output names. work_function_eV and
        # metadata are literals, so they are recovered through job_metadata.
        recovery.bind_outputs(
            critical=("job_metadata",),
            job_metadata=str(metadata_path),
            pp_input=str(run_dir / "pp.in"),
            average_input=str(run_dir / "average.in"),
            pp_output=str(run_dir / "pp.out"),
            average_output=str(run_dir / "average.out"),
            work_function_result=str(run_dir / "work_function_result.txt"),
            work_function_html=str(run_dir / "workfunction_plot.html"),
        )
        recovery.arm()
        # ==================== MATTER TERMINATION RECOVERY: OUTPUT BINDING END ======================

        result = _postprocess(
            scf_outdir_path=scf_outdir.path,
            scf_pw_out_path=scf_pw_out.path,
            scf_prefix=scf_prefix,
            cell_c_ang=cell_c_ang,
            pp_params=pp_params,
            avg_params=avg_params,
            out_config=out_config,
            nproc=nproc,
            pp_exe=pp_exe,
            average_exe=average_exe,
            # ==================== MATTER TERMINATION RECOVERY: MANAGED ENGINE START ====================
            engine_guard=lambda: recovery.running_engine(
                stop_callback=lambda: terminate_descendants(
                    logger, engine_name=_ENGINE_NAME, terminate_wait_seconds=10,
                )
            ),
            on_stage=_on_stage,
            # ==================== MATTER TERMINATION RECOVERY: MANAGED ENGINE END ======================
        )

        progress["stage"] = "packaging"
        write_json_atomically(str(metadata_path), {**result["metadata"], "success": True})
        logger.info("Work function: %.4f eV.", result["work_function_eV"])

        return WFPostOutput(
            pp_input              = FlyteFile(str(result["pp_input"])),
            average_input          = FlyteFile(str(result["average_input"])),
            pp_output              = FlyteFile(str(result["pp_output"])),
            average_output          = FlyteFile(str(result["average_output"])),
            work_function_result   = FlyteFile(str(result["work_function_result"])),
            work_function_html     = FlyteFile(str(result["work_function_html"])),
            work_function_eV       = result["work_function_eV"],
            metadata                = result["metadata"],
            job_metadata            = FlyteFile(str(metadata_path)),
        )

    # ==================== MATTER TERMINATION RECOVERY: FAILURE PUBLISH START ====================
    except Exception as exc:
        if USER_ERROR_MARKER not in str(exc):
            _write_recovery_metadata(
                "TASK_RUNTIME_FAILURE",
                f"The calculation stopped unexpectedly ({type(exc).__name__}); "
                "the files produced so far have been saved.",
            )
        recovery.publish_failure(exc)
        raise
    # ==================== MATTER TERMINATION RECOVERY: FAILURE PUBLISH END ======================


# ==========================================================
# Dynamic wrapper -- resource overrides (matches the rest of the pipeline)
# ==========================================================

@dynamic(container_image=TASK_IMAGE)
def wf_postprocessing_wf_dyn(

    # SCF inputs
    scf_outdir:   Optional[FlyteDirectory] = None,
    scf_pw_out:   Optional[FlyteFile] = None,
    scf_prefix:   Optional[str] = None,
    cell_c_ang:   Optional[float] = None,

    # pp.x settings
    plot_num:     int = 11,

    # average.x settings
    macroscopic_average_window: Optional[float] = None,
    n_layers_estimated:         Optional[int] = None,

    # output settings
    output_prefix:  str = "wf",
    output_dir:     str = "wf_pp",
    write_metadata: bool = True,

    # hardware / execution
    nproc:        int = 1,
    cpu_request:  str = "2",
    mem_request:  int = 8,
    gpu_request:  int = 0,
    ephemeral_storage_request: int = 10,
    pp_exe:       str = "pp.x",
    average_exe:  str = "average.x",

    # ==================== MATTER TERMINATION RECOVERY: DYNAMIC INPUT START ====================
    timeout_minutes: Optional[int] = None,
    checkpointing: Optional[bool] = None,
    checkpoint_interval_minutes: Optional[int] = None,
    # ==================== MATTER TERMINATION RECOVERY: DYNAMIC INPUT END ======================

) -> WFPostOutput:
    """Dynamic wrapper: applies resource overrides to wf_postprocessing.

    All dataclass parameters are flattened into individual arguments so that
    Flyte's API receives only primitive types -- avoids 'expected_inputs missing'
    errors when triggering executions via the UI or REST API.

    Args:
        scf_outdir  : Optional folder (required in practice): the pw.x outdir.
        scf_pw_out  : Optional file (required in practice): the pw.x stdout.
        scf_prefix  : Optional str (required in practice): QE prefix of the SCF run.
        cell_c_ang  : Optional float (required in practice): c-axis length in Angstrom.
        plot_num    : pp.x plot_num (11 = total electrostatic potential).
        macroscopic_average_window : average.x window in Angstrom (None = auto).
        n_layers_estimated         : Number of atomic layers (None = auto-parse).
        output_prefix : Prefix for generated output files.
        output_dir    : Relative folder name for generated output files.
        write_metadata: Whether to write pp_metadata.json (job_metadata is
                        always written for the platform).
        nproc         : MPI ranks for pp.x; at most cpu_request.
        cpu_request   : CPU cores to request, as a whole-number string (e.g. "2").
        mem_request   : Memory to request in GiB (e.g. 8).
        gpu_request   : GPUs to request; must be 0 (pp.x/average.x run on CPU).
        ephemeral_storage_request : Scratch storage to request in GiB (e.g. 10).
        pp_exe        : pp.x executable name; only "pp.x" is accepted.
        average_exe   : average.x executable name; only "average.x" is accepted.
        timeout_minutes : Optional int, default None. Logged only; the platform
                        backend owns the run-time limit.
        checkpointing   : Optional bool, default None (disabled).
        checkpoint_interval_minutes : Optional int, default None (60 when on).

    Returns:
        WFPostOutput: Result from wf_postprocessing with overridden resources.
    """
    # ==================== MATTER HARDWARE ROUTING ====================
    user_resources, cpu_cores = build_user_resources(
        logger,
        cpu_request=cpu_request,
        mem_request=mem_request,
        gpu_request=gpu_request,
        ephemeral_storage_request=ephemeral_storage_request,
    )
    if gpu_request != 0:
        raise_user_error(
            logger, "INVALID_RESOURCE_REQUEST",
            "This calculation runs on CPUs only. Set the GPU request to 0.",
        )
    if not _is_whole_number(nproc, 1) or nproc > cpu_cores:
        raise_user_error(
            logger, "INVALID_PARALLEL_SETTINGS",
            "The number of pp.x processes must be a whole number no greater than the requested CPUs.",
        )

    logger.info(
        "Resource selection: cpu=%s, memory=%sGi, ephemeral_storage=%sGi, gpu=%s, "
        "nproc=%s, timeout_minutes=%s, termination_grace_seconds=%s.",
        cpu_request, mem_request, ephemeral_storage_request, gpu_request,
        nproc, timeout_minutes, DEFAULT_TERMINATION_GRACE_SECONDS,
    )

    # ==================== MATTER TERMINATION RECOVERY: DYNAMIC OVERRIDES START ====================
    _overrides = dict(
        container_image=TASK_IMAGE,
        requests=user_resources,
        limits=user_resources,
        pod_template=termination_grace_pod_template(),
    )
    # The platform backend owns the runtime clock and aborts at T; no task timeout.
    # ==================== MATTER TERMINATION RECOVERY: DYNAMIC OVERRIDES END ======================

    return wf_postprocessing(
        scf_outdir=scf_outdir,
        scf_pw_out=scf_pw_out,
        scf_prefix=scf_prefix,
        cell_c_ang=cell_c_ang,
        pp_params=PPParameters(plot_num=plot_num),
        avg_params=AverageParameters(
            macroscopic_average_window=macroscopic_average_window,
            n_layers_estimated=n_layers_estimated,
        ),
        out_config=WFPostOutputConfig(
            output_prefix=output_prefix,
            output_dir=output_dir,
            write_metadata=write_metadata,
        ),
        nproc=nproc,
        pp_exe=pp_exe,
        average_exe=average_exe,
        # ==================== MATTER TERMINATION RECOVERY: TIMEOUT FORWARDING START ====================
        timeout_minutes=timeout_minutes,
        checkpointing=checkpointing,
        checkpoint_interval_minutes=checkpoint_interval_minutes,
        # ==================== MATTER TERMINATION RECOVERY: TIMEOUT FORWARDING END ======================
    ).with_overrides(**_overrides)


# ==========================================================
# Local CLI testing (no Flyte cluster needed)
# ==========================================================

def main() -> None:

    ap = argparse.ArgumentParser(
        description=(
            "Run pp.x + average.x + parse_wf.py for work-function post-processing.\n"
            "Requires a completed pw.x SCF run (outdir + stdout file), and pp.x /\n"
            "average.x / mpirun on PATH.\n"
            "\n"
            "Pipeline run:\n"
            "  pp.x (potential) -> average.x (planar avg) -> parse_wf.py (Phi + plot)"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # -- SCF inputs --
    ap.add_argument(
        "--scf-outdir",
        required=True,
        help="Path to pw.x outdir (the ./tmp folder from the SCF run)",
    )
    ap.add_argument(
        "--scf-pw-out",
        required=True,
        help="Path to pw.x stdout file (contains 'the Fermi energy is ...')",
    )
    ap.add_argument(
        "--scf-prefix",
        required=True,
        help="QE prefix used in the SCF run",
    )
    ap.add_argument(
        "--cell-c",
        type=float,
        required=True,
        help="c-axis length of the slab in Angstrom",
    )

    # -- pp.x --
    ap.add_argument(
        "--plot-num",
        type=int,
        default=11,
        help="pp.x plot_num (default 11 = total electrostatic potential)",
    )
    ap.add_argument("--pp-exe", default="pp.x", help="pp.x executable name/path")
    ap.add_argument("--nproc", type=int, default=1, help="MPI ranks for pp.x")

    # -- average.x --
    ap.add_argument(
        "--macro-window",
        type=float,
        default=None,
        help="Macroscopic averaging window for average.x (Angstrom). Auto if not set.",
    )
    ap.add_argument(
        "--n-layers",
        type=int,
        default=None,
        help="Number of atomic layers (for auto window). Parsed from pw.x output if not set.",
    )
    ap.add_argument("--average-exe", default="average.x", help="average.x executable name/path")

    # -- output --
    ap.add_argument("--prefix",  default="wf",    help="Output file prefix (default: wf)")
    ap.add_argument("--out-dir", default="wf_pp", help="Output directory (default: wf_pp)")

    args = ap.parse_args()

    # -- resolve absolute paths --
    # Flyte's type engine requires absolute paths and existing filesystem
    # objects. For local CLI testing we bypass the @task wrapper entirely
    # and call the core pipeline directly.

    scf_outdir_path = str(Path(args.scf_outdir).resolve())
    scf_pw_out_path = str(Path(args.scf_pw_out).resolve())

    if not Path(scf_outdir_path).is_dir():
        ap.error(f"--scf-outdir '{args.scf_outdir}' is not a directory")
    if not Path(scf_pw_out_path).is_file():
        ap.error(f"--scf-pw-out '{args.scf_pw_out}' is not a file")

    pp_params  = PPParameters(plot_num=args.plot_num)
    avg_params = AverageParameters(
        macroscopic_average_window=args.macro_window,
        n_layers_estimated=args.n_layers,
    )
    out_config = WFPostOutputConfig(
        output_prefix=args.prefix,
        output_dir=args.out_dir,
    )

    result = _postprocess(
        scf_outdir_path=scf_outdir_path,
        scf_pw_out_path=scf_pw_out_path,
        scf_prefix=args.scf_prefix,
        cell_c_ang=args.cell_c,
        pp_params=pp_params,
        avg_params=avg_params,
        out_config=out_config,
        nproc=args.nproc,
        pp_exe=args.pp_exe,
        average_exe=args.average_exe,
    )

    print("\nWork-function post-processing complete")
    print("pp.x input      :", result["pp_input"])
    print("pp.x output     :", result["pp_output"])
    print("average.x input :", result["average_input"])
    print("average.x out   :", result["average_output"])
    print("Result (txt)    :", result["work_function_result"])
    print("Interactive plot:", result["work_function_html"])
    print("Work function   :", f"{result['work_function_eV']:.4f} eV")


# ==========================================================
# CLI entry
# ==========================================================

if __name__ == "__main__":
    main()
