"""
General-purpose NEB Workflow for Quantum ESPRESSO
===================================================
Reads ALL system details (cell, atoms, species, pseudopotentials, cutoffs,
k-points, smearing) directly from the IS and FS relax.out files at runtime.
Nothing is hard-coded about the system.

Production lifecycle
--------------------
* Inputs added (all optional, default None): timeout_minutes (logged only;
  the platform backend owns the run-time limit), checkpointing (periodic
  saving of partial results, disabled by default) and
  checkpoint_interval_minutes (minutes between saves when it is on).
* Termination recovery: on manual or backend abort (SIGTERM) neb.x is asked
  to stop through ``<prefix>.EXIT`` in the run folder (the location neb.x
  checks; verified), and the NEB input, neb.out, results_metadata and the
  tmp_neb outdir are uploaded to
  ``partial_results/<execution_id>/<node_id>/<output_name>/``.

# For Local Testing with Docker (run from this task's folder)
docker run -it --rm \
  -v $(pwd):/workspace \
  -v "$(git rev-parse --show-toplevel)/common/utils":/utils \
  -w /workspace \
  REGISTRY/matter-flyte-tasks/qe_cpu:v2 \
  /bin/bash -c 'export PYTHONPATH=$PYTHONPATH:/; exec /bin/bash'

# Then inside the container:
python matterv1_neb_qe.py

# For Registration (from the repository root; packs the task with common/utils)
common/dev/register.sh tasks/quantum_simulation/plane_wave_dft/dft_neb_transition_state_search/matterv1_neb_qe.py

"""

import json
import math
import os
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Tuple
from flytekit import task, Resources, dynamic
from flytekit.types.file import FlyteFile
from flytekit.types.directory import FlyteDirectory

from utils.process_logging import run_streaming_command
from utils.resources import build_user_resources
from utils.task_errors import USER_ERROR_MARKER, raise_user_error
from utils.task_logging import get_task_logger
# ==================== MATTER TERMINATION RECOVERY: IMPORTS START ====================
from utils.qe_recovery import stop_qe_cleanly
from utils.recovery import (
    DEFAULT_TERMINATION_GRACE_SECONDS,
    RecoverySession,
    termination_grace_pod_template,
    write_json_atomically,
)
# ==================== MATTER TERMINATION RECOVERY: IMPORTS END ======================


logger = get_task_logger()

_RESOURCES = Resources(cpu="1", mem="4Gi", gpu="0")
TASK_IMAGE = "REGISTRY/matter-flyte-tasks/qe_cpu:v2"
GPU_TASK_IMAGE = "REGISTRY/matter-flyte-tasks/qe_gpu:v2"

BOHR_TO_ANG = 0.529177210903

# Accepted &PATH enumerations (QE v7 neb.x).
_STRING_METHODS = frozenset({"neb", "smd"})
_OPT_SCHEMES = frozenset({"quick-min", "broyden", "broyden2", "sd", "langevin"})
_CI_SCHEMES = frozenset({"no-CI", "auto", "manual"})
_PREFIX_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
_KPOINTS_PATTERN = re.compile(r"\s*(\d+)\s+(\d+)\s+(\d+)\s+([01])\s+([01])\s+([01])\s*")


# -------------------------------------------------------------------
# Output Schema (mirrors pw_qe's QEOutput style for downstream chaining)
# -------------------------------------------------------------------
class NEBOutput(NamedTuple):
    neb_input_file:   FlyteFile        # The generated neb_input.dat
    neb_output_file:  FlyteFile        # The raw neb.out
    outdir:           FlyteDirectory   # tmp_neb/ scratch (for restart/inspection)
    forward_barrier_eV: float             # Extracted from neb.out
    backward_barrier_eV: float            # Extracted from neb.out
    results_metadata: FlyteFile        # JSON with barriers + endpoint energies


# ═══════════════════════════════════════════════════════════════════════════════
# Data container
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class QERelaxData:
    """All information extracted from a pw.x relax output file."""
    alat_bohr:         float = 0.0
    cell_vectors_alat: List[Tuple[float, float, float]] = field(default_factory=list)
    species:           Dict[str, Tuple[float, str]]     = field(default_factory=dict)
    positions:         List[Tuple[str, float, float, float]] = field(default_factory=list)
    if_pos:            List[Optional[Tuple[int,int,int]]]    = field(default_factory=list)
    positions_unit:    str   = "crystal"   # captured from the ATOMIC_POSITIONS card; needed so
                                           # the NEB builder doesn't reinterpret angstrom as crystal
    ecutwfc:           float = 50.0
    ecutrho:           float = 400.0
    nat:               int   = 0
    ntyp:              int   = 0
    kpoints_str:       str   = "3 3 1 0 0 0"
    smearing_type:     str   = "mp"
    degauss:           float = 0.02
    total_energy:      float = 0.0


# ═══════════════════════════════════════════════════════════════════════════════
# Parser
# ═══════════════════════════════════════════════════════════════════════════════

def parse_relax_out(path: str) -> QERelaxData:
    """
    Parse a pw.x relax output and return a QERelaxData.
    Extracts: cell, species+pseudos, cutoffs, k-points, smearing,
    and the *final* ATOMIC_POSITIONS block.
    """
    text = Path(path).read_text()
    d = QERelaxData()

    # ── lattice parameter ────────────────────────────────────────────────────
    m = re.search(r"lattice parameter \(alat\)\s*=\s*([\d.]+)\s*a\.u\.", text)
    if m:
        d.alat_bohr = float(m.group(1))

    # ── crystal axes (units of alat) ─────────────────────────────────────────
    axes = re.search(
        r"crystal axes:.*?a\(1\)\s*=\s*\((.*?)\).*?a\(2\)\s*=\s*\((.*?)\).*?a\(3\)\s*=\s*\((.*?)\)",
        text, re.DOTALL,
    )
    if axes:
        for i in range(1, 4):
            vals = tuple(float(x) for x in axes.group(i).split())
            d.cell_vectors_alat.append(vals)

    # ── nat / ntyp ───────────────────────────────────────────────────────────
    m = re.search(r"number of atoms/cell\s*=\s*(\d+)", text)
    if m:
        d.nat = int(m.group(1))
    m = re.search(r"number of atomic types\s*=\s*(\d+)", text)
    if m:
        d.ntyp = int(m.group(1))

    # ── cutoffs ──────────────────────────────────────────────────────────────
    m = re.search(r"kinetic-energy cutoff\s*=\s*([\d.]+)\s*Ry", text)
    if m:
        d.ecutwfc = float(m.group(1))
    m = re.search(r"charge density cutoff\s*=\s*([\d.]+)\s*Ry", text)
    if m:
        d.ecutrho = float(m.group(1))

    # ── pseudopotential filenames ─────────────────────────────────────────────
    # "PseudoPot. # 1 for Pt read from file: ../pseudos/Pt.pbe-xxx.UPF"
    pseudo_files: Dict[str, str] = {}
    for pm in re.finditer(
        r"PseudoPot\.\s*#\s*\d+\s+for\s+(\w+)\s+read from file:\s*(\S+)",
        text, re.IGNORECASE,
    ):
        pseudo_files[pm.group(1)] = Path(pm.group(2)).name

    # ── species table ─────────────────────────────────────────────────────────
    # Locate the "atomic species  valence  mass  pseudopotential" header block
    species_section = re.search(
        r"atomic species\s+valence\s+mass\s+pseudopotential(.*?)(?:\n\s*\n|\Z)",
        text, re.DOTALL | re.IGNORECASE,
    )
    if species_section:
        for sm in re.finditer(
            r"^\s+(\w+)\s+([\d.]+)\s+([\d.]+)\s+\S+",
            species_section.group(1), re.MULTILINE,
        ):
            sp   = sm.group(1)
            mass = float(sm.group(3))
            pseudo = pseudo_files.get(sp, f"{sp}.UPF")
            if sp not in d.species:
                d.species[sp] = (mass, pseudo)
    else:
        # Fallback: scan full file
        for sm in re.finditer(
            r"^\s+(\w+)\s+([\d.]+)\s+([\d.]+)\s+\w+\(",
            text, re.MULTILINE,
        ):
            sp   = sm.group(1)
            mass = float(sm.group(3))
            pseudo = pseudo_files.get(sp, f"{sp}.UPF")
            if sp not in d.species:
                d.species[sp] = (mass, pseudo)

    # ── smearing ─────────────────────────────────────────────────────────────
    smear_map = {
        "methfessel-paxton": "mp", "m-p": "mp", "mp": "mp",
        "marzari-vanderbilt": "mv", "cold": "mv",
        "fermi-dirac": "fd", "f-d": "fd",
        "gaussian": "gauss", "gauss": "gauss",
    }
    m = re.search(r"smearing\s*=\s*'?([\w\-]+)'?", text, re.IGNORECASE)
    if m:
        raw = m.group(1).lower().replace("_", "-")
        d.smearing_type = smear_map.get(raw, raw)
    # "Methfessel-Paxton smearing, width (Ry)= 0.0200"  or  degauss = 0.02
    m = re.search(
        r"(?:degauss\s*=\s*|smearing.*?width\s*\(Ry\)\s*=\s*)([\d.Ee+\-]+)",
        text, re.IGNORECASE,
    )
    if m:
        d.degauss = float(m.group(1))

    # ── k-points ─────────────────────────────────────────────────────────────
    # Strategy 1: echoed "K_POINTS automatic" block
    kpts_auto = re.search(
        r"K_POINTS\s+(?:automatic|\{automatic\})\s+((?:\d+\s+){3,6})",
        text, re.IGNORECASE,
    )
    if kpts_auto:
        nums = kpts_auto.group(1).split()[:6]
        while len(nums) < 6:
            nums.append("0")
        d.kpoints_str = " ".join(nums)
    else:
        # Strategy 2: reconstruct from listed k-coord header
        kcoords = re.findall(
            r"k\(\s*\d+\)\s*=\s*\(\s*([\d.\-]+)\s+([\d.\-]+)\s+([\d.\-]+)\s*\)",
            text,
        )
        if kcoords:
            d.kpoints_str = _reconstruct_kgrid(kcoords)

    # ── total energy ─────────────────────────────────────────────────────────
    energies = re.findall(r"!\s*total energy\s*=\s*([\d.\-]+)\s*Ry", text)
    if energies:
        d.total_energy = float(energies[-1])

    # ── final ATOMIC_POSITIONS (with unit so the NEB builder doesn't guess) ──
    result = _extract_final_positions(text, d.nat)
    if result is None:
        raise ValueError(f"Could not find final ATOMIC_POSITIONS in {path}")
    d.positions, d.if_pos, d.positions_unit = result

    return d


def _reconstruct_kgrid(kcoords: List[Tuple[str, str, str]]) -> str:
    """
    Reconstruct Monkhorst-Pack grid N1 N2 N3 s1 s2 s3 from listed k-coords.
    For each direction: find the smallest nonzero |k| value, N = round(1/|k|).
    Shift flag: 1 if smallest coord ≈ 1/(2N) (half-shifted), else 0.
    """
    def _n_and_shift(vals: List[float]) -> Tuple[int, int]:
        nonzero = sorted({abs(v) for v in vals if abs(v) > 1e-6})
        if not nonzero:
            return 1, 0
        min_f = nonzero[0]
        N = max(1, round(1.0 / min_f))
        shifted = abs(min_f - 1.0 / (2 * N)) < 1e-4
        return N, (1 if shifted else 0)

    kx = [float(c[0]) for c in kcoords]
    ky = [float(c[1]) for c in kcoords]
    kz = [float(c[2]) for c in kcoords]
    n1, s1 = _n_and_shift(kx)
    n2, s2 = _n_and_shift(ky)
    n3, s3 = _n_and_shift(kz)
    return f"{n1} {n2} {n3} {s1} {s2} {s3}"


def _extract_final_positions(
    text: str,
    nat: int,
) -> Optional[Tuple[List, List, str]]:
    """Return (positions, if_pos, unit) from the last ATOMIC_POSITIONS block.

    The third element is the unit tag QE wrote ('angstrom', 'crystal', 'bohr',
    'alat', ...). Earlier this function dropped the unit; build_neb_input
    therefore had no choice but to hardcode 'crystal', which silently broke
    chaining with pw_qe (whose ASE-driven runs emit positions in 'angstrom').
    """
    final_section = re.search(
        r"Begin final coordinates(.*?)End final coordinates",
        text, re.DOTALL,
    )
    search_text = final_section.group(1) if final_section else text

    blocks = list(re.finditer(
        r"ATOMIC_POSITIONS\s*[\(\s]?([\w\s]*?)[\)\s]?\n((?:[ \t]*\S.*\n)*)",
        search_text, re.IGNORECASE,
    ))
    if not blocks:
        return None

    # Normalize the captured unit tag (handles "(crystal)", " angstrom ", etc.)
    unit_raw = (blocks[-1].group(1) or "").strip().lower()
    unit_map = {
        "":           "alat",      # QE's default when no tag is given
        "alat":       "alat",
        "bohr":       "bohr",
        "angstrom":   "angstrom",
        "ang":        "angstrom",
        "crystal":    "crystal",
        "crystal_sg": "crystal_sg",
    }
    unit = unit_map.get(unit_raw, unit_raw)

    body = blocks[-1].group(2)
    positions, if_pos_list = [], []

    atom_re = re.compile(
        r"^\s*(\w+)\s+([\d.\-Ee]+)\s+([\d.\-Ee]+)\s+([\d.\-Ee]+)"
        r"(?:\s+(0|1)\s+(0|1)\s+(0|1))?\s*$"
    )
    for line in body.splitlines():
        m = atom_re.match(line)
        if m:
            sp = m.group(1)
            x, y, z = float(m.group(2)), float(m.group(3)), float(m.group(4))
            positions.append((sp, x, y, z))
            if m.group(5) is not None:
                if_pos_list.append((int(m.group(5)), int(m.group(6)), int(m.group(7))))
            else:
                if_pos_list.append(None)
            if len(positions) == nat:
                break

    return (positions, if_pos_list, unit) if positions else None


# ═══════════════════════════════════════════════════════════════════════════════
# Cell helper
# ═══════════════════════════════════════════════════════════════════════════════

def _cell_angstrom_block(d: QERelaxData) -> str:
    lines = []
    for vec in d.cell_vectors_alat:
        ax = vec[0] * d.alat_bohr * BOHR_TO_ANG
        ay = vec[1] * d.alat_bohr * BOHR_TO_ANG
        az = vec[2] * d.alat_bohr * BOHR_TO_ANG
        lines.append(f"  {ax:20.13f}  {ay:20.13f}  {az:20.13f}")
    return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════════════════════
# Positions block helper
# ═══════════════════════════════════════════════════════════════════════════════

def _positions_block(d: QERelaxData) -> str:
    lines = []
    for (sp, x, y, z), ifp in zip(d.positions, d.if_pos):
        coord = f"{sp:<4s}  {x:18.10f}  {y:18.10f}  {z:18.10f}"
        if ifp is not None:
            coord += f"   {ifp[0]} {ifp[1]} {ifp[2]}"
        lines.append(coord)
    return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════════════════════
# NEB input builder  —  correct QE v7.x structure
# ═══════════════════════════════════════════════════════════════════════════════

def build_neb_input(
    is_data:        QERelaxData,
    fs_data:        QERelaxData,
    *,
    pseudo_dir:     str   = "./pseudos/",
    outdir:         str   = "./tmp_neb/",
    prefix:         str   = "neb",
    n_images:       int   = 7,
    path_thr:       float = 0.05,
    nstep_path:     int   = 200,
    ds:             float = 1.0,
    string_method:  str   = "neb",
    opt_scheme:     str   = "quick-min",
    ci_scheme:      str   = "auto",
    k_max:          float = 0.20,
    k_min:          float = 0.15,
    first_last_opt: bool  = False,
    ecutwfc:        Optional[float] = None,
    ecutrho:        Optional[float] = None,
    kpts_str:       Optional[str]   = None,
) -> str:
    """
    Build a complete neb.x input file matching the correct QE v7.x structure:

      BEGIN
        &PATH ... /           ← path namelist (NO outdir/prefix here)
        BEGIN_ENGINE_INPUT    ← pw.x block (NOT BEGIN_PATH_INPUT)
          &CONTROL calculation='scf' ... /
          &SYSTEM  ... /
          &ELECTRONS ... /    ← NO &IONS block
          K_POINTS automatic
          ATOMIC_SPECIES
          CELL_PARAMETERS angstrom
        END_ENGINE_INPUT
        BEGIN_POSITIONS
          FIRST_IMAGE / LAST_IMAGE
        END_POSITIONS
      END
    """
    d = is_data   # IS is reference for shared parameters

    _ecutwfc = ecutwfc  if ecutwfc  is not None else d.ecutwfc
    _ecutrho = ecutrho  if ecutrho  is not None else d.ecutrho
    _kpts    = kpts_str if kpts_str is not None else d.kpoints_str

    first_last = ".true." if first_last_opt else ".false."

    species_lines = "\n".join(
        f"{sp:<4s}  {mass:10.5f}   {pseudo}"
        for sp, (mass, pseudo) in d.species.items()
    )

    # ──────────────────────────────────────────────────────────────────────
    # Positions unit
    # ──────────────────────────────────────────────────────────────────────
    # PREVIOUS VERSION (kept for reference): the FIRST_IMAGE / LAST_IMAGE
    # blocks below hardcoded 'crystal':
    #
    #     FIRST_IMAGE
    #     ATOMIC_POSITIONS crystal
    #     {_positions_block(is_data)}
    #
    #     LAST_IMAGE
    #     ATOMIC_POSITIONS crystal
    #     {_positions_block(fs_data)}
    #
    # WHY THAT WAS WRONG (especially when chaining with pw_qe):
    #   ASE writes ATOMIC_POSITIONS in 'angstrom' by default, so pw_qe's
    #   espresso.pwo (the file we feed in here) reports its "Begin final
    #   coordinates" in angstrom. Forcing the 'crystal' tag on top of those
    #   numbers makes neb.x reinterpret angstrom values as fractional
    #   coordinates → silently corrupted NEB images and meaningless barriers.
    #
    # FIX:
    #   parse_relax_out now captures the actual unit ('angstrom', 'crystal',
    #   'bohr', 'alat', ...) into QERelaxData.positions_unit. We use it here
    #   verbatim. IS and FS must agree on the unit; otherwise neb.x would see
    #   mixed coordinate systems.
    if is_data.positions_unit != fs_data.positions_unit:
        raise ValueError(
            f"IS and FS positions are in different units "
            f"({is_data.positions_unit} vs {fs_data.positions_unit}); "
            f"re-run the relaxes with a consistent ATOMIC_POSITIONS unit."
        )
    pos_unit = is_data.positions_unit or "crystal"

    return f"""\
BEGIN
BEGIN_PATH_INPUT
&PATH
  restart_mode     = 'from_scratch'
  string_method    = '{string_method}'
  nstep_path       = {nstep_path}
  ds               = {ds:.1f}
  opt_scheme       = '{opt_scheme}'
  num_of_images    = {n_images}
  k_max            = {k_max:.2f}
  k_min            = {k_min:.2f}
  path_thr         = {path_thr:.4f}
  CI_scheme        = '{ci_scheme}'
  first_last_opt   = {first_last}
/
END_PATH_INPUT

BEGIN_ENGINE_INPUT
&CONTROL
  calculation      = 'scf'
  restart_mode     = 'from_scratch'
  pseudo_dir       = '{pseudo_dir}'
  outdir           = '{outdir}'
  prefix           = '{prefix}'
  tprnfor          = .true.
  tstress          = .false.
/
&SYSTEM
  ibrav            = 0
  nat              = {d.nat}
  ntyp             = {d.ntyp}
  ecutwfc          = {_ecutwfc:.1f}
  ecutrho          = {_ecutrho:.1f}
  occupations      = 'smearing'
  smearing         = '{d.smearing_type}'
  degauss          = {d.degauss:.4f}
  nosym            = .true.
  noncolin         = .false.
/
&ELECTRONS
  conv_thr         = 1.0d-8
  mixing_beta      = 0.4
  electron_maxstep = 200
  diagonalization  = 'david'
/

K_POINTS automatic
{_kpts}

ATOMIC_SPECIES
{species_lines}

CELL_PARAMETERS angstrom
{_cell_angstrom_block(d)}
END_ENGINE_INPUT

BEGIN_POSITIONS

FIRST_IMAGE
ATOMIC_POSITIONS {pos_unit}
{_positions_block(is_data)}

LAST_IMAGE
ATOMIC_POSITIONS {pos_unit}
{_positions_block(fs_data)}

END_POSITIONS

END
"""


# ═══════════════════════════════════════════════════════════════════════════════
# Input validation (structured user errors, before recovery is armed)
# ═══════════════════════════════════════════════════════════════════════════════

def _is_whole_number(value, minimum: int) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= minimum


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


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


def _validate_path_settings(
    n_images, path_thr, nstep_path, ds, string_method, opt_scheme, ci_scheme,
    k_max, k_min, first_last_opt,
) -> None:
    if not _is_whole_number(n_images, 2) or not _is_whole_number(nstep_path, 1):
        raise_user_error(
            logger, "INVALID_NEB_SETTINGS",
            "The number of images must be at least 2 and the number of path steps at least 1.",
        )
    if not all(_is_number(value) and value > 0 for value in (path_thr, ds, k_max, k_min)):
        raise_user_error(
            logger, "INVALID_NEB_SETTINGS",
            "path_thr, ds, k_max and k_min must be positive numbers.",
        )
    if (
        string_method not in _STRING_METHODS
        or opt_scheme not in _OPT_SCHEMES
        or ci_scheme not in _CI_SCHEMES
        or not isinstance(first_last_opt, bool)
    ):
        raise_user_error(
            logger, "INVALID_NEB_SETTINGS",
            "Use string_method neb or smd, opt_scheme quick-min, broyden, broyden2, sd or langevin, "
            "and CI scheme no-CI, auto or manual.",
        )


def _validate_engine_settings(ecutwfc, ecutrho, kpts_str, prefix, output_dir, nproc, ni) -> None:
    if not (_is_number(ecutwfc) and ecutwfc >= 0 and _is_number(ecutrho) and ecutrho >= 0):
        raise_user_error(
            logger, "INVALID_ENGINE_OVERRIDES",
            "Cutoff overrides must be numbers of at least 0; 0 keeps the value from the endpoint run.",
        )
    if not isinstance(kpts_str, str) or (kpts_str and _KPOINTS_PATTERN.fullmatch(kpts_str) is None):
        raise_user_error(
            logger, "INVALID_ENGINE_OVERRIDES",
            "The k-point override must be empty or six whole numbers: three grid sizes then three 0/1 shifts.",
        )
    if kpts_str and any(int(value) < 1 for value in kpts_str.split()[:3]):
        raise_user_error(
            logger, "INVALID_ENGINE_OVERRIDES",
            "The k-point grid sizes must be at least 1.",
        )
    if not isinstance(prefix, str) or _PREFIX_PATTERN.fullmatch(prefix) is None:
        raise_user_error(
            logger, "INVALID_PREFIX",
            "The prefix must be a plain name using letters, digits, '.', '_' or '-'.",
        )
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
    if not _is_whole_number(nproc, 1) or (ni is not None and (not _is_whole_number(ni, 1) or nproc % ni != 0)):
        raise_user_error(
            logger, "INVALID_PARALLEL_SETTINGS",
            "MPI processes must be at least 1, and the image groups (ni) must divide them evenly.",
        )


def _validate_image_groups(ni, n_images, first_last_opt) -> None:
    """neb.x refuses more image groups than images it moves (verified)."""

    if ni is None:
        return
    movable_images = n_images if first_last_opt else n_images - 2
    if ni > movable_images:
        raise_user_error(
            logger, "INVALID_PARALLEL_SETTINGS",
            "The image groups (ni) cannot exceed the images that move: the number of images minus 2, "
            "or all images when the endpoints are optimised.",
        )


def _validate_pseudopotential_map_type(pseudopotentials_map) -> None:
    if pseudopotentials_map is not None and not isinstance(pseudopotentials_map, dict):
        raise_user_error(
            logger, "INVALID_PSEUDOPOTENTIAL_NAME",
            "The pseudopotential map must map element symbols to file names.",
        )


def _validate_pseudopotential_names(pseudopotentials_map) -> None:
    """Pseudopotential names become file names, so they must be plain names."""

    for element, filename in pseudopotentials_map.items():
        if (
            not isinstance(element, str)
            or not element.strip()
            or not isinstance(filename, str)
            or not filename.strip()
            or filename in {".", ".."}
            or filename != os.path.basename(filename)
            or "\\" in filename
        ):
            raise_user_error(
                logger, "INVALID_PSEUDOPOTENTIAL_NAME",
                "Each pseudopotential must be given as a plain file name without folders.",
            )


def _parse_endpoint(path: str) -> QERelaxData:
    """Parse one endpoint; an unreadable or incomplete relax output is a user error."""

    try:
        data = parse_relax_out(path)
    except Exception:
        raise_user_error(
            logger, "INVALID_ENDPOINT_OUTPUT",
            "An endpoint file is not a complete pw.x relax output with final atomic positions.",
        )
    if data.nat < 1 or len(data.cell_vectors_alat) != 3 or not data.species or len(data.positions) != data.nat:
        raise_user_error(
            logger, "INVALID_ENDPOINT_OUTPUT",
            "An endpoint file is missing the cell, species or atomic positions of a pw.x relax run.",
        )
    return data


def _validate_endpoint_pair(is_data: QERelaxData, fs_data: QERelaxData) -> None:
    if (
        is_data.nat != fs_data.nat
        or set(is_data.species) != set(fs_data.species)
        or is_data.positions_unit != fs_data.positions_unit
    ):
        raise_user_error(
            logger, "ENDPOINT_MISMATCH",
            "The initial and final states must have the same atoms, species and coordinate units.",
        )


def _neb_failure_message(returncode: int, neb_out_path: str, local_outdir: str) -> str:
    """Build a single error string so the failure log shows it all."""

    ui_msg = f"neb.x exited with code {returncode}\n\n"
    if os.path.exists(neb_out_path):
        tail = "\n".join(Path(neb_out_path).read_text().splitlines()[-60:])
        ui_msg += f"=== LAST 60 LINES OF neb.out ===\n{tail}\n"
    else:
        ui_msg += "=== neb.out WAS NOT GENERATED ===\n"
    crash_path = os.path.join(local_outdir, "CRASH")
    if os.path.exists(crash_path):
        ui_msg += f"\n=== QE CRASH FILE ===\n{Path(crash_path).read_text()}\n"
    return ui_msg


def _read_barriers(neb_out_path: str) -> Tuple[List[str], List[str]]:
    """Every forward and backward activation energy neb.out reports, in order."""

    text = Path(neb_out_path).read_text()
    fwd = re.findall(r"activation energy\s*\(->\)\s*=\s*([\d.\-]+)\s*eV", text, re.IGNORECASE)
    rev = re.findall(r"activation energy\s*\(<-\)\s*=\s*([\d.\-]+)\s*eV", text, re.IGNORECASE)
    return fwd, rev


def _neb_command(nproc: int, ni: Optional[int], inp_path: str) -> List[str]:
    """mpirun + neb.x argument list (the legacy shell command, without the shell)."""

    cmd = ["mpirun", "--allow-run-as-root", "-np", str(nproc), "neb.x"]
    if ni:
        cmd += ["-ni", str(ni)]
    return cmd + ["-inp", inp_path]


def _preflight_executables(*executables: str) -> None:
    """A missing MPI or QE program is an image defect, not a user error."""

    missing = [exe for exe in executables if shutil.which(exe) is None]
    if missing:
        raise RuntimeError(f"Required executable(s) not found on PATH: {', '.join(missing)}")


# ═══════════════════════════════════════════════════════════════════════════════
# Flyte task
# ═══════════════════════════════════════════════════════════════════════════════

@task(
    container_image=TASK_IMAGE,
    requests=_RESOURCES,
    limits=_RESOURCES,
)
def neb_qe(
    # --- Required inputs (chain from pw_qe relax outputs) ---
    is_pwo_file: FlyteFile,                  # = pw_qe(...).output_file from IS relax
    fs_pwo_file: FlyteFile,                  # = pw_qe(...).output_file from FS relax

    # --- Pseudo handling (mirrors pw_qe pattern) ---
    pseudopotentials_map: Optional[Dict[str, str]] = None,  # auto-derived from IS .pwo if empty
    pseudo_dir: Optional[FlyteDirectory] = None,            # tried first; falls back to QE repo

    # --- NEB algorithmic parameters ---
    n_images:       int   = 7,
    nproc:          int   = 7,
    path_thr:       float = 0.05,
    nstep_path:     int   = 200,
    ds:             float = 1.0,
    string_method:  str   = "neb",
    opt_scheme:     str   = "quick-min",
    ci_scheme:      str   = "auto",
    k_max:          float = 0.20,
    k_min:          float = 0.15,
    first_last_opt: bool  = False,
    ni: Optional[int] = None, # neb.x ni tag

    # --- Optional overrides (parsed from IS .pwo if left at defaults) ---
    ecutwfc:    float = 0.0,
    ecutrho:    float = 0.0,
    kpts_str:   str   = "",

    prefix:     str = "neb",
    output_dir: str = "./run_outputs/",   # all artifacts land in this single folder

    # ==================== MATTER TERMINATION RECOVERY: INPUT START ====================
    timeout_minutes: Optional[int] = None,  # Logged only; the platform backend owns the limit
    checkpointing: Optional[bool] = None,
    checkpoint_interval_minutes: Optional[int] = None,
    # ==================== MATTER TERMINATION RECOVERY: INPUT END ======================
) -> NEBOutput:
    """Run a NEB calculation between two relaxed endpoints.

    The IS and FS endpoints are typically produced by `pw_qe` with
    calculation_mode="relax" (or "vc-relax"). Pass each `pw_qe` result's
    `output_file` directly into `is_pwo_file` / `fs_pwo_file` to chain.

    Args:
        is_pwo_file:          pw.x relax output (.pwo) for the Initial State.
                              From pw_qe: `is_relax_result.output_file`.
        fs_pwo_file:          pw.x relax output (.pwo) for the Final State.
        pseudopotentials_map: Optional, default None. {element: UPF filename}.
                              If empty or None, auto-extracted from the IS
                              .pwo's species table.
        pseudo_dir:           Optional folder of UPF files (e.g. a GCP
                              bucket). Resolved via the same helper pw_qe uses;
                              falls back to the official QE repository when a
                              UPF is missing locally.
        n_images / path_thr / nstep_path / ds / string_method /
        opt_scheme / ci_scheme / k_max / k_min / first_last_opt:
            Passed straight to the &PATH namelist.
        nproc / ni:           MPI processes for neb.x and optional image
                              groups (-ni); ni must divide nproc.
        ecutwfc / ecutrho / kpts_str: optional overrides; leave at defaults
                              (0.0 / "") to inherit from the IS .pwo.
        prefix:               QE prefix used inside the outdir.
        output_dir:           Relative workspace where neb_input.dat, neb.out,
                              the results_metadata.json, and tmp_neb/ are written.
        timeout_minutes:      Optional int, default None. Logged only.
        checkpointing:        Optional bool, default None (disabled).
        checkpoint_interval_minutes: Optional int, default None (60 when on).

    Returns:
        NEBOutput NamedTuple with:
            - neb_input_file:   The generated neb_input.dat
            - neb_output_file:  The raw neb.out
            - outdir:           tmp_neb/ scratch directory (for restart/inspection)
            - results_metadata: JSON containing forward/backward activation
                                energies plus IS/FS total energies.
    """
    # Reuse pw_qe's pseudo resolver: tries pseudo_dir first, falls back to QE repo
    from utils.qe_calculator_utils import enable_gpu_driver_libs, resolve_pseudopotentials

    _validate_checkpoint_settings(checkpointing, checkpoint_interval_minutes)
    _validate_path_settings(
        n_images, path_thr, nstep_path, ds, string_method, opt_scheme, ci_scheme,
        k_max, k_min, first_last_opt,
    )
    _validate_engine_settings(ecutwfc, ecutrho, kpts_str, prefix, output_dir, nproc, ni)
    _validate_image_groups(ni, n_images, first_last_opt)
    _validate_pseudopotential_map_type(pseudopotentials_map)

    # neb.x via mpirun-as-root inside Docker
    os.environ["OMPI_ALLOW_RUN_AS_ROOT"] = "1"
    os.environ["OMPI_ALLOW_RUN_AS_ROOT_CONFIRM"] = "1"
    os.environ["OMPI_MCA_hwloc_base_binding_policy"] = "none"
    os.environ["OMPI_MCA_btl"] = "tcp,self"

    # --- THE INFINIBAND EXORCISM ---
    os.environ["OMPI_MCA_coll_hcoll_enable"] = "0"  # Turn off Mellanox HCOLL
    os.environ["UCX_TLS"] = "tcp,sm,self"           # Force standard TCP/Shared Memory
    os.environ["UCX_WARN_UNUSED_ENV_VARS"] = "n"    # Silence UCX complaining
    enable_gpu_driver_libs()

    # 1. Setup Output Directory — single folder holds neb_input.dat, neb.out,
    #    results_metadata.json, and tmp_neb/ scratch.
    work_dir = os.path.abspath(output_dir)
    os.makedirs(work_dir, exist_ok=True)

    # neb.x's outdir (analogous to pw_qe's local_outdir)
    local_outdir = os.path.join(work_dir, "tmp_neb")
    os.makedirs(local_outdir, exist_ok=True)
    logger.info("Created the NEB run folder with tmp_neb/ for neb.x scratch data.")

    inp_path = os.path.join(work_dir, "neb_input.dat")
    neb_out_path = os.path.join(work_dir, "neb.out")
    metadata_path = os.path.join(work_dir, "results_metadata.json")

    # ==================== MATTER TERMINATION RECOVERY: SESSION START ====================
    progress = {"stage": "setup", "E_IS_Ry": None, "E_FS_Ry": None}

    def _write_recovery_metadata(error_code: str, message: str, **extra) -> None:
        write_json_atomically(
            metadata_path,
            {
                "n_images": n_images,
                "E_IS_Ry": progress["E_IS_Ry"],
                "E_FS_Ry": progress["E_FS_Ry"],
                "success": False,
                "error_code": error_code,
                "error_message": message,
                "interrupted_stage": progress["stage"],
                **extra,
            },
        )

    def _before_termination(signum: int) -> None:
        _write_recovery_metadata(
            "TASK_TERMINATED",
            "The NEB calculation was stopped before completion. "
            "The input, the neb.x output and the calculation files so far have been saved.",
            termination_signal=signum,
        )

    recovery = RecoverySession(
        output_type=NEBOutput,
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
        # 2. Download IS / FS relax outputs (works for FlyteFile in Flyte AND for
        #    plain local paths wrapped in FlyteFile for isolated local runs).
        is_path = is_pwo_file.download()
        fs_path = fs_pwo_file.download()

        # 3. Parse endpoints (cell, species, cutoffs, k-points, smearing, positions)
        is_data = _parse_endpoint(is_path)
        fs_data = _parse_endpoint(fs_path)
        _validate_endpoint_pair(is_data, fs_data)
        progress["E_IS_Ry"] = is_data.total_energy
        progress["E_FS_Ry"] = fs_data.total_energy

        # 4. Auto-derive pseudopotentials_map from the IS .pwo species table if not given
        #    (_parse_endpoint guarantees a non-empty species table).
        if not pseudopotentials_map:
            pseudopotentials_map = {sp: pseudo for sp, (_, pseudo) in is_data.species.items()}
            logger.info("Pseudopotentials taken from the initial-state output: %s", pseudopotentials_map)
        _validate_pseudopotential_names(pseudopotentials_map)

        # 5. Resolve Pseudos (same pattern as pw_qe: pseudo_dir → fallback to QE repo)
        pseudo_out = resolve_pseudopotentials(
            pseudopotentials_map=pseudopotentials_map,
            pseudo_dir=pseudo_dir,
            local_target_dir="/pseudo"
        )

        # 6. Build NEB input
        content = build_neb_input(
            is_data, fs_data,
            pseudo_dir=pseudo_out.pseudo_dir.rstrip("/") + "/",
            outdir=local_outdir,
            prefix=prefix,
            n_images=n_images,
            path_thr=path_thr,
            nstep_path=nstep_path,
            ds=ds,
            string_method=string_method,
            opt_scheme=opt_scheme,
            ci_scheme=ci_scheme,
            k_max=k_max,
            k_min=k_min,
            first_last_opt=first_last_opt,
            ecutwfc=ecutwfc if ecutwfc > 0 else None,
            ecutrho=ecutrho if ecutrho > 0 else None,
            kpts_str=kpts_str if kpts_str else None,
        )

        Path(inp_path).write_text(content)
        logger.info(
            "Wrote the NEB input: nat=%s species=%s ecutwfc=%s kpts='%s'; E_IS=%.6f Ry E_FS=%.6f Ry.",
            is_data.nat, list(is_data.species), is_data.ecutwfc, is_data.kpoints_str,
            is_data.total_energy, fs_data.total_energy,
        )

        _preflight_executables("mpirun", "neb.x")

        # ==================== MATTER TERMINATION RECOVERY: OUTPUT BINDING START ====================
        # Keys are the exact NamedTuple output names. The barrier floats are
        # recovered through results_metadata. The broad outdir is published
        # last, after neb.x has stopped.
        recovery.bind_outputs(
            critical=("results_metadata",),
            results_metadata=metadata_path,
            neb_input_file=inp_path,
            neb_output_file=neb_out_path,
            outdir=local_outdir,
        )
        recovery.arm()
        # ==================== MATTER TERMINATION RECOVERY: OUTPUT BINDING END ======================

        # 7. Execute neb.x
        cmd = _neb_command(nproc, ni, inp_path)
        logger.info("Running neb.x with %s MPI processes.", nproc)

        progress["stage"] = "neb"
        if recovery.checkpointing:
            _write_recovery_metadata(
                "TASK_IN_PROGRESS",
                "The NEB calculation was still running when this checkpoint was saved.",
            )
        # ==================== MATTER TERMINATION RECOVERY: MANAGED ENGINE START ====================
        # neb.x checks for <prefix>.EXIT in its working directory (not in
        # outdir), so the clean-stop flag is written to work_dir.
        with recovery.running_engine(
            stop_callback=lambda: stop_qe_cleanly(work_dir, prefix, logger, wait_seconds=60)
        ):
            returncode = run_streaming_command(
                cmd, logger, cwd=work_dir, check=False, output_path=neb_out_path,
            )
        # ==================== MATTER TERMINATION RECOVERY: MANAGED ENGINE END ======================

        if returncode != 0:
            raise RuntimeError(_neb_failure_message(returncode, neb_out_path, local_outdir))

        # 8. Extract barrier metadata
        progress["stage"] = "result_extraction"
        fwd, rev = _read_barriers(neb_out_path)
        metadata = {
            "n_images": n_images,
            "E_IS_Ry": is_data.total_energy,
            "E_FS_Ry": fs_data.total_energy,
            "forward_barrier_eV":  float(fwd[-1]) if fwd else None,
            "backward_barrier_eV": float(rev[-1]) if rev else None,
            "success": bool(fwd or rev),
        }

        if not (fwd and rev):
            # The barrier outputs are floats; a run without both barriers
            # cannot return them, so it fails with the files published.
            raise RuntimeError("neb.out reports no forward and backward activation energy.")
        logger.info("Forward  barrier (IS→TS): %s eV", fwd[-1])
        logger.info("Backward barrier (FS→TS): %s eV", rev[-1])

        write_json_atomically(metadata_path, metadata)

        return NEBOutput(
            neb_input_file=FlyteFile(inp_path),
            neb_output_file=FlyteFile(neb_out_path),
            outdir=FlyteDirectory(local_outdir),
            forward_barrier_eV=metadata["forward_barrier_eV"],
            backward_barrier_eV=metadata["backward_barrier_eV"],
            results_metadata=FlyteFile(metadata_path),
        )

    # ==================== MATTER TERMINATION RECOVERY: FAILURE PUBLISH START ====================
    except Exception as exc:
        if USER_ERROR_MARKER not in str(exc):
            _write_recovery_metadata(
                "TASK_RUNTIME_FAILURE",
                f"The NEB calculation stopped unexpectedly ({type(exc).__name__}); "
                "the files produced so far have been saved.",
            )
        recovery.publish_failure(exc)
        raise
    # ==================== MATTER TERMINATION RECOVERY: FAILURE PUBLISH END ======================


@dynamic
def neb_qe_dyn(
    # --- Required inputs (chain from pw_qe relax outputs) ---
    is_pwo_file: FlyteFile,
    fs_pwo_file: FlyteFile,

    # --- Override/Hardware Parameters ---
    cpu_request:   str  = "8",
    mem_request:   int  = 32,
    gpu_request:   int  = 0,
    ephemeral_storage_request: int = 10,

    # --- Pseudo handling (mirrors pw_qe pattern) ---
    pseudopotentials_map: Optional[Dict[str, str]] = None,
    pseudo_dir: Optional[FlyteDirectory] = None,

    # --- NEB algorithmic parameters ---
    n_images:       int   = 7,
    nproc:          int   = 7,
    path_thr:       float = 0.05,
    nstep_path:     int   = 200,
    ds:             float = 1.0,
    string_method:  str   = "neb",
    opt_scheme:     str   = "quick-min",
    ci_scheme:      str   = "auto",
    k_max:          float = 0.20,
    k_min:          float = 0.15,
    first_last_opt: bool  = False,
    ni:             Optional[int] = None,

    # --- Optional overrides (parsed from IS .pwo if left at defaults) ---
    ecutwfc:    float = 0.0,
    ecutrho:    float = 0.0,
    kpts_str:   str   = "",

    prefix:     str = "neb",
    output_dir: str = "./run_outputs/",

    # ==================== MATTER TERMINATION RECOVERY: DYNAMIC INPUT START ====================
    timeout_minutes: Optional[int] = None,
    checkpointing: Optional[bool] = None,
    checkpoint_interval_minutes: Optional[int] = None,
    # ==================== MATTER TERMINATION RECOVERY: DYNAMIC INPUT END ======================
) -> NEBOutput:
    """Dynamic wrapper: applies validated resource overrides to neb_qe.

    Args:
        cpu_request  : CPU cores to request, as a whole-number string (e.g. "8").
        mem_request  : Memory to request in GiB (e.g. 32).
        gpu_request  : GPUs to request; 1 or more routes to the GPU image.
        ephemeral_storage_request : Scratch storage to request in GiB (e.g. 10).
        nproc        : neb.x MPI processes; at most cpu_request.
        timeout_minutes : Optional int, default None. Logged only; the platform
                       backend owns the run-time limit.
        checkpointing   : Optional bool, default None (disabled).
        checkpoint_interval_minutes : Optional int, default None (60 when on).
        (all remaining args) : Passed through unchanged to neb_qe.

    Returns:
        NEBOutput: Result from neb_qe with overridden resources.
    """
    # ==================== MATTER HARDWARE ROUTING ====================
    user_resources, cpu_cores = build_user_resources(
        logger,
        cpu_request=cpu_request,
        mem_request=mem_request,
        gpu_request=gpu_request,
        ephemeral_storage_request=ephemeral_storage_request,
    )
    # The GPU request selects the matching image.
    target_image = GPU_TASK_IMAGE if gpu_request >= 1 else TASK_IMAGE
    if not _is_whole_number(nproc, 1) or nproc > cpu_cores:
        raise_user_error(
            logger, "INVALID_PARALLEL_SETTINGS",
            "The number of MPI processes must be a whole number no greater than the requested CPUs.",
        )

    logger.info(
        "Resource selection: cpu=%s, memory=%sGi, ephemeral_storage=%sGi, gpu=%s, "
        "nproc=%s, timeout_minutes=%s, termination_grace_seconds=%s.",
        cpu_request, mem_request, ephemeral_storage_request, gpu_request,
        nproc, timeout_minutes, DEFAULT_TERMINATION_GRACE_SECONDS,
    )

    # ==================== MATTER TERMINATION RECOVERY: DYNAMIC OVERRIDES START ====================
    _overrides = dict(
        container_image=target_image,
        requests=user_resources,
        limits=user_resources,
        pod_template=termination_grace_pod_template(),
    )
    # The platform backend owns the runtime clock and aborts at T; no task timeout.
    # ==================== MATTER TERMINATION RECOVERY: DYNAMIC OVERRIDES END ======================

    return neb_qe(
        is_pwo_file=is_pwo_file,
        fs_pwo_file=fs_pwo_file,
        pseudopotentials_map=pseudopotentials_map,
        pseudo_dir=pseudo_dir,
        n_images=n_images,
        nproc=nproc,
        path_thr=path_thr,
        nstep_path=nstep_path,
        ds=ds,
        string_method=string_method,
        opt_scheme=opt_scheme,
        ci_scheme=ci_scheme,
        k_max=k_max,
        k_min=k_min,
        first_last_opt=first_last_opt,
        ni=ni,
        ecutwfc=ecutwfc,
        ecutrho=ecutrho,
        kpts_str=kpts_str,
        prefix=prefix,
        output_dir=output_dir,
        # ==================== MATTER TERMINATION RECOVERY: TIMEOUT FORWARDING START ====================
        timeout_minutes=timeout_minutes,
        checkpointing=checkpointing,
        checkpoint_interval_minutes=checkpoint_interval_minutes,
        # ==================== MATTER TERMINATION RECOVERY: TIMEOUT FORWARDING END ======================
    ).with_overrides(**_overrides)


if __name__ == "__main__":
    print("--- Testing neb_qe locally (FAST DEBUG MODE) ---")

    # Isolated local run with parameters minimized to bypass physical convergence
    # and strictly test the data parsing, input generation, and execution pipeline.
    result = neb_qe(
        is_pwo_file=FlyteFile("IS/relax.out"),
        fs_pwo_file=FlyteFile("FS/relax.out"),
        pseudo_dir=FlyteDirectory("./pseudos/"),
        prefix="neb",
        n_images=3,               # Small path for a quick check
        nproc=1,                  # 1 MPI process to prevent local resource hanging
        path_thr=100.0,           # Massive threshold so it immediately "converges"
        nstep_path=1,             # Hard cap at 1 optimization step
        ecutwfc=10.0,             # Extremely low wavefunction cutoff to speed up SCF
        ecutrho=40.0,             # Extremely low charge density cutoff
        kpts_str="1 1 1 0 0 0",   # Gamma point only for the fastest possible calculation
        output_dir="./run_outputs/",
    )

    print("\n[SUCCESS] NEB Fast Debug Completed!")
    print(f"NEB Input:    {result.neb_input_file}")
    print(f"NEB Output:   {result.neb_output_file}")
    print(f"Outdir:       {result.outdir}")
    print(f"Metadata:     {result.results_metadata}")
