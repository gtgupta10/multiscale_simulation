"""Electronic band structure, density of states and band gap with Quantum ESPRESSO.

Starts from a finished pw.x SCF (the outdir and the input file pw_qe returns) and
runs, on its converged charge density:

- ``bands``: pw.x ``calculation='bands'`` along a high-symmetry k-path. The path
  comes from the cell's Bravais lattice (ASE ``Cell.bandpath``) unless the user
  gives one, e.g. ``"GXWKGL"``. A 2D slab (SCF k-mesh with kz = 1) gets an
  in-plane path.
- ``dos``: pw.x ``calculation='nscf'`` on a dense Monkhorst-Pack mesh with
  optimized tetrahedra, then dos.x (total DOS) and, unless turned off,
  projwfc.x (DOS projected on every element and orbital: s, p, d, f).
- ``bands_and_dos`` (default): both, from two separate copies of the SCF data.

Use it for: band gaps (value, direct or indirect, where the band edges sit),
band-structure and DOS plots, which orbitals form the valence and conduction band
edges, and metallic versus insulating behaviour.

Band gap: from every k-point the task sampled (path and mesh). For a
non-spin-polarized calculation the occupied bands are counted from the number of
electrons; otherwise bands are split at the SCF Fermi level. Overlapping bands
give ``gap_type = "metal"`` and a gap of 0. Without an empty band (nbnd too small
to reach the conduction band) the gap is reported as unknown. A semilocal
functional (LDA, PBE) underestimates gaps; the task reports what the SCF gives.

The SCF input must be an SCF (not relax or vc-relax: their input holds the
starting geometry, not the one the charge density belongs to) and must use a
Monkhorst-Pack mesh (gamma-point tricks cannot be continued). Every setting of
the SCF (functional, cutoffs, spin, Hubbard, ...) is kept; the task changes only
the calculation, the k-points, the number of bands and, for the DOS, the
occupations. The pseudopotentials are read from the SCF's ``<prefix>.save``
folder, where pw.x copies them.

Outputs: the gap, its type and the Fermi level; band-structure and DOS plots (SVG)
with their data as CSV; the projected DOS as CSV; a folder with every QE input and
output (``qe_files``); ``results_metadata.json`` with the settings, every band
energy, the DOS and PDOS series and the band edges (the UI charts from it).

Engine failure: when pw.x, dos.x or projwfc.x stops with an error after writing
output, the task succeeds with ``success: false`` and ``error_code``
``QE_RUN_FAILED``, ``DOS_RUN_FAILED`` or ``PROJWFC_RUN_FAILED`` in the metadata,
and returns every file written so far. Results of the steps that finished stay in
the metadata.

Abort (manual or platform runtime limit): pw.x is stopped through its EXIT file
and dos.x / projwfc.x by SIGTERM; the QE files, the results written so far and
the metadata are saved to ``partial_results/<execution_id>/<node_id>/<output_name>/``.
An out-of-memory kill or SIGKILL runs no recovery: only a checkpoint completed
earlier survives (checkpointing is off by default).

GPU: not supported; the task runs on the CPU image.

# Local test with Docker (run from this task's folder)
docker run -it --rm \
  -v "$(pwd)":/workspace \
  -v "$(git rev-parse --show-toplevel)/common/utils":/utils \
  -w /workspace \
  REGISTRY/matter-flyte-tasks/qe_cpu:v2 \
  /bin/bash -c 'export PYTHONPATH=$PYTHONPATH:/; exec /bin/bash'

# Then, inside the container:
python matterv1_bands_qe.py <scf_outdir> <scf_input.pwi>

# Registration (from the repository root)
common/dev/register.sh tasks/quantum_simulation/plane_wave_dft/dft_band_structure/matterv1_bands_qe.py
"""

import csv
import glob
import io
import math
import os
import re
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Dict, List, NamedTuple, Optional, Tuple

from flytekit import Resources, dynamic, task
from flytekit.types.directory import FlyteDirectory
from flytekit.types.file import FlyteFile

from utils.process_control import terminate_descendants
from utils.process_logging import build_thread_limited_env, run_streaming_command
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

logger = get_task_logger(__name__)

TASK_IMAGE = "REGISTRY/matter-flyte-tasks/qe_cpu:v2"

HARTREE_TO_EV = 27.211386245988
# Plots show this window around the Fermi level (eV); the CSV and metadata hold everything.
PLOT_WINDOW_EV = 10.0
# Two eigenvalues closer than this (eV) count as the same level.
_LEVEL_TOL_EV = 1e-3

# Open MPI settings for the QE executables: the same ones the pw.x calculator
# (utils.qe_calculator_utils.QE_DFT_Calculator) and dielectric_qe set.
_MPI_ENV = {
    "OMPI_ALLOW_RUN_AS_ROOT": "1",
    "OMPI_ALLOW_RUN_AS_ROOT_CONFIRM": "1",
    "OMPI_MCA_hwloc_base_binding_policy": "none",
    "OMPI_MCA_btl": "tcp,self",
    "OMPI_MCA_coll_hcoll_enable": "0",
    "UCX_TLS": "tcp,sm,self",
    "UCX_WARN_UNUSED_ENV_VARS": "n",
}

_CARD_NAMES = (
    "ATOMIC_SPECIES", "ATOMIC_POSITIONS", "K_POINTS", "ADDITIONAL_K_POINTS",
    "CELL_PARAMETERS", "OCCUPATIONS", "CONSTRAINTS", "ATOMIC_VELOCITIES",
    "ATOMIC_FORCES", "SOLVENTS", "HUBBARD",
)
# Namelists a bands / nscf run reads; &IONS and &CELL belong to relaxations.
_NAMELIST_ORDER = ("control", "system", "electrons")


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
class BandsCalculation(str, Enum):
    """What to compute from the SCF: the band structure, the DOS, or both."""

    BANDS_AND_DOS = "bands_and_dos"
    BANDS = "bands"
    DOS = "dos"


@dataclass
class BandsParameters:
    """The k-path of the band structure.

    Only used when calculation is BANDS or BANDS_AND_DOS.
    """

    kpath: Optional[str] = None   # special-point path, e.g. "GXWKGL" or "GXM,GR"; None = from the lattice
    npoints: int = 100            # k-points along the whole path (20-2000)


@dataclass
class DosParameters:
    """The dense k-mesh and the energy grid of the DOS.

    Only used when calculation is DOS or BANDS_AND_DOS.
    """

    kmesh: Optional[str] = None   # "kx,ky,kz"; None = twice the SCF mesh (kz kept at 1 for a slab)
    delta_e_eV: float = 0.01      # energy step of the DOS (eV), 0.001-1
    projected: bool = True        # also run projwfc.x for the element- and orbital-projected DOS


class BandsOutput(NamedTuple):
    band_gap_eV: Optional[float]                 # None when no empty band was computed or the runs failed
    gap_type: str                                # "direct", "indirect", "metal" or "unknown"
    fermi_energy_eV: Optional[float]             # SCF Fermi level (highest occupied level for fixed occupations)
    band_structure_plot: Optional[FlyteFile]     # band_structure.svg (bands route)
    band_structure_csv: Optional[FlyteFile]      # band_structure.csv: k-distance, k-point, label, every band (eV)
    dos_plot: Optional[FlyteFile]                # dos.svg (DOS route)
    dos_csv: Optional[FlyteFile]                 # dos.csv: energy, DOS, integrated DOS
    pdos_csv: Optional[FlyteFile]                # pdos.csv: energy, total, one column per element and orbital
    qe_files: FlyteDirectory                     # every QE input and output written
    job_metadata: FlyteFile                      # results_metadata.json


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------
def _engine_started(output_path: str) -> bool:
    """Return whether the launched engine wrote native output."""

    return os.path.isfile(output_path) and os.path.getsize(output_path) > 0


def _is_number(value) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _is_whole(value, minimum: int) -> bool:
    return not isinstance(value, bool) and isinstance(value, int) and value >= minimum


def _validate_checkpoint_settings(checkpointing, checkpoint_interval_minutes) -> None:
    """Reject malformed checkpoint inputs before the recovery session exists."""

    if checkpointing is not None and not isinstance(checkpointing, bool):
        raise_user_error(logger, "INVALID_CHECKPOINT_SETTINGS", "checkpointing must be true or false.")
    if checkpointing and checkpoint_interval_minutes is not None and not _is_whole(
        checkpoint_interval_minutes, 1
    ):
        raise_user_error(
            logger,
            "INVALID_CHECKPOINT_SETTINGS",
            "checkpoint_interval_minutes must be a whole number of at least 1.",
        )


def _parse_kmesh(text) -> Optional[Tuple[int, int, int]]:
    """"8,8,8" or "8 8 8" -> (8, 8, 8); None when it is not three whole numbers from 1 to 100."""

    if not isinstance(text, str):
        return None
    parts = [part for part in re.split(r"[,\s]+", text.strip()) if part]
    if len(parts) != 3 or not all(re.fullmatch(r"\d+", part) for part in parts):
        return None
    values = tuple(int(part) for part in parts)
    return values if all(1 <= value <= 100 for value in values) else None


def _validate_bands_parameters(params: BandsParameters) -> None:
    if not _is_whole(params.npoints, 20) or params.npoints > 2000:
        raise_user_error(
            logger,
            "INVALID_BANDS_PARAMETERS",
            "The number of k-points along the path must be a whole number from 20 to 2000.",
        )
    if params.kpath is not None and (
        not isinstance(params.kpath, str) or not re.fullmatch(r"[A-Za-z0-9,]+", params.kpath.strip())
    ):
        raise_user_error(
            logger,
            "INVALID_KPATH",
            "The k-path must be special-point letters, with a comma between separate segments, "
            "for example GXWKGL or GXM,GR.",
        )


def _validate_dos_parameters(params: DosParameters) -> None:
    if params.kmesh is not None and _parse_kmesh(params.kmesh) is None:
        raise_user_error(
            logger,
            "INVALID_DOS_PARAMETERS",
            "The DOS k-mesh must be three whole numbers from 1 to 100, for example 8,8,8.",
        )
    if not (_is_number(params.delta_e_eV) and 0.001 <= params.delta_e_eV <= 1.0):
        raise_user_error(
            logger,
            "INVALID_DOS_PARAMETERS",
            "The DOS energy step must be a number from 0.001 to 1 eV.",
        )
    if not isinstance(params.projected, bool):
        raise_user_error(logger, "INVALID_DOS_PARAMETERS", "projected must be true or false.")


def _find_qe_prefix(outdir: str) -> Optional[str]:
    """The prefix of the single ``<prefix>.save`` folder in a pw.x outdir, else None."""

    prefixes = sorted(
        name[: -len(".save")]
        for name in os.listdir(outdir)
        if name.endswith(".save") and os.path.isdir(os.path.join(outdir, name))
    )
    if len(prefixes) != 1 or not re.fullmatch(r"[A-Za-z0-9_.+-]+", prefixes[0]):
        return None
    return prefixes[0]


# ---------------------------------------------------------------------------
# pw.x input: read the SCF input, write bands / nscf inputs
# ---------------------------------------------------------------------------
def _split_cards(card_lines: List[str]) -> List[Tuple[str, List[str]]]:
    """Group the card lines after the namelists into (header line, body lines)."""

    cards: List[Tuple[str, List[str]]] = []
    for line in card_lines:
        stripped = line.strip()
        if not stripped or stripped.startswith(("!", "#")):
            continue
        if stripped.split()[0].upper() in _CARD_NAMES:
            cards.append((stripped, []))
        elif cards:
            cards[-1][1].append(stripped)
    return cards


def _read_scf_input(path: str):
    """Namelists (lower-case keys), cards and structure of a pw.x input file."""

    from ase.io import read
    from ase.io.espresso import read_fortran_namelist

    with open(path, "r", encoding="utf-8") as handle:
        text = handle.read()
    data, card_lines = read_fortran_namelist(io.StringIO(text))
    namelists = {
        str(name).lower(): {str(key).lower(): value for key, value in dict(values).items()}
        for name, values in dict(data).items()
    }
    atoms = read(io.StringIO(text), format="espresso-in")
    return namelists, _split_cards(card_lines), atoms


def _fortran_value(value) -> str:
    if isinstance(value, bool):
        return ".true." if value else ".false."
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return repr(value).replace("e", "d") if "e" in repr(value) else repr(value)
    return "'" + str(value).replace("'", "") + "'"


def _write_pw_input(path: str, namelists: Dict[str, Dict], cards: List[Tuple[str, List[str]]],
                    kpoints_card: List[str]) -> None:
    """Write a pw.x input: the namelists, every card except K_POINTS, then kpoints_card."""

    lines: List[str] = []
    for name in _NAMELIST_ORDER:
        lines.append(f"&{name.upper()}")
        for key, value in namelists.get(name, {}).items():
            lines.append(f"   {key} = {_fortran_value(value)}")
        lines.append("/")
    for header, body in cards:
        if header.split()[0].upper() in ("K_POINTS", "ADDITIONAL_K_POINTS"):
            continue
        lines.append(header)
        lines.extend(body)
        lines.append("")
    lines.extend(kpoints_card)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def _scf_kmesh(cards) -> Optional[Tuple[int, int, int]]:
    """The SCF Monkhorst-Pack mesh, or None (gamma, an explicit list, or no K_POINTS)."""

    for header, body in cards:
        if header.split()[0].upper() == "K_POINTS":
            if "automatic" in header.lower() and body:
                values = body[0].split()
                if len(values) >= 3 and all(re.fullmatch(r"\d+", v) for v in values[:3]):
                    return tuple(int(v) for v in values[:3])
            return None
    return None


def _is_gamma_scf(cards) -> bool:
    return any(
        header.split()[0].upper() == "K_POINTS" and "gamma" in header.lower() for header, _ in cards
    )


# ---------------------------------------------------------------------------
# pw.x XML: eigenvalues, Fermi level, electrons
# ---------------------------------------------------------------------------
def _xml_root(path: str):
    """Root element of a pw.x XML file.

    defusedxml when the image has it; otherwise the standard parser, which never
    fetches external entities and whose expat (Python 3.11) limits entity
    expansion. The file is pw.x's own data-file-schema.xml.
    """

    try:
        from defusedxml.ElementTree import parse
    except ImportError:
        # Reads only pw.x's own data-file-schema.xml; Python 3.11 expat fetches no external entities.
        # nosemgrep: python.lang.security.use-defused-xml.use-defused-xml
        from xml.etree.ElementTree import parse
    # pw.x's own XML; defusedxml when installed, else the stdlib parser without external entities.
    # nosemgrep: python.lang.security.use-defused-xml-parse.use-defused-xml-parse
    return parse(path).getroot()


def _read_band_xml(path: str) -> Dict[str, object]:
    """Band data of a pw.x data-file-schema.xml (energies in eV, k in 2pi/alat)."""

    root = _xml_root(path)
    bs = root.find("output/band_structure")
    if bs is None:
        raise ValueError("no band_structure in the pw.x XML")

    def _text(tag):
        node = bs.find(tag)
        return None if node is None or node.text is None else node.text.strip()

    lsda = (_text("lsda") or "false").lower() == "true"
    noncolin = (_text("noncolin") or "false").lower() == "true"
    if lsda:
        nbnd_up, nbnd_dw = int(_text("nbnd_up")), int(_text("nbnd_dw"))
    else:
        nbnd_up, nbnd_dw = int(_text("nbnd")), 0
    kpoints, channels = [], [[] for _ in range(2 if lsda else 1)]
    for ks in bs.findall("ks_energies"):
        kpoints.append([float(v) for v in ks.find("k_point").text.split()])
        values = [float(v) * HARTREE_TO_EV for v in ks.find("eigenvalues").text.split()]
        channels[0].append(values[:nbnd_up])
        if lsda:
            channels[1].append(values[nbnd_up:nbnd_up + nbnd_dw])

    def _energy(tag):
        value = _text(tag)
        return None if value is None else float(value.split()[0]) * HARTREE_TO_EV

    alat = float(root.find("output/atomic_structure").get("alat"))
    cell = [
        [float(v) / alat for v in root.find(f"output/atomic_structure/cell/a{i}").text.split()]
        for i in (1, 2, 3)
    ]
    return {
        "lsda": lsda,
        "noncolin": noncolin,
        "nelec": float(_text("nelec")),
        "nbnd": nbnd_up,
        "fermi_energy_eV": _energy("fermi_energy"),
        "highest_occupied_eV": _energy("highestOccupiedLevel"),
        "kpoints_cart": kpoints,
        "channels": channels,
        "cell_alat": cell,
    }


def _reference_level(band_data: Dict[str, object]) -> Optional[float]:
    """The SCF Fermi level, or the highest occupied level for fixed occupations."""

    if band_data["fermi_energy_eV"] is not None:
        return band_data["fermi_energy_eV"]
    return band_data["highest_occupied_eV"]


def _occupied_band_count(band_data: Dict[str, object]) -> Optional[int]:
    """Occupied bands from the electron count, when that is unambiguous (no spin polarization)."""

    if band_data["lsda"]:
        return None
    nelec = band_data["nelec"]
    per_band = 1.0 if band_data["noncolin"] else 2.0
    count = nelec / per_band
    return int(round(count)) if abs(count - round(count)) < 1e-6 else None


def _band_edges(channels, kpoints, n_occupied: Optional[int], reference: Optional[float]) -> Dict[str, object]:
    """Band gap, its type and the edges from eigenvalues sampled at kpoints.

    channels: one list per spin channel of [k][band] energies (eV).
    """

    import numpy as np

    vbm = (-math.inf, None)
    cbm = (math.inf, None)
    metal = False
    for eigs in channels:
        arr = np.asarray(eigs, dtype=float)
        if arr.size == 0:
            continue
        if n_occupied is not None:
            if n_occupied < 1 or n_occupied > arr.shape[1]:
                metal = metal or n_occupied < 1
                continue
            occupied, empty = arr[:, :n_occupied], arr[:, n_occupied:]
        elif reference is not None:
            band_max, band_min = arr.max(axis=0), arr.min(axis=0)
            crossing = (band_min < reference - _LEVEL_TOL_EV) & (band_max > reference + _LEVEL_TOL_EV)
            if crossing.any():
                metal = True
            occupied = arr[:, band_max <= reference + _LEVEL_TOL_EV]
            empty = arr[:, band_min > reference + _LEVEL_TOL_EV]
        else:
            continue
        if occupied.size:
            k = int(np.unravel_index(np.argmax(occupied), occupied.shape)[0])
            if occupied.max() > vbm[0]:
                vbm = (float(occupied.max()), k)
        if empty.size:
            k = int(np.unravel_index(np.argmin(empty), empty.shape)[0])
            if empty.min() < cbm[0]:
                cbm = (float(empty.min()), k)

    result = {"band_gap_eV": None, "gap_type": "unknown", "vbm_eV": None, "cbm_eV": None,
              "vbm_kpoint": None, "cbm_kpoint": None}
    if vbm[1] is not None:
        result.update(vbm_eV=vbm[0], vbm_kpoint=list(kpoints[vbm[1]]))
    if cbm[1] is not None:
        result.update(cbm_eV=cbm[0], cbm_kpoint=list(kpoints[cbm[1]]))
    if metal or (vbm[1] is not None and cbm[1] is not None and cbm[0] <= vbm[0] + _LEVEL_TOL_EV):
        result.update(band_gap_eV=0.0, gap_type="metal")
    elif vbm[1] is not None and cbm[1] is not None:
        same_k = np.allclose(kpoints[vbm[1]], kpoints[cbm[1]], atol=1e-4)
        result.update(band_gap_eV=cbm[0] - vbm[0], gap_type="direct" if same_k else "indirect")
    return result


def _same_kpoint(k1, k2) -> bool:
    """Two crystal k-points equal up to a reciprocal lattice vector."""

    return all(abs((a - b) - round(a - b)) < 1e-4 for a, b in zip(k1, k2))


def _combine_edges(edge_sets: List[Dict[str, object]]) -> Dict[str, object]:
    """One gap from the edges of the k-path and of the DOS mesh (both in crystal coordinates).

    The valence band maximum and conduction band minimum may come from different
    k-sets; a gap between edges at different k-points is indirect.
    """

    final: Dict[str, object] = {"band_gap_eV": None, "gap_type": "unknown"}
    if any(e["gap_type"] == "metal" for e in edge_sets):
        return {"band_gap_eV": 0.0, "gap_type": "metal"}
    vbms = [e for e in edge_sets if e["vbm_eV"] is not None]
    cbms = [e for e in edge_sets if e["cbm_eV"] is not None]
    if not vbms or not cbms:
        return final
    vbm = max(vbms, key=lambda e: e["vbm_eV"])
    cbm = min(cbms, key=lambda e: e["cbm_eV"])
    gap = cbm["cbm_eV"] - vbm["vbm_eV"]
    if gap <= _LEVEL_TOL_EV:
        return {"band_gap_eV": 0.0, "gap_type": "metal"}
    if vbm is cbm:
        gap_type = vbm["gap_type"]
    else:
        gap_type = "direct" if _same_kpoint(vbm["vbm_kpoint"], cbm["cbm_kpoint"]) else "indirect"
    return {"band_gap_eV": gap, "gap_type": gap_type}


# ---------------------------------------------------------------------------
# dos.x / projwfc.x output
# ---------------------------------------------------------------------------
def _read_columns(path: str) -> List[List[float]]:
    rows = []
    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            try:
                rows.append([float(v) for v in line.split()])
            except ValueError:
                continue
    return rows


def _read_dos(path: str, lsda: bool) -> Dict[str, object]:
    """dos.x output: E (eV), dos (or dos up, dos down), integrated dos; EFermi from the header."""

    fermi = None
    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        match = re.search(r"EFermi\s*=\s*([-\d.Ee+]+)", handle.readline())
        if match:
            fermi = float(match.group(1))
    rows = _read_columns(path)
    data: Dict[str, object] = {"fermi_energy_eV": fermi, "energy_eV": [r[0] for r in rows]}
    if lsda:
        data["dos_up"] = [r[1] for r in rows]
        data["dos_down"] = [r[2] for r in rows]
        data["integrated_dos"] = [r[3] for r in rows]
    else:
        data["dos"] = [r[1] for r in rows]
        data["integrated_dos"] = [r[2] for r in rows]
    return data


_PDOS_NAME = re.compile(r"_atm#\d+\(([A-Za-z]+)\d*\)_wfc#\d+\(([a-z])")


def _read_pdos(folder: str, filpdos: str, lsda: bool) -> Optional[Dict[str, object]]:
    """projwfc.x output summed by element and orbital letter (s, p, d, f)."""

    total_path = os.path.join(folder, f"{filpdos}.pdos_tot")
    if not os.path.isfile(total_path):
        return None
    total_rows = _read_columns(total_path)
    energies = [r[0] for r in total_rows]
    total = [r[1] + r[2] if lsda else r[1] for r in total_rows]
    projections: Dict[str, List[float]] = {}
    for path in sorted(glob.glob(os.path.join(folder, f"{filpdos}.pdos_atm#*"))):
        match = _PDOS_NAME.search(os.path.basename(path))
        if not match:
            continue
        label = f"{match.group(1)}_{match.group(2)}"
        rows = _read_columns(path)
        if len(rows) != len(energies):
            continue
        values = [r[1] + r[2] if lsda else r[1] for r in rows]
        current = projections.setdefault(label, [0.0] * len(values))
        projections[label] = [a + b for a, b in zip(current, values)]
    return {"energy_eV": energies, "total": total, "projections": projections}


# ---------------------------------------------------------------------------
# Plots: dependency-free SVG
# ---------------------------------------------------------------------------
def _svg_plot(path: str, series, x_range, y_range, x_label: str, y_label: str,
              vlines=(), hline: Optional[float] = None, title: str = "") -> None:
    """Write a line plot as SVG. series: (xs, ys, colour, dashed, legend or None)."""

    width, height, left, right, top, bottom = 720, 480, 70, 20, 30, 50
    plot_w, plot_h = width - left - right, height - top - bottom
    (x0, x1), (y0, y1) = x_range, y_range
    x1 = x1 if x1 > x0 else x0 + 1.0
    y1 = y1 if y1 > y0 else y0 + 1.0

    def sx(x):
        return left + (x - x0) / (x1 - x0) * plot_w

    def sy(y):
        return top + (y1 - y) / (y1 - y0) * plot_h

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="sans-serif" font-size="12">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<clipPath id="area"><rect x="{left}" y="{top}" width="{plot_w}" height="{plot_h}"/></clipPath>',
        f'<rect x="{left}" y="{top}" width="{plot_w}" height="{plot_h}" fill="none" stroke="black"/>',
    ]
    if title:
        out.append(f'<text x="{width / 2}" y="18" text-anchor="middle">{title}</text>')
    for i in range(6):
        y = y0 + (y1 - y0) * i / 5
        out.append(f'<text x="{left - 6}" y="{sy(y) + 4:.1f}" text-anchor="end">{y:.1f}</text>')
    if not vlines:
        for i in range(6):
            x = x0 + (x1 - x0) * i / 5
            out.append(f'<text x="{sx(x):.1f}" y="{top + plot_h + 16}" text-anchor="middle">{x:.1f}</text>')
    for x, label in vlines:
        out.append(f'<line x1="{sx(x):.1f}" y1="{top}" x2="{sx(x):.1f}" y2="{top + plot_h}" '
                   'stroke="#999" stroke-width="0.6"/>')
        out.append(f'<text x="{sx(x):.1f}" y="{top + plot_h + 16}" text-anchor="middle">{label}</text>')
    if hline is not None and y0 <= hline <= y1:
        out.append(f'<line x1="{left}" y1="{sy(hline):.1f}" x2="{left + plot_w}" y2="{sy(hline):.1f}" '
                   'stroke="#c00" stroke-width="0.8" stroke-dasharray="4 3"/>')
    legend_y = top + 14
    for xs, ys, colour, dashed, legend in series:
        points = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in zip(xs, ys))
        dash = ' stroke-dasharray="5 3"' if dashed else ""
        out.append(f'<polyline points="{points}" fill="none" stroke="{colour}" stroke-width="1.2"'
                   f'{dash} clip-path="url(#area)"/>')
        if legend:
            out.append(f'<text x="{left + plot_w - 8}" y="{legend_y}" text-anchor="end" fill="{colour}">{legend}</text>')
            legend_y += 16
    out.append(f'<text x="{left + plot_w / 2}" y="{height - 10}" text-anchor="middle">{x_label}</text>')
    out.append(f'<text x="16" y="{top + plot_h / 2}" text-anchor="middle" '
               f'transform="rotate(-90 16 {top + plot_h / 2})">{y_label}</text>')
    out.append("</svg>")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(out) + "\n")


_PALETTE = ("#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b", "#17becf", "#e377c2")


def _special_label(name: str) -> str:
    return "Γ" if name == "G" else name


# ---------------------------------------------------------------------------
# Core task
# ---------------------------------------------------------------------------
@task(
    container_image=TASK_IMAGE,
    environment={"PYTHONUNBUFFERED": "1"},
    requests=Resources(cpu="2", mem="4Gi", gpu="0"),
    limits=Resources(cpu="2", mem="4Gi", gpu="0"),
)
def bands_qe(
    # --- From the SCF (pw_qe outputs) ---
    scf_outdir: Optional[FlyteDirectory] = None,
    scf_input_file: Optional[FlyteFile] = None,
    # --- Top-level trigger ---
    calculation: BandsCalculation = BandsCalculation.BANDS_AND_DOS,
    # --- Branches ---
    bands_params: Optional[BandsParameters] = None,
    dos_params: Optional[DosParameters] = None,
    # --- Shared ---
    nbnd: Optional[int] = None,
    nproc: Optional[int] = None,
    threads: Optional[int] = None,
    output_dir: Optional[str] = "./bands_output",
    # ==================== MATTER TERMINATION RECOVERY: INPUT START ====================
    timeout_minutes: Optional[int] = None,
    checkpointing: Optional[bool] = None,
    checkpoint_interval_minutes: Optional[int] = None,
    # ==================== MATTER TERMINATION RECOVERY: INPUT END ======================
) -> BandsOutput:
    """Band structure, DOS and band gap from a finished pw.x SCF.

    Args:
        scf_outdir: Required folder, the outdir of a pw.x SCF (pw_qe's ``outdir``)
            holding one ``<prefix>.save`` folder with the charge density and the
            pseudopotentials.
        scf_input_file: Required file, the pw.x input of that SCF (pw_qe's
            ``input_file``). Must be calculation='scf' with an automatic k-mesh.
        calculation: BandsCalculation, default bands_and_dos. bands runs the
            k-path only, dos the dense mesh (DOS, PDOS) only.
        bands_params: Optional BandsParameters (kpath, npoints). Only used when
            calculation is bands or bands_and_dos; BandsParameters() when omitted.
        dos_params: Optional DosParameters (kmesh, delta_e_eV, projected). Only
            used when calculation is dos or bands_and_dos; DosParameters() when
            omitted.
        nbnd: Optional number of bands; default the occupied bands plus 30%
            (at least 4 more), and never fewer than the SCF used.
        nproc: Optional MPI processes, default 1 (the wrapper sets it from the
            CPU request).
        threads: Optional OpenMP threads per process, default 1.
        output_dir: Work folder, default ./bands_output.
        timeout_minutes: Optional; logged only. The platform owns the limit.
        checkpointing: Optional bool, default None (off).
        checkpoint_interval_minutes: Optional int, minutes between checkpoints.

    Returns:
        BandsOutput: band_gap_eV, gap_type, fermi_energy_eV, the band-structure
        and DOS plots (SVG) and CSVs, pdos_csv, qe_files and job_metadata.
        Outputs of a route that did not run are None.
    """

    import numpy as np

    # 1. Cheap validation, before anything is created.
    mode = BandsCalculation(calculation)
    runs_bands = mode in (BandsCalculation.BANDS, BandsCalculation.BANDS_AND_DOS)
    runs_dos = mode in (BandsCalculation.DOS, BandsCalculation.BANDS_AND_DOS)
    if scf_outdir is None:
        raise_user_error(logger, "MISSING_SCF_OUTDIR",
                         "Provide the output folder (outdir) of a finished pw.x SCF.")
    if scf_input_file is None:
        raise_user_error(logger, "MISSING_SCF_INPUT_FILE",
                         "Provide the pw.x input file of the same SCF run.")

    nproc = 1 if nproc is None else nproc
    if not _is_whole(nproc, 1) or (threads is not None and not _is_whole(threads, 1)):
        raise_user_error(logger, "INVALID_PARALLEL_SETTINGS",
                         "QE process and thread counts must be positive whole numbers.")
    if nbnd is not None and not _is_whole(nbnd, 1):
        raise_user_error(logger, "INVALID_NBND", "The number of bands must be a positive whole number.")
    _validate_checkpoint_settings(checkpointing, checkpoint_interval_minutes)
    bands_params = bands_params or BandsParameters()
    dos_params = dos_params or DosParameters()
    if runs_bands:
        _validate_bands_parameters(bands_params)
    if runs_dos:
        _validate_dos_parameters(dos_params)

    # 2. Work folder and every output path.
    work_dir = os.path.abspath(output_dir or "./bands_output")
    qe_dir = os.path.join(work_dir, "qe_files")
    bands_outdir = os.path.join(work_dir, "tmp_bands")
    dos_outdir = os.path.join(work_dir, "tmp_dos")
    pdos_dir = os.path.join(qe_dir, "pdos")
    os.makedirs(qe_dir, exist_ok=True)

    bands_in, bands_out = os.path.join(qe_dir, "bands.in"), os.path.join(qe_dir, "bands.out")
    nscf_in, nscf_out = os.path.join(qe_dir, "nscf.in"), os.path.join(qe_dir, "nscf.out")
    dos_in, dos_out = os.path.join(qe_dir, "dos.in"), os.path.join(qe_dir, "dos.out")
    dos_dat = os.path.join(qe_dir, "dos.dat")
    projwfc_in, projwfc_out = os.path.join(qe_dir, "projwfc.in"), os.path.join(qe_dir, "projwfc.out")
    band_svg, band_csv = os.path.join(work_dir, "band_structure.svg"), os.path.join(work_dir, "band_structure.csv")
    dos_svg, dos_csv_path = os.path.join(work_dir, "dos.svg"), os.path.join(work_dir, "dos.csv")
    pdos_csv_path = os.path.join(work_dir, "pdos.csv")
    metadata_path = os.path.join(work_dir, "results_metadata.json")

    # ==================== MATTER TERMINATION RECOVERY: SESSION START ====================
    state: Dict[str, object] = {"stage": "setup", "qe_prefix": None, "n_atoms": None}
    results: Dict[str, object] = {}

    def _base_metadata() -> Dict[str, object]:
        return {
            "calculation": mode.value,
            "qe_prefix": state["qe_prefix"],
            "n_atoms": state["n_atoms"],
            "nproc": nproc,
            "threads": threads,
            **results,
        }

    def _write_recovery_metadata(error_code: str, message: str, **extra) -> None:
        write_json_atomically(metadata_path, {**_base_metadata(), "success": False,
                                              "error_code": error_code, "error_message": message, **extra})

    def _before_termination(signum: int) -> None:
        _write_recovery_metadata(
            "TASK_TERMINATED",
            "The calculation was terminated before completion. "
            "The QE files and results produced so far have been saved.",
            termination_signal=signum,
            interrupted_stage=state["stage"],
        )

    recovery = RecoverySession(
        output_type=BandsOutput,
        logger=logger,
        termination_recovery=True,
        checkpointing=checkpointing,
        checkpoint_interval_minutes=checkpoint_interval_minutes,
        before_termination=_before_termination,
    )
    recovery.install_termination_handlers()
    logger.info("Requested runtime limit (timeout_minutes): %s", timeout_minutes)
    # ==================== MATTER TERMINATION RECOVERY: SESSION END ======================

    try:
        # 3. Download and validate the SCF (still before arm()).
        local_scf = scf_outdir.download()
        prefix = _find_qe_prefix(local_scf) if os.path.isdir(local_scf) else None
        if prefix is None:
            raise_user_error(logger, "INVALID_SCF_OUTDIR",
                             "The SCF output folder must hold the .save folder of exactly one pw.x run.")
        state["qe_prefix"] = prefix
        scf_xml = os.path.join(local_scf, f"{prefix}.save", "data-file-schema.xml")
        try:
            scf_bands = _read_band_xml(scf_xml)
        except (OSError, ValueError, TypeError, AttributeError, SyntaxError):
            # MATTER ERROR HANDLING: the XML parser (ParseError is a SyntaxError) and float() raise these
            # on a missing or damaged file.
            raise_user_error(logger, "INVALID_SCF_OUTDIR",
                             "The SCF output folder has no readable pw.x results (data-file-schema.xml).")

        try:
            namelists, cards, atoms = _read_scf_input(scf_input_file.download())
        except Exception:
            # MATTER ERROR HANDLING: the ASE namelist and structure readers raise assorted types.
            raise_user_error(logger, "INVALID_SCF_INPUT_FILE",
                             "The SCF input file could not be read as a pw.x input.")
        state["n_atoms"] = len(atoms)
        if str(namelists.get("control", {}).get("calculation", "scf")).lower() != "scf":
            raise_user_error(logger, "SCF_INPUT_NOT_SCF",
                             "The input file must be a pw.x SCF (calculation = 'scf'). A relaxation input "
                             "holds the starting geometry; run an SCF on the relaxed structure first.")
        if _is_gamma_scf(cards):
            raise_user_error(logger, "UNSUPPORTED_SCF_KPOINTS",
                             "The SCF used K_POINTS gamma, which cannot be continued. "
                             "Run the SCF with an automatic k-mesh.")
        n_xml = _xml_atom_count(scf_xml)
        if n_xml is not None and n_xml != len(atoms):
            raise_user_error(logger, "SCF_FILES_MISMATCH",
                             "The SCF input file and the SCF output folder do not belong to the same run "
                             "(different numbers of atoms).")

        save_dir_name = f"{prefix}.save"
        pseudo_files = [body_line.split()[2] for header, body in cards
                        if header.split()[0].upper() == "ATOMIC_SPECIES"
                        for body_line in body if len(body_line.split()) >= 3]
        missing = [name for name in pseudo_files
                   if not os.path.isfile(os.path.join(local_scf, save_dir_name, name))]
        if missing:
            raise_user_error(logger, "MISSING_PSEUDOPOTENTIALS",
                             "The SCF output folder does not hold the pseudopotential files named in the "
                             "SCF input. Use the complete outdir of the same pw.x run.")

        n_occupied = _occupied_band_count(scf_bands)
        occupied_estimate = math.ceil(scf_bands["nelec"] / (1.0 if scf_bands["noncolin"] else 2.0))
        default_nbnd = max(int(scf_bands["nbnd"]), occupied_estimate + max(4, math.ceil(0.3 * occupied_estimate)))
        if nbnd is not None and nbnd <= occupied_estimate:
            raise_user_error(logger, "INVALID_NBND",
                             f"The number of bands must be above the {occupied_estimate} occupied bands "
                             "so that the conduction band is computed.")
        n_bands = nbnd if nbnd is not None else default_nbnd
        reference = _reference_level(scf_bands)
        results.update(
            nbnd=n_bands,
            formula=atoms.get_chemical_formula(),
            scf={"nelec": scf_bands["nelec"], "lsda": scf_bands["lsda"], "noncolin": scf_bands["noncolin"],
                 "nbnd": scf_bands["nbnd"], "fermi_energy_eV": scf_bands["fermi_energy_eV"],
                 "highest_occupied_level_eV": scf_bands["highest_occupied_eV"],
                 "kmesh": list(_scf_kmesh(cards) or [])},
            fermi_energy_eV=reference,
        )

        scf_mesh = _scf_kmesh(cards)
        is_slab = scf_mesh is not None and scf_mesh[2] == 1 and max(scf_mesh[:2]) > 1

        # The k-path (bands route).
        if runs_bands:
            pbc = [True, True, not is_slab]
            try:
                bandpath = atoms.cell.bandpath(path=(bands_params.kpath or None), npoints=bands_params.npoints,
                                               pbc=pbc)
            except (KeyError, ValueError):
                raise_user_error(logger, "INVALID_KPATH",
                                 "The k-path names a special point this lattice does not have. Leave it "
                                 "empty to use the standard path.")
            path_kpts = [list(map(float, k)) for k in bandpath.kpts]
            k_distance, special_x, special_names = bandpath.get_linear_kpoint_axis()
            k_distance = [float(x) for x in k_distance]
            special = [(float(x), _special_label(name)) for x, name in zip(special_x, special_names)]
            logger.info("Band path %s with %s k-points%s.", bandpath.path, len(path_kpts),
                        " (in-plane, slab)" if is_slab else "")

        # The DOS mesh (dos route).
        if runs_dos:
            if dos_params.kmesh is not None:
                dos_mesh = _parse_kmesh(dos_params.kmesh)
            elif scf_mesh is not None:
                dos_mesh = (2 * scf_mesh[0], 2 * scf_mesh[1], 1 if is_slab else 2 * scf_mesh[2])
            else:
                dos_mesh = (8, 8, 1 if is_slab else 8)
            logger.info("DOS k-mesh %sx%sx%s.", *dos_mesh)

        # Preflight: a missing executable is an image defect, not a user error.
        required = ["mpirun", "pw.x"] + (["dos.x"] if runs_dos else []) + (
            ["projwfc.x"] if runs_dos and dos_params.projected else [])
        missing_exe = [exe for exe in required if shutil.which(exe) is None]
        if missing_exe:
            raise RuntimeError(f"Required executable(s) not found on PATH: {', '.join(missing_exe)}")

        # Engine inputs. The SCF settings are kept; the task sets what a bands / nscf run needs.
        def _namelists_for(calc: str, outdir: str) -> Dict[str, Dict]:
            new = {name: dict(namelists.get(name, {})) for name in _NAMELIST_ORDER}
            control = new["control"]
            control.update(calculation=calc, prefix=prefix, outdir=outdir, restart_mode="from_scratch",
                           pseudo_dir=os.path.join(outdir, save_dir_name))
            for key in ("tstress", "tprnfor", "max_seconds"):
                control.pop(key, None)
            new["system"]["nbnd"] = n_bands
            if calc == "nscf":
                for key in ("smearing", "degauss"):
                    new["system"].pop(key, None)
                new["system"]["occupations"] = "tetrahedra_opt"
            return new

        if runs_bands:
            shutil.copytree(local_scf, bands_outdir, dirs_exist_ok=True)
            card = ["K_POINTS crystal", str(len(path_kpts))] + [
                f"{k[0]:.10f} {k[1]:.10f} {k[2]:.10f} 1.0" for k in path_kpts]
            _write_pw_input(bands_in, _namelists_for("bands", bands_outdir), cards, card)
        if runs_dos:
            shutil.copytree(local_scf, dos_outdir, dirs_exist_ok=True)
            card = ["K_POINTS automatic", f"{dos_mesh[0]} {dos_mesh[1]} {dos_mesh[2]} 0 0 0"]
            _write_pw_input(nscf_in, _namelists_for("nscf", dos_outdir), cards, card)
            with open(dos_in, "w", encoding="utf-8") as handle:
                handle.write(f"&DOS\n   prefix = '{prefix}'\n   outdir = '{dos_outdir}'\n"
                             f"   fildos = '{dos_dat}'\n   DeltaE = {dos_params.delta_e_eV}\n/\n")
            if dos_params.projected:
                os.makedirs(pdos_dir, exist_ok=True)
                with open(projwfc_in, "w", encoding="utf-8") as handle:
                    handle.write(f"&PROJWFC\n   prefix = '{prefix}'\n   outdir = '{dos_outdir}'\n"
                                 f"   filpdos = 'pdos'\n   DeltaE = {dos_params.delta_e_eV}\n/\n")

        # 4. Bind outputs and arm recovery.
        # ==================== MATTER TERMINATION RECOVERY: OUTPUT BINDING START ====================
        def _if_exists(path: str):
            return lambda: path if os.path.isfile(path) else None

        recovery.bind_outputs(
            critical=("job_metadata",),
            band_structure_plot=_if_exists(band_svg),
            band_structure_csv=_if_exists(band_csv),
            dos_plot=_if_exists(dos_svg),
            dos_csv=_if_exists(dos_csv_path),
            pdos_csv=_if_exists(pdos_csv_path),
            qe_files=qe_dir,
            job_metadata=metadata_path,
        )
        recovery.arm()
        # ==================== MATTER TERMINATION RECOVERY: OUTPUT BINDING END ======================

        engine_env = build_thread_limited_env(threads or 1)
        engine_env.update(_MPI_ENV)

        def _run(executable: str, input_path: str, output_path: str, stop_callback, cwd: str) -> None:
            with recovery.running_engine(stop_callback=stop_callback):
                run_streaming_command(["mpirun", "-np", str(nproc), executable, "-in", input_path], logger,
                                      cwd=cwd, env=engine_env, check=True, output_path=output_path)

        def _finish(success: bool, error_code: Optional[str] = None, message: Optional[str] = None) -> BandsOutput:
            state["stage"] = "result_extraction"
            final = _combine_edges([g for g in (results.get("band_structure", {}).get("edges"),
                                                results.get("dos", {}).get("edges")) if g])
            results.update(final)
            metadata = {**_base_metadata(), "output_files": {
                name: os.path.basename(path) for name, path in (
                    ("band_structure_plot", band_svg), ("band_structure_csv", band_csv),
                    ("dos_plot", dos_svg), ("dos_csv", dos_csv_path), ("pdos_csv", pdos_csv_path))
                if os.path.isfile(path)}, "success": success}
            if not success:
                metadata.update(error_code=error_code, error_message=message)
            write_json_atomically(metadata_path, metadata)

            def _file(path):
                return FlyteFile(path) if os.path.isfile(path) else None

            return BandsOutput(
                band_gap_eV=final["band_gap_eV"], gap_type=final["gap_type"], fermi_energy_eV=reference,
                band_structure_plot=_file(band_svg), band_structure_csv=_file(band_csv),
                dos_plot=_file(dos_svg), dos_csv=_file(dos_csv_path), pdos_csv=_file(pdos_csv_path),
                qe_files=FlyteDirectory(qe_dir), job_metadata=FlyteFile(metadata_path),
            )

        def _failed(code: str, what: str) -> BandsOutput:
            message = (f"{what} stopped before completion. Its full output and the files and results "
                       "produced so far are returned.")
            logger.error(message)
            return _finish(False, code, message)

        # 5. Band structure.
        if runs_bands:
            state["stage"] = "bands_calculation"
            logger.info("Starting the band-structure calculation (pw.x, %s bands).", n_bands)
            try:
                _run("pw.x", bands_in, bands_out,
                     lambda: stop_qe_cleanly(bands_outdir, prefix, logger, wait_seconds=60), qe_dir)
            except subprocess.CalledProcessError:
                # MATTER ERROR HANDLING: a non-empty output file proves pw.x started.
                if not _engine_started(bands_out):
                    raise
                return _failed("QE_RUN_FAILED", "The band-structure calculation (pw.x)")
            path_data = _read_band_xml(os.path.join(bands_outdir, save_dir_name, "data-file-schema.xml"))
            channels = path_data["channels"]
            edges = _band_edges(channels, path_kpts, n_occupied, reference)
            for key in ("vbm_kpoint", "cbm_kpoint"):
                if edges[key] is not None:
                    edges[key + "_label"] = next(
                        (label for x, label in special
                         if abs(x - k_distance[path_kpts.index(edges[key])]) < 1e-9), "")
            results["band_structure"] = {
                "path": bandpath.path, "npoints": len(path_kpts), "slab": is_slab,
                "k_distance": k_distance, "kpoints_crystal": path_kpts,
                "special_points": {"positions": [x for x, _ in special], "labels": [lab for _, lab in special]},
                "spin_channels": [
                    {"spin": ("up", "down")[i] if len(channels) == 2 else "none",
                     "bands_eV": np.asarray(ch).T.tolist()} for i, ch in enumerate(channels)],
                "edges": edges,
            }
            with open(band_csv, "w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                suffixes = ["_up", "_down"] if len(channels) == 2 else [""]
                writer.writerow(["k_distance", "k1", "k2", "k3", "label"] + [
                    f"band_{b + 1}{s}" for s, ch in zip(suffixes, channels) for b in range(len(ch[0]))])
                labels_at = {round(x, 9): lab for x, lab in special}
                for i, (x, k) in enumerate(zip(k_distance, path_kpts)):
                    writer.writerow([f"{x:.6f}", *(f"{v:.6f}" for v in k), labels_at.get(round(x, 9), "")]
                                    + [f"{e:.6f}" for ch in channels for e in ch[i]])
            ref = reference if reference is not None else 0.0
            series = [(k_distance, [e - ref for e in band], ("#1f77b4", "#d62728")[i], i == 1,
                       ("spin up", "spin down")[i] if len(channels) == 2 and b == 0 else None)
                      for i, ch in enumerate(channels) for b, band in enumerate(np.asarray(ch).T.tolist())]
            _svg_plot(band_svg, series, (k_distance[0], k_distance[-1]), (-PLOT_WINDOW_EV, PLOT_WINDOW_EV),
                      "", "E - E_F (eV)", vlines=special, hline=0.0,
                      title=f"{atoms.get_chemical_formula()} band structure")
            logger.info("Band structure done: gap %s eV (%s).",
                        None if edges["band_gap_eV"] is None else round(edges["band_gap_eV"], 4), edges["gap_type"])

        # 6. DOS and PDOS.
        if runs_dos:
            state["stage"] = "nscf_calculation"
            logger.info("Starting the dense-mesh calculation for the DOS (pw.x nscf, %s bands).", n_bands)
            try:
                _run("pw.x", nscf_in, nscf_out,
                     lambda: stop_qe_cleanly(dos_outdir, prefix, logger, wait_seconds=60), qe_dir)
            except subprocess.CalledProcessError:
                if not _engine_started(nscf_out):
                    raise
                return _failed("QE_RUN_FAILED", "The DOS k-mesh calculation (pw.x)")
            mesh_data = _read_band_xml(os.path.join(dos_outdir, save_dir_name, "data-file-schema.xml"))
            # Crystal coordinates of the mesh: k_i = a_i . k (a in alat, k in 2pi/alat).
            mesh_kpts = [[float(v) for v in np.asarray(mesh_data["cell_alat"]) @ np.asarray(k)]
                         for k in mesh_data["kpoints_cart"]]
            mesh_reference = _reference_level(mesh_data)
            mesh_edges = _band_edges(mesh_data["channels"], mesh_kpts, n_occupied,
                                     reference if mesh_reference is None else mesh_reference)
            results["dos"] = {"kmesh": list(dos_mesh), "delta_e_eV": dos_params.delta_e_eV,
                              "nscf_fermi_energy_eV": _reference_level(mesh_data), "edges": mesh_edges}

            state["stage"] = "dos_calculation"
            try:
                _run("dos.x", dos_in, dos_out,
                     lambda: terminate_descendants(logger, engine_name="dos.x", terminate_wait_seconds=10), qe_dir)
            except subprocess.CalledProcessError:
                if not _engine_started(dos_out):
                    raise
                return _failed("DOS_RUN_FAILED", "dos.x")
            dos = _read_dos(dos_dat, mesh_data["lsda"])
            results["dos"].update(dos)
            fermi_dos = dos["fermi_energy_eV"] if dos["fermi_energy_eV"] is not None else (reference or 0.0)
            with open(dos_csv_path, "w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                columns = ["energy_eV"] + (["dos_up", "dos_down"] if mesh_data["lsda"] else ["dos"]) + ["integrated_dos"]
                writer.writerow(columns)
                for row in zip(*(dos[c] for c in columns)):
                    writer.writerow([f"{v:.6f}" for v in row])
            energies = [e - fermi_dos for e in dos["energy_eV"]]
            if mesh_data["lsda"]:
                series = [(energies, dos["dos_up"], "#1f77b4", False, "spin up"),
                          (energies, [-v for v in dos["dos_down"]], "#d62728", False, "spin down")]
                top = max(max(dos["dos_up"] or [1.0]), max(dos["dos_down"] or [1.0]))
                y_range = (-top * 1.05, top * 1.05)
            else:
                series = [(energies, dos["dos"], "#1f77b4", False, None)]
                y_range = (0.0, max(dos["dos"] or [1.0]) * 1.05)
            _svg_plot(dos_svg, series, (-PLOT_WINDOW_EV, PLOT_WINDOW_EV), y_range, "E - E_F (eV)",
                      "DOS (states/eV)", title=f"{atoms.get_chemical_formula()} density of states")
            logger.info("DOS done (%s points).", len(dos["energy_eV"]))

            if dos_params.projected:
                state["stage"] = "projwfc_calculation"
                try:
                    _run("projwfc.x", projwfc_in, projwfc_out,
                         lambda: terminate_descendants(logger, engine_name="projwfc.x", terminate_wait_seconds=10),
                         pdos_dir)
                except subprocess.CalledProcessError:
                    if not _engine_started(projwfc_out):
                        raise
                    return _failed("PROJWFC_RUN_FAILED", "projwfc.x")
                pdos = _read_pdos(pdos_dir, "pdos", mesh_data["lsda"])
                if pdos is not None:
                    results["pdos"] = pdos
                    labels = sorted(pdos["projections"])
                    with open(pdos_csv_path, "w", newline="", encoding="utf-8") as handle:
                        writer = csv.writer(handle)
                        writer.writerow(["energy_eV", "total"] + labels)
                        for i, energy in enumerate(pdos["energy_eV"]):
                            writer.writerow([f"{energy:.6f}", f"{pdos['total'][i]:.6f}"]
                                            + [f"{pdos['projections'][lab][i]:.6f}" for lab in labels])
                    logger.info("Projected DOS done: %s.", ", ".join(labels) or "no projections")
                else:
                    logger.warning("projwfc.x wrote no projected DOS; the pseudopotentials may lack "
                                   "atomic wavefunctions.")

        # 7. Results.
        result = _finish(True)
        logger.info("Finished: band gap %s eV (%s), Fermi level %s eV.",
                    None if result.band_gap_eV is None else round(result.band_gap_eV, 4), result.gap_type,
                    None if reference is None else round(reference, 4))
        return result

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


def _xml_atom_count(path: str) -> Optional[int]:
    """Number of atoms in a pw.x XML, or None when it cannot be read."""

    try:
        node = _xml_root(path).find("output/atomic_structure")
        return int(node.get("nat")) if node is not None else None
    except (OSError, ValueError, TypeError, SyntaxError):
        # MATTER ERROR HANDLING: a damaged XML raises ParseError, a SyntaxError subclass.
        return None


# ---------------------------------------------------------------------------
# Dynamic wrapper
# ---------------------------------------------------------------------------
@dynamic
def bands_qe_dyn(
    cpu_request: str = "2",
    mem_request: int = 4,
    gpu_request: int = 0,
    ephemeral_storage_request: int = 5,
    # ==================== MATTER TERMINATION RECOVERY: DYNAMIC INPUT START ====================
    timeout_minutes: Optional[int] = None,
    checkpointing: Optional[bool] = None,
    checkpoint_interval_minutes: Optional[int] = None,
    # ==================== MATTER TERMINATION RECOVERY: DYNAMIC INPUT END ======================
    scf_outdir: Optional[FlyteDirectory] = None,
    scf_input_file: Optional[FlyteFile] = None,
    calculation: BandsCalculation = BandsCalculation.BANDS_AND_DOS,
    bands_params: Optional[BandsParameters] = None,
    dos_params: Optional[DosParameters] = None,
    nbnd: Optional[int] = None,
    nproc: Optional[int] = None,
    threads: Optional[int] = None,
    output_dir: Optional[str] = "./bands_output",
) -> BandsOutput:
    """Validate resources and run bands_qe on the QE CPU image.

    Args:
        cpu_request: CPU cores as a whole-number string (default "2").
        mem_request: memory in GiB (default 4).
        gpu_request: GPUs (default 0); must be 0, the task runs on CPU.
        ephemeral_storage_request: scratch storage in GiB (default 5). The SCF
            outdir is copied once per route, so allow about three times its size.
        timeout_minutes, checkpointing, checkpoint_interval_minutes: forwarded.
        nproc: MPI processes; default the CPU cores. nproc x threads must not
            exceed the CPU cores.
        (all remaining args): passed unchanged to bands_qe.

    Returns:
        BandsOutput from bands_qe.
    """

    # ==================== MATTER HARDWARE ROUTING: RESOURCES START ====================
    user_resources, cpu_cores = build_user_resources(
        logger,
        cpu_request=cpu_request,
        mem_request=mem_request,
        gpu_request=gpu_request,
        ephemeral_storage_request=ephemeral_storage_request,
    )
    if gpu_request != 0:
        raise_user_error(logger, "INVALID_RESOURCE_REQUEST",
                         "The band-structure task runs on CPU only; set the GPU request to 0.")
    effective_nproc = cpu_cores if nproc is None else nproc
    if not _is_whole(effective_nproc, 1) or (threads is not None and not _is_whole(threads, 1)):
        raise_user_error(logger, "INVALID_PARALLEL_SETTINGS",
                         "QE process and thread counts must be positive whole numbers.")
    if effective_nproc * (threads or 1) > cpu_cores:
        raise_user_error(logger, "INVALID_RESOURCE_REQUEST",
                         "QE processes times threads must not exceed the requested CPU cores.")
    logger.info(
        "Resource selection: cpu=%s, memory=%sGi, ephemeral_storage=%sGi, gpu=%s, nproc=%s, "
        "timeout_minutes=%s, termination_grace_seconds=%s.",
        cpu_request, mem_request, ephemeral_storage_request, gpu_request, effective_nproc,
        timeout_minutes, DEFAULT_TERMINATION_GRACE_SECONDS,
    )
    # ==================== MATTER HARDWARE ROUTING: RESOURCES END ======================

    return bands_qe(
        scf_outdir=scf_outdir,
        scf_input_file=scf_input_file,
        calculation=calculation,
        bands_params=bands_params,
        dos_params=dos_params,
        nbnd=nbnd,
        nproc=effective_nproc,
        threads=threads,
        output_dir=output_dir,
        # ==================== MATTER TERMINATION RECOVERY: TIMEOUT FORWARDING START ====================
        timeout_minutes=timeout_minutes,
        checkpointing=checkpointing,
        checkpoint_interval_minutes=checkpoint_interval_minutes,
        # ==================== MATTER TERMINATION RECOVERY: TIMEOUT FORWARDING END ======================
    ).with_overrides(
        container_image=TASK_IMAGE,
        requests=user_resources,
        limits=user_resources,
        pod_template=termination_grace_pod_template(),
    )


if __name__ == "__main__":
    # Band structure and DOS of an SCF run: python matterv1_bands_qe.py <scf_outdir> <scf_input.pwi>
    result = bands_qe(
        scf_outdir=FlyteDirectory(sys.argv[1]),
        scf_input_file=FlyteFile(sys.argv[2]),
        bands_params=BandsParameters(npoints=60),
        dos_params=DosParameters(kmesh="6,6,6"),
        nproc=2,
        output_dir="./bands_test_output",
    )
    print(f"Band gap: {result.band_gap_eV} eV ({result.gap_type}); metadata: {result.job_metadata}")
