"""Bulk crystal structure builder.

Builds one periodic bulk crystal from exactly one of six sources, then applies
an optional supercell expansion and spglib post-processing, and writes the
structure in the requested formats:

- ``shortcut``: a single element from the stored lattice-constant table
  (fcc, bcc, hcp, sc or diamond);
- ``binary``: a binary/ternary prototype from the stored prototype table;
- ``mp_id``: a Materials Project entry fetched by ID (needs ``MP_API_KEY``);
- ``spacegroup``: an international spacegroup plus Wyckoff basis;
- ``manual_frac``: explicit fractional coordinates plus a cell;
- ``input_file``: an uploaded CIF, POSCAR, XYZ or extxyz file.

The CIF file is the primary ``structure_file``; extxyz is always written and
also returned gzip+base64 encoded in ``encoded_xyz``.

Production lifecycle: inputs are validated with structured user errors before
anything is built, and the ``builder_bulk_dyn`` wrapper applies the user's CPU,
memory and storage request with the shared 20-minute termination grace. This
builder is fast, pure Python and produces one atomic result, so it has no
termination recovery: an aborted run publishes no partial files, because a
half-written structure set would be misleading.

# For Local Testing with Docker (run from this task's folder)
docker run -it --rm \
  -v $(pwd):/workspace \
  -v "$(git rev-parse --show-toplevel)/common/utils":/utils \
  -w /workspace \
  -e MP_API_KEY \
  guptag13/slab:v5 \
  /bin/bash -c 'export PYTHONPATH=$PYTHONPATH:/; exec /bin/bash'

# Then inside the container:
python matterv1_builder_bulk.py --mode shortcut --element Cu --crystal fcc

# For Registration (from the repository root; packs the task with common/utils
# and injects MP_API_KEY from .env)
common/dev/register.sh tasks/builder/bulk_structure_builder/matterv1_builder_bulk.py
"""

from __future__ import annotations

import base64
import gzip
import math
import os
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, List, NamedTuple, Optional

from flytekit import Resources, dynamic, task
from flytekit.types.file import FlyteFile

# MATTER ERROR HANDLING: single shared error helper, no custom exception class.
from utils.task_errors import raise_user_error
from utils.task_logging import get_task_logger
from utils.resources import build_user_resources
# ==================== MATTER TERMINATION RECOVERY: IMPORTS START ====================
from utils.recovery import DEFAULT_TERMINATION_GRACE_SECONDS, termination_grace_pod_template
# ==================== MATTER TERMINATION RECOVERY: IMPORTS END ======================

if TYPE_CHECKING:
    import numpy as np

logger = get_task_logger(__name__)

# ── API key & container ───────────────────────────────────────────────────────
# Injected at registration (common/dev/register.sh reads .env). Never hardcode it.
MP_API_KEY = os.environ.get("MP_API_KEY")
_RESOURCES = Resources(cpu="1", mem="4Gi", gpu="0")
TASK_IMAGE = "REGISTRY/matter-flyte-tasks/slab_cpu:v1"

# ── Single-element shortcut table  (a, c) in Å ───────────────────────────────
KNOWN_ALAT = {
    "Pd": (3.859, None), "Pt": (3.924, None), "Au": (4.078, None),
    "Ag": (4.086, None), "Cu": (3.615, None), "Ni": (3.524, None),
    "Al": (4.046, None), "Fe": (2.856, None), "W":  (3.165, None),
    "Mo": (3.147, None), "Rh": (3.803, None), "Ir": (3.840, None),
    "Ti": (2.951, 4.684), "Zr": (3.232, 5.148), "Mg": (3.209, 5.211),
    "Co": (2.507, 4.069), "Zn": (2.665, 4.947), "Ru": (2.706, 4.282),
    "Os": (2.734, 4.319), "Re": (2.761, 4.456), "Hf": (3.196, 5.051),
}

# ── Binary/ternary prototype table ───────────────────────────────────────────
# Format: name → (spacegroup, flat_basis, (default_a, default_c))
KNOWN_BINARY = {
    "NaCl":       (225, [0,0,0, 0.5,0.5,0.5],               (4.21, None)),
    "MgO":        (225, [0,0,0, 0.5,0.5,0.5],               (4.21, None)),
    "rocksalt":   (225, [0,0,0, 0.5,0.5,0.5],               (4.21, None)),
    "CsCl":       (221, [0,0,0, 0.5,0.5,0.5],               (4.12, None)),
    "B2":         (221, [0,0,0, 0.5,0.5,0.5],               (3.00, None)),
    "ZnS":        (216, [0,0,0, 0.25,0.25,0.25],            (5.42, None)),
    "zincblende": (216, [0,0,0, 0.25,0.25,0.25],            (5.42, None)),
    "GaAs":       (216, [0,0,0, 0.25,0.25,0.25],            (5.65, None)),
    "wurtzite":   (186, [0.333,0.667,0.0, 0.333,0.667,0.375], (3.25, 5.21)),
    "ZnO":        (186, [0.333,0.667,0.0, 0.333,0.667,0.375], (3.25, 5.21)),
    "GaN":        (186, [0.333,0.667,0.0, 0.333,0.667,0.375], (3.19, 5.19)),
    "fluorite":   (225, [0,0,0, 0.25,0.25,0.25],            (5.46, None)),
    "CaF2":       (225, [0,0,0, 0.25,0.25,0.25],            (5.46, None)),
    "rutile":     (136, [0,0,0, 0.305,0.305,0.0],           (4.59, 2.96)),
    "TiO2":       (136, [0,0,0, 0.305,0.305,0.0],           (4.59, 2.96)),
    "perovskite": (221, [0,0,0, 0.5,0.5,0.5, 0.5,0.5,0.0], (3.90, None)),
    "SrTiO3":     (221, [0,0,0, 0.5,0.5,0.5, 0.5,0.5,0.0], (3.90, None)),
    "NiAs":       (194, [0,0,0, 0.333,0.667,0.25],          (3.60, 5.01)),
    "L12":        (221, [0,0,0, 0.5,0.5,0.0],               (3.57, None)),
    "Ni3Al":      (221, [0,0,0, 0.5,0.5,0.0],               (3.57, None)),
    "L10":        (123, [0,0,0, 0.5,0.5,0.5],               (3.85, 3.71)),
    "FePt":       (123, [0,0,0, 0.5,0.5,0.5],               (3.85, 3.71)),
}
_SG_NEEDS_C = {123, 136, 186, 194}
_SG_HEX     = {186, 194}

# Values the documented inputs accept. Used only by input validation.
_SHORTCUT_CRYSTALS = frozenset({"fcc", "bcc", "hcp", "sc", "diamond"})
_ONDUPLICATES = frozenset({"keep", "replace", "warn", "error"})
_PBC_TOKENS = frozenset({"t", "true", "1", "f", "false", "0"})
_MP_ID_PATTERN = re.compile(r"(mp|mvc)-\d+", re.ASCII)
_MAX_PREFIX_LENGTH = 128


# ═════════════════════════════════════════════════════════════════════════════
# Input dataclasses
# ═════════════════════════════════════════════════════════════════════════════

@dataclass
class ShortcutParams:
    """
    Fastest mode — looks up lattice constants from KNOWN_ALAT table.
    Override a/alat_c if you want non-default values.

    element  : symbol from KNOWN_ALAT (Pd, Pt, Au, Ag, Cu, Ni, Al, Fe, W,
               Mo, Rh, Ir, Ti, Zr, Mg, Co, Zn, Ru, Os, Re, Hf), or any
               element symbol together with an explicit alat
    crystal  : fcc | bcc | hcp | sc | diamond
    alat     : override lattice a (Å) — optional
    alat_c   : override lattice c (Å) — HCP only, optional

    UI JSON examples:
      Pd FCC:  {"element":"Pd","crystal":"fcc","alat":null,"alat_c":null}
      Cu FCC:  {"element":"Cu","crystal":"fcc","alat":null,"alat_c":null}
      Fe BCC:  {"element":"Fe","crystal":"bcc","alat":null,"alat_c":null}
      Ti HCP:  {"element":"Ti","crystal":"hcp","alat":null,"alat_c":null}
      Al FCC:  {"element":"Al","crystal":"fcc","alat":null,"alat_c":null}
      W  BCC:  {"element":"W","crystal":"bcc","alat":null,"alat_c":null}
      Ni FCC custom a: {"element":"Ni","crystal":"fcc","alat":3.52,"alat_c":null}
    """
    element: str          = "Pd"
    crystal: str          = "fcc"
    alat: Optional[float] = None
    alat_c: Optional[float] = None


@dataclass
class MPIDParams:
    """
    Fetch structure from Materials Project by known mp-id.
    Requires MP_API_KEY environment variable.

    mp_id             e.g. "mp-30" (also "mvc-<number>")
    conventional_cell True → conventional cell, False → primitive

    Common mp-ids:
      mp-13   Fe BCC       mp-30   Cu FCC       mp-134  Al FCC
      mp-149  Si diamond   mp-804  GaN wz       mp-2657 TiO2 rutile
      mp-2998 BaTiO3       mp-1143 Al2O3        mp-22862 NaCl
      mp-361  Ni FCC       mp-81   Pd FCC       mp-124  Pt FCC

    UI JSON:
      {"mp_id":"mp-30","conventional_cell":true}
    """
    mp_id: str              = "mp-30"
    conventional_cell: bool = True


@dataclass
class BinaryParams:
    """
    Build binary/ternary crystal from KNOWN_BINARY prototype table.
    No API key required — purely local construction.

    prototype_name : name from table below
    elements  : comma-sep element symbols matching prototype site order
    a         : override lattice a (Å) — optional, uses table default
    c         : override lattice c (Å) — optional, uses table default

    Available prototypes (elements order matters):
      NaCl / MgO / rocksalt  → 2 elements  e.g. "Mg,O"     (SG 225)
      CsCl / B2              → 2 elements  e.g. "Cs,Cl"    (SG 221)
      ZnS / zincblende / GaAs→ 2 elements  e.g. "Ga,As"    (SG 216)
      wurtzite / ZnO / GaN   → 2 elements  e.g. "Ga,N"     (SG 186, needs c)
      fluorite / CaF2        → 2 elements  e.g. "Ca,F"     (SG 225)
      rutile / TiO2          → 2 elements  e.g. "Sn,O"     (SG 136, needs c)
      perovskite / SrTiO3    → 3 elements  e.g. "Ba,Ti,O"  (SG 221)
      NiAs                   → 2 elements  e.g. "Ni,As"    (SG 194, needs c)
      L12 / Ni3Al            → 2 elements  e.g. "Ni,Al"    (SG 221)
      L10 / FePt             → 2 elements  e.g. "Fe,Pt"    (SG 123, needs c)

    UI JSON examples:
      MgO:         {"prototype_name":"NaCl","elements":"Mg,O","a":4.21,"c":null}
      GaAs:        {"prototype_name":"GaAs","elements":"Ga,As","a":5.65,"c":null}
      GaN wz:      {"prototype_name":"GaN","elements":"Ga,N","a":3.19,"c":5.19}
      BaTiO3:      {"prototype_name":"perovskite","elements":"Ba,Ti,O","a":4.01,"c":null}
      SnO2 rutile: {"prototype_name":"rutile","elements":"Sn,O","a":4.74,"c":3.19}
      Ni3Al L12:   {"prototype_name":"L12","elements":"Ni,Al","a":3.57,"c":null}
      FePt L10:    {"prototype_name":"L10","elements":"Fe,Pt","a":3.85,"c":3.71}
    """
    prototype_name: str   = "NaCl"
    elements: str         = "Na,Cl"
    a: Optional[float]    = None
    c: Optional[float]    = None


@dataclass
class SpacegroupParams:
    """
    Build from international spacegroup + Wyckoff basis.
    Most powerful mode for known crystal structures.

    spacegroup    int 1-230 OR full Hermann-Mauguin symbol, e.g. "F m -3 m", "P 63/m m c"
    symbols       comma-sep, one per Wyckoff site e.g. "Na,Cl"
    basis         flat fractional coords, 3 per site
                  null → origin (0,0,0) for each symbol (single symbol only)
    lattice_params 1 value (cubic a), 2 (hex a,c), 3 (ortho a,b,c), 6 (triclinic)
    setting       spacegroup setting 1 or 2
    primitive_cell reduce to primitive after build
    onduplicates  "keep"|"replace"|"warn"|"error"
    symprec       symmetry precision

    UI JSON examples:
      Cu FCC:   {"spacegroup":"225","symbols":"Cu","basis":"0,0,0","lattice_params":"3.59","setting":1,"primitive_cell":false,"onduplicates":"replace","symprec":0.0001}
      NaCl:     {"spacegroup":"225","symbols":"Na,Cl","basis":"0,0,0,0.5,0.5,0.5","lattice_params":"5.64","setting":1,"primitive_cell":false,"onduplicates":"replace","symprec":0.0001}
      TiO2:     {"spacegroup":"136","symbols":"Ti,O","basis":"0,0,0,0.305,0.305,0","lattice_params":"4.594,4.594,2.958","setting":1,"primitive_cell":false,"onduplicates":"replace","symprec":0.0001}
      BaTiO3:   {"spacegroup":"221","symbols":"Ba,Ti,O","basis":"0,0,0,0.5,0.5,0.5,0.5,0.5,0","lattice_params":"4.01","setting":1,"primitive_cell":false,"onduplicates":"replace","symprec":0.0001}
      GaN wz:   {"spacegroup":"186","symbols":"Ga,N","basis":"0.333,0.667,0,0.333,0.667,0.375","lattice_params":"3.19,3.19,5.19","setting":1,"primitive_cell":false,"onduplicates":"replace","symprec":0.0001}
      Al2O3:    {"spacegroup":"167","symbols":"Al,O","basis":"0,0,0.3523,0.3064,0,0.25","lattice_params":"4.76,4.76,13.0","setting":1,"primitive_cell":false,"onduplicates":"replace","symprec":0.0001}
    """
    spacegroup: str       = "225"
    symbols: str          = "Cu"
    basis: Optional[str]  = None
    lattice_params: str   = "3.59"
    setting: int          = 1
    primitive_cell: bool  = False
    onduplicates: str     = "warn"
    symprec: float        = 1e-4


@dataclass
class ManualFracParams:
    """
    Build from fractional coordinates + cell.

    symbols           comma-sep element symbols, one per atom
    scaled_positions  flat s1,s2,s3 per atom
    cell              9 floats (3×3 row-major) OR 6 cellpar OR 3 diagonal OR 1 cubic
    pbc               "T,T,T"

    UI JSON examples:
      BCC Fe: {"symbols":"Fe,Fe","scaled_positions":"0,0,0,0.5,0.5,0.5","cell":"2.87,0,0,0,2.87,0,0,0,2.87","pbc":"T,T,T"}
      FCC Cu: {"symbols":"Cu,Cu,Cu,Cu","scaled_positions":"0,0,0,0.5,0.5,0,0.5,0,0.5,0,0.5,0.5","cell":"3.59,0,0,0,3.59,0,0,0,3.59","pbc":"T,T,T"}
    """
    symbols: str          = "Cu"
    scaled_positions: str = "0,0,0"
    cell: str             = "3.59,0,0,0,3.59,0,0,0,3.59"
    pbc: str              = "T,T,T"


@dataclass
class SupercellOptions:
    """
    Supercell expansion applied after build.

    supercell        "nx,ny,nz" e.g. "2,2,2" or single "3" → 3×3×3
    supercell_matrix 9 ints row-major e.g. "2,1,0,0,2,0,0,0,2"
                     supercell_matrix takes priority if both given.
                     Both null → no expansion.

    UI JSON:
      {"supercell":"2,2,2","supercell_matrix":null}
      {"supercell":null,"supercell_matrix":null}
    """
    supercell: Optional[str]        = None
    supercell_matrix: Optional[str] = None


@dataclass
class PostProcessOptions:
    """
    Post-processing pipeline applied after build + supercell.
    NOTE: postprocess applies to all modes.

    primitive    reduce to primitive cell via spglib
    standardise  standardise cell orientation via spglib
    sort_atoms   sort atoms by atomic number (recommended for VASP)
    wrap         wrap atoms into unit cell
    symprec      symmetry precision for spglib

    UI JSON:
      {"primitive":false,"standardise":true,"sort_atoms":true,"wrap":true,"symprec":0.0001}
    """
    primitive: bool   = False
    standardise: bool = True
    sort_atoms: bool  = True
    wrap: bool        = True
    symprec: float    = 1e-4


@dataclass
class BulkOutputConfig:
    """
    Output file settings.

    output_prefix   filename stem e.g. "cu_fcc" (a plain file name, no slashes)
    output_formats  comma-sep: extxyz (default), vasp, cif, xyz, json

    UI JSON:
      {"output_prefix":"structure","output_formats":"extxyz,vasp,cif"}
    """
    output_prefix: str  = "structure"
    output_formats: str = "extxyz,vasp,cif"


# ── Output ────────────────────────────────────────────────────────────────────

class BulkStructureOutput(NamedTuple):
    structure_file: FlyteFile
    encoded_xyz: Dict[str, str]
    additional_files: Dict[str, FlyteFile]
    formula: str
    num_atoms: int
    cell_lengths: str
    cell_angles: str
    spacegroup_info: str
    execution_metadata: dict # FIX: Changed from metadata to execution_metadata to avoid conflict with Flyte's internal metadata handling


# ═════════════════════════════════════════════════════════════════════════════
# Parse helpers  (from old script — flexible, handles shorthand)
# ═════════════════════════════════════════════════════════════════════════════

def _floats(s: str) -> List[float]:
    return [float(x.strip()) for x in s.split(",")]

def _ints(s: str) -> List[int]:
    return [int(x.strip()) for x in s.split(",")]

def _pbc(s: str):
    m = {"t": True, "true": True, "1": True,
         "f": False, "false": False, "0": False}
    return [m[x.strip().lower()] for x in s.split(",")]

def _parse_cell(cell_str: str) -> np.ndarray:
    """Flexible: accepts 1 (cubic), 3 (diagonal), 6 (cellpar), or 9 (matrix) values."""
    import numpy as np
    from ase.geometry import cellpar_to_cell
    vals = _floats(cell_str)
    if len(vals) == 9:  return np.array(vals).reshape(3, 3)
    if len(vals) == 6:  return cellpar_to_cell(vals)
    if len(vals) == 3:  return cellpar_to_cell(list(vals) + [90., 90., 90.])
    if len(vals) == 1:  return cellpar_to_cell([vals[0]]*3 + [90., 90., 90.])
    raise ValueError(f"cell needs 1/3/6/9 values, got {len(vals)}: '{cell_str}'")

def _parse_cellpar(s: str) -> List[float]:
    """Flexible: accepts 1 (cubic), 2 (hex), 3 (ortho), or 6 (full) values."""
    vals = _floats(s)
    if len(vals) == 1:  return [vals[0]]*3 + [90., 90., 90.]
    if len(vals) == 2:  return [vals[0], vals[0], vals[1], 90., 90., 120.]
    if len(vals) == 3:  return list(vals) + [90., 90., 90.]
    if len(vals) == 6:  return list(vals)
    raise ValueError(f"cellpar needs 1/2/3/6 values, got {len(vals)}: '{s}'")

def _parse_symbols(s: str, n_sites: int = None) -> List[str]:
    syms = [x.strip() for x in s.split(",")]
    if n_sites and len(syms) == 1 and n_sites > 1:
        syms = syms * n_sites
    return syms

def _parse_basis(s: Optional[str], n: int):
    """Parse flat fractional coord string → list of (x,y,z) tuples. None → origins."""
    if not s:
        return [(0., 0., 0.)] * n
    vals = _floats(s)
    if len(vals) % 3 != 0:
        raise ValueError(f"basis must have 3N floats, got {len(vals)}")
    basis = [tuple(vals[i:i+3]) for i in range(0, len(vals), 3)]
    if len(basis) != n:
        raise ValueError(f"basis has {len(basis)} positions but symbols has {n}")
    return basis

def _parse_positions(s: str, name: str = "positions"):
    vals = _floats(s)
    if len(vals) % 3 != 0:
        raise ValueError(f"{name} must be divisible by 3, got {len(vals)} values")
    return [vals[i:i+3] for i in range(0, len(vals), 3)]


# ═════════════════════════════════════════════════════════════════════════════
# Input validation  (runs before anything is built; mirrors the build helpers'
# own parsing so a user mistake becomes one structured error, not a traceback)
# ═════════════════════════════════════════════════════════════════════════════

def _is_finite_number(value) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _is_positive_number(value) -> bool:
    return _is_finite_number(value) and value > 0


def _is_whole_number(value, minimum: int) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= minimum


def _is_optional_length(value) -> bool:
    """A lattice override may be unset (None or 0 falls back to the table) or positive."""
    return value is None or (_is_finite_number(value) and value >= 0)


def _csv_values(text, convert) -> Optional[list]:
    """Parse a comma-separated string the way _floats/_ints do; None if any item is invalid."""
    if not isinstance(text, str):
        return None
    try:
        values = [convert(item.strip()) for item in text.split(",")]
    except (TypeError, ValueError):
        return None
    if convert is float and not all(math.isfinite(value) for value in values):
        return None
    return values


def _csv_symbols(text) -> List[str]:
    return _parse_symbols(text) if isinstance(text, str) else []


def _are_element_symbols(symbols: List[str]) -> bool:
    from ase.data import chemical_symbols
    known = set(chemical_symbols[1:])  # index 0 is ASE's dummy "X"
    return bool(symbols) and all(isinstance(symbol, str) and symbol in known for symbol in symbols)


def _lengths_and_angles_valid(values: List[float]) -> bool:
    """1, 2, 3 or 6 cell parameters: lengths above 0, angles strictly between 0 and 180."""
    return all(value > 0 for value in values[:3]) and all(0 < value < 180 for value in values[3:])


def _cell_is_valid(cell_text: str, values: List[float]) -> bool:
    import numpy as np
    if len(values) != 9 and not _lengths_and_angles_valid(values):
        return False
    try:
        volume = float(np.linalg.det(_parse_cell(cell_text)))
    except (ValueError, FloatingPointError, np.linalg.LinAlgError):
        return False
    return math.isfinite(volume) and abs(volume) > 1e-6


def _is_safe_file_stem(name) -> bool:
    """Accept a name that can be used as a single file-name component."""
    if not isinstance(name, str) or not name.strip() or len(name) > _MAX_PREFIX_LENGTH:
        return False
    if name in {".", ".."} or "/" in name or "\\" in name:
        return False
    return all(ord(character) >= 32 and ord(character) != 127 for character in name)


def _spacegroup_exists(spacegroup, setting) -> bool:
    from ase.spacegroup import Spacegroup
    from ase.spacegroup.spacegroup import SpacegroupError
    try:
        sg = int(spacegroup)
    except (TypeError, ValueError):
        sg = spacegroup
    try:
        Spacegroup(sg, setting)
    except (SpacegroupError, KeyError, TypeError, ValueError):
        return False
    return True


def _shortcut_error(params: ShortcutParams) -> Optional[str]:
    if not _are_element_symbols([params.element]):
        return "Shortcut element must be one chemical element symbol, for example Cu."
    if params.crystal not in _SHORTCUT_CRYSTALS:
        return "Shortcut crystal must be one of fcc, bcc, hcp, sc or diamond."
    if not (_is_optional_length(params.alat) and _is_optional_length(params.alat_c)):
        return "Shortcut lattice overrides must be positive numbers."
    known = KNOWN_ALAT.get(params.element, (None, None))
    if not (params.alat or known[0]):
        return "This element has no stored lattice constant. Set the lattice a override."
    if params.crystal == "hcp" and not (params.alat_c or known[1]):
        return "HCP needs a lattice c value. Set the lattice c override."
    return None


def _binary_error(params: BinaryParams) -> Optional[str]:
    if params.prototype_name not in KNOWN_BINARY:
        return "Prototype must be one of the listed binary or ternary prototypes."
    sg, basis_flat, (_default_a, default_c) = KNOWN_BINARY[params.prototype_name]
    n_basis = len(basis_flat) // 3
    elements = [e.strip() for e in params.elements.split(",")] if isinstance(params.elements, str) else []
    if not _are_element_symbols(elements):
        return "Elements must be comma-separated chemical element symbols, for example Ga,N."
    if len(elements) not in (1, n_basis):
        return f"This prototype has {n_basis} sites. Give {n_basis} elements in site order."
    if not (_is_optional_length(params.a) and _is_optional_length(params.c)):
        return "Prototype lattice overrides must be positive numbers."
    if sg in _SG_NEEDS_C and not (params.c or default_c):
        return "This prototype needs a lattice c value. Set the lattice c override."
    return None


def _mp_id_error(params: MPIDParams) -> Optional[str]:
    if not isinstance(params.mp_id, str) or not _MP_ID_PATTERN.fullmatch(params.mp_id.strip()):
        return "Materials Project ID must look like mp-30."
    return None


def _spacegroup_error(params: SpacegroupParams) -> Optional[str]:
    symbols = _csv_symbols(params.symbols)
    if not _are_element_symbols(symbols):
        return "Symbols must be comma-separated chemical element symbols, one per Wyckoff site."
    if not _is_whole_number(params.setting, 1) or not _spacegroup_exists(params.spacegroup, params.setting):
        return ("Spacegroup must be a number from 1 to 230 or a full symbol such as F m -3 m, "
                "with setting 1 or 2.")
    if len(symbols) > 1 and not params.basis:
        return "A basis is required when more than one symbol is given: three fractional coordinates per symbol."
    if params.basis:
        basis = _csv_values(params.basis, float)
        if basis is None or len(basis) != 3 * len(symbols):
            return "Basis must contain three fractional coordinates per symbol."
    lattice = _csv_values(params.lattice_params, float)
    if lattice is None or len(lattice) not in (1, 2, 3, 6) or not _lengths_and_angles_valid(lattice):
        return ("Lattice parameters need 1 (a), 2 (a,c), 3 (a,b,c) or 6 (a,b,c,alpha,beta,gamma) values: "
                "lengths above 0 and angles between 0 and 180.")
    if params.onduplicates not in _ONDUPLICATES:
        return "On-duplicates must be one of keep, replace, warn or error."
    if not _is_positive_number(params.symprec):
        return "Spacegroup symmetry precision must be a number above 0."
    return None


def _manual_frac_error(params: ManualFracParams) -> Optional[str]:
    symbols = _csv_symbols(params.symbols)
    if not _are_element_symbols(symbols):
        return "Symbols must be comma-separated chemical element symbols, one per atom."
    positions = _csv_values(params.scaled_positions, float)
    if positions is None or len(positions) != 3 * len(symbols):
        return "Scaled positions must contain three fractional coordinates per symbol."
    cell = _csv_values(params.cell, float)
    if cell is None or len(cell) not in (1, 3, 6, 9) or not _cell_is_valid(params.cell, cell):
        return ("Cell needs 1 (a), 3 (a,b,c), 6 (a,b,c,alpha,beta,gamma) or 9 (3x3 matrix) values "
                "that describe a cell with non-zero volume.")
    pbc = [token.strip().lower() for token in params.pbc.split(",")] if isinstance(params.pbc, str) else []
    if len(pbc) not in (1, 3) or not all(token in _PBC_TOKENS for token in pbc):
        return "Periodic boundary conditions must be T or F for each axis, for example T,T,T."
    return None


def _supercell_error(opts: SupercellOptions) -> Optional[str]:
    # Same precedence as _apply_supercell: a set matrix wins and the
    # diagonal value is then ignored, so only the active field is checked.
    import numpy as np
    if opts.supercell_matrix:
        matrix = _csv_values(opts.supercell_matrix, int)
        if matrix is None or len(matrix) != 9:
            return "Supercell matrix must be 9 whole numbers in row order."
        if round(float(np.linalg.det(np.array(matrix).reshape(3, 3)))) == 0:
            return "Supercell matrix must have a non-zero determinant."
    elif opts.supercell:
        reps = _csv_values(opts.supercell, int)
        if reps is None or len(reps) not in (1, 3) or min(reps) < 1:
            return "Supercell must be 1 or 3 whole numbers of at least 1, for example 2,2,2."
    return None


def _output_config_error(config: BulkOutputConfig) -> Optional[str]:
    if not _is_safe_file_stem(config.output_prefix):
        return "Output prefix must be a plain file name without slashes, for example structure."
    if not isinstance(config.output_formats, str):
        return "Output formats must be a comma-separated list such as extxyz,vasp,cif."
    return None


_MODE_VALIDATORS = {
    "shortcut": ("INVALID_SHORTCUT_PARAMETERS", _shortcut_error),
    "binary": ("INVALID_BINARY_PARAMETERS", _binary_error),
    "mp_id": ("INVALID_MP_ID", _mp_id_error),
    "spacegroup": ("INVALID_SPACEGROUP_PARAMETERS", _spacegroup_error),
    "manual_frac": ("INVALID_MANUAL_FRAC_PARAMETERS", _manual_frac_error),
}


def _selected_mode(modes: Dict[str, object]) -> str:
    """Exactly one source must be filled; the legacy task enforced the same rule."""
    filled = [name for name, value in modes.items() if value is not None]
    if not filled:
        raise_user_error(
            logger, "NO_BUILD_MODE",
            "Choose one structure source: shortcut, binary, mp_id, spacegroup, manual_frac or input_file.",
        )
    if len(filled) > 1:
        raise_user_error(
            logger, "MULTIPLE_BUILD_MODES",
            "Fill exactly one structure source and leave the others empty.",
        )
    return filled[0]


def _validate_shared_options(
    supercell: SupercellOptions, postprocess: PostProcessOptions, out_config: BulkOutputConfig,
) -> None:
    supercell_error = _supercell_error(supercell)
    if supercell_error:
        raise_user_error(logger, "INVALID_SUPERCELL", supercell_error)
    if not _is_positive_number(postprocess.symprec):
        raise_user_error(
            logger, "INVALID_POSTPROCESS_OPTIONS",
            "Post-processing symmetry precision must be a number above 0.",
        )
    output_error = _output_config_error(out_config)
    if output_error:
        raise_user_error(logger, "INVALID_OUTPUT_CONFIG", output_error)


def _validate_checkpoint_settings(checkpointing, checkpoint_interval_minutes) -> None:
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


# ═════════════════════════════════════════════════════════════════════════════
# Mode builders
# ═════════════════════════════════════════════════════════════════════════════

def _build_shortcut(p: ShortcutParams):
    from ase.build import bulk
    known = KNOWN_ALAT.get(p.element, (None, None))
    a = p.alat or known[0]
    c = p.alat_c or known[1]
    if not a:
        raise ValueError(f"No lattice param for '{p.element}'. Add to KNOWN_ALAT or set alat.")
    kw = {"crystalstructure": p.crystal, "a": a}
    if p.crystal == "hcp":
        if not c:
            raise ValueError("HCP requires alat_c. Set it explicitly or use an element with c in KNOWN_ALAT.")
        kw["covera"] = c / a
    atoms = bulk(p.element, **kw)
    logger.info(f"  Shortcut: {p.element} {p.crystal}  a={a}" + (f"  c={c}" if c else ""))
    return atoms

def _pmg_to_ase(structure):
    """Convert pymatgen Structure to ASE Atoms. Works with any pymatgen version."""
    try:
        from pymatgen.io.ase import AseAtomsAdaptor
        return AseAtomsAdaptor.get_atoms(structure)
    except Exception:
        from ase import Atoms
        return Atoms(
            symbols=[str(site.specie.symbol) for site in structure],
            scaled_positions=[site.frac_coords for site in structure],
            cell=structure.lattice.matrix,
            pbc=True,
        )

def _mp_rester():
    """
    Return the correct MPRester based on API key length and Python version.

    MP API key formats:
      16 characters → old Materials Project portal (legacy key)
                       must use pymatgen.ext.matproj.MPRester
      32 characters → new Materials Project portal (v2 key)
                       must use mp_api.client.MPRester

    mp_api.client also requires Python 3.11+ (emmet-core uses
    typing.NotRequired). On Python 3.10 it may import but crash later.
    We force the legacy rester for 16-char keys regardless.
    """
    key = MP_API_KEY.strip() if MP_API_KEY else ""

    # 16-char key → always use legacy pymatgen MPRester (old MP portal)
    if len(key) == 16:
        logger.info("  Using legacy pymatgen MPRester (16-char API key detected)")
        from pymatgen.ext.matproj import MPRester
        return MPRester(key)

    # 32-char key → try new mp-api client first, fall back if emmet fails
    try:
        from mp_api.client import MPRester
        return MPRester(key)
    except Exception as e:
        if "NotRequired" in str(e) or "emmet" in str(e) or "ImportError" in type(e).__name__:
            logger.info("  mp_api.client unavailable (Python<3.11), falling back to legacy MPRester")
            from pymatgen.ext.matproj import MPRester
            return MPRester(key)
        raise

def _build_mp_id(p: MPIDParams):
    logger.info(f"  MP API: fetching {p.mp_id} ...")
    with _mp_rester() as mpr:
        try:
            structure = mpr.get_structure_by_material_id(
                p.mp_id, conventional_unit_cell=p.conventional_cell)
        except TypeError:
            structure = mpr.get_structure_by_material_id(p.mp_id)

        # newer mp_api versions return a list instead of a single Structure
        if isinstance(structure, list):
            if not structure:
                raise ValueError(f"mp_id '{p.mp_id}' returned empty list — check the ID.")
            structure = structure[0]
            logger.info("  mp_api returned list — using first entry")

        if p.conventional_cell:
            from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
            structure = SpacegroupAnalyzer(structure).get_conventional_standard_structure()

    atoms = _pmg_to_ase(structure)
    logger.info(f"  {p.mp_id}: {atoms.get_chemical_formula()} ({len(atoms)} atoms)")
    return atoms

def _build_binary(p: BinaryParams):
    from ase.spacegroup import crystal
    if p.prototype_name not in KNOWN_BINARY:
        raise ValueError(f"Unknown prototype '{p.prototype_name}'. Available: {sorted(KNOWN_BINARY)}")
    sg, basis_flat, (default_a, default_c) = KNOWN_BINARY[p.prototype_name]
    a = p.a or default_a
    c = p.c or default_c
    if sg in _SG_NEEDS_C and not c:
        raise ValueError(f"Prototype '{p.prototype_name}' (SG {sg}) requires c. Provide it explicitly.")
    cellpar = ([a, a, c, 90, 90, 120] if sg in _SG_HEX
               else ([a, a, c, 90, 90, 90] if sg in _SG_NEEDS_C
                     else [a, a, a, 90, 90, 90]))
    n_basis  = len(basis_flat) // 3
    basis    = [basis_flat[i:i+3] for i in range(0, len(basis_flat), 3)]
    elements = [e.strip() for e in p.elements.split(",")]
    if len(elements) == 1 and n_basis > 1:
        elements = elements * n_basis
    elif len(elements) != n_basis:
        raise ValueError(f"Prototype '{p.prototype_name}' has {n_basis} sites but {len(elements)} elements given.")
    logger.info(f"  Binary: {p.prototype_name}  SG={sg}  {elements}  a={a}" + (f"  c={c}" if c else ""))
    return crystal(symbols=elements, basis=basis, spacegroup=sg, cellpar=cellpar)

def _build_spacegroup(p: SpacegroupParams):
    from ase.spacegroup import crystal
    try:
        sg = int(p.spacegroup)
    except (TypeError, ValueError):
        sg = p.spacegroup
    syms  = _parse_symbols(p.symbols)

    # ── Guard: multi-element structures MUST provide explicit Wyckoff basis ──
    # Without a basis, _parse_basis places every atom at (0,0,0). When
    # onduplicates="replace", the last atom silently overwrites all earlier
    # ones, producing a single-element structure with no error raised.
    # Example failure: CsCl (SG 221, symbols="Cs,Cl", basis=None)
    #   → both placed at (0,0,0) → Cs replaced by Cl → only 1 Cl atom output.
    if not p.basis and len(syms) > 1:
        # Build a concise cheat-sheet of the most common cases
        examples = {
            "2-element cubic (rocksalt / CsCl / zincblende)":
                "basis='0,0,0,0.5,0.5,0.5'  e.g. CsCl SG 221, NaCl SG 225",
            "2-element rutile TiO2 (SG 136)":
                "basis='0,0,0,0.305,0.305,0'",
            "2-element wurtzite GaN (SG 186)":
                "basis='0.333,0.667,0,0.333,0.667,0.375'",
            "2-element corundum Al2O3 (SG 167)":
                "basis='0,0,0.3523,0.3064,0,0.25'",
            "3-element perovskite BaTiO3 (SG 221)":
                "basis='0,0,0,0.5,0.5,0.5,0.5,0.5,0'",
        }
        hint_lines = "\n".join(f"  {k}:\n    {v}" for k, v in examples.items())
        raise ValueError(
            f"\nSpacegroup mode error: 'basis' is required when symbols has more than one element.\n"
            f"You provided symbols='{p.symbols}' ({len(syms)} elements) but basis=None.\n\n"
            f"Without basis coordinates every atom is placed at (0,0,0). With "
            f"onduplicates='{p.onduplicates}', duplicate positions are silently collapsed "
            f"to a single atom — which is why you see only 1 atom in the output.\n\n"
            f"Fix: add a 'basis' string with 3×{len(syms)}={3*len(syms)} fractional values "
            f"(x,y,z per site).\n\n"
            f"Common examples:\n{hint_lines}\n\n"
            f"Reference: Bilbao Crystallographic Server → cryst.ehu.es → Wyckoff positions for SG {sg}."
        )

    basis = _parse_basis(p.basis, len(syms))
    cp    = _parse_cellpar(p.lattice_params)
    atoms = crystal(symbols=syms, basis=basis, spacegroup=sg, cellpar=cp,
                    setting=p.setting, primitive_cell=p.primitive_cell,
                    onduplicates=p.onduplicates, symprec=p.symprec)

    # Post-build sanity check: warn if atom count seems too low
    expected_min = len(syms)
    if len(atoms) < expected_min:
        logger.warning(
            f"  WARNING: built {len(atoms)} atoms for {len(syms)} input symbols. "
            f"Check that your basis coordinates place atoms on distinct Wyckoff sites."
        )

    logger.info(f"  spacegroup.crystal(sg={sg}) → {len(atoms)} atoms  "
                f"({', '.join(set(atoms.get_chemical_symbols()))})")
    return atoms

def _build_manual_frac(p: ManualFracParams):
    from ase import Atoms
    syms = _parse_symbols(p.symbols)
    spos = _parse_positions(p.scaled_positions, "scaled_positions")
    if len(spos) != len(syms):
        raise ValueError(f"symbols({len(syms)}) vs scaled_positions({len(spos)}) mismatch")
    atoms = Atoms(symbols=syms, scaled_positions=spos, cell=_parse_cell(p.cell), pbc=_pbc(p.pbc))
    logger.info(f"  Manual fractional → {len(atoms)} atoms")
    return atoms


# ═════════════════════════════════════════════════════════════════════════════
# Supercell + post-processing  (from new script, with old flexibility)
# ═════════════════════════════════════════════════════════════════════════════

def _apply_supercell(atoms, opts: SupercellOptions):
    import numpy as np
    from ase.build import make_supercell
    if opts.supercell_matrix:
        mat = _ints(opts.supercell_matrix)
        if len(mat) != 9:
            raise ValueError("supercell_matrix must have 9 values")
        M = np.array(mat).reshape(3, 3)
        atoms = make_supercell(atoms, M)
        logger.info(f"  Supercell (matrix) → {len(atoms)} atoms")
    elif opts.supercell:
        reps = _ints(opts.supercell)
        if len(reps) == 1: reps = reps * 3
        elif len(reps) != 3: raise ValueError("supercell must have 1 or 3 values")
        atoms = atoms.repeat(reps)
        logger.info(f"  Supercell ({reps[0]}×{reps[1]}×{reps[2]}) → {len(atoms)} atoms")
    return atoms

def _apply_postprocess(atoms, opts: PostProcessOptions):
    from ase import Atoms
    from ase.build import sort as ase_sort
    if opts.standardise or opts.primitive:
        try:
            import spglib
            cell_data = (atoms.get_cell().T,
                         atoms.get_scaled_positions(),
                         atoms.get_atomic_numbers())
            if opts.primitive:
                std = spglib.find_primitive(cell_data, symprec=opts.symprec)
                label = "Primitive cell"
            else:
                std = spglib.standardize_cell(cell_data, symprec=opts.symprec)
                label = "Standardised cell"
            if std is not None:
                lat, pos, nums = std
                atoms = Atoms(numbers=nums, scaled_positions=pos,
                              cell=lat.T, pbc=atoms.pbc)
                logger.info(f"  {label} → {len(atoms)} atoms")
            else:
                logger.warning("  Warning: spglib failed, keeping original")
        except ImportError:
            logger.warning("  Warning: spglib not installed, skipping standardise/primitive")
    if opts.sort_atoms:
        atoms = ase_sort(atoms)
    if opts.wrap:
        atoms.wrap()
    logger.info(f"  Sorted + wrapped → {len(atoms)} atoms")
    return atoms

def _detect_spacegroup(atoms, symprec=1e-4) -> str:
    try:
        import spglib
        cell_data = (atoms.get_cell().T,
                     atoms.get_scaled_positions(),
                     atoms.get_atomic_numbers())
        ds = spglib.get_symmetry_dataset(cell_data, symprec=symprec)
        if ds:
            return f"{ds['international']},{ds['number']}"
    except Exception:
        pass
    return "unknown"

def _encode_file(path: str) -> Dict[str, str]:
    with open(path, "rb") as f: data = f.read()
    return {"name": os.path.basename(path),
            "encoded_structure": base64.b64encode(gzip.compress(data)).decode()}

def _write_outputs(atoms, prefix: str, formats_str: str) -> Dict[str, str]:
    from ase.io import write as aw
    fmt_map = {
        "extxyz": (f"{prefix}.extxyz", "extxyz"),
        "xyz":    (f"{prefix}.xyz",    "xyz"),
        "vasp":   (f"{prefix}_POSCAR", "vasp"),
        "cif":    (f"{prefix}.cif",    "cif"),
        "json":   (f"{prefix}.json",   "json"),
    }
    fmts = [f.strip().lower() for f in formats_str.split(",") if f.strip()]
    if "extxyz" not in fmts: fmts = ["extxyz"] + fmts
    written = {}
    for fmt in fmts:
        if fmt not in fmt_map:
            logger.warning(f"  Warning: unknown format '{fmt}', skipping"); continue
        path, afmt = fmt_map[fmt]
        aw(path, atoms, format=afmt)
        written[fmt] = path
        logger.info(f"  Wrote {path}")
    return written

def _finalise(atoms, mode: str, out_config: BulkOutputConfig,
              pp: PostProcessOptions, extra_meta: dict) -> BulkStructureOutput:
    lengths = atoms.cell.lengths().tolist()
    angles  = atoms.cell.angles().tolist()
    sg_str  = _detect_spacegroup(atoms, pp.symprec)
    formula = atoms.get_chemical_formula()
    volume  = atoms.get_volume()

    cell_lengths = "  ".join(f"{v:.4f}" for v in lengths)
    cell_angles  = "  ".join(f"{v:.4f}" for v in angles)

    logger.info(f"  Formula    : {formula}")
    logger.info(f"  Atoms      : {len(atoms)}")
    logger.info(f"  a,b,c (Å)  : {cell_lengths}")
    logger.info(f"  α,β,γ  (°) : {cell_angles}")
    logger.info(f"  Spacegroup : {sg_str.replace(',', ' (') + ')' if ',' in sg_str else sg_str}")
    logger.info(f"  Volume(Å³) : {volume:.4f}")

    written = _write_outputs(atoms, out_config.output_prefix, out_config.output_formats)
    primary = written.get("cif", list(written.values())[0])

    encoded_xyz = {}
    additional  = {}
    for fmt, path in written.items():
        if fmt == "cif":
            pass  # cif is the primary structure_file, not an additional
        elif fmt in ("extxyz", "xyz"):
            with open(path, "rb") as fh:
                encoded_xyz[fmt] = base64.b64encode(gzip.compress(fh.read())).decode()
            additional[fmt] = FlyteFile(path)
        else:
            additional[fmt] = FlyteFile(path)

    cl = ",".join(f"{v:.6f}" for v in lengths)
    ca = ",".join(f"{v:.6f}" for v in angles)

    meta = {"source_mode": mode, "formula": formula,
            "num_atoms": len(atoms), "volume_A3": round(volume, 4),
            "spacegroup": sg_str, **extra_meta}

    return BulkStructureOutput(
        structure_file      = FlyteFile(primary),
        encoded_xyz         = encoded_xyz,
        additional_files    = additional,
        formula             = formula,
        num_atoms           = len(atoms),
        cell_lengths        = cl,
        cell_angles         = ca,
        spacegroup_info     = sg_str,
        execution_metadata  = meta,
    )


def _read_input_file(input_file: FlyteFile):
    """Read an uploaded structure file; an unreadable or empty file is a user error."""
    from ase.io import read
    local = input_file.download()
    try:
        a = read(local)
    except Exception:
        # ASE raises many exception types for an unknown or malformed file;
        # each one means the uploaded file is not a readable structure.
        raise_user_error(
            logger, "INVALID_INPUT_FILE",
            "The uploaded structure file could not be read. Use a valid CIF, POSCAR, XYZ or extxyz file.",
        )
    atoms = a[-1] if isinstance(a, list) else a
    if len(atoms) == 0:
        raise_user_error(logger, "INVALID_INPUT_FILE", "The uploaded structure file contains no atoms.")
    return atoms


def _build_selected(mode: str, params):
    """Run the one selected mode builder and return (atoms, source_mode label)."""
    if mode == "shortcut":
        return _build_shortcut(params), "shortcut"
    if mode == "binary":
        return _build_binary(params), "binary"
    if mode == "mp_id":
        try:
            return _build_mp_id(params), "mp_id"
        except IndexError:
            # pymatgen's MPRester indexes an empty search result for an
            # unknown ID; the ID format was already validated.
            raise_user_error(
                logger, "MP_ID_NOT_FOUND",
                "No Materials Project entry was found for this ID. Check the ID and try again.",
            )
    if mode == "spacegroup":
        from ase.spacegroup.spacegroup import SpacegroupError
        try:
            return _build_spacegroup(params), "spacegroup"
        except SpacegroupError:
            # The spacegroup itself was validated, so this is ASE rejecting
            # the requested sites, e.g. equivalent positions with onduplicates=error.
            raise_user_error(
                logger, "SPACEGROUP_BUILD_FAILED",
                "The spacegroup structure could not be built. Place the basis atoms on distinct "
                "Wyckoff sites or choose a different on-duplicates setting.",
            )
    if mode == "manual_frac":
        return _build_manual_frac(params), "manual_frac"
    return _read_input_file(params), "from_file"


# ═════════════════════════════════════════════════════════════════════════════
# Core Flyte Task
# ═════════════════════════════════════════════════════════════════════════════

@task(
    container_image=TASK_IMAGE,
    requests=_RESOURCES,
    limits=_RESOURCES,
    environment={"PYTHONUNBUFFERED": "1"},
)
def builder_bulk(
    # ── Mode inputs — fill exactly ONE, set all others to none ────────────────
    shortcut:    Optional[ShortcutParams]   = None,
    binary:      Optional[BinaryParams]     = None,
    mp_id:       Optional[MPIDParams]       = None,
    spacegroup:  Optional[SpacegroupParams] = None,
    manual_frac: Optional[ManualFracParams] = None,
    input_file:  Optional[FlyteFile]        = None,
    # ── Shared — always fill ──────────────────────────────────────────────────
    supercell:   SupercellOptions   = SupercellOptions(),
    postprocess: PostProcessOptions = PostProcessOptions(),
    out_config:  BulkOutputConfig   = BulkOutputConfig(),
    # ==================== MATTER TERMINATION RECOVERY: INPUT START ====================
    timeout_minutes: Optional[int] = None,
    checkpointing: Optional[bool] = None,
    checkpoint_interval_minutes: Optional[int] = None,
    # ==================== MATTER TERMINATION RECOVERY: INPUT END ======================
) -> BulkStructureOutput:
    """Build a bulk crystal structure from one of 6 input modes.

    Fill exactly ONE mode parameter and leave all others as None. No mode, or
    more than one mode, fails with a structured user error.

    Args:
        shortcut     : Optional[ShortcutParams], default None. Single element
                       with lattice constants from the KNOWN_ALAT table.
        binary       : Optional[BinaryParams], default None. Binary/ternary
                       crystal from the KNOWN_BINARY prototype table.
        mp_id        : Optional[MPIDParams], default None. Materials Project
                       entry by ID (e.g. "mp-30"); needs MP_API_KEY.
        spacegroup   : Optional[SpacegroupParams], default None. International
                       spacegroup plus Wyckoff basis coordinates.
        manual_frac  : Optional[ManualFracParams], default None. Explicit
                       fractional coordinates plus a cell.
        input_file   : Optional[FlyteFile], default None. Uploaded CIF,
                       POSCAR, XYZ or extxyz file (the last frame is used).
        supercell    : SupercellOptions, default SupercellOptions() (no
                       expansion). Diagonal "nx,ny,nz" or 3×3 matrix.
        postprocess  : PostProcessOptions, default PostProcessOptions().
                       Primitive reduction, standardisation, sorting, wrapping.
        out_config   : BulkOutputConfig, default BulkOutputConfig(). Output
                       file prefix and formats (extxyz, vasp, cif, xyz, json).
        timeout_minutes: Optional[int], default None. Platform runtime; the
            backend aborts the run at this limit. Recorded only; the task
            never shortens its own runtime from it.
        checkpointing: Optional[bool], default None (disabled). Accepted for a
            uniform interface. This builder writes its structure once at the
            end, so there is nothing to save periodically and the setting has
            no effect.
        checkpoint_interval_minutes: Optional[int], default None. Validated
            (at least 1 when checkpointing is true); no effect, as above.

    Returns:
        BulkStructureOutput: NamedTuple containing:
            structure_file     — primary output file (CIF when requested,
                                 otherwise the first written format).
            encoded_xyz        — {"extxyz"/"xyz": gzip+base64 string}.
            additional_files   — dict of the other written formats (one file per format).
            formula            — chemical formula string.
            num_atoms          — number of atoms in the output cell.
            cell_lengths       — a, b, c in Angstrom (comma-separated).
            cell_angles        — α, β, γ in degrees (comma-separated).
            spacegroup_info    — "symbol,number" string from spglib.
            execution_metadata — dict with source mode, formula, atom count,
                                 volume and spacegroup.
    """
    logger.info("Validating inputs.")
    _validate_checkpoint_settings(checkpointing, checkpoint_interval_minutes)
    modes = {
        "shortcut":    shortcut,
        "binary":      binary,
        "mp_id":       mp_id,
        "spacegroup":  spacegroup,
        "manual_frac": manual_frac,
        "input_file":  input_file,
    }
    selected = _selected_mode(modes)
    if selected in _MODE_VALIDATORS:
        code, validator = _MODE_VALIDATORS[selected]
        mode_error = validator(modes[selected])
        if mode_error:
            raise_user_error(logger, code, mode_error)
    _validate_shared_options(supercell, postprocess, out_config)

    # MATTER ERROR HANDLING: a missing key is a deployment defect, not a user
    # mistake, so it stays an internal error.
    if selected == "mp_id" and not MP_API_KEY:
        raise RuntimeError("MP_API_KEY is not configured for the Materials Project source.")

    # ==================== MATTER TERMINATION RECOVERY: POLICY START ====================
    # Builder decision: fast, pure Python, one atomic result. No recovery
    # session is created, so an abort exits without publishing partial files.
    logger.info(
        "Timeout policy: timeout_minutes=%s; the platform owns the runtime limit.",
        timeout_minutes,
    )
    if checkpointing:
        logger.info(
            "Periodic saving was requested, but this builder writes its structure "
            "once at the end, so there is nothing to save periodically."
        )
    # ==================== MATTER TERMINATION RECOVERY: POLICY END ======================

    logger.info("Building bulk structure.")
    logger.info(f"  Mode: {selected.upper()}")
    atoms, mode = _build_selected(selected, modes[selected])

    atoms = _apply_supercell(atoms, supercell)
    atoms = _apply_postprocess(atoms, postprocess)

    extra = {"source_mode": mode}

    return _finalise(atoms, mode, out_config, postprocess, extra)


@dynamic
def builder_bulk_dyn(
    shortcut:    Optional[ShortcutParams]   = None,
    binary:      Optional[BinaryParams]     = None,
    mp_id:       Optional[MPIDParams]       = None,
    spacegroup:  Optional[SpacegroupParams] = None,
    manual_frac: Optional[ManualFracParams] = None,
    input_file:  Optional[FlyteFile]        = None,
    supercell:   SupercellOptions   = SupercellOptions(),
    postprocess: PostProcessOptions = PostProcessOptions(),
    out_config:  BulkOutputConfig   = BulkOutputConfig(),
    # ==================== MATTER HARDWARE ROUTING: INPUTS START ====================
    # A whole number of cores as a string; numeric GiB values (users do not
    # enter "Gi"). The defaults equal the original static request.
    cpu_request: str = "1",
    mem_request: int = 4,
    ephemeral_storage_request: int = 1,
    # CPU-only builder: must be 0.
    gpu_request: int = 0,
    # ==================== MATTER HARDWARE ROUTING: INPUTS END ======================
    # ==================== MATTER TERMINATION RECOVERY: DYNAMIC INPUT START ====================
    timeout_minutes: Optional[int] = None,
    checkpointing: Optional[bool] = None,
    checkpoint_interval_minutes: Optional[int] = None,
    # ==================== MATTER TERMINATION RECOVERY: DYNAMIC INPUT END ======================
) -> BulkStructureOutput:
    """Dynamic wrapper: applies user-requested resource overrides to builder_bulk.

    Args:
        shortcut, binary, mp_id, spacegroup, manual_frac, input_file,
            supercell, postprocess, out_config: passed through unchanged to
            builder_bulk (fill exactly one of the six mode inputs).
        cpu_request: str, default "1". Whole number of CPU cores, e.g. "2".
        mem_request: int, default 4. Memory to request, in GiB.
        ephemeral_storage_request: int, default 1. Storage to request, in GiB.
        gpu_request: int, default 0. Must be 0; this builder runs on CPU only.
        timeout_minutes, checkpointing, checkpoint_interval_minutes:
            optional lifecycle inputs forwarded unchanged to builder_bulk.

    Returns:
        BulkStructureOutput: Result from builder_bulk with overridden resources.
    """
    # ==================== MATTER HARDWARE ROUTING: RESOURCES START ====================
    user_resources, _cpu_cores = build_user_resources(
        logger,
        cpu_request=cpu_request,
        mem_request=mem_request,
        gpu_request=gpu_request,
        ephemeral_storage_request=ephemeral_storage_request,
    )
    if gpu_request != 0:
        raise_user_error(
            logger,
            "INVALID_RESOURCE_REQUEST",
            "This builder runs on CPU only. Set the GPU request to 0.",
        )

    logger.info(
        "Resource selection: cpu=%s, memory=%sGi, ephemeral_storage=%sGi, gpu=%s.",
        cpu_request,
        mem_request,
        ephemeral_storage_request,
        gpu_request,
    )
    # ==================== MATTER HARDWARE ROUTING: RESOURCES END ======================

    # ==================== MATTER TERMINATION RECOVERY: DYNAMIC OVERRIDES START ====================
    logger.info(
        "Timeout policy: timeout_minutes=%s, termination_grace_seconds=%s.",
        timeout_minutes,
        DEFAULT_TERMINATION_GRACE_SECONDS,
    )
    overrides = {
        "container_image": TASK_IMAGE,
        "requests": user_resources,
        "limits": user_resources,
        "pod_template": termination_grace_pod_template(),
    }
    # ==================== MATTER TERMINATION RECOVERY: DYNAMIC OVERRIDES END ======================

    return builder_bulk(
        shortcut=shortcut,
        binary=binary,
        mp_id=mp_id,
        spacegroup=spacegroup,
        manual_frac=manual_frac,
        input_file=input_file,
        supercell=supercell,
        postprocess=postprocess,
        out_config=out_config,
        # ==================== MATTER TERMINATION RECOVERY: TIMEOUT FORWARDING START ====================
        timeout_minutes=timeout_minutes,
        checkpointing=checkpointing,
        checkpoint_interval_minutes=checkpoint_interval_minutes,
        # ==================== MATTER TERMINATION RECOVERY: TIMEOUT FORWARDING END ======================
    ).with_overrides(**overrides)


# ═════════════════════════════════════════════════════════════════════════════
# Local CLI tests
# ═════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Bulk Structure Builder CLI")
    parser.add_argument("--mode", required=True,
        choices=["shortcut", "mp", "binary", "spacegroup", "frac", "file"])
    parser.add_argument("--element", default="Cu")
    parser.add_argument("--crystal", default="fcc")
    parser.add_argument("--alat", type=float, default=None)
    parser.add_argument("--alat-c", type=float, default=None)
    parser.add_argument("--a", type=float, default=None)
    parser.add_argument("--c", type=float, default=None)
    parser.add_argument("--mp-id", default="mp-30")
    parser.add_argument("--prototype", default="NaCl")
    parser.add_argument("--elements", default="Na,Cl")
    parser.add_argument("--spacegroup", default="225")
    parser.add_argument("--symbols", default="Cu")
    parser.add_argument("--lattice-params", default="3.59")
    parser.add_argument("--basis", default=None)
    parser.add_argument("--scaled-positions", default="0,0,0")
    parser.add_argument("--cell", default="3.59,0,0,0,3.59,0,0,0,3.59")
    parser.add_argument("--pbc", default="T,T,T")
    parser.add_argument("--input-file", default=None)
    parser.add_argument("--supercell", default=None)
    parser.add_argument("--supercell-matrix", default=None)
    parser.add_argument("--no-standardise", action="store_true")
    parser.add_argument("--primitive", action="store_true")
    parser.add_argument("--no-sort", action="store_true")
    parser.add_argument("--no-wrap", action="store_true")
    parser.add_argument("--symprec", type=float, default=1e-4)
    parser.add_argument("--prefix", default="output")
    parser.add_argument("--formats", default="extxyz,vasp,cif")
    args = parser.parse_args()

    SC  = SupercellOptions(supercell=args.supercell, supercell_matrix=args.supercell_matrix)
    PP  = PostProcessOptions(primitive=args.primitive, standardise=not args.no_standardise,
                             sort_atoms=not args.no_sort, wrap=not args.no_wrap,
                             symprec=args.symprec)
    OUT = BulkOutputConfig(output_prefix=args.prefix, output_formats=args.formats)
    kw  = dict(supercell=SC, postprocess=PP, out_config=OUT)

    m = args.mode
    if m == "shortcut":
        kw["shortcut"] = ShortcutParams(element=args.element, crystal=args.crystal,
                                        alat=args.alat, alat_c=args.alat_c)
    elif m == "mp":
        kw["mp_id"] = MPIDParams(mp_id=args.mp_id)
    elif m == "binary":
        kw["binary"] = BinaryParams(prototype_name=args.prototype, elements=args.elements,
                                    a=args.a,
                                    c=args.c)
    elif m == "spacegroup":
        kw["spacegroup"] = SpacegroupParams(spacegroup=args.spacegroup, symbols=args.symbols,
                                            lattice_params=args.lattice_params, basis=args.basis)
    elif m == "frac":
        kw["manual_frac"] = ManualFracParams(symbols=args.symbols, scaled_positions=args.scaled_positions,
                                             cell=args.cell, pbc=args.pbc)
    elif m == "file":
        if not args.input_file: parser.error("--input-file required")
        kw["input_file"] = FlyteFile(args.input_file)

    print(f"\n{'='*60}\n  Mode: {m.upper()}\n{'='*60}")
    r = builder_bulk(**kw)
    print(f"\n  OK  {r.formula}  |  {r.num_atoms} atoms  |  SG: {r.spacegroup_info}")
    print(f"      a,b,c : {r.cell_lengths}")
    print(f"      α,β,γ : {r.cell_angles}\n")
