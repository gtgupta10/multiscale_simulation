"""Surface slab builder: cleave surface slabs from bulk crystals with pymatgen.

One of five bulk sources is used, in this precedence order when several are
supplied: ``shortcut_params`` (element + crystal type), ``binary_params``
(prototype table), ``miller_params`` with ``input_file`` (uploaded bulk),
``mp_params`` (Materials Project) or ``cod_params`` (Crystallography Open
Database). The bulk is cleaved along the requested Miller index with
pymatgen's SlabGenerator (with fallback strategies), vacuum is added, an
optional in-plane supercell is applied, and every termination is written as
CIF plus the requested formats.

Production lifecycle: inputs are validated with structured user errors,
CPU/memory/GPU/ephemeral-storage requests are routed through the dynamic
wrapper, and the worker uses the shared 20-minute termination grace. This is a
fast, pure-Python builder with one atomic result, so it has no partial-result
recovery: a manual or backend abort stops the run and publishes nothing.

# For Local Testing with Docker (run from this task's folder)
docker run -it --rm \
  -v $(pwd):/workspace \
  -v "$(git rev-parse --show-toplevel)/common/utils":/utils \
  -w /workspace \
  guptag13/slab:v5 \
  /bin/bash -c 'export PYTHONPATH=$PYTHONPATH:/; exec /bin/bash'

# Then inside the container:
python matterv1_builder_surface.py --mode shortcut --element Cu --miller "1 1 1"

# For Registration (from the repository root; packs the task with common/utils)
common/dev/register.sh tasks/builder/surface_slab_builder/matterv1_builder_surface.py
"""

from __future__ import annotations
from typing import NamedTuple, Optional, Dict
from dataclasses import dataclass
import os, gzip, base64, json, math, re, urllib.error, urllib.request, tempfile
from flytekit import task, dynamic, Resources
from flytekit.types.file import FlyteFile

# MATTER ERROR HANDLING: single shared error helper, no custom exception class.
from utils.task_errors import raise_user_error
from utils.task_logging import get_task_logger
from utils.resources import build_user_resources
# ==================== MATTER TERMINATION RECOVERY: IMPORTS START ====================
# No RecoverySession: a fast pure-Python builder with one atomic result
# publishes no partial results. Only the shared pod grace is applied.
from utils.recovery import DEFAULT_TERMINATION_GRACE_SECONDS, termination_grace_pod_template
# ==================== MATTER TERMINATION RECOVERY: IMPORTS END ======================

logger = get_task_logger(__name__)

# ── Materials Project API key (injected into the task environment at registration)
MP_API_KEY = os.environ.get("MP_API_KEY")

TASK_IMAGE = "REGISTRY/matter-flyte-tasks/slab_cpu:v1"

# Formats _write_one_slab can write; anything else in output_formats is skipped.
_SUPPORTED_FORMATS = ("extxyz", "xyz", "vasp", "cif")
_MAX_PREFIX_LENGTH = 64
_MP_ID_PATTERN = re.compile(r"(mp|mvc)-\d+", re.IGNORECASE)

# ── Single-element lattice param table (a, c) in Angstrom ────────────────────
KNOWN_ALAT = {
    "Pd": (3.859, None), "Pt": (3.924, None), "Au": (4.078, None),
    "Ag": (4.086, None), "Cu": (3.615, None), "Ni": (3.524, None),
    "Al": (4.046, None), "Fe": (2.856, None), "W":  (3.165, None),
    "Mo": (3.147, None), "Rh": (3.803, None), "Ir": (3.840, None),
    "Ti": (2.951, 4.684), "Zr": (3.232, 5.148), "Mg": (3.209, 5.211),
    "Co": (2.507, 4.069), "Zn": (2.665, 4.947), "Ru": (2.706, 4.282),
    "Os": (2.734, 4.319), "Re": (2.761, 4.456), "Hf": (3.196, 5.051),
}

# ── Binary/multi-element prototype table ─────────────────────────────────────
KNOWN_BINARY = {
    "rocksalt":   {"sg":225, "n_species":2, "coords":[[0,0,0],[0.5,0.5,0.5]],                "a":4.210, "c":None},
    "NaCl":       {"sg":225, "n_species":2, "coords":[[0,0,0],[0.5,0.5,0.5]],                "a":5.640, "c":None},
    "MgO":        {"sg":225, "n_species":2, "coords":[[0,0,0],[0.5,0.5,0.5]],                "a":4.211, "c":None},
    "NiO":        {"sg":225, "n_species":2, "coords":[[0,0,0],[0.5,0.5,0.5]],                "a":4.177, "c":None},
    "FeO":        {"sg":225, "n_species":2, "coords":[[0,0,0],[0.5,0.5,0.5]],                "a":4.302, "c":None},
    "TiN":        {"sg":225, "n_species":2, "coords":[[0,0,0],[0.5,0.5,0.5]],                "a":4.240, "c":None},
    "ZrN":        {"sg":225, "n_species":2, "coords":[[0,0,0],[0.5,0.5,0.5]],                "a":4.585, "c":None},
    "zincblende": {"sg":216, "n_species":2, "coords":[[0,0,0],[0.25,0.25,0.25]],             "a":5.420, "c":None},
    "GaAs":       {"sg":216, "n_species":2, "coords":[[0,0,0],[0.25,0.25,0.25]],             "a":5.653, "c":None},
    "ZnS":        {"sg":216, "n_species":2, "coords":[[0,0,0],[0.25,0.25,0.25]],             "a":5.420, "c":None},
    "InP":        {"sg":216, "n_species":2, "coords":[[0,0,0],[0.25,0.25,0.25]],             "a":5.869, "c":None},
    "CsCl":       {"sg":221, "n_species":2, "coords":[[0,0,0],[0.5,0.5,0.5]],                "a":4.123, "c":None},
    "B2":         {"sg":221, "n_species":2, "coords":[[0,0,0],[0.5,0.5,0.5]],                "a":3.000, "c":None},
    "fluorite":   {"sg":225, "n_species":2, "coords":[[0,0,0],[0.25,0.25,0.25]],             "a":5.462, "c":None},
    "CaF2":       {"sg":225, "n_species":2, "coords":[[0,0,0],[0.25,0.25,0.25]],             "a":5.462, "c":None},
    "CeO2":       {"sg":225, "n_species":2, "coords":[[0,0,0],[0.25,0.25,0.25]],             "a":5.411, "c":None},
    "ZrO2":       {"sg":225, "n_species":2, "coords":[[0,0,0],[0.25,0.25,0.25]],             "a":5.070, "c":None},
    "rutile":     {"sg":136, "n_species":2, "coords":[[0,0,0],[0.305,0.305,0]],              "a":4.594, "c":2.959},
    "TiO2":       {"sg":136, "n_species":2, "coords":[[0,0,0],[0.305,0.305,0]],              "a":4.594, "c":2.959},
    "SnO2":       {"sg":136, "n_species":2, "coords":[[0,0,0],[0.307,0.307,0]],              "a":4.737, "c":3.186},
    "RuO2":       {"sg":136, "n_species":2, "coords":[[0,0,0],[0.306,0.306,0]],              "a":4.491, "c":3.107},
    "IrO2":       {"sg":136, "n_species":2, "coords":[[0,0,0],[0.305,0.305,0]],              "a":4.498, "c":3.154},
    "wurtzite":   {"sg":186, "n_species":2, "coords":[[1/3,2/3,0.0],[1/3,2/3,0.375]],       "a":3.250, "c":5.207},
    "ZnO":        {"sg":186, "n_species":2, "coords":[[1/3,2/3,0.0],[1/3,2/3,0.375]],       "a":3.250, "c":5.207},
    "GaN":        {"sg":186, "n_species":2, "coords":[[1/3,2/3,0.0],[1/3,2/3,0.375]],       "a":3.189, "c":5.185},
    "AlN":        {"sg":186, "n_species":2, "coords":[[1/3,2/3,0.0],[1/3,2/3,0.375]],       "a":3.111, "c":4.978},
    "InN":        {"sg":186, "n_species":2, "coords":[[1/3,2/3,0.0],[1/3,2/3,0.375]],       "a":3.545, "c":5.703},
    "corundum":   {"sg":167, "n_species":2, "coords":[[0,0,0.352],[0.306,0,0.25]],           "a":4.758, "c":12.991},
    "Al2O3":      {"sg":167, "n_species":2, "coords":[[0,0,0.352],[0.306,0,0.25]],           "a":4.758, "c":12.991},
    "Fe2O3":      {"sg":167, "n_species":2, "coords":[[0,0,0.355],[0.306,0,0.25]],           "a":5.034, "c":13.752},
    "Cr2O3":      {"sg":167, "n_species":2, "coords":[[0,0,0.348],[0.306,0,0.25]],           "a":4.958, "c":13.584},
    "perovskite": {"sg":221, "n_species":3, "coords":[[0,0,0],[0.5,0.5,0.5],[0.5,0.5,0.0]], "a":3.905, "c":None},
    "SrTiO3":     {"sg":221, "n_species":3, "coords":[[0,0,0],[0.5,0.5,0.5],[0.5,0.5,0.0]], "a":3.905, "c":None},
    "BaTiO3":     {"sg":221, "n_species":3, "coords":[[0,0,0],[0.5,0.5,0.5],[0.5,0.5,0.0]], "a":4.006, "c":None},
    "L12":        {"sg":221, "n_species":2, "coords":[[0.5,0.5,0.0],[0,0,0]],                "a":3.572, "c":None},
    "Ni3Al":      {"sg":221, "n_species":2, "coords":[[0.5,0.5,0.0],[0,0,0]],                "a":3.572, "c":None},
    "Pt3Al":      {"sg":221, "n_species":2, "coords":[[0.5,0.5,0.0],[0,0,0]],                "a":3.876, "c":None},
    "L10":        {"sg":123, "n_species":2, "coords":[[0,0,0],[0.5,0.5,0.5]],                "a":3.850, "c":3.713},
    "FePt":       {"sg":123, "n_species":2, "coords":[[0,0,0],[0.5,0.5,0.5]],                "a":3.850, "c":3.713},
    "CoPt":       {"sg":123, "n_species":2, "coords":[[0,0,0],[0.5,0.5,0.5]],                "a":3.810, "c":3.690},
    "NiAs":       {"sg":194, "n_species":2, "coords":[[0,0,0],[1/3,2/3,0.25]],               "a":3.619, "c":5.034},
}


# ═════════════════════════════════════════════════════════════════════════════
# Input Dataclasses
# ═════════════════════════════════════════════════════════════════════════════

@dataclass
class ShortcutSlabParams:
    """One-liner slab generation: element + crystal structure + Miller index."""
    element:          str            = "Cu"
    crystal:          str            = "fcc"
    miller:           str            = "1 1 1"
    alat:             Optional[float]= None
    alat_c:           Optional[float]= None
    min_slab_size:    float          = 8.0
    vacuum:           float          = 15.0
    center_slab:      bool           = True
    in_unit_planes:   bool           = False
    symmetrize:       bool           = True
    all_terminations: bool           = True
    shift:            Optional[float]= None
    max_normal_search:int            = 2
    primitive:        bool           = True
    reorient_lattice: bool           = True


@dataclass
class BinarySlabParams:
    """One-liner slab for binary/ternary compounds using KNOWN_BINARY table."""
    prototype:        str            = "TiO2"
    elements:         str            = "Ti,O"
    miller:           str            = "1 0 1"
    a:                Optional[float]= None
    c:                Optional[float]= None
    min_slab_size:    float          = 10.0
    vacuum:           float          = 15.0
    center_slab:      bool           = True
    in_unit_planes:   bool           = False
    symmetrize:       bool           = True
    all_terminations: bool           = True
    shift:            Optional[float]= None
    max_normal_search:int            = 2
    primitive:        bool           = True
    reorient_lattice: bool           = True


@dataclass
class MillerParams:
    """Cleave a slab from any structure file using Miller indices."""
    miller:           str            = "1 1 1"
    min_slab_size:    float          = 8.0
    vacuum:           float          = 15.0
    center_slab:      bool           = True
    in_unit_planes:   bool           = False
    symmetrize:       bool           = True
    all_terminations: bool           = True
    shift:            Optional[float]= None
    tol:              float          = 0.1
    max_normal_search:int            = 2
    primitive:        bool           = True
    reorient_lattice: bool           = True


@dataclass
class MPSlabParams:
    """Fetch bulk from Materials Project, then cleave with Miller indices."""
    mp_id:            Optional[str]  = None
    formula:          Optional[str]  = None
    is_stable:        bool           = False
    max_e_hull:       float          = 0.1
    conventional_cell:bool           = True
    miller:           str            = "1 0 0"
    min_slab_size:    float          = 8.0
    vacuum:           float          = 15.0
    center_slab:      bool           = True
    in_unit_planes:   bool           = False
    symmetrize:       bool           = True
    all_terminations: bool           = True
    shift:            Optional[float]= None
    max_normal_search:int            = 2
    primitive:        bool           = True
    reorient_lattice: bool           = True


@dataclass
class CODSlabParams:
    """Fetch bulk from COD, then cleave with Miller indices."""
    cod_id:           int            = 1010942
    miller:           str            = "1 0 0"
    min_slab_size:    float          = 8.0
    vacuum:           float          = 15.0
    center_slab:      bool           = True
    in_unit_planes:   bool           = False
    symmetrize:       bool           = True
    all_terminations: bool           = True
    shift:            Optional[float]= None
    max_normal_search:int            = 2
    primitive:        bool           = True
    reorient_lattice: bool           = True


@dataclass
class SupercellOptions:
    """In-plane supercell expansion applied after slab generation."""
    nx:               int            = 1
    ny:               int            = 1
    supercell_matrix: Optional[str]  = None


@dataclass
class SlabOutputConfig:
    """Output format and prefix settings."""
    output_prefix:         str  = "slab"
    output_formats:        str  = "extxyz,vasp,cif"
    write_all_terminations:bool = True


# ═════════════════════════════════════════════════════════════════════════════
# Output NamedTuple
# ═════════════════════════════════════════════════════════════════════════════

class SlabOutput(NamedTuple):
    primary_slab_file:     FlyteFile             # CIF of first termination (matterviz preview)
    additional_files:      Dict[str, FlyteFile]  # every other format / every other termination
    termination_metadata:  FlyteFile             # JSON file: per-termination metadata list
    formula:               str
    num_atoms:             int
    n_terminations:        int
    miller:                str
    slab_thickness:        float
    surface_area:          float
    spacegroup_info:       str
    encoded_xyz:           Dict[str, str]
    job_metadata:          Dict            # renamed from 'metadata' (Flyte reserved keyword)


# ═════════════════════════════════════════════════════════════════════════════
# Parse helpers
# ═════════════════════════════════════════════════════════════════════════════

def _parse_miller(miller_str: str) -> tuple:
    parts = miller_str.replace(",", " ").split()
    if len(parts) == 4:
        h, k, i, l = (int(x) for x in parts)
        if i != -(h + k):
            logger.warning("Miller-Bravais i=%s != -(h+k)=%s, using (h,k,l)=(%s,%s,%s)", i, -(h + k), h, k, l)
        return (h, k, l)
    elif len(parts) == 3:
        return tuple(int(x) for x in parts)
    raise ValueError(f"Miller indices must be 3 or 4 integers, got: '{miller_str}'")


def _is_hexagonal_spacegroup(sg_number: int) -> bool:
    return any(start <= sg_number <= end for start, end in [(143, 167), (168, 194)])


# ═════════════════════════════════════════════════════════════════════════════
# Core: SlabGenerator with fallback strategies
# ═════════════════════════════════════════════════════════════════════════════

def _run_slabgenerator_with_fallback(structure, miller, min_slab_size, vacuum, center_slab,
                                     in_unit_planes, symmetrize, all_terminations, shift_override,
                                     max_normal_search, primitive, reorient_lattice):
    from pymatgen.core.surface import SlabGenerator

    strategies = [
        {"name": "Original parameters",        "symmetrize": symmetrize,  "max_normal_search": max_normal_search, "min_slab_size": min_slab_size,        "in_unit_planes": in_unit_planes},
        {"name": "Increased max_normal_search", "symmetrize": symmetrize,  "max_normal_search": max(5, max_normal_search + 2), "min_slab_size": min_slab_size, "in_unit_planes": in_unit_planes},
        {"name": "Larger min_slab_size",        "symmetrize": symmetrize,  "max_normal_search": max_normal_search, "min_slab_size": min_slab_size * 1.5,   "in_unit_planes": in_unit_planes},
        {"name": "Symmetrize=False",            "symmetrize": False,       "max_normal_search": max_normal_search, "min_slab_size": min_slab_size,        "in_unit_planes": in_unit_planes},
        {"name": "Unit planes mode",            "symmetrize": symmetrize,  "max_normal_search": max_normal_search, "min_slab_size": max(3, int(min_slab_size / structure.lattice.c * 2)), "in_unit_planes": True},
    ]

    sg = structure.get_space_group_info()[1]
    if _is_hexagonal_spacegroup(sg) and miller == (0, 0, 1):
        logger.info("Detected hexagonal structure (SG %s) with (0,0,1) orientation", sg)
        strategies.insert(1, {"name": "Hexagonal (0,0,1) special", "symmetrize": False,
                              "max_normal_search": 10, "min_slab_size": max(15.0, min_slab_size * 2),
                              "in_unit_planes": False})

    for i, strategy in enumerate(strategies):
        try:
            logger.info("Slab strategy %s: %s", i + 1, strategy["name"])
            sg_gen = SlabGenerator(
                initial_structure=structure, miller_index=miller,
                min_slab_size=strategy["min_slab_size"], min_vacuum_size=vacuum,
                center_slab=center_slab, in_unit_planes=strategy["in_unit_planes"],
                max_normal_search=strategy["max_normal_search"],
                primitive=primitive, reorient_lattice=reorient_lattice,
            )
            if shift_override is not None:
                slab  = sg_gen.get_slab(shift=shift_override, tol=0.1)
                slabs = [slab] if slab is not None else []
            elif all_terminations:
                slabs = sg_gen.get_slabs(symmetrize=strategy["symmetrize"])
            else:
                slabs = sg_gen.get_slabs(symmetrize=strategy["symmetrize"])[:1]

            if slabs:
                logger.info("Generated %s slab(s)", len(slabs))
                return slabs
            logger.info("No slabs generated by this strategy")
        except Exception as e:
            # MATTER ERROR HANDLING: a failed strategy is expected here; the
            # loop falls through to the next one. Only the type is logged so
            # library messages with internal paths never reach the user.
            logger.info("Strategy failed (%s)", type(e).__name__)
            continue

    # MATTER ERROR HANDLING: every strategy failing is a user-correctable
    # choice of Miller index or slab settings, not an internal failure.
    raise_user_error(
        logger, "SLAB_GENERATION_FAILED",
        "No slab could be generated for this Miller index with any fallback strategy. "
        "Try a different Miller index, a larger min_slab_size, symmetrize false, or shift 0.0.",
    )


# ═════════════════════════════════════════════════════════════════════════════
# ASE / pymatgen converters
# ═════════════════════════════════════════════════════════════════════════════

def _ase_to_pmg(atoms):
    from pymatgen.io.ase import AseAtomsAdaptor
    return AseAtomsAdaptor.get_structure(atoms)


def _pmg_to_ase(structure):
    from pymatgen.io.ase import AseAtomsAdaptor
    return AseAtomsAdaptor.get_atoms(structure)


def _pmg_from_file(path: str):
    from pymatgen.core import Structure
    return Structure.from_file(path)


# ═════════════════════════════════════════════════════════════════════════════
# Mode builders
# ═════════════════════════════════════════════════════════════════════════════

def _build_shortcut_slab(params: ShortcutSlabParams) -> tuple:
    from ase.build import bulk as ase_bulk
    known_a, known_c = KNOWN_ALAT.get(params.element, (None, None))
    a = params.alat or known_a
    c = params.alat_c or known_c
    if not a:
        raise_user_error(
            logger, "MISSING_LATTICE_PARAMETER",
            "This element has no built-in lattice parameter. Provide alat for the shortcut structure.",
        )
    if params.crystal == "hcp" and not c:
        raise_user_error(
            logger, "MISSING_LATTICE_PARAMETER",
            "An hcp shortcut structure needs alat_c for this element.",
        )
    kw = {"crystalstructure": params.crystal, "a": a}
    if params.crystal == "hcp":
        kw["covera"] = c / a
    try:
        atoms = ase_bulk(params.element, **kw)
    except (ValueError, KeyError, TypeError):
        # MATTER ERROR HANDLING: ASE rejects an unknown element symbol or a
        # crystal type that needs more lattice parameters than a and c.
        raise_user_error(
            logger, "INVALID_SHORTCUT_STRUCTURE",
            "The shortcut bulk could not be built. Check the element symbol and use a crystal "
            "type such as fcc, bcc, hcp, sc or diamond.",
        )
    structure = _ase_to_pmg(atoms)
    miller    = _parse_miller(params.miller)
    slabs     = _run_slabgenerator_with_fallback(
        structure, miller, params.min_slab_size, params.vacuum, params.center_slab,
        params.in_unit_planes, params.symmetrize, params.all_terminations,
        params.shift, params.max_normal_search, params.primitive, params.reorient_lattice)
    return slabs, miller


def _is_real_species(symbol: str) -> bool:
    """True for an element or oxidation-state species pymatgen knows (not a dummy)."""
    from pymatgen.core.periodic_table import DummySpecies, get_el_sp
    try:
        return not isinstance(get_el_sp(symbol), DummySpecies)
    except ValueError:
        return False


def _check_prototype_elements(elems: list, n_sites: int) -> None:
    if len(elems) != n_sites:
        raise_user_error(
            logger, "INVALID_PROTOTYPE_ELEMENTS",
            f"This prototype has {n_sites} Wyckoff sites, so elements must list exactly "
            f"{n_sites} comma-separated element symbols.",
        )
    if not all(_is_real_species(e) for e in elems):
        # pymatgen would silently turn an unknown symbol into a dummy species.
        raise_user_error(
            logger, "INVALID_PROTOTYPE_ELEMENTS",
            "The prototype bulk could not be built. Check that elements lists valid element symbols.",
        )


def _build_binary_slab(params: BinarySlabParams) -> tuple:
    from pymatgen.core import Structure, Lattice
    proto_key = params.prototype.strip()
    if proto_key not in KNOWN_BINARY:
        raise_user_error(
            logger, "UNKNOWN_PROTOTYPE",
            "Unknown prototype. Available prototypes: " + ", ".join(sorted(KNOWN_BINARY)) + ".",
        )
    proto   = KNOWN_BINARY[proto_key]
    sg      = proto["sg"]
    coords  = proto["coords"]
    n_sites = proto["n_species"]
    a_val   = params.a or proto["a"]
    c_val   = params.c or proto["c"]
    elems   = [e.strip() for e in params.elements.replace(".", ",").split(",") if e.strip()]
    _check_prototype_elements(elems, n_sites)
    if sg in (225, 216, 221, 123):
        lattice = Lattice.tetragonal(a_val, c_val) if c_val and abs(c_val - a_val) > 0.01 else Lattice.cubic(a_val)
    elif sg in (186, 194, 167):
        if not c_val:
            raise ValueError(f"Prototype '{proto_key}' (SG {sg}) requires c.")
        lattice = Lattice.hexagonal(a_val, c_val)
    elif sg == 136:
        if not c_val:
            raise ValueError(f"Prototype '{proto_key}' (SG {sg}) requires c.")
        lattice = Lattice.tetragonal(a_val, c_val)
    else:
        lattice = Lattice.cubic(a_val)
    try:
        structure = Structure.from_spacegroup(sg=sg, lattice=lattice, species=elems, coords=coords)
    except (ValueError, KeyError, TypeError):
        # MATTER ERROR HANDLING: pymatgen rejects an unknown element symbol.
        raise_user_error(
            logger, "INVALID_PROTOTYPE_ELEMENTS",
            "The prototype bulk could not be built. Check that elements lists valid element symbols.",
        )
    miller    = _parse_miller(params.miller)
    slabs     = _run_slabgenerator_with_fallback(
        structure, miller, params.min_slab_size, params.vacuum, params.center_slab,
        params.in_unit_planes, params.symmetrize, params.all_terminations,
        params.shift, params.max_normal_search, params.primitive, params.reorient_lattice)
    return slabs, miller


def _read_input_structure(input_path: str):
    import pymatgen.core  # noqa: F401  (an import failure stays an internal error)
    try:
        return _pmg_from_file(input_path)
    except Exception:
        # MATTER ERROR HANDLING: pymatgen raises many exception types for an
        # unreadable, empty or unsupported structure file; the broad catch is
        # scoped to parsing the user's own upload only.
        raise_user_error(
            logger, "INVALID_INPUT_FILE",
            "The input structure file could not be read. Upload a CIF, POSCAR or another "
            "structure format pymatgen can read.",
        )


def _build_miller_slabs(input_path: str, params: MillerParams) -> tuple:
    structure = _read_input_structure(input_path)
    miller    = _parse_miller(params.miller)
    slabs     = _run_slabgenerator_with_fallback(
        structure, miller, params.min_slab_size, params.vacuum, params.center_slab,
        params.in_unit_planes, params.symmetrize, params.all_terminations,
        params.shift, params.max_normal_search, params.primitive, params.reorient_lattice)
    return slabs, miller


def _patch_typing_for_mp_api():
    """Backport typing.NotRequired/Required for Python <3.11 so emmet-core imports cleanly."""
    import typing
    import sys
    if sys.version_info < (3, 11) and not hasattr(typing, "NotRequired"):
        try:
            from typing_extensions import NotRequired, Required
            typing.NotRequired = NotRequired
            typing.Required = Required
        except ImportError:
            pass


def _fetch_mp_structure(mp_id: str, conventional_cell: bool):
    _patch_typing_for_mp_api()
    from mp_api.client import MPRester
    with MPRester(MP_API_KEY) as mpr:
        return mpr.get_structure_by_material_id(mp_id, conventional_unit_cell=conventional_cell)


def _fetch_mp_search_structure(formula, is_stable, max_e_hull, conventional_cell):
    _patch_typing_for_mp_api()
    from mp_api.client import MPRester
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    query_kwargs = dict(formula=formula, energy_above_hull=(0, max_e_hull),
                        fields=["material_id", "energy_above_hull", "is_stable", "structure"])
    if is_stable:
        query_kwargs["is_stable"] = True
    with MPRester(MP_API_KEY) as mpr:
        try:
            results = mpr.materials.summary.search(**query_kwargs)
        except TypeError:
            query_kwargs["chemsys_formula"] = query_kwargs.pop("formula")
            results = mpr.materials.summary.search(**query_kwargs)
    if not results:
        raise_user_error(
            logger, "MP_NO_MATCHING_ENTRY",
            "No Materials Project entry matches this formula within max_e_hull. "
            "Check the formula or raise max_e_hull.",
        )
    best = sorted(results, key=lambda r: r.energy_above_hull)[0]
    structure = best.structure
    if conventional_cell:
        structure = SpacegroupAnalyzer(structure).get_conventional_standard_structure()
    return structure


def _build_mp_slabs(params: MPSlabParams) -> tuple:
    if params.mp_id:
        structure = _fetch_mp_structure(params.mp_id, params.conventional_cell)
    elif params.formula:
        structure = _fetch_mp_search_structure(params.formula, params.is_stable,
                                               params.max_e_hull, params.conventional_cell)
    else:
        raise_user_error(
            logger, "MISSING_MP_QUERY",
            "Materials Project mode needs either mp_id or formula.",
        )
    miller = _parse_miller(params.miller)
    slabs  = _run_slabgenerator_with_fallback(
        structure, miller, params.min_slab_size, params.vacuum, params.center_slab,
        params.in_unit_planes, params.symmetrize, params.all_terminations,
        params.shift, params.max_normal_search, params.primitive, params.reorient_lattice)
    return slabs, miller


def _build_cod_slabs(params: CODSlabParams) -> tuple:
    import warnings
    from ase.io import read
    url = f"https://www.crystallography.net/cod/{params.cod_id}.cif"
    # The downloaded CIF is only read here, so a temporary directory removes it
    # afterwards (the legacy NamedTemporaryFile(delete=False) leaked it).
    with tempfile.TemporaryDirectory(prefix="cod-") as tmp_dir:
        cif_path = os.path.join(tmp_dir, f"{params.cod_id}.cif")
        try:
            urllib.request.urlretrieve(url, cif_path)
        except urllib.error.HTTPError as exc:
            # MATTER ERROR HANDLING: COD answers 404 for an unknown entry. Other
            # network failures stay internal errors.
            if exc.code != 404:
                raise
            raise_user_error(
                logger, "COD_ENTRY_NOT_FOUND",
                "No Crystallography Open Database entry exists for this cod_id.",
            )
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="crystal system.*is not interpreted", category=UserWarning)
                atoms = read(cif_path)
        except Exception:
            # MATTER ERROR HANDLING: scoped to parsing the downloaded CIF only.
            raise_user_error(
                logger, "COD_ENTRY_UNREADABLE",
                "The Crystallography Open Database entry could not be read as a crystal structure.",
            )
    structure = _ase_to_pmg(atoms)
    miller    = _parse_miller(params.miller)
    slabs     = _run_slabgenerator_with_fallback(
        structure, miller, params.min_slab_size, params.vacuum, params.center_slab,
        params.in_unit_planes, params.symmetrize, params.all_terminations,
        params.shift, params.max_normal_search, params.primitive, params.reorient_lattice)
    return slabs, miller


# ═════════════════════════════════════════════════════════════════════════════
# Supercell + output helpers
# ═════════════════════════════════════════════════════════════════════════════

def _apply_supercell(atoms, opts: SupercellOptions):
    import numpy as np
    from ase.build import make_supercell
    if opts.supercell_matrix:
        mat = [int(x.strip()) for x in opts.supercell_matrix.split(",")]
        if len(mat) != 9:
            raise ValueError("supercell_matrix must have exactly 9 integers")  # pre-validated
        M = np.array(mat, dtype=int).reshape(3, 3)
        M[2, 0] = M[2, 1] = M[0, 2] = M[1, 2] = 0
        M[2, 2] = 1
        atoms = make_supercell(atoms, M)
        return atoms, (int(M[0, 0]), int(M[1, 1]), 1)
    nx = max(1, int(opts.nx))
    ny = max(1, int(opts.ny))
    atoms = atoms.repeat([nx, ny, 1])
    return atoms, (nx, ny, 1)


def _spacegroup_info(atoms, symprec: float = 0.1) -> str:
    try:
        import spglib
        cell_data = (atoms.get_cell().T, atoms.get_scaled_positions(), atoms.get_atomic_numbers())
        ds = spglib.get_symmetry_dataset(cell_data, symprec=symprec)
        return f"{ds['international']},{ds['number']}"
    except Exception:
        return "unknown"


def _write_one_slab(atoms, prefix, term_idx, miller_label, miller, vacuum, mode, formats, extra_meta, supercell_used=(1,1,1)):
    import numpy as np
    from ase.io import write
    label        = f"{prefix}_{miller_label}_t{term_idx}"
    cell         = atoms.get_cell()
    formula      = atoms.get_chemical_formula()
    n_sites      = len(atoms)
    z_coords     = atoms.get_positions()[:, 2]
    thickness    = float(max(z_coords) - min(z_coords))
    a_vec, b_vec = cell[0], cell[1]
    surface_area = float(np.linalg.norm(np.cross(a_vec, b_vec)))
    sg_info      = _spacegroup_info(atoms)

    if "cif" not in formats:
        formats = list(formats) + ["cif"]   # CIF always produced for matterviz preview

    format_map = {"extxyz": (f"{label}.extxyz", "extxyz"), "xyz": (f"{label}.xyz", "xyz"),
                  "vasp":   (f"{label}_POSCAR",  "vasp"),  "cif": (f"{label}.cif", "cif")}
    written_files = {}
    encoded_xyz   = {}
    for fmt in formats:
        if fmt not in format_map:
            continue
        fname, ase_fmt = format_map[fmt]
        write(fname, atoms, format=ase_fmt)
        written_files[fmt] = fname
        if fmt in ("extxyz", "xyz"):
            with open(fname, "rb") as fh:
                encoded_xyz[fmt] = base64.b64encode(gzip.compress(fh.read())).decode()

    meta = {
        "source_mode": mode, "formula": formula, "miller": list(miller) if miller else None,
        "termination_index": term_idx, "n_sites": n_sites, "supercell": list(supercell_used),
        "vacuum_requested": vacuum, "slab_thickness_A": round(thickness, 4),
        "surface_area_A2": round(surface_area, 4), "spacegroup": sg_info,
        "cell": cell.tolist(), "files": written_files, **extra_meta,
    }
    logger.info("Termination %2d | %20s | %4d atoms | thickness=%.2f A", term_idx, formula, n_sites, thickness)
    return {"metadata": meta, "encoded_xyz": encoded_xyz, "files": written_files, "label": label}


def _finalise_slabs(slab_list, miller, mode, vacuum, supercell_opts, out_config):
    from ase.build import add_vacuum
    miller_label  = f"m{''.join(str(h) for h in miller)}"
    prefix        = out_config.output_prefix
    formats       = [f.strip() for f in out_config.output_formats.split(",")]
    all_metadata  = []
    all_results   = []
    primary_meta  = {}
    primary_enc   = {}

    logger.info("Mode: %s | Miller: %s | Terminations: %s", mode.upper(), miller, len(slab_list))

    for idx, slab_obj in enumerate(slab_list):
        if hasattr(slab_obj, "get_cell"):
            atoms = slab_obj
            extra = {}
        else:
            atoms = _pmg_to_ase(slab_obj)
            extra = {
                "pmg_shift": float(slab_obj.shift) if hasattr(slab_obj, "shift") else None,
                "pmg_scale_factor": (slab_obj.scale_factor.tolist()
                                     if hasattr(slab_obj, "scale_factor") and hasattr(slab_obj.scale_factor, "tolist")
                                     else None),
            }
        atoms.center(vacuum=0, axis=2)
        add_vacuum(atoms, vacuum)
        atoms, supercell_used = _apply_supercell(atoms, supercell_opts)

        write_this = (idx == 0) or out_config.write_all_terminations
        if write_this:
            result = _write_one_slab(atoms, prefix, idx, miller_label, miller, vacuum, mode,
                                     formats, extra, supercell_used)
            all_metadata.append(result["metadata"])
            all_results.append(result)
            if idx == 0:
                primary_meta = result["metadata"]
                primary_enc  = result["encoded_xyz"]

    if not all_results:
        raise ValueError("No slab terminations were written. Check write_all_terminations / slab generation.")

    primary = all_results[0]
    # Primary preview is always CIF (matterviz-friendly), like the bulk builder.
    primary_cif_path = primary["files"].get("cif") or list(primary["files"].values())[0]
    primary_key      = (primary["label"], "cif" if "cif" in primary["files"] else next(iter(primary["files"])))

    additional_files: Dict[str, FlyteFile] = {}
    for res in all_results:
        for fmt, fpath in res["files"].items():
            key = (res["label"], fmt)
            if key == primary_key:
                continue   # skip the file already shown as the primary preview
            additional_files[f"{res['label']}_{fmt}"] = FlyteFile(fpath)

    metadata_path = f"{prefix}_metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(all_metadata, f, indent=2)

    return SlabOutput(
        primary_slab_file=FlyteFile(primary_cif_path),
        additional_files=additional_files,
        termination_metadata=FlyteFile(metadata_path),
        formula=primary_meta.get("formula", ""),
        num_atoms=primary_meta.get("n_sites", 0),
        n_terminations=len(slab_list),
        miller=str(miller),
        slab_thickness=primary_meta.get("slab_thickness_A", 0.0),
        surface_area=primary_meta.get("surface_area_A2", 0.0),
        spacegroup_info=primary_meta.get("spacegroup", "unknown"),
        encoded_xyz=primary_enc,
        job_metadata=primary_meta,
    )


# ═════════════════════════════════════════════════════════════════════════════
# Input validation
# ═════════════════════════════════════════════════════════════════════════════

def _is_whole_number(value, minimum: Optional[int] = None) -> bool:
    if isinstance(value, bool) or not isinstance(value, int):
        return False
    return minimum is None or value >= minimum


def _is_finite_number(value, minimum: Optional[float] = None) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    if not math.isfinite(value):
        return False
    return minimum is None or value >= minimum


def _is_text(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _is_lattice_override(value) -> bool:
    """Empty, 0 (both fall back to the built-in table, as before) or a positive length."""
    return value is None or _is_finite_number(value, 0.0)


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


def _select_source(shortcut_params, binary_params, miller_params, mp_params, cod_params):
    """Return the bulk source the legacy precedence order picks."""
    supplied = [
        (mode, params) for mode, params in (
            ("shortcut", shortcut_params),
            ("binary", binary_params),
            ("miller_file", miller_params),
            ("mp_slab", mp_params),
            ("cod_slab", cod_params),
        )
        if params is not None
    ]
    if not supplied:
        raise_user_error(
            logger, "NO_INPUT_MODE",
            "Choose a bulk source: shortcut, binary prototype, uploaded file, "
            "Materials Project or COD settings.",
        )
    if len(supplied) > 1:
        logger.info("Several bulk sources were supplied; using '%s' by precedence.", supplied[0][0])
    return supplied[0]


def _miller_error(miller) -> Optional[str]:
    message = (
        "miller must be three integers (h k l) or four Miller-Bravais integers "
        "(h k i l), not all zero."
    )
    if not isinstance(miller, str):
        return message
    parts = miller.replace(",", " ").split()
    if len(parts) not in (3, 4):
        return message
    try:
        values = [int(part) for part in parts]
    except ValueError:
        return message
    hkl = values if len(values) == 3 else [values[0], values[1], values[3]]
    return None if any(hkl) else message


def _slab_settings_error(params) -> Optional[str]:
    if not _is_finite_number(params.min_slab_size) or params.min_slab_size <= 0:
        return "min_slab_size must be a positive number."
    if not _is_finite_number(params.vacuum, 0.0):
        return "vacuum must be a non-negative number of angstroms."
    if params.shift is not None and not _is_finite_number(params.shift):
        return "shift must be empty or a finite number."
    if not _is_whole_number(params.max_normal_search, 1):
        return "max_normal_search must be a whole number of at least 1."
    return None


def _shortcut_settings_error(params: ShortcutSlabParams) -> Optional[str]:
    if not _is_text(params.element) or not _is_text(params.crystal):
        return "Shortcut element and crystal must not be empty."
    if not (_is_lattice_override(params.alat) and _is_lattice_override(params.alat_c)):
        return "alat and alat_c must be empty or positive lengths in angstroms."
    return None


def _binary_settings_error(params: BinarySlabParams) -> Optional[str]:
    if not _is_text(params.prototype) or not _is_text(params.elements):
        return "Binary prototype and elements must not be empty."
    if not (_is_lattice_override(params.a) and _is_lattice_override(params.c)):
        return "a and c must be empty or positive lengths in angstroms."
    return None


def _mp_settings_error(params: MPSlabParams) -> Optional[str]:
    if not _is_finite_number(params.max_e_hull, 0.0):
        return "max_e_hull must be a non-negative number."
    return None


def _cod_settings_error(params: CODSlabParams) -> Optional[str]:
    if not _is_whole_number(params.cod_id, 1):
        return "cod_id must be a positive whole number."
    return None


_SOURCE_SETTINGS_CHECKS = {
    "shortcut": _shortcut_settings_error,
    "binary": _binary_settings_error,
    "mp_slab": _mp_settings_error,
    "cod_slab": _cod_settings_error,
}


def _source_settings_error(mode: str, params) -> Optional[str]:
    check = _SOURCE_SETTINGS_CHECKS.get(mode)
    return check(params) if check else None


def _validate_mp_query(params: MPSlabParams) -> None:
    # Legacy precedence: a non-empty mp_id wins, otherwise formula is searched.
    if params.mp_id:
        if not isinstance(params.mp_id, str) or not _MP_ID_PATTERN.fullmatch(params.mp_id):
            raise_user_error(
                logger, "INVALID_MP_ID",
                "mp_id must be a Materials Project ID such as mp-149.",
            )
    elif not _is_text(params.formula):
        raise_user_error(
            logger, "MISSING_MP_QUERY",
            "Materials Project mode needs either mp_id or formula.",
        )


def _supercell_error(opts: SupercellOptions) -> Optional[str]:
    # nx/ny below 1 are clamped to 1 by _apply_supercell, as before.
    if not (_is_whole_number(opts.nx) and _is_whole_number(opts.ny)):
        return "Supercell nx and ny must be whole numbers."
    if not opts.supercell_matrix:
        return None
    message = (
        "supercell_matrix must be 9 comma-separated integers whose in-plane 2x2 block "
        "has a non-zero determinant."
    )
    if not isinstance(opts.supercell_matrix, str):
        return message
    try:
        mat = [int(x.strip()) for x in opts.supercell_matrix.split(",")]
    except ValueError:
        return message
    if len(mat) != 9:
        return message
    # _apply_supercell keeps only the in-plane block and fixes the normal to 1.
    return None if mat[0] * mat[4] - mat[1] * mat[3] != 0 else message


def _output_prefix_ok(prefix) -> bool:
    """The prefix starts every output file name, so it must be one safe name component."""
    if not _is_text(prefix) or len(prefix) > _MAX_PREFIX_LENGTH:
        return False
    if prefix in {".", ".."} or "/" in prefix or "\\" in prefix:
        return False
    return all(ord(character) >= 32 and ord(character) != 127 for character in prefix)


def _validate_inputs(mode: str, params, input_file, supercell, out_config) -> None:
    if mode == "miller_file" and input_file is None:
        raise_user_error(
            logger, "MISSING_INPUT_FILE",
            "The uploaded-file mode needs a bulk structure file.",
        )
    miller_error = _miller_error(params.miller)
    if miller_error:
        raise_user_error(logger, "INVALID_MILLER_INDEX", miller_error)
    settings_error = _slab_settings_error(params) or _source_settings_error(mode, params)
    if settings_error:
        raise_user_error(logger, "INVALID_SLAB_PARAMETERS", settings_error)
    if mode == "mp_slab":
        _validate_mp_query(params)
    supercell_error = _supercell_error(supercell)
    if supercell_error:
        raise_user_error(logger, "INVALID_SUPERCELL_MATRIX", supercell_error)
    if not _output_prefix_ok(out_config.output_prefix):
        raise_user_error(
            logger, "INVALID_OUTPUT_PREFIX",
            f"output_prefix must be 1 to {_MAX_PREFIX_LENGTH} characters with no path "
            "separators or control characters.",
        )
    requested = [f.strip() for f in str(out_config.output_formats).split(",")]
    if any(fmt not in _SUPPORTED_FORMATS for fmt in requested):
        logger.warning(
            "Unsupported output formats are skipped; supported formats are %s. CIF is always written.",
            ", ".join(_SUPPORTED_FORMATS),
        )


# ═════════════════════════════════════════════════════════════════════════════
# Flyte Task
# ═════════════════════════════════════════════════════════════════════════════

@task(
    container_image=TASK_IMAGE,
    requests=Resources(cpu="1", mem="4Gi"),
    limits=Resources(cpu="1", mem="4Gi"),
    environment={"PYTHONUNBUFFERED": "1"},
)
def builder_surface(
    shortcut_params: Optional[ShortcutSlabParams] = None,
    binary_params:   Optional[BinarySlabParams]   = None,
    miller_params:   Optional[MillerParams]       = None,
    mp_params:       Optional[MPSlabParams]       = None,
    cod_params:      Optional[CODSlabParams]      = None,
    input_file:      Optional[FlyteFile]          = None,
    supercell:       SupercellOptions             = SupercellOptions(),
    out_config:      SlabOutputConfig             = SlabOutputConfig(),
    # ==================== MATTER TERMINATION RECOVERY: INPUT START ====================
    timeout_minutes: Optional[int] = None,
    checkpointing: Optional[bool] = None,
    checkpoint_interval_minutes: Optional[int] = None,
    # ==================== MATTER TERMINATION RECOVERY: INPUT END ======================
) -> SlabOutput:
    """Generate surface slab structures from bulk crystals.

    Provide one of the mode-specific param dataclasses. When several are
    supplied, the first in this order is used: shortcut_params, binary_params,
    miller_params, mp_params, cod_params. The input_file argument is required
    only for miller_params mode.

    Args:
        shortcut_params : Settings for element+crystal shortcut mode. Optional.
        binary_params   : Settings for binary compound shortcut mode. Optional.
        miller_params   : Settings for slab-from-file mode. Optional.
        mp_params       : Settings for Materials Project fetch mode. Optional.
        cod_params      : Settings for COD fetch mode. Optional.
        input_file      : Structure file required for miller_params mode. Optional.
        supercell       : In-plane supercell expansion settings. Optional.
        out_config      : Output format and prefix settings. Optional.
        timeout_minutes : Optional[int], default None. Platform runtime; the
            backend aborts the run at this limit. Logged only; the task never
            shortens its own runtime from it.
        checkpointing : Optional[bool], default None (disabled). Accepted for
            interface compatibility; this one-step builder has no periodic saving.
        checkpoint_interval_minutes : Optional[int], default None. Must be at
            least 1 when checkpointing is true; otherwise unused.

    Returns:
        SlabOutput NamedTuple with:
            primary_slab_file     : FlyteFile — CIF of first termination (matterviz preview).
            additional_files      : Dict[str, FlyteFile] — every other format / termination.
            termination_metadata  : FlyteFile — JSON file with per-termination metadata.
            formula               : str — Chemical formula.
            num_atoms             : int — Atoms in primary slab.
            n_terminations        : int — Total terminations generated.
            miller                : str — Miller index string.
            slab_thickness        : float — Slab thickness in Angstrom.
            surface_area          : float — Surface area in Angstrom^2.
            spacegroup_info       : str — Spacegroup symbol and number.
            encoded_xyz           : Dict[str, str] — base64+gzip extxyz.
            job_metadata          : Dict — Full metadata for primary slab.
    """
    logger.info("Validating inputs.")
    _validate_checkpoint_settings(checkpointing, checkpoint_interval_minutes)
    selected_mode, selected_params = _select_source(
        shortcut_params, binary_params, miller_params, mp_params, cod_params,
    )
    _validate_inputs(selected_mode, selected_params, input_file, supercell, out_config)

    # MATTER ERROR HANDLING: a missing API key is an image/registration defect,
    # not something the user can fix, so it stays an internal error.
    if selected_mode == "mp_slab" and not MP_API_KEY:
        raise RuntimeError("Materials Project access is not configured for this task.")

    # ==================== MATTER TERMINATION RECOVERY: POLICY START ====================
    logger.info(
        "Timeout policy: timeout_minutes=%s; the platform owns the runtime limit.",
        timeout_minutes,
    )
    if checkpointing:
        logger.info("Periodic saving is not used by this builder; the slabs are written in one step.")
    # ==================== MATTER TERMINATION RECOVERY: POLICY END ======================

    logger.info("Building the bulk structure and cleaving slabs.")
    slab_list = []
    miller    = None
    mode      = ""
    vacuum    = 15.0

    if shortcut_params is not None:
        slabs, miller = _build_shortcut_slab(shortcut_params)
        slab_list = slabs; mode = "shortcut"; vacuum = shortcut_params.vacuum

    elif binary_params is not None:
        slabs, miller = _build_binary_slab(binary_params)
        slab_list = slabs; mode = "binary"; vacuum = binary_params.vacuum

    elif miller_params is not None:
        local_path = input_file.download()
        slabs, miller = _build_miller_slabs(local_path, miller_params)
        slab_list = slabs; mode = "miller_file"; vacuum = miller_params.vacuum

    elif mp_params is not None:
        slabs, miller = _build_mp_slabs(mp_params)
        slab_list = slabs; mode = "mp_slab"; vacuum = mp_params.vacuum

    elif cod_params is not None:
        slabs, miller = _build_cod_slabs(cod_params)
        slab_list = slabs; mode = "cod_slab"; vacuum = cod_params.vacuum

    logger.info("Writing slab files.")
    return _finalise_slabs(slab_list=slab_list, miller=miller, mode=mode,
                           vacuum=vacuum, supercell_opts=supercell, out_config=out_config)


# ═════════════════════════════════════════════════════════════════════════════
# Dynamic Wrapper — resource routing
# ═════════════════════════════════════════════════════════════════════════════

@dynamic
def builder_surface_dyn(
    # ==================== MATTER HARDWARE ROUTING: INPUTS START ====================
    # Whole number of CPU cores as a string; memory and storage in GiB.
    cpu_request: str = "2",
    mem_request: int = 8,
    # CPU-only builder: only 0 is accepted.
    gpu_request: int = 0,
    ephemeral_storage_request: int = 1,
    # ==================== MATTER HARDWARE ROUTING: INPUTS END ======================
    # Task parameters
    shortcut_params: Optional[ShortcutSlabParams] = None,
    binary_params:   Optional[BinarySlabParams]   = None,
    miller_params:   Optional[MillerParams]       = None,
    mp_params:       Optional[MPSlabParams]       = None,
    cod_params:      Optional[CODSlabParams]      = None,
    input_file:      Optional[FlyteFile]          = None,
    supercell:       SupercellOptions             = SupercellOptions(),
    out_config:      SlabOutputConfig             = SlabOutputConfig(),
    # ==================== MATTER TERMINATION RECOVERY: DYNAMIC INPUT START ====================
    timeout_minutes: Optional[int] = None,
    checkpointing: Optional[bool] = None,
    checkpoint_interval_minutes: Optional[int] = None,
    # ==================== MATTER TERMINATION RECOVERY: DYNAMIC INPUT END ======================
) -> SlabOutput:
    """Dynamic wrapper: applies user-requested resource overrides to builder_surface.

    Args:
        cpu_request: str, default "2". Whole number of CPU cores, e.g. "4".
        mem_request: int, default 8. Memory to request, in GiB.
        gpu_request: int, default 0. Must be 0; this builder runs on CPU only.
        ephemeral_storage_request: int, default 1. Ephemeral storage to
            request, in GiB.
        shortcut_params, binary_params, miller_params, mp_params, cod_params,
            input_file, supercell, out_config: passed through unchanged to
            builder_surface.
        timeout_minutes, checkpointing, checkpoint_interval_minutes:
            optional lifecycle inputs (default None) forwarded unchanged.

    Returns:
        SlabOutput: Result from builder_surface with overridden resources.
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
            "GPU request must be 0; the surface slab builder runs on CPU only.",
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

    return builder_surface(
        shortcut_params=shortcut_params,
        binary_params=binary_params,
        miller_params=miller_params,
        mp_params=mp_params,
        cod_params=cod_params,
        input_file=input_file,
        supercell=supercell,
        out_config=out_config,
        # ==================== MATTER TERMINATION RECOVERY: TIMEOUT FORWARDING START ====================
        timeout_minutes=timeout_minutes,
        checkpointing=checkpointing,
        checkpoint_interval_minutes=checkpoint_interval_minutes,
        # ==================== MATTER TERMINATION RECOVERY: TIMEOUT FORWARDING END ======================
    ).with_overrides(**overrides)


# ═════════════════════════════════════════════════════════════════════════════
# CLI
# ═════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Surface Slab Generator")
    parser.add_argument("--mode", required=True, choices=["shortcut", "binary", "miller", "mp", "cod"])
    parser.add_argument("--element", default="Cu")
    parser.add_argument("--crystal", default="fcc")
    parser.add_argument("--alat", type=float, default=None)
    parser.add_argument("--alat-c", type=float, default=None)
    parser.add_argument("--prototype", default="TiO2")
    parser.add_argument("--elements", default="Ti,O")
    parser.add_argument("--input-file", default=None)
    parser.add_argument("--miller", default="1 1 1")
    parser.add_argument("--min-slab-size", type=float, default=8.0)
    parser.add_argument("--vacuum", type=float, default=15.0)
    parser.add_argument("--no-all-terms", action="store_true")
    parser.add_argument("--shift", type=float, default=None)
    parser.add_argument("--mp-id", default=None)
    parser.add_argument("--formula", default=None)
    parser.add_argument("--max-e-hull", type=float, default=0.1)
    parser.add_argument("--cod-id", type=int, default=1010942)
    parser.add_argument("--nx", type=int, default=1)
    parser.add_argument("--ny", type=int, default=1)
    parser.add_argument("--prefix", default="slab")
    parser.add_argument("--formats", default="extxyz,vasp,cif")
    args = parser.parse_args()

    SC  = SupercellOptions(nx=args.nx, ny=args.ny)
    OUT = SlabOutputConfig(output_prefix=args.prefix, output_formats=args.formats,
                           write_all_terminations=not args.no_all_terms)
    kwargs = dict(supercell=SC, out_config=OUT)

    if args.mode == "shortcut":
        kwargs["shortcut_params"] = ShortcutSlabParams(element=args.element, crystal=args.crystal,
                                                       miller=args.miller, alat=args.alat, alat_c=args.alat_c,
                                                       min_slab_size=args.min_slab_size, vacuum=args.vacuum,
                                                       all_terminations=not args.no_all_terms, shift=args.shift)
    elif args.mode == "binary":
        kwargs["binary_params"] = BinarySlabParams(prototype=args.prototype, elements=args.elements,
                                                   miller=args.miller, min_slab_size=args.min_slab_size,
                                                   vacuum=args.vacuum, all_terminations=not args.no_all_terms,
                                                   shift=args.shift)
    elif args.mode == "miller":
        if not args.input_file:
            parser.error("--input-file required for --mode miller")
        kwargs["miller_params"] = MillerParams(miller=args.miller, min_slab_size=args.min_slab_size,
                                               vacuum=args.vacuum, all_terminations=not args.no_all_terms,
                                               shift=args.shift)
        kwargs["input_file"] = FlyteFile(args.input_file)
    elif args.mode == "mp":
        kwargs["mp_params"] = MPSlabParams(mp_id=args.mp_id, formula=args.formula,
                                           max_e_hull=args.max_e_hull, miller=args.miller,
                                           min_slab_size=args.min_slab_size, vacuum=args.vacuum,
                                           all_terminations=not args.no_all_terms, shift=args.shift)
    elif args.mode == "cod":
        kwargs["cod_params"] = CODSlabParams(cod_id=args.cod_id, miller=args.miller,
                                             min_slab_size=args.min_slab_size, vacuum=args.vacuum,
                                             all_terminations=not args.no_all_terms, shift=args.shift)

    r = builder_surface(**kwargs)
    print(f"\n  OK  {r.formula}  |  miller={r.miller}  |  n_terminations={r.n_terminations}  |  atoms={r.num_atoms}")
