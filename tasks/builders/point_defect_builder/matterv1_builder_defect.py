"""Point-defect builder: vacancies, substitutions and interstitials in a slab.

Loads a host structure (POSCAR, CIF or extxyz) and generates every requested
defect family: symmetrically inequivalent vacancies, substitutions, and
interstitials (one manual position or automatic Voronoi voids). Each defect
structure is written in the requested formats; the first defect's CIF is the
primary preview, the remaining files are returned by name, and a JSON file
lists the per-defect metadata.

- Termination recovery: on manual or backend abort (SIGTERM), generation
  stops and only defects whose files are complete are uploaded to
  ``partial_results/<execution_id>/<node_id>/<output_name>/``, together with
  ``job_metadata/metadata.json`` (completed and interrupted defects) and the
  per-defect metadata of the completed defects. Optional periodic
  checkpointing is disabled by default.

# For Local Testing with Docker (run from this task's folder)
docker run -it --rm \
  -v $(pwd):/workspace \
  -v "$(git rev-parse --show-toplevel)/common/utils":/utils \
  -w /workspace \
  guptag13/slab:v5 \
  /bin/bash -c 'export PYTHONPATH=$PYTHONPATH:/; exec /bin/bash'

# Then inside the container:
python matterv1_builder_defect.py --mode vacancy --input-file <structure file>

# For Registration (from the repository root; packs the task with common/utils)
common/dev/register.sh tasks/builder/point_defect_builder/matterv1_builder_defect.py
"""

import base64
import gzip
import json
import math
import os
import signal
import tempfile
from dataclasses import dataclass
from typing import Callable, Dict, List, NamedTuple, Optional

from flytekit import Resources, dynamic, task
from flytekit.types.file import FlyteFile

# MATTER ERROR HANDLING: single shared error helper, no custom exception class.
from utils.task_errors import USER_ERROR_MARKER, raise_user_error
from utils.task_logging import get_task_logger
from utils.resources import build_user_resources
# ==================== MATTER TERMINATION RECOVERY: IMPORTS START ====================
from utils.recovery import (
    DEFAULT_TERMINATION_GRACE_SECONDS,
    RecoverySession,
    termination_grace_pod_template,
    write_json_atomically,
)
# ==================== MATTER TERMINATION RECOVERY: IMPORTS END ======================

logger = get_task_logger(__name__)

# ── Shared task resources ─────────────────────────────────────────────────────
TASK_IMAGE = "REGISTRY/matter-flyte-tasks/slab_cpu:v1"
_RESOURCES = Resources(cpu="2", mem="8Gi")

_MAX_NAME_LENGTH = 128


# ═════════════════════════════════════════════════════════════════════════════
# Input Dataclasses
# ═════════════════════════════════════════════════════════════════════════════

@dataclass
class VacancyParams:
    """
    Generate all symmetrically non-equivalent vacancy defects for a given species.

    species      : element to remove, e.g. "Ti" — leave blank ("") to generate
                   vacancies for ALL species in the slab
    n_jobs       : max number of inequivalent vacancies to generate (0 = all)
    charge_states: comma-separated charge states to annotate, e.g. "0,-1,-2"
    tol          : site-equivalence tolerance in Å (default 0.1)
    frac_coords  : optional target site(s) as "a,b,c" or semicolon-separated list.
                   If set, only remove the atom nearest to each given position.
                   If blank/None, generate all inequivalent sites.
    """
    species:       str           = ""
    n_jobs:        int           = 0
    charge_states: str           = "0"
    tol:           float         = 0.1
    frac_coords:   Optional[str] = None


@dataclass
class SubstitutionParams:
    """
    Generate substitution defects replacing 'species' with 'sub_species'.

    replace_all=False (default) — per-site mode: one output per inequivalent site.
    replace_all=True            — bulk mode: replace ALL occurrences in one shot.

    species      : host element to replace, e.g. "Al"
    sub_species  : substituting element, e.g. "Mg"
    replace_all  : if True, replace all occurrences in one structure
    n_jobs       : max inequivalent sites in per-site mode (0 = all)
    charge_states: comma-separated charge states to annotate
    tol          : site-equivalence tolerance in Å
    frac_coords  : optional target site(s) as "a,b,c" or semicolon-separated list.
                   If set, only substitute the atom nearest to each given position.
                   If blank/None, generate all inequivalent sites.
    """
    species:       str           = "Al"
    sub_species:   str           = "Mg"
    replace_all:   bool          = False
    n_jobs:        int           = 0
    charge_states: str           = "0"
    tol:           float         = 0.1
    frac_coords:   Optional[str] = None


@dataclass
class InterstitialParams:
    """
    Generate interstitial defects by inserting an atom at high-symmetry voids.

    int_species  : species to insert, e.g. "H", "O", "Li", "N"
    frac_coords  : if set, insert at this specific fractional position "x,y,z"
    n_jobs       : max number of Voronoi sites to generate (0 = all)
    min_dist     : minimum distance from inserted atom to any host atom (Å)
    charge_states: comma-separated charge states to annotate
    """
    int_species:   str           = "H"
    frac_coords:   Optional[str] = None
    n_jobs:        int           = 0
    min_dist:      float         = 1.0
    charge_states: str           = "0"


@dataclass
class DefectOutputConfig:
    """Output format and file naming settings."""
    output_prefix:  str  = "defect"
    output_formats: str  = "extxyz,vasp,cif"
    write_metadata: bool = True


# ═════════════════════════════════════════════════════════════════════════════
# Output NamedTuple
# ═════════════════════════════════════════════════════════════════════════════

class DefectOutput(NamedTuple):
    primary_defect_file: FlyteFile          # CIF of the first generated defect (matterviz preview)
    additional_files:    Dict[str, FlyteFile]  # every other format / every other defect's files
    defect_metadata:     FlyteFile          # JSON file: per-defect metadata list
    host_formula:        str
    n_defects:           int
    defect_type:         str
    summary:             str
    encoded_xyz:          Dict[str, str]
    job_metadata:        Dict            # renamed from 'metadata' (Flyte reserved keyword)


# ═════════════════════════════════════════════════════════════════════════════
# Input validation
# ═════════════════════════════════════════════════════════════════════════════

def _is_whole_number(value, minimum: int) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= minimum


def _is_finite_number(value) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(value)


def _is_safe_name(name) -> bool:
    """Accept a name that can be used as a single file-name component."""
    if not isinstance(name, str) or not name.strip() or len(name) > _MAX_NAME_LENGTH:
        return False
    if name in {".", ".."} or "/" in name or "\\" in name:
        return False
    return all(ord(character) >= 32 and ord(character) != 127 for character in name)


def _is_element(symbol) -> bool:
    """True when pymatgen accepts the symbol exactly as the generators use it."""
    from pymatgen.core import Element

    if not isinstance(symbol, str) or not symbol:
        return False
    try:
        Element(symbol)
    except ValueError:
        return False
    return True


def _charge_states_valid(charge_states) -> bool:
    """Mirror the generators' parse of a comma-separated integer list."""
    if not isinstance(charge_states, str):
        return False
    try:
        [int(c.strip()) for c in charge_states.split(",")]
    except ValueError:
        return False
    return True


def _site_targets_valid(frac_coords) -> bool:
    """Mirror _parse_frac_coords_list: 'a,b,c' entries separated by ';'."""
    if frac_coords is None:
        return True
    if not isinstance(frac_coords, str):
        return False
    for entry in frac_coords.split(";"):
        entry = entry.strip()
        if not entry:
            continue
        try:
            parts = [float(x.strip()) for x in entry.split(",")]
        except ValueError:
            return False
        if len(parts) != 3 or not all(math.isfinite(p) for p in parts):
            return False
    return True


def _single_position_valid(frac_coords) -> bool:
    """Mirror the interstitial parse: exactly one 'x,y,z' position."""
    if not isinstance(frac_coords, str):
        return False
    try:
        fc = [float(v.strip()) for v in frac_coords.split(",")]
    except ValueError:
        return False
    return len(fc) == 3 and all(math.isfinite(v) for v in fc)


def _has_site_targets(frac_coords) -> bool:
    return bool(frac_coords and frac_coords.strip())


def _vacancy_parameter_error(params: VacancyParams) -> Optional[str]:
    if not isinstance(params.species, str):
        return "Vacancy species must be an element symbol, or blank for every species."
    if not _is_whole_number(params.n_jobs, 0):
        return "Vacancy n_jobs must be a whole number of at least 0 (0 generates every site)."
    if not _charge_states_valid(params.charge_states):
        return "Vacancy charge_states must be comma-separated whole numbers, for example 0,-1,-2."
    if not _is_finite_number(params.tol) or params.tol <= 0:
        return "Vacancy tol must be a positive number of angstroms."
    if not _site_targets_valid(params.frac_coords):
        return ("Vacancy frac_coords must be blank or a;-separated list of a,b,c "
                "fractional positions with three numbers each.")
    return None


def _substitution_parameter_error(params: SubstitutionParams) -> Optional[str]:
    if not isinstance(params.species, str):
        return "Substitution species must be an element symbol."
    if not _is_element(params.sub_species):
        return "Substitution sub_species must be a valid element symbol, for example Mg."
    if not isinstance(params.replace_all, bool):
        return "Substitution replace_all must be true or false."
    if not _is_whole_number(params.n_jobs, 0):
        return "Substitution n_jobs must be a whole number of at least 0 (0 generates every site)."
    if not _charge_states_valid(params.charge_states):
        return "Substitution charge_states must be comma-separated whole numbers, for example 0,-1,-2."
    if not _is_finite_number(params.tol) or params.tol <= 0:
        return "Substitution tol must be a positive number of angstroms."
    if not _site_targets_valid(params.frac_coords):
        return ("Substitution frac_coords must be blank or a;-separated list of a,b,c "
                "fractional positions with three numbers each.")
    return None


def _interstitial_parameter_error(params: InterstitialParams) -> Optional[str]:
    if not _is_element(params.int_species):
        return "Interstitial int_species must be a valid element symbol, for example H."
    if params.frac_coords is not None and not _single_position_valid(params.frac_coords):
        return ("Interstitial frac_coords must be empty for automatic sites or one x,y,z "
                "fractional position with three numbers.")
    if not _is_whole_number(params.n_jobs, 0):
        return "Interstitial n_jobs must be a whole number of at least 0 (0 generates every site)."
    if not _is_finite_number(params.min_dist) or params.min_dist < 0:
        return "Interstitial min_dist must be a non-negative number of angstroms."
    if not _charge_states_valid(params.charge_states):
        return "Interstitial charge_states must be comma-separated whole numbers, for example 0,-1,-2."
    return None


def _output_config_error(out_config: DefectOutputConfig) -> Optional[str]:
    if not _is_safe_name(out_config.output_prefix):
        return ("Output prefix must be non-empty, at most 128 characters, and contain no "
                "path separators.")
    if not isinstance(out_config.output_formats, str):
        return "Output formats must be a comma-separated list such as extxyz,vasp,cif."
    return None


def _validate_defect_settings(
    vacancy_params: Optional[VacancyParams],
    sub_params: Optional[SubstitutionParams],
    int_params: Optional[InterstitialParams],
    out_config: DefectOutputConfig,
) -> None:
    """Reject malformed settings before any structure is loaded or generated."""
    checks = (
        (vacancy_params, VacancyParams, "INVALID_VACANCY_PARAMETERS", _vacancy_parameter_error),
        (sub_params, SubstitutionParams, "INVALID_SUBSTITUTION_PARAMETERS", _substitution_parameter_error),
        (int_params, InterstitialParams, "INVALID_INTERSTITIAL_PARAMETERS", _interstitial_parameter_error),
        (out_config, DefectOutputConfig, "INVALID_OUTPUT_CONFIG", _output_config_error),
    )
    for params, params_type, code, error_of in checks:
        if params is None:
            continue
        if not isinstance(params, params_type):
            raise_user_error(logger, code, "Defect settings could not be read. Check the field names and value types.")
        message = error_of(params)
        if message:
            raise_user_error(logger, code, message)

    if vacancy_params is None and sub_params is None and int_params is None:
        raise_user_error(
            logger, "NO_DEFECT_MODE",
            "Provide at least one of vacancy, substitution or interstitial settings.",
        )


def _validate_targets_in_host(host, vacancy_params, sub_params) -> None:
    """A targeted site needs at least one atom of the requested species in the host."""
    host_species = {site.species_string for site in host}
    for params, code, label in (
        (vacancy_params, "INVALID_VACANCY_PARAMETERS", "Vacancy"),
        (sub_params, "INVALID_SUBSTITUTION_PARAMETERS", "Substitution"),
    ):
        if params is None or not _has_site_targets(params.frac_coords):
            continue
        if params.species and params.species not in host_species:
            raise_user_error(
                logger, code,
                f"{label} species is not present in the input structure, so no site can be targeted.",
            )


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


def _load_host_structure(input_file: FlyteFile):
    """Download and parse the host structure; an unreadable file is a user error."""
    local_path = input_file.download()
    try:
        host = _load_structure(local_path)
    except ImportError:
        raise
    except Exception:
        # MATTER ERROR HANDLING: pymatgen and ASE raise many exception types
        # for an unreadable file; the raw text can contain internal paths.
        host = None
    if host is None or len(host) == 0:
        raise_user_error(
            logger, "INVALID_INPUT_STRUCTURE",
            "The input structure could not be read. Upload a POSCAR, CIF or extxyz file that has a cell and at least one atom.",
        )
    return host


# ═════════════════════════════════════════════════════════════════════════════
# Parse / IO helpers
# ═════════════════════════════════════════════════════════════════════════════

def _load_structure(path: str):
    """Load POSCAR / CIF / extxyz → pymatgen Structure."""
    from pymatgen.core import Structure
    from pymatgen.io.ase import AseAtomsAdaptor
    from ase.io import read as ase_read

    try:
        return Structure.from_file(path)
    except Exception:
        pass
    atoms = ase_read(path)
    return AseAtomsAdaptor.get_structure(atoms)


def _pmg_to_ase(structure):
    from pymatgen.io.ase import AseAtomsAdaptor
    return AseAtomsAdaptor.get_atoms(structure)


def _get_inequivalent_sites(structure, species: str, tol: float = 0.1):
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    try:
        spa    = SpacegroupAnalyzer(structure, symprec=tol)
        symm   = spa.get_symmetrized_structure()
        groups = symm.equivalent_indices
    except Exception:
        logger.warning("  Warning: symmetry analysis failed — treating all sites as inequivalent")
        groups = [[i] for i in range(len(structure))]

    ineq = []
    for group in groups:
        rep_idx = group[0]
        el = structure[rep_idx].species_string
        if species == "" or el == species:
            ineq.append(rep_idx)
    return ineq


def _spacegroup_info(structure) -> str:
    try:
        from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
        spa = SpacegroupAnalyzer(structure, symprec=0.1)
        ds  = spa.get_symmetry_dataset()
        return f"{ds['international']},{ds['number']}"
    except Exception:
        return "unknown,0"


def _write_defect(structure, label, mode, defect_idx, meta_extra, out_config, out_dir):
    """Write one defect's files into ``out_dir``; metadata keeps the bare file names."""
    from ase.io import write
    atoms   = _pmg_to_ase(structure)
    formula = structure.composition.reduced_formula
    n_sites = len(structure)
    cell    = atoms.get_cell().array
    sg_info = _spacegroup_info(structure)

    formats    = [f.strip().lower() for f in out_config.output_formats.split(",")]
    if "cif" not in formats:
        formats.append("cif")   # always produce a CIF so it can serve as the primary preview
    format_map = {
        "extxyz": (f"{label}.extxyz", "extxyz"),
        "xyz":    (f"{label}.xyz",    "xyz"),
        "vasp":   (f"{label}_POSCAR", "vasp"),
        "cif":    (f"{label}.cif",    "cif"),
    }

    written_files = {}
    written_paths = {}
    encoded_xyz   = {}

    for fmt in formats:
        if fmt not in format_map:
            logger.warning("  Warning: unknown format '%s', skipping", fmt)
            continue
        fname, ase_fmt = format_map[fmt]
        fpath = os.path.join(out_dir, fname)
        write(fpath, atoms, format=ase_fmt)
        written_files[fmt] = fname
        written_paths[fmt] = fpath
        if fmt in ("extxyz", "xyz"):
            with open(fpath, "rb") as fh:
                encoded_xyz[fmt] = base64.b64encode(gzip.compress(fh.read())).decode()

    meta = {
        "defect_type":    mode,
        "defect_index":   defect_idx,
        "host_formula":   meta_extra.get("host_formula", ""),
        "defect_formula": formula,
        "n_sites":        n_sites,
        "spacegroup":     sg_info,
        "cell":           cell.tolist(),
        "files":          written_files,
        **meta_extra,
    }

    logger.info("  Defect %3d | %-14s | %-20s | %4d atoms", defect_idx, mode, formula, n_sites)
    return {"metadata": meta, "encoded_xyz": encoded_xyz, "files": written_files,
            "paths": written_paths, "label": label}


def _write_json_list_atomically(path: str, payload: list) -> None:
    """Same bytes as json.dump(payload, f, indent=2), replaced in one step."""
    target = os.path.abspath(path)
    file_descriptor, temporary = tempfile.mkstemp(
        prefix=f".{os.path.basename(target)}.", suffix=".tmp", dir=os.path.dirname(target),
    )
    try:
        with os.fdopen(file_descriptor, "w") as stream:
            json.dump(payload, stream, indent=2)
        os.replace(temporary, target)
    except Exception:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


# ═════════════════════════════════════════════════════════════════════════════
# Vacancy
# ═════════════════════════════════════════════════════════════════════════════

def _parse_frac_coords_list(frac_coords_str: str) -> List[List[float]]:
    """Parse 'a,b,c' or 'a,b,c; d,e,f; ...' into list of [a,b,c] triplets."""
    result = []
    for entry in frac_coords_str.split(";"):
        entry = entry.strip()
        if not entry:
            continue
        parts = [float(x.strip()) for x in entry.split(",")]
        if len(parts) != 3:
            raise ValueError(f"Each fractional coordinate must have 3 values (a,b,c), got: '{entry}'")
        result.append(parts)
    return result


def _nearest_site_to_frac(host, target_frac: List[float], species: str) -> int:
    """Return index of the atom of the given species nearest to target_frac (fractional coords)."""
    import numpy as np
    target = np.array(target_frac)
    best_idx, best_dist = None, float("inf")
    for i, site in enumerate(host):
        if species and site.species_string != species:
            continue
        diff = site.frac_coords - target
        diff -= np.round(diff)  # minimum image convention
        dist = float(np.linalg.norm(diff @ host.lattice.matrix))
        if dist < best_dist:
            best_dist, best_idx = dist, i
    if best_idx is None:
        raise ValueError(f"No site of species '{species}' found near frac_coords {target_frac}")
    logger.info("  frac_coords %s → nearest site idx=%s (%s) dist=%.4f Å",
                target_frac, best_idx, host[best_idx].species_string, best_dist)
    return best_idx


def _build_vacancies(host, params, host_formula, out_config, prefix, write_defect):
    results       = []
    charge_states = [int(c.strip()) for c in params.charge_states.split(",")]

    # ── mode: user-specified fractional coordinates ──────────────────────────
    if params.frac_coords and params.frac_coords.strip():
        targets = _parse_frac_coords_list(params.frac_coords)
        logger.info("  Vacancy: targeting %d user-specified site(s)", len(targets))
        for job_i, fc in enumerate(targets):
            site_idx = _nearest_site_to_frac(host, fc, params.species)
            site     = host[site_idx]
            el       = site.species_string
            defect   = host.copy()
            defect.remove_sites([site_idx])
            label = f"{prefix}_vac_{el}_site{site_idx}"
            res   = write_defect(defect, label, "vacancy", job_i,
                                 {"host_formula": host_formula, "removed_species": el,
                                  "site_index_host": site_idx,
                                  "site_frac_coords": site.frac_coords.tolist(),
                                  "site_cart_coords": site.coords.tolist(),
                                  "charge_states": charge_states},
                                 out_config)
            results.append(res)
        return results

    # ── mode: auto-enumerate all inequivalent sites ───────────────────────────
    ineq_indices = _get_inequivalent_sites(host, params.species, params.tol)
    if not ineq_indices:
        logger.warning("  Warning: no inequivalent sites found for species='%s'", params.species or 'any')
        return results

    max_jobs = params.n_jobs if params.n_jobs > 0 else len(ineq_indices)
    logger.info("  Vacancy: %d inequivalent site(s) for species='%s' (generating %d)",
                len(ineq_indices), params.species or 'ALL', max_jobs)

    for job_i, site_idx in enumerate(ineq_indices[:max_jobs]):
        site   = host[site_idx]
        el     = site.species_string
        defect = host.copy()
        defect.remove_sites([site_idx])
        label  = f"{prefix}_vac_{el}_site{site_idx}"
        res    = write_defect(defect, label, "vacancy", job_i,
                              {"host_formula": host_formula, "removed_species": el,
                               "site_index_host": site_idx,
                               "site_frac_coords": site.frac_coords.tolist(),
                               "site_cart_coords": site.coords.tolist(),
                               "charge_states": charge_states},
                              out_config)
        results.append(res)
    return results


# ═════════════════════════════════════════════════════════════════════════════
# Substitution
# ═════════════════════════════════════════════════════════════════════════════

def _build_substitutions(host, params, host_formula, out_config, prefix, write_defect):
    from pymatgen.core import Element
    results       = []
    charge_states = [int(c.strip()) for c in params.charge_states.split(",")]
    sub_el        = Element(params.sub_species)

    # ── mode: user-specified fractional coordinates ──────────────────────────
    if params.frac_coords and params.frac_coords.strip():
        targets = _parse_frac_coords_list(params.frac_coords)
        logger.info("  Substitution: targeting %d user-specified site(s) '%s'->'%s'",
                    len(targets), params.species, params.sub_species)
        for job_i, fc in enumerate(targets):
            site_idx = _nearest_site_to_frac(host, fc, params.species)
            site     = host[site_idx]
            el       = site.species_string
            defect   = host.copy()
            defect.replace(site_idx, sub_el)
            label = f"{prefix}_sub_{el}_to_{params.sub_species}_site{site_idx}"
            res   = write_defect(defect, label, "substitution", job_i,
                                 {"host_formula": host_formula, "replaced_species": el,
                                  "sub_species": params.sub_species,
                                  "site_index_host": site_idx,
                                  "site_frac_coords": site.frac_coords.tolist(),
                                  "site_cart_coords": site.coords.tolist(),
                                  "charge_states": charge_states},
                                 out_config)
            results.append(res)
        return results

    # ── mode: auto-enumerate all inequivalent sites ───────────────────────────
    ineq_indices = _get_inequivalent_sites(host, params.species, params.tol)
    if not ineq_indices:
        logger.warning("  Warning: no inequivalent sites for species='%s'", params.species)
        return results

    max_jobs = params.n_jobs if params.n_jobs > 0 else len(ineq_indices)
    logger.info("  Substitution: %d inequivalent site(s) '%s'->'%s' (generating %d)",
                len(ineq_indices), params.species, params.sub_species, max_jobs)

    for job_i, site_idx in enumerate(ineq_indices[:max_jobs]):
        site   = host[site_idx]
        el     = site.species_string
        defect = host.copy()
        defect.replace(site_idx, sub_el)
        label  = f"{prefix}_sub_{el}_to_{params.sub_species}_site{site_idx}"
        res    = write_defect(defect, label, "substitution", job_i,
                              {"host_formula": host_formula, "replaced_species": el,
                               "sub_species": params.sub_species,
                               "site_index_host": site_idx,
                               "site_frac_coords": site.frac_coords.tolist(),
                               "site_cart_coords": site.coords.tolist(),
                               "charge_states": charge_states},
                              out_config)
        results.append(res)
    return results


# ═════════════════════════════════════════════════════════════════════════════
# Interstitial
# ═════════════════════════════════════════════════════════════════════════════

def _build_interstitials(host, params, host_formula, out_config, prefix, write_defect):
    from pymatgen.core import Element, PeriodicSite
    results       = []
    charge_states = [int(c.strip()) for c in params.charge_states.split(",")]
    int_el        = Element(params.int_species)

    if params.frac_coords is not None:
        try:
            fc = [float(v.strip()) for v in params.frac_coords.split(",")]
            if len(fc) != 3:
                raise ValueError
        except ValueError:
            raise ValueError(f"frac_coords must be 3 floats e.g. '0.5,0.5,0.75', got: '{params.frac_coords}'")

        site      = PeriodicSite(int_el, fc, host.lattice)
        host_sites = list(host)
        min_d     = min(site.distance(s) for s in host_sites)
        if min_d < params.min_dist:
            logger.warning("  Warning: interstitial at %s is only %.3f Å from host atom — still inserting",
                           fc, min_d)

        defect = host.copy()
        defect.append(int_el, fc, coords_are_cartesian=False)
        label  = f"{prefix}_int_{params.int_species}_manual"
        res    = write_defect(defect, label, "interstitial", 0,
                              {"host_formula": host_formula, "inserted_species": params.int_species,
                               "insertion_strategy": "manual", "frac_coords": fc,
                               "min_dist_to_host": round(min_d, 4), "charge_states": charge_states},
                              out_config)
        results.append(res)
        return results

    logger.info("  Interstitial (auto Voronoi): inserting '%s' into %s", params.int_species, host_formula)
    try:
        from pymatgen.analysis.defects.generators import VoronoiInterstitialGenerator
        gen   = VoronoiInterstitialGenerator(min_dist=params.min_dist)
        sites = list(gen.generate(host, {params.int_species: 1}))
    except ImportError:
        sites = _voronoi_fallback(host, params.int_species, params.min_dist)

    if not sites:
        logger.warning("  Warning: no valid interstitial sites found (min_dist=%s Å may be too large)",
                       params.min_dist)
        return results

    max_jobs = params.n_jobs if params.n_jobs > 0 else len(sites)
    logger.info("  Found %d Voronoi site(s), generating %d", len(sites), min(max_jobs, len(sites)))

    for job_i, site_obj in enumerate(sites[:max_jobs]):
        try:
            defect_struct = site_obj.defect_structure
            fc            = site_obj.site.frac_coords.tolist()
            cart          = site_obj.site.coords.tolist()
        except AttributeError:
            defect = host.copy()
            defect.append(int_el, site_obj.frac_coords, coords_are_cartesian=False)
            defect_struct = defect
            fc   = site_obj.frac_coords.tolist()
            cart = site_obj.coords.tolist()

        label = f"{prefix}_int_{params.int_species}_voronoi{job_i}"
        res   = write_defect(defect_struct, label, "interstitial", job_i,
                             {"host_formula": host_formula, "inserted_species": params.int_species,
                              "insertion_strategy": "voronoi", "frac_coords": fc,
                              "cart_coords": cart, "charge_states": charge_states},
                             out_config)
        results.append(res)
    return results


def _voronoi_fallback(host, int_species: str, min_dist: float):
    import numpy as np
    from scipy.spatial import Voronoi
    from pymatgen.core import PeriodicSite, Element
    logger.info("  (using scipy Voronoi fallback)")
    cart_points = []
    for dx in range(-1, 2):
        for dy in range(-1, 2):
            for site in host:
                shifted_frac = site.frac_coords + np.array([dx, dy, 0])
                cart_points.append(np.dot(shifted_frac, host.lattice.matrix))
    vor = Voronoi(np.array(cart_points))
    inv_lat    = np.linalg.inv(host.lattice.matrix)
    candidates = [np.dot(v, inv_lat) for v in vor.vertices if np.all(np.dot(v, inv_lat) >= 0) and np.all(np.dot(v, inv_lat) < 1)]
    el         = Element(int_species)
    host_sites = list(host)
    valid      = [fc for fc in candidates if min(PeriodicSite(el, fc, host.lattice).distance(s) for s in host_sites) >= min_dist]
    unique     = []
    for ps_fc in valid:
        ps = PeriodicSite(el, ps_fc, host.lattice)
        if not any(np.linalg.norm(ps.coords - PeriodicSite(el, u, host.lattice).coords) < 0.5 for u in unique):
            unique.append(ps_fc)
    return [PeriodicSite(el, fc, host.lattice) for fc in unique]


# ═════════════════════════════════════════════════════════════════════════════
# Finalise
# ═════════════════════════════════════════════════════════════════════════════

def _primary_format(files: Dict[str, str]) -> str:
    """The primary preview is the CIF (always written), as in the bulk builder."""
    return "cif" if "cif" in files else next(iter(files))


def _finalise_defects(all_results, defect_type, host_formula, out_config, metadata_path):
    if not all_results:
        raise_user_error(
            logger, "NO_DEFECTS_GENERATED",
            "No defect structures were generated. Check the species names, settings and input structure.",
        )

    primary = all_results[0]
    # Primary preview is always CIF (matterviz-friendly), like the bulk builder.
    primary_fmt      = _primary_format(primary["files"])
    primary_cif_path = primary["paths"][primary_fmt]
    primary_key      = (primary["label"], primary_fmt)

    additional_files: Dict[str, FlyteFile] = {}
    for res in all_results:
        for fmt, fpath in res["paths"].items():
            key = (res["label"], fmt)
            if key == primary_key:
                continue   # skip the file already shown as the primary preview
            additional_files[f"{res['label']}_{fmt}"] = FlyteFile(fpath)

    all_meta = [r["metadata"] for r in all_results]
    enc_xyz  = primary.get("encoded_xyz", {})
    summary  = (
        f"Defect type    : {defect_type}\n"
        f"Host formula   : {host_formula}\n"
        f"N defects      : {len(all_results)}\n"
        f"Output prefix  : {out_config.output_prefix}\n"
        f"Formats        : {out_config.output_formats}\n"
    )
    logger.info("\n%s\n  Summary\n%s\n%s", "=" * 60, "=" * 60, summary)

    _write_json_list_atomically(metadata_path, all_meta)

    return DefectOutput(
        primary_defect_file=FlyteFile(primary_cif_path),
        additional_files=additional_files,
        defect_metadata=FlyteFile(metadata_path),
        host_formula=host_formula,
        n_defects=len(all_results),
        defect_type=defect_type,
        summary=summary,
        encoded_xyz=enc_xyz,
        job_metadata=primary["metadata"],
    )


# ==================== MATTER TERMINATION RECOVERY: COMPLETED DEFECTS START ====================
class _CompletedDefects:
    """Stage each defect's files and publish them only once every file is written.

    Files are written to ``staging_dir`` and moved into ``primary_dir`` (the
    first defect's CIF) or ``additional_dir`` (everything else) as one step with
    SIGTERM/SIGINT blocked, so a recovery upload never sees half a defect.
    """

    def __init__(self, staging_dir: str, primary_dir: str, additional_dir: str):
        self.staging_dir = staging_dir
        self.primary_dir = primary_dir
        self.additional_dir = additional_dir
        self.results: List[dict] = []
        self.primary_key = None

    def commit(self, res: dict, on_committed: Callable[[], None]) -> None:
        """Move the staged files; ``on_committed`` runs before signals are unblocked."""
        previous_mask = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM, signal.SIGINT})
        try:
            if self.primary_key is None:
                self.primary_key = (res["label"], _primary_format(res["files"]))
            for fmt, staged in list(res["paths"].items()):
                target_dir = self.primary_dir if (res["label"], fmt) == self.primary_key else self.additional_dir
                final_path = os.path.join(target_dir, os.path.basename(staged))
                os.replace(staged, final_path)
                res["paths"][fmt] = final_path
            self.results.append(res)
            on_committed()
        finally:
            signal.pthread_sigmask(signal.SIG_SETMASK, previous_mask)

    def primary_path(self) -> Optional[str]:
        if not self.results:
            return None
        first = self.results[0]
        return first["paths"][_primary_format(first["files"])]

    def additional_dir_if_populated(self) -> Optional[str]:
        return self.additional_dir if os.listdir(self.additional_dir) else None


def _stop_defect_generation() -> None:
    """Defect generation runs in this Python process; the handler never returns to it."""
    logger.info("Stopping defect generation; the defect in progress is discarded.")
# ==================== MATTER TERMINATION RECOVERY: COMPLETED DEFECTS END ======================


# ═════════════════════════════════════════════════════════════════════════════
# Flyte Task
# ═════════════════════════════════════════════════════════════════════════════

@task(
    container_image=TASK_IMAGE,
    requests=_RESOURCES,
    limits=_RESOURCES,
    environment={"PYTHONUNBUFFERED": "1"},
)
def builder_defect(
    input_file:     FlyteFile,
    vacancy_params: Optional[VacancyParams]      = None,
    sub_params:     Optional[SubstitutionParams] = None,
    int_params:     Optional[InterstitialParams] = None,
    out_config:     Optional[DefectOutputConfig] = None,
    # ==================== MATTER TERMINATION RECOVERY: INPUT START ====================
    timeout_minutes: Optional[int] = None,
    checkpointing: Optional[bool] = None,
    checkpoint_interval_minutes: Optional[int] = None,
    # ==================== MATTER TERMINATION RECOVERY: INPUT END ======================
) -> DefectOutput:
    """Generate point defects on a surface slab.

    Every supplied defect family runs, in the order vacancy, substitution,
    interstitial; at least one must be supplied.

    Args:
        input_file:     Host slab structure file (POSCAR, CIF, or extxyz). Required.
        vacancy_params: Settings for vacancy defect generation. Optional, default None.
        sub_params:     Settings for substitution defect generation. Optional, default None.
        int_params:     Settings for interstitial defect generation. Optional, default None.
        out_config:     Output format and prefix settings. Optional, default None
                        (prefix "defect", formats "extxyz,vasp,cif").
        timeout_minutes: Optional[int], default None. Platform runtime; the
            backend aborts the run at this limit. Recorded only; the task never
            shortens its own runtime from it.
        checkpointing: Optional[bool], default None (disabled). When true, the
            completed defects and their metadata are uploaded periodically.
        checkpoint_interval_minutes: Optional[int], default None (60 when
            checkpointing is enabled). Must be at least 1.

    Returns:
        DefectOutput NamedTuple with:
            primary_defect_file : FlyteFile — CIF of first defect structure (matterviz preview).
            additional_files    : Dict[str, FlyteFile] — every other format / defect, named.
            defect_metadata     : FlyteFile — JSON file with per-defect metadata list.
            host_formula        : str — Chemical formula of host slab.
            n_defects           : int — Total defect structures generated.
            defect_type         : str — Type(s) of defect generated.
            summary             : str — Human-readable summary.
            encoded_xyz         : Dict[str, str] — base64+gzip extxyz of primary defect.
            job_metadata        : Dict — Full metadata dict for primary defect.
    """
    logger.info("Validating inputs.")
    _validate_checkpoint_settings(checkpointing, checkpoint_interval_minutes)

    # ==================== MATTER TERMINATION RECOVERY: SESSION START ====================
    # Handlers are installed before setup so a signal at any point is handled.
    # Before arm() a signal exits immediately without publishing anything, so
    # before_termination is only ever called once _write_termination_files
    # (defined with the output paths below) exists.
    recovery = RecoverySession(
        output_type=DefectOutput,
        logger=logger,
        termination_recovery=True,
        checkpointing=checkpointing,
        checkpoint_interval_minutes=checkpoint_interval_minutes,
        before_termination=lambda signum: _write_termination_files(
            "TASK_TERMINATED",
            "The task was terminated; completed defects were saved.",
            signum=signum,
        ),
    )
    recovery.install_termination_handlers()
    # ==================== MATTER TERMINATION RECOVERY: SESSION END ======================

    if input_file is None:
        raise_user_error(
            logger, "MISSING_INPUT_FILE",
            "Upload a host structure file before generating defects.",
        )
    if out_config is None:
        out_config = DefectOutputConfig()
    _validate_defect_settings(vacancy_params, sub_params, int_params, out_config)

    logger.info("\n%s\n  Mode: DEFECT GENERATION\n%s", "=" * 60, "=" * 60)

    host_raw     = _load_host_structure(input_file)
    host_formula = host_raw.composition.reduced_formula
    logger.info("  Host structure: %s  (%d sites)", host_formula, len(host_raw))
    _validate_targets_in_host(host_raw, vacancy_params, sub_params)

    logger.info("Preparing the calculation.")
    logger.info(
        "Timeout policy: timeout_minutes=%s; the platform owns the runtime limit.",
        timeout_minutes,
    )

    prefix    = out_config.output_prefix
    work_dir  = tempfile.mkdtemp(prefix="defect_builder_", dir=os.getcwd())
    completed = _CompletedDefects(
        staging_dir=os.path.join(work_dir, "staging"),
        primary_dir=os.path.join(work_dir, "primary_defect_file"),
        additional_dir=os.path.join(work_dir, "additional_files"),
    )
    for directory in (completed.staging_dir, completed.primary_dir, completed.additional_dir):
        os.makedirs(directory, exist_ok=True)
    defect_metadata_path = os.path.join(work_dir, f"{prefix}_metadata.json")
    job_metadata_path = os.path.join(work_dir, "metadata.json")
    requested_modes = [
        mode for mode, params in (
            ("vacancy", vacancy_params), ("substitution", sub_params), ("interstitial", int_params),
        ) if params is not None
    ]
    mode_used = []

    # ==================== MATTER TERMINATION RECOVERY: OUTPUT BINDING START ====================
    progress = {"stage": "setup", "active_defect": None}

    def _write_termination_files(error_code: str, error_message: str, signum: Optional[int] = None) -> None:
        """Describe only completed defects; the active one is reported as interrupted."""
        _write_json_list_atomically(defect_metadata_path, [r["metadata"] for r in completed.results])
        write_json_atomically(job_metadata_path, {
            "success": False,
            "error_code": error_code,
            "error_message": error_message,
            "termination_signal": signum,
            "interrupted_stage": progress["stage"],
            "interrupted_defect": progress["active_defect"],
            "requested_defect_types": requested_modes,
            "completed_defect_types": list(mode_used),
            "completed_defects": [r["label"] for r in completed.results],
            "n_completed_defects": len(completed.results),
            "host_formula": host_formula,
        })

    def _publish_runtime_failure(exc: Exception) -> None:
        if USER_ERROR_MARKER not in str(exc):
            _write_termination_files(
                "TASK_RUNTIME_FAILURE",
                f"Defect generation stopped unexpectedly ({type(exc).__name__}); completed defects were saved.",
            )
        recovery.publish_failure(exc)

    def _write_and_commit(structure, label, mode, defect_idx, meta_extra, out_config):
        progress["active_defect"] = label
        res = _write_defect(structure, label, mode, defect_idx, meta_extra, out_config,
                            completed.staging_dir)
        completed.commit(res, on_committed=lambda: progress.update(active_defect=None))
        if recovery.checkpointing:
            _write_termination_files(
                "TASK_IN_PROGRESS",
                "Defect generation was still running when this checkpoint was saved.",
            )
        return res

    # Keys are the exact NamedTuple output names. Scalars (host_formula,
    # n_defects, ...) are recovered through job_metadata/metadata.json.
    recovery.bind_outputs(
        critical=("job_metadata",),
        primary_defect_file=completed.primary_path,
        additional_files=completed.additional_dir_if_populated,
        defect_metadata=defect_metadata_path,
        job_metadata=job_metadata_path,
    )
    recovery.arm()
    # ==================== MATTER TERMINATION RECOVERY: OUTPUT BINDING END ======================

    builders = (
        ("vacancy", vacancy_params, _build_vacancies, "_v"),
        ("substitution", sub_params, _build_substitutions, "_s"),
        ("interstitial", int_params, _build_interstitials, "_i"),
    )
    all_res = []
    try:
        # ==================== MATTER TERMINATION RECOVERY: MANAGED ENGINE START ====================
        with recovery.running_engine(stop_callback=_stop_defect_generation):
            for mode, params, build, suffix in builders:
                if params is None:
                    continue
                progress["stage"] = mode
                logger.info("\n%s\n  Generating %s defects\n%s", "─" * 60, mode.upper(), "─" * 60)
                all_res.extend(build(host_raw, params, host_formula, out_config,
                                     prefix=f"{prefix}{suffix}", write_defect=_write_and_commit))
                mode_used.append(mode)
        # ==================== MATTER TERMINATION RECOVERY: MANAGED ENGINE END ======================

        progress["stage"] = "output_preparation"
        defect_type = "+".join(mode_used) if len(mode_used) > 1 else mode_used[0]
        result = _finalise_defects(all_res, defect_type, host_formula, out_config, defect_metadata_path)
    except Exception as exc:
        # ==================== MATTER TERMINATION RECOVERY: FAILURE PUBLISH START ====================
        _publish_runtime_failure(exc)
        # ==================== MATTER TERMINATION RECOVERY: FAILURE PUBLISH END ======================
        raise

    return result


# ═════════════════════════════════════════════════════════════════════════════
# Dynamic Wrapper — resource routing
# ═════════════════════════════════════════════════════════════════════════════

@dynamic
def builder_defect_dyn(
    # ==================== MATTER HARDWARE ROUTING: INPUTS START ====================
    # A whole number of cores as a string; numeric GiB values (users do not
    # enter "Gi"). This builder is CPU-only, so the GPU request must be 0.
    cpu_request: str = "2",
    mem_request: int = 8,
    gpu_request: int = 0,
    ephemeral_storage_request: int = 2,
    # ==================== MATTER HARDWARE ROUTING: INPUTS END ======================
    # Task parameters
    input_file:     FlyteFile                    = None,
    vacancy_params: Optional[VacancyParams]      = None,
    sub_params:     Optional[SubstitutionParams] = None,
    int_params:     Optional[InterstitialParams] = None,
    out_config:     Optional[DefectOutputConfig] = None,
    # ==================== MATTER TERMINATION RECOVERY: DYNAMIC INPUT START ====================
    timeout_minutes: Optional[int] = None,
    checkpointing: Optional[bool] = None,
    checkpoint_interval_minutes: Optional[int] = None,
    # ==================== MATTER TERMINATION RECOVERY: DYNAMIC INPUT END ======================
) -> DefectOutput:
    """Dynamic wrapper: applies resource overrides to builder_defect.

    Args:
        cpu_request: str, default "2". Whole number of CPU cores, e.g. "2".
        mem_request: int, default 8. Memory to request, in GiB.
        gpu_request: int, default 0. Must be 0; this builder runs on CPU only.
        ephemeral_storage_request: int, default 2. Storage to request, in GiB.
        input_file, vacancy_params, sub_params, int_params, out_config:
            passed through unchanged to builder_defect. input_file is required.
        timeout_minutes, checkpointing, checkpoint_interval_minutes:
            optional lifecycle inputs forwarded unchanged to builder_defect.

    Returns:
        DefectOutput from builder_defect with overridden resources.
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
            "GPU request must be 0; the defect builder runs on CPU only.",
        )
    if input_file is None:
        raise_user_error(
            logger, "MISSING_INPUT_FILE",
            "Upload a host structure file before generating defects.",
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

    return builder_defect(
        input_file=input_file,
        vacancy_params=vacancy_params,
        sub_params=sub_params,
        int_params=int_params,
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

    parser = argparse.ArgumentParser(description="Defect Surface Generator (Vacancy / Substitution / Interstitial)")
    parser.add_argument("--mode", required=True, choices=["vacancy", "substitution", "interstitial", "all"])
    parser.add_argument("--input-file", required=True)
    parser.add_argument("--species", default="")
    parser.add_argument("--n-jobs", type=int, default=0)
    parser.add_argument("--tol", type=float, default=0.1)
    parser.add_argument("--charge-states", default="0")
    parser.add_argument("--sub-species", default="Zr")
    parser.add_argument("--int-species", default="H")
    parser.add_argument("--frac-coords", default=None)
    parser.add_argument("--min-dist", type=float, default=1.0)
    parser.add_argument("--prefix", default="defect")
    parser.add_argument("--formats", default="extxyz,vasp,cif")
    args = parser.parse_args()

    OUT    = DefectOutputConfig(output_prefix=args.prefix, output_formats=args.formats)
    kwargs = dict(input_file=FlyteFile(args.input_file), out_config=OUT)

    if args.mode in ("vacancy", "all"):
        kwargs["vacancy_params"] = VacancyParams(species=args.species, n_jobs=args.n_jobs,
                                                 charge_states=args.charge_states, tol=args.tol)
    if args.mode in ("substitution", "all"):
        kwargs["sub_params"] = SubstitutionParams(species=args.species, sub_species=args.sub_species,
                                                  n_jobs=args.n_jobs, charge_states=args.charge_states,
                                                  tol=args.tol)
    if args.mode in ("interstitial", "all"):
        kwargs["int_params"] = InterstitialParams(int_species=args.int_species, frac_coords=args.frac_coords,
                                                  n_jobs=args.n_jobs, min_dist=args.min_dist,
                                                  charge_states=args.charge_states)

    r = builder_defect(**kwargs)
    print(f"\n{'='*60}")
    print(f"  OK  {r.host_formula}  |  type={r.defect_type}  |  n={r.n_defects}")
    print(f"{'='*60}")
