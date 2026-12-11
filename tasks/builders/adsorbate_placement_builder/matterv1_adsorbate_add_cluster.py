"""
Adsorbate placement on periodic slabs and finite clusters/nanoparticles.

This is a superset of matterv1_adsorbate_add.py that also supports finite
clusters / nanoparticles (non-periodic structures — no lattice, pbc=False),
in addition to the original periodic slabs. The two files are kept separate
on purpose: matterv1_adsorbate_add.py is left untouched as the proven slab-only
baseline; this file adds cluster support alongside it.

Why slabs needed a different code path than clusters
------------------------------------------------------
The original script leans on pymatgen's AdsorbateSiteFinder, which assumes a
periodic 2D slab with a single surface normal along +z. That has no meaning
for a finite cluster (e.g. a faceted Au nanoparticle) — there is no "top of
the cell," and each surface atom has its own outward direction.

Cluster site-finding here uses scipy's ConvexHull, but *only* for the facet
planes/normals — not for `hull.vertices` directly. For an idealized
crystalline nanoparticle (flat {111}/{100}-type facets), most true surface
atoms sit exactly coplanar with a facet, not at a hull-defining corner, so
qhull silently drops them from `.vertices` (verified against a real 201-atom
Au cluster: only 24/201 atoms showed up in `hull.vertices`, vs. 122/201 true
surface atoms found by checking which atoms lie within a small tolerance of
*any* facet plane). So surface atoms are found by plane-proximity instead,
and bridge/hollow sites are built from a nearest-neighbor graph among those
surface atoms (not from the hull's own triangulation, which produces
arbitrary long/thin triangles across flat facets when most points are
coplanar).

geometry is REQUIRED ("slab" or "cluster") — there is no auto-detection.
An earlier version tried to auto-detect from whether the file has a real
periodic cell, but that's unreliable: a cluster exported to a periodic-format
file (e.g. a nanoparticle saved as .cif, which requires *some* cell block —
typically a padding box around the atoms) has a perfectly valid, non-singular
cell, so it silently passes as a periodic slab. Verified directly: padding the
real 201-atom Au cluster into a CIF-style box and running auto-detect on it
classified it as "slab" and placed the adsorbate above whatever atom happened
to have the highest z-coordinate in the padding box — no error, just a
structurally wrong result. Since these outputs feed further calculations,
geometry must be stated explicitly rather than guessed.

Termination recovery: every placed structure (one site/height/orientation
combination) is written to a staging folder and moved into the published
structure folder only once all of its files are complete. On manual or
backend abort (SIGTERM), placement stops and the completed structures, the
first completed structure, and a ``metadata.json`` (completed and interrupted
structures) are uploaded to
``partial_results/<execution_id>/<node_id>/<output_name>/``. Optional
periodic checkpointing is disabled by default.

# For Local Testing with Docker (run from this task's folder)
docker run -it --rm \
  -v $(pwd):/workspace \
  -v "$(git rev-parse --show-toplevel)/common/utils":/utils \
  -w /workspace \
  guptag13/slab:v5 \
  /bin/bash -c 'export PYTHONPATH=$PYTHONPATH:/; exec /bin/bash'

# Then inside the container:
python matterv1_adsorbate_add_cluster.py --slab <structure file> --geometry slab

# For Registration (from the repository root; packs the task with common/utils)
common/dev/register.sh tasks/builder/adsorbate_placement_builder/matterv1_adsorbate_add_cluster.py
"""

from __future__ import annotations

import base64
import gzip
import json
import math
import os
import shutil
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Dict, List, NamedTuple, Optional, Tuple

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

if TYPE_CHECKING:
    import numpy as np
    from ase import Atoms as AseAtoms
    from pymatgen.core import Molecule, Structure

logger = get_task_logger(__name__)


# ── Flyte resources ───────────────────────────────────────────────────────────
TASK_IMAGE = "REGISTRY/matter-flyte-tasks/slab_cpu:v1"
_RESOURCES = Resources(cpu="2", mem="8Gi")

# Local folders, relative to the task's working directory. Structures are
# written in STAGING and moved to STRUCTURES only once all their files exist,
# so the recoverable structure folder never holds a half-written structure.
OUTPUT_ROOT = "adsorbate_placement"
_STAGING_DIR_NAME = "staging"
_STRUCTURES_DIR_NAME = "structures"
_METADATA_FILE_NAME = "metadata.json"
# Prefix, adsorbate and site-element text become part of every output file
# name, so each is kept short enough for one file-name component.
_MAX_LABEL_LENGTH = 64


# ── Fallback adsorbate library ────────────────────────────────────────────────
_FALLBACK_ADSORBATE_NAMES = ("CO", "OH", "H")


def _fallback_adsorbates() -> Dict[str, Molecule]:
    from pymatgen.core import Molecule

    return {
        "CO": Molecule(["C", "O"], [[0, 0, 0], [0, 0, 1.15]]),
        "OH": Molecule(["O", "H"], [[0, 0, 0], [0, 0, 0.97]]),
        "H":  Molecule(["H"],      [[0, 0, 0]]),
    }


# ase.build.molecule() atom ordering doesn't always match the chemically correct
# surface-bonding atom (get_adsorbate() anchors through index 0). Verified against
# a real placement: ASE's g2 "CO" entry is ordered [O, C], so without this override
# the molecule bonds through oxygen and carbon lands well inside typical bonding
# distance of the surface. CO binds metal surfaces through carbon (Blyholder model)
# in essentially all cases, so it's safe to force here. Other common adsorbates
# (NO, OH, H2O, NH3, CO2, CH4) were checked and their default ASE ordering already
# anchors through the correct atom, so they're left alone.
_ANCHOR_ATOM_OVERRIDE: Dict[str, str] = {
    "CO": "C",
}

SITE_TYPE_KEYS    = ("ontop", "bridge", "hollow")
ORIENTATION_KEYS  = ("vertical", "horizontal", "tilted", "all")
GEOMETRY_KEYS     = ("slab", "cluster")

_ORIENT_SPEC: Dict[str, tuple] = {
    "vertical":   ([1, 0, 0],   0, "axis along surface normal (z-up for slabs, local outward normal for clusters)"),
    "horizontal": ([1, 0, 0],  90, "axis flat in the local surface tangent plane"),
    "tilted":     ([1, 0, 0],  45, "axis at 45 deg to the surface normal"),
}

FORMAT_MAP: Dict[str, tuple] = {
    "vasp":   ("_POSCAR", "poscar"),
    "cif":    (".cif",    "cif"),
    "extxyz": (".extxyz", "extxyz"),
    "xyz":    (".xyz",    "xyz"),
}
_PERIODIC_FORMATS = {"vasp", "cif"}  # need a real (padded, for clusters) cell to write
# Slab structures are written with pymatgen's Structure.to(), which accepts
# only these two of FORMAT_MAP's formats (it rejects "extxyz" and "xyz").
_SLAB_FORMATS = ("vasp", "cif")


# ═════════════════════════════════════════════════════════════════════════════
# Input / Output dataclasses
# ═════════════════════════════════════════════════════════════════════════════

@dataclass
class AdsorbateParams:
    """
    adsorbate    : ase.build.molecule name, element symbol, or built-in (CO/OH/H).
    site_type    : ontop | bridge | hollow
    site_element : element(s) nearest to the desired site for alloys/MXenes.
                   Leave blank ("") to accept any site of site_type.
                   Examples: "Mo" (ontop-Mo), "Mo,Ti" (bridge-Mo/Ti).
    height       : adsorption height(s) in Angstrom above the topmost slab atom
                   (slab) or above the site along its local outward normal (cluster).
                   Single: "2.0"  |  Sweep: "1.9,2.0,2.1"
    orientation  : vertical | horizontal | tilted | all
    geometry     : REQUIRED — "slab" or "cluster". No auto-detection: a cluster
                   saved in a periodic-format file (e.g. a nanoparticle exported
                   to .cif, which requires *some* cell block) can silently pass
                   as a periodic slab, giving a wrong placement with no error.
                   Since these structures feed further calculations, geometry
                   must be stated explicitly rather than guessed.
    all_symmetric_sites : if False (default), place on just the first matching
                   site of site_type (legacy single-site behavior). If True,
                   place one structure per *symmetrically distinct* matching
                   site instead of every raw candidate — e.g. a 201-atom
                   cuboctahedral Au cluster has 122 raw "ontop" surface atoms,
                   but only 6 are symmetrically distinct under its Oh point
                   group (orbit sizes 6/8/12/24/24/48, verified to sum to 122);
                   this generates 6 structures, not 122 or just 1. For slabs,
                   this uses pymatgen's own symmetry-reduced site list (no
                   extra computation needed there). Each output's manifest
                   entry records orbit_size (how many equivalent copies the
                   representative stands in for).
    combine_into_single_structure : if False (default), each matching site
                   becomes its own separate output structure (one adsorbate
                   each). If True, ALL matching sites are filled at once in a
                   SINGLE combined structure per height/orientation — e.g.
                   all_symmetric_sites=True + combine_into_single_structure=True
                   with site_type="ontop" on the 201-atom Au cluster places
                   all 6 symmetrically distinct CO's (representing all 122
                   ontop positions) onto one structure, not 6 separate files.
                   Has no effect when only one site matches (nothing to
                   combine). The manifest entry records n_sites_used and
                   sites_used (coords/normal/orbit_size per site placed).
    coverage_percent : only used when combine_into_single_structure=True.
                   100 (default) = every matching site gets filled. A lower
                   value (e.g. 50) fills only that percentage of sites, chosen
                   via farthest-point sampling so they're spread evenly across
                   the surface rather than bunched together — e.g. 50% of 122
                   ontop sites on the 201-atom Au cluster places ~61 adsorbates,
                   30% places ~37. Rounds to the nearest whole site count.
    """
    adsorbate:    str = "CO"
    site_type:    str = "ontop"
    site_element: str = ""
    height:       str = "2.0"
    orientation:  str = "vertical"
    geometry:     str = ""   # placeholder only — dataclass field-ordering requires a
                             # default; the task validates this is "slab"/"cluster"
                             # and raises otherwise. Never rely on this default.
    all_symmetric_sites: bool = False
    combine_into_single_structure: bool = False
    coverage_percent: float = 100.0


@dataclass
class ClusterSiteParams:
    """
    Advanced tuning for cluster surface/site detection. Defaults were validated
    against a real 201-atom faceted Au nanoparticle and should work for most
    metallic clusters without changes.

    surface_eps_frac   : an atom counts as "on the surface" if it lies within
                          (surface_eps_frac * nearest_neighbor_distance) of any
                          convex-hull facet plane. Must stay well below the
                          smallest interlayer spacing (~0.7x NN distance) or
                          subsurface atoms will be misclassified as surface.
    neighbor_cutoff_frac: surface atoms within (neighbor_cutoff_frac *
                          nearest_neighbor_distance) of each other are treated
                          as adjacent when building bridge (pairs) and hollow
                          (mutually-adjacent triplets) sites.
    symmetry_tol       : Cartesian distance tolerance (Angstrom) used only when
                          AdsorbateParams.all_symmetric_sites=True. Two candidate
                          sites are considered symmetry-equivalent if a point-group
                          operation maps one onto the other within this tolerance.
                          Verified stable across 0.01-0.5 on a real 201-atom Au
                          cluster (all gave the same Oh point group, 48 operations).
    """
    surface_eps_frac:    float = 0.25
    neighbor_cutoff_frac: float = 1.15
    symmetry_tol:        float = 0.3


@dataclass
class AdsorbateOutputConfig:
    """Output format and prefix settings."""
    output_prefix:  str  = "ads"
    output_formats: str  = "vasp,cif"
    write_metadata: bool = True


# ═════════════════════════════════════════════════════════════════════════════
# Output NamedTuple
# ═════════════════════════════════════════════════════════════════════════════

class AdsorbateOutput(NamedTuple):
    primary_structure:   FlyteFile
    all_structure_files: Dict[str, FlyteFile]
    manifest:            List[Dict]
    host_formula:        str
    adsorbate_name:      str
    n_structures:        int
    summary:             str
    encoded_xyz:         Dict[str, str]
    job_metadata:        Dict            # renamed from 'metadata' (Flyte reserved keyword)
    geometry_used:       str             # echoes the required ads_params.geometry ("slab" or "cluster")


# ═════════════════════════════════════════════════════════════════════════════
# Input validation (all of it runs before recovery is armed)
# ═════════════════════════════════════════════════════════════════════════════

def _is_whole_number(value, minimum: int) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= minimum


def _is_finite_number(value) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(value)


def _is_safe_label(value, allow_empty: bool) -> bool:
    """Accept text that can be embedded in a single file-name component."""
    if not isinstance(value, str) or len(value) > _MAX_LABEL_LENGTH:
        return False
    if not value.strip():
        # A blank site_element means "any element"; a blank prefix is legal.
        return allow_empty
    if "/" in value or "\\" in value:
        return False
    return all(ord(character) >= 32 and ord(character) != 127 for character in value)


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


def _resolve_settings(ads_params, cluster_site_params, out_config):
    """None selects each settings group's defaults; anything else must be that group."""
    ads_params = AdsorbateParams() if ads_params is None else ads_params
    cluster_site_params = ClusterSiteParams() if cluster_site_params is None else cluster_site_params
    out_config = AdsorbateOutputConfig() if out_config is None else out_config
    if not isinstance(ads_params, AdsorbateParams):
        raise_user_error(logger, "INVALID_ADSORBATE_PARAMS", "Adsorbate settings could not be read.")
    if not isinstance(cluster_site_params, ClusterSiteParams):
        raise_user_error(logger, "INVALID_CLUSTER_SITE_PARAMS", "Cluster site settings could not be read.")
    if not isinstance(out_config, AdsorbateOutputConfig):
        raise_user_error(logger, "INVALID_OUTPUT_CONFIG", "Output settings could not be read.")
    return ads_params, cluster_site_params, out_config


def _validate_placement_choices(ads_params: AdsorbateParams) -> None:
    if ads_params.geometry not in GEOMETRY_KEYS:
        raise_user_error(
            logger, "INVALID_GEOMETRY",
            "geometry must be set to slab or cluster. It is never detected automatically, "
            "because a cluster saved in a periodic file can look like a slab.",
        )
    if ads_params.site_type not in SITE_TYPE_KEYS:
        raise_user_error(logger, "INVALID_SITE_TYPE", "site_type must be ontop, bridge or hollow.")
    if ads_params.orientation not in ORIENTATION_KEYS:
        raise_user_error(
            logger, "INVALID_ORIENTATION",
            "orientation must be vertical, horizontal, tilted or all.",
        )
    if not _is_finite_number(ads_params.coverage_percent) or not (
        0.0 < ads_params.coverage_percent <= 100.0
    ):
        raise_user_error(
            logger, "INVALID_COVERAGE_PERCENT",
            "coverage_percent must be greater than 0 and at most 100.",
        )
    if not isinstance(ads_params.all_symmetric_sites, bool) or not isinstance(
        ads_params.combine_into_single_structure, bool
    ):
        raise_user_error(
            logger, "INVALID_ADSORBATE_PARAMS",
            "all_symmetric_sites and combine_into_single_structure must be true or false.",
        )
    if not _is_safe_label(ads_params.adsorbate, allow_empty=False):
        raise_user_error(
            logger, "UNKNOWN_ADSORBATE",
            "Adsorbate must be an ASE molecule name, an element symbol, or one of CO, OH, H.",
        )
    if not _is_safe_label(ads_params.site_element, allow_empty=True):
        raise_user_error(
            logger, "INVALID_SITE_ELEMENT",
            "site_element must be blank or element symbols separated by commas, "
            "with no path separators.",
        )


def _validated_heights(height) -> List[float]:
    message = "height must be one or more finite numbers in Angstrom separated by commas, e.g. 1.9,2.0,2.1."
    if not isinstance(height, str):
        raise_user_error(logger, "INVALID_HEIGHT", message)
    try:
        heights = _parse_heights(height)
    except ValueError:
        heights = []
    if not heights or not all(math.isfinite(value) for value in heights):
        raise_user_error(logger, "INVALID_HEIGHT", message)
    return heights


def _validated_formats(out_config: AdsorbateOutputConfig, geometry: str) -> List[str]:
    if not _is_safe_label(out_config.output_prefix, allow_empty=True):
        raise_user_error(
            logger, "INVALID_OUTPUT_PREFIX",
            "output_prefix must be at most 64 characters with no path separators.",
        )
    if not isinstance(out_config.write_metadata, bool):
        raise_user_error(logger, "INVALID_OUTPUT_CONFIG", "write_metadata must be true or false.")
    if not isinstance(out_config.output_formats, str):
        raise_user_error(
            logger, "INVALID_OUTPUT_FORMATS",
            "output_formats must list vasp, cif, extxyz or xyz separated by commas.",
        )
    formats = [f.strip() for f in out_config.output_formats.split(",")]
    if any(fmt not in FORMAT_MAP for fmt in formats):
        raise_user_error(
            logger, "INVALID_OUTPUT_FORMATS",
            "output_formats must list vasp, cif, extxyz or xyz separated by commas.",
        )
    if geometry == "slab" and any(fmt not in _SLAB_FORMATS for fmt in formats):
        raise_user_error(
            logger, "UNSUPPORTED_OUTPUT_FORMAT",
            "Slab structures can be written only as vasp or cif. Use extxyz or xyz with geometry cluster.",
        )
    return formats


def _validate_cluster_site_params(params: ClusterSiteParams) -> None:
    values = (params.surface_eps_frac, params.neighbor_cutoff_frac, params.symmetry_tol)
    if not all(_is_finite_number(value) and value > 0 for value in values):
        raise_user_error(
            logger, "INVALID_CLUSTER_SITE_PARAMS",
            "surface_eps_frac, neighbor_cutoff_frac and symmetry_tol must be positive numbers.",
        )


def _read_host_atoms(local_path: str):
    try:
        raw_atoms, is_periodic = _load_any(local_path)
    except Exception:
        # MATTER ERROR HANDLING: ASE raises many exception types for an
        # unreadable or unsupported upload; each one is a bad user file here.
        raw_atoms, is_periodic = None, False
    if raw_atoms is None or len(raw_atoms) == 0:
        raise_user_error(
            logger, "INVALID_STRUCTURE_FILE",
            "The host structure file could not be read. Upload a POSCAR, CIF, extxyz or xyz file.",
        )
    return raw_atoms, is_periodic


def _read_slab(local_path: str):
    try:
        return _load_structure(local_path)
    except Exception:
        # MATTER ERROR HANDLING: pymatgen and the ASE fallback both failed on
        # a file ASE could already open; it is still an unusable upload.
        raise_user_error(
            logger, "INVALID_STRUCTURE_FILE",
            "The host structure file could not be read as a periodic slab.",
        )


def _load_adsorbate(name: str):
    try:
        return get_adsorbate(name)
    except ValueError:
        raise_user_error(
            logger, "UNKNOWN_ADSORBATE",
            "Adsorbate must be an ASE molecule name, an element symbol, or one of CO, OH, H.",
        )


def _wanted_elements(site_element: str) -> List[str]:
    """The site_element parsing used by both site matchers."""
    return (sorted(e.strip() for e in site_element.replace(" ", ",").split(",") if e.strip())
            if site_element.strip() else [])


def _requested_site_available(
    available_sites: Dict[str, List[str]], ads_params: AdsorbateParams, geometry: str,
) -> bool:
    """Pre-check the site request against the labels already found for this host.

    The labels use the same site search and element matching as placement,
    except for the slab full-coverage mode (combine without symmetry
    reduction), which searches a larger unreduced site list. There only the
    site type is checked here; placement still checks the elements.
    """
    labels = available_sites.get(ads_params.site_type) or []
    if not labels:
        return False
    wanted = _wanted_elements(ads_params.site_element)
    slab_full_coverage = (
        geometry == "slab"
        and ads_params.combine_into_single_structure
        and not ads_params.all_symmetric_sites
    )
    if not wanted or slab_full_coverage:
        return True
    return f"{ads_params.site_type}-{'/'.join(wanted)}" in labels


def _raise_no_matching_site(available_sites: Dict[str, List[str]]) -> None:
    logger.info("Available sites: %s", available_sites)
    raise_user_error(
        logger, "NO_MATCHING_SITE",
        "No site of the requested type and element(s) was found on this structure. "
        "Check site_type and site_element against the available sites in the log.",
    )


# ═════════════════════════════════════════════════════════════════════════════
# Shared helpers (unchanged from matterv1_adsorbate_add.py)
# ═════════════════════════════════════════════════════════════════════════════

def _parse_heights(height_str: str) -> List[float]:
    return [float(x.strip()) for x in height_str.replace(",", " ").split()]


def _load_structure(path: str) -> Structure:
    from pymatgen.core import Structure
    from pymatgen.io.ase import AseAtomsAdaptor

    try:
        return Structure.from_file(path)
    except Exception:
        from ase.io import read as ase_read
        return AseAtomsAdaptor.get_structure(ase_read(path))


def _encode_file(path: str) -> str:
    with open(path, "rb") as fh:
        return base64.b64encode(gzip.compress(fh.read())).decode()


def _pmg_to_ase(mol: Molecule) -> AseAtoms:
    from ase import Atoms as AseAtoms

    return AseAtoms(symbols=[str(s.specie) for s in mol], positions=mol.cart_coords)


def _ase_to_pmg(atoms: AseAtoms) -> Molecule:
    from pymatgen.core import Molecule

    return Molecule(species=list(atoms.get_chemical_symbols()), coords=atoms.get_positions().tolist())


def get_adsorbate(name: str) -> Molecule:
    """Load adsorbate: tries ASE database -> fallback dict -> single-atom symbol.
    The first atom becomes the anchor bonded to the surface; _ANCHOR_ATOM_OVERRIDE
    corrects known cases where ase.build.molecule()'s atom ordering doesn't match
    the chemically correct bonding atom (e.g. ASE's g2 'CO' entry lists O before C)."""
    from ase.build import molecule as ase_molecule
    from pymatgen.core import Molecule

    try:
        atoms = ase_molecule(name)
        anchor_symbol = _ANCHOR_ATOM_OVERRIDE.get(name)
        if anchor_symbol is not None:
            symbols = atoms.get_chemical_symbols()
            if anchor_symbol not in symbols:
                raise ValueError(f"Anchor override element '{anchor_symbol}' not found in '{name}'.")
            anchor_idx = symbols.index(anchor_symbol)
            order = [anchor_idx] + [i for i in range(len(atoms)) if i != anchor_idx]
            atoms = atoms[order]
        atoms.positions -= atoms.positions[0]
        mol = _ase_to_pmg(atoms)
        logger.info("Adsorbate '%s' loaded from ase.build.molecule (%d atom(s)); anchor=%s", name, len(mol), mol[0].specie)
        return mol
    except Exception:
        pass
    fallback_adsorbates = _fallback_adsorbates()
    if name in fallback_adsorbates:
        mol = fallback_adsorbates[name]
        logger.info("Adsorbate '%s' loaded from built-in library (%d atom(s))", name, len(mol))
        return mol
    try:
        mol = Molecule([name], [[0, 0, 0]])
        logger.info("Adsorbate '%s' treated as single atom", name)
        return mol
    except Exception:
        pass
    raise ValueError(
        f"Unknown adsorbate '{name}'. "
        f"Pass an ase.build.molecule name (CO, H2O, NH3, ...), element symbol, "
        f"or built-in: {list(_FALLBACK_ADSORBATE_NAMES)}"
    )


def _rotation_matrix(axis, angle_deg: float) -> np.ndarray:
    """Rodrigues' rotation formula: rotation matrix for `angle_deg` about `axis`."""
    import numpy as np

    angle = np.deg2rad(angle_deg)
    axis  = np.asarray(axis, dtype=float)
    axis /= np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)


def _rotate_molecule(atoms: AseAtoms, axis: list, angle_deg: float) -> AseAtoms:
    atoms = atoms.copy()
    R = _rotation_matrix(axis, angle_deg)
    atoms.positions = atoms.positions @ R.T
    return atoms


def _build_oriented_molecules(base_mol: Molecule, orientation: str) -> List[tuple]:
    if len(base_mol) == 1:
        return [("vertical", base_mol.copy())]
    keys     = list(_ORIENT_SPEC.keys()) if orientation == "all" else [orientation]
    base_ase = _pmg_to_ase(base_mol)
    result   = []
    for key in keys:
        axis, angle, desc = _ORIENT_SPEC[key]
        rotated = _rotate_molecule(base_ase, axis, angle)
        result.append((key, _ase_to_pmg(rotated)))
        # MATTER LOGGING: debug only; cluster placement calls this once per site.
        logger.debug("Orientation [%s]: %s", key, desc)
    return result


# ═════════════════════════════════════════════════════════════════════════════
# Periodicity detection / loading
# ═════════════════════════════════════════════════════════════════════════════

def _is_periodic(atoms: AseAtoms) -> bool:
    import numpy as np

    if not np.any(atoms.pbc):
        return False
    vol = abs(np.linalg.det(np.asarray(atoms.cell)))
    return vol > 1e-6


def _load_any(path: str) -> Tuple[AseAtoms, bool]:
    """Reads the structure once via ASE and reports whether it has a real periodic cell."""
    from ase.io import read as ase_read

    atoms = ase_read(path)
    return atoms, _is_periodic(atoms)


# ═════════════════════════════════════════════════════════════════════════════
# Slab site-finding (site discovery/labeling unchanged from matterv1_adsorbate_add.py;
# site selection below now returns a list to support all_symmetric_sites)
# ═════════════════════════════════════════════════════════════════════════════

def _site_nearest_elements(slab, site_coords, n_nearest, z_tol=3.0):
    import numpy as np

    z_max = max(s.coords[2] for s in slab)
    surf  = [(s, np.linalg.norm(s.coords[:2] - site_coords[:2]))
             for s in slab if s.coords[2] >= z_max - z_tol]
    surf.sort(key=lambda x: x[1])
    return sorted(str(s.specie) for s, _ in surf[:n_nearest])


def _n_nearest_for_site_type(site_type: str) -> int:
    return {"ontop": 1, "bridge": 2, "hollow": 3}.get(site_type, 1)


def list_available_sites(slab: Structure) -> Dict[str, List[str]]:
    import numpy as np
    from pymatgen.analysis.adsorption import AdsorbateSiteFinder

    asf       = AdsorbateSiteFinder(slab)
    all_sites = asf.find_adsorption_sites()
    n_near    = _n_nearest_for_site_type
    result: Dict[str, List[str]] = {}
    for stype, coords_list in all_sites.items():
        if stype == "all":
            continue
        labels = []
        for coords in coords_list:
            elems = _site_nearest_elements(slab, np.array(coords), n_near(stype))
            labels.append(f"{stype}-{'/'.join(elems)}")
        result[stype] = labels
    return result


def _select_coverage_subset(coords: np.ndarray, coverage_percent: float) -> List[int]:
    """Farthest-point sampling: greedily picks the subset of `coords` that is
    spread out as evenly as possible (each new pick maximizes its minimum
    distance to everything already picked). Used to choose a physically
    reasonable partial-coverage subset (e.g. 50% of 122 ontop sites -> 61
    sites spread across the whole surface, not 61 sites bunched together).

    coverage_percent=100 (or n<=1) returns every index unchanged.
    """
    import numpy as np

    n = len(coords)
    if coverage_percent >= 100.0 or n <= 1:
        return list(range(n))
    k = max(1, round(coverage_percent / 100.0 * n))
    if k >= n:
        return list(range(n))

    selected = [0]
    dists = np.linalg.norm(coords - coords[0], axis=1)
    for _ in range(1, k):
        next_idx = int(np.argmax(dists))
        selected.append(next_idx)
        dists = np.minimum(dists, np.linalg.norm(coords - coords[next_idx], axis=1))
    return sorted(selected)


def _get_matching_sites(slab, asf, site_type, site_element, all_symmetric_sites: bool,
                         combine_into_single_structure: bool = False,
                         coverage_percent: float = 100.0) -> List[np.ndarray]:
    """Returns the candidate site coords to place an adsorbate on. Three modes:

    all_symmetric_sites=False, combine_into_single_structure=False (default):
        just the first element-matching site (legacy single-site behavior).
    all_symmetric_sites=True:
        every element-matching site pymatgen's own AdsorbateSiteFinder returned
        (it already symmetry-reduces via the slab's space group internally —
        no extra reduction needed here). Used whether combining or not.
    all_symmetric_sites=False, combine_into_single_structure=True:
        every raw element-matching candidate with symmetry reduction disabled
        (symm_reduce=0) — true full coverage, not just the reduced set.
    """
    import numpy as np

    all_sites = asf.find_adsorption_sites(symm_reduce=0 if (combine_into_single_structure and not all_symmetric_sites) else 1e-2)
    if site_type not in all_sites or len(all_sites[site_type]) == 0:
        _raise_no_matching_site(list_available_sites(slab))
    n_near      = _n_nearest_for_site_type(site_type)
    want_elems  = (sorted(e.strip() for e in site_element.replace(" ", ",").split(",") if e.strip())
                   if site_element.strip() else [])

    matches: List[np.ndarray] = []
    for coords in all_sites[site_type]:
        coords = np.array(coords)
        elems  = _site_nearest_elements(slab, coords, n_near)
        if not want_elems or elems == want_elems:
            matches.append(coords)

    if not matches:
        _raise_no_matching_site(list_available_sites(slab))

    if not all_symmetric_sites and not combine_into_single_structure:
        logger.info("Selected site: %s at %s", site_type, matches[0].round(3))
        return [matches[0]]

    if not all_symmetric_sites:
        logger.info("Using all %d raw candidate '%s' site(s) (full coverage, symm_reduce disabled)", len(matches), site_type)
    else:
        logger.info("Found %d symmetrically distinct '%s' site(s) (pymatgen symm_reduce)", len(matches), site_type)
        for i, c in enumerate(matches):
            logger.info("site[%d]: at %s", i, c.round(3))

    if combine_into_single_structure and coverage_percent < 100.0:
        coords_arr = np.array(matches)
        idxs = _select_coverage_subset(coords_arr, coverage_percent)
        kept = [matches[i] for i in idxs]
        logger.info("Coverage %.0f%% requested -> %d/%d site(s) selected (evenly spread, farthest-point sampling)",
                    coverage_percent, len(kept), len(matches))
        return kept

    return matches


# ═════════════════════════════════════════════════════════════════════════════
# Cluster site-finding (NEW)
#
# ConvexHull is used only for facet planes/normals. Surface atoms are found by
# plane-proximity (not hull.vertices — see module docstring for why that
# undercounts badly on faceted crystalline clusters). bridge/hollow sites come
# from a nearest-neighbor graph among those surface atoms.
# ═════════════════════════════════════════════════════════════════════════════

def _nn_distance(positions: np.ndarray) -> float:
    import numpy as np
    from scipy.spatial import cKDTree

    tree = cKDTree(positions)
    d2, _ = tree.query(positions, k=2)
    return float(np.median(d2[:, 1]))


def _find_cluster_adsorption_sites(
    mol: Molecule, params: ClusterSiteParams
) -> Dict[str, List[dict]]:
    import numpy as np
    from scipy.spatial import ConvexHull, cKDTree

    positions = mol.cart_coords
    symbols   = [str(s.specie) for s in mol]

    if len(positions) < 4:
        raise_user_error(
            logger, "CLUSTER_TOO_SMALL",
            "A cluster needs at least 4 non-coplanar atoms for surface site detection.",
        )
    try:
        hull = ConvexHull(positions)
    except Exception:
        # MATTER ERROR HANDLING: qhull reports a flat or degenerate cluster
        # with its own exception type; the raw text is not shown to the user.
        raise_user_error(
            logger, "CLUSTER_HULL_FAILED",
            "Could not find the cluster surface. The atoms may be coplanar or collinear.",
        )

    nn_dist = _nn_distance(positions)
    eps     = params.surface_eps_frac * nn_dist
    cutoff  = params.neighbor_cutoff_frac * nn_dist

    normals = hull.equations[:, :3]
    offsets = hull.equations[:, 3]
    plane_dist = np.abs(positions @ normals.T + offsets[None, :])   # (n_atoms, n_facets)
    near_mask  = plane_dist < eps
    is_surface = near_mask.any(axis=1)
    surf_idx   = np.where(is_surface)[0]

    if len(surf_idx) == 0:
        raise_user_error(
            logger, "NO_SURFACE_ATOMS",
            "No surface atoms detected. Try increasing cluster_site_params.surface_eps_frac.",
        )

    com = positions.mean(axis=0)
    surf_normal: Dict[int, np.ndarray] = {}
    for i in surf_idx:
        facets = np.where(near_mask[i])[0]
        n = normals[facets].mean(axis=0)
        norm = np.linalg.norm(n)
        if norm > 1e-6:
            n = n / norm
        else:
            r = positions[i] - com
            n = r / np.linalg.norm(r)
        surf_normal[int(i)] = n

    ontop: List[dict] = [
        {
            "coords": positions[i], "normal": surf_normal[i],
            "atoms": [int(i)], "elements": [symbols[i]],
        }
        for i in surf_idx
    ]

    surf_tree = cKDTree(positions[surf_idx])
    pairs = surf_tree.query_pairs(r=cutoff)  # indices are into surf_idx, not the full atom list

    def _avg_normal(local_idxs):
        n = np.mean([surf_normal[int(surf_idx[k])] for k in local_idxs], axis=0)
        norm = np.linalg.norm(n)
        return n / norm if norm > 1e-6 else n

    bridge: List[dict] = []
    for a, b in pairs:
        i, j = int(surf_idx[a]), int(surf_idx[b])
        bridge.append({
            "coords": (positions[i] + positions[j]) / 2.0,
            "normal": _avg_normal([a, b]),
            "atoms": [i, j], "elements": sorted([symbols[i], symbols[j]]),
        })

    adj: Dict[int, set] = {}
    for a, b in pairs:
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)

    triangles = set()
    for a, b in pairs:
        for c in adj.get(a, set()) & adj.get(b, set()):
            triangles.add(tuple(sorted((a, b, c))))

    hollow: List[dict] = []
    for a, b, c in triangles:
        i, j, k = int(surf_idx[a]), int(surf_idx[b]), int(surf_idx[c])
        hollow.append({
            "coords": positions[[i, j, k]].mean(axis=0),
            "normal": _avg_normal([a, b, c]),
            "atoms": [i, j, k], "elements": sorted([symbols[i], symbols[j], symbols[k]]),
        })

    return {"ontop": ontop, "bridge": bridge, "hollow": hollow}


def list_available_cluster_sites(mol: Molecule, params: ClusterSiteParams) -> Dict[str, List[str]]:
    sites = _find_cluster_adsorption_sites(mol, params)
    return {
        stype: sorted({f"{stype}-{'/'.join(s['elements'])}" for s in entries})
        for stype, entries in sites.items()
    }


def _reduce_sites_by_symmetry(mol: Molecule, sites: List[dict], tol: float) -> List[dict]:
    """Groups candidate sites into point-group symmetry orbits (using the
    cluster's own molecular point group, e.g. Oh/Ih/Td/C1) and returns one
    representative per orbit, each tagged with orbit_size (the degeneracy —
    how many equivalent copies of that site exist on the cluster).

    Verified against a real 201-atom faceted Au nanoparticle: Oh point group
    (48 operations) detected robustly across tol=0.01-0.5; reduces 122 raw
    ontop candidates to 6 distinct orbits (sizes 6/8/12/24/24/48, summing back
    to 122), 336 raw bridge candidates to 9 orbits, 192 raw hollow to 6.
    """
    import numpy as np
    from pymatgen.symmetry.analyzer import PointGroupAnalyzer

    if not sites:
        return []
    try:
        pga = PointGroupAnalyzer(mol, tolerance=tol)
        ops = pga.get_symmetry_operations()
    except Exception as e:
        logger.warning("Point-group analysis failed (%s); using all %d candidate site(s) unreduced.",
                       type(e).__name__, len(sites))
        return [dict(s, orbit_size=1) for s in sites]

    com    = np.array(mol.center_of_mass)
    coords = np.array([s["coords"] for s in sites])
    used   = np.zeros(len(sites), dtype=bool)
    representatives: List[dict] = []

    for i in range(len(sites)):
        if used[i]:
            continue
        p = coords[i] - com
        orbit = {i}
        for op in ops:
            pt = op.operate(p) + com
            dists = np.linalg.norm(coords - pt, axis=1)
            orbit.update(int(m) for m in np.where(dists < tol)[0])
        for m in orbit:
            used[m] = True
        rep = dict(sites[i])
        rep["orbit_size"] = len(orbit)
        representatives.append(rep)

    return representatives


def _get_matching_cluster_sites(
    mol: Molecule, site_type: str, site_element: str, params: ClusterSiteParams,
    all_symmetric_sites: bool, combine_into_single_structure: bool = False,
    coverage_percent: float = 100.0,
) -> List[dict]:
    """Returns the candidate site(s) to place an adsorbate on. Three modes:

    all_symmetric_sites=False, combine_into_single_structure=False (default):
        just the first element-matching site (legacy single-site behavior).
    all_symmetric_sites=True:
        every symmetrically distinct element-matching site (see
        _reduce_sites_by_symmetry) — sparse, symmetry-representative coverage.
        Used whether combining into one structure or generating separate ones.
    all_symmetric_sites=False, combine_into_single_structure=True:
        every raw element-matching candidate, unreduced — true full coverage
        (e.g. all 122 raw ontop atoms on the 201-atom Au cluster, not just the
        6 symmetry-distinct representatives).

    When combine_into_single_structure is True and coverage_percent < 100, the
    resulting site list is further thinned via farthest-point sampling (see
    _select_coverage_subset) to approximately coverage_percent% of the sites,
    spread evenly rather than clustered together.
    """
    import numpy as np

    sites = _find_cluster_adsorption_sites(mol, params)
    if site_type not in sites or not sites[site_type]:
        _raise_no_matching_site(list_available_cluster_sites(mol, params))

    want_elems = (sorted(e.strip() for e in site_element.replace(" ", ",").split(",") if e.strip())
                  if site_element.strip() else [])
    matching = [s for s in sites[site_type] if not want_elems or sorted(s["elements"]) == want_elems]

    if not matching:
        _raise_no_matching_site(list_available_cluster_sites(mol, params))

    if not all_symmetric_sites and not combine_into_single_structure:
        s = matching[0]
        logger.info("Selected cluster site: %s-%s at %s", site_type, '/'.join(s['elements']), np.round(s['coords'], 3))
        return [dict(s, orbit_size=1)]

    if not all_symmetric_sites:
        # combine_into_single_structure=True with no symmetry reduction requested:
        # full coverage, every raw matching candidate.
        logger.info("Using all %d raw candidate '%s' site(s) (full coverage, no symmetry reduction)", len(matching), site_type)
        result = [dict(s, orbit_size=1) for s in matching]
    else:
        result = _reduce_sites_by_symmetry(mol, matching, params.symmetry_tol)
        logger.info("Found %d candidate '%s' site(s) -> %d symmetrically distinct", len(matching), site_type, len(result))
        for i, r in enumerate(result):
            logger.info("site[%d]: %s-%s at %s  (orbit size %d)", i, site_type, '/'.join(r['elements']),
                        np.round(r['coords'], 3), r['orbit_size'])

    if combine_into_single_structure and coverage_percent < 100.0:
        coords_arr = np.array([s["coords"] for s in result])
        idxs = _select_coverage_subset(coords_arr, coverage_percent)
        kept = [result[i] for i in idxs]
        logger.info("Coverage %.0f%% requested -> %d/%d site(s) selected (evenly spread, farthest-point sampling)",
                    coverage_percent, len(kept), len(result))
        return kept

    return result


# ═════════════════════════════════════════════════════════════════════════════
# Orientation alignment (NEW) — generalizes the slab's implicit "vertical = +z"
# to "vertical = local outward normal" for clusters. For slabs (normal=[0,0,1])
# this is the identity and reproduces the original behavior exactly.
# ═════════════════════════════════════════════════════════════════════════════

def _rotation_aligning_z_to(normal: np.ndarray) -> np.ndarray:
    import numpy as np

    z = np.array([0.0, 0.0, 1.0])
    n = normal / np.linalg.norm(normal)
    v = np.cross(z, n)
    s = np.linalg.norm(v)
    c = np.dot(z, n)
    if s < 1e-8:
        return np.eye(3) if c > 0 else _rotation_matrix([1.0, 0.0, 0.0], 180.0)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * ((1 - c) / (s ** 2))


def _oriented_molecules_for_normal(base_mol: Molecule, orientation: str, normal: np.ndarray) -> List[tuple]:
    import numpy as np

    z_based = _build_oriented_molecules(base_mol, orientation)
    if np.allclose(normal, [0.0, 0.0, 1.0]):
        return z_based
    R = _rotation_aligning_z_to(normal)
    result = []
    for label, mol in z_based:
        ase_atoms = _pmg_to_ase(mol)
        ase_atoms.positions = ase_atoms.positions @ R.T
        result.append((label, _ase_to_pmg(ase_atoms)))
    return result


# ═════════════════════════════════════════════════════════════════════════════
# Padding box — vasp/cif need a real (non-singular) cell; clusters have none
# ═════════════════════════════════════════════════════════════════════════════

def _pad_box(atoms: AseAtoms, padding: float = 15.0) -> AseAtoms:
    import numpy as np

    atoms = atoms.copy()
    pos  = atoms.get_positions()
    span = pos.max(axis=0) - pos.min(axis=0)
    cell = span + 2 * padding
    atoms.set_cell(np.diag(cell))
    atoms.center()
    atoms.pbc = True
    return atoms


def _ignore_completed_structure(_entry: dict) -> None:
    """Default for callers that only need the returned manifest."""


# ═════════════════════════════════════════════════════════════════════════════
# Placement — slab (placement math unchanged from matterv1_adsorbate_add.py;
# now loops over every matching site when all_symmetric_sites=True)
# ═════════════════════════════════════════════════════════════════════════════

def _place_one_adsorbate_slab(asf, slab_z_max, n_slab, orient_mol, site_coords, h):
    """Returns a Structure = the bare slab + one oriented adsorbate placed at
    site_coords, height-adjusted to h above slab_z_max. AdsorbateSiteFinder.add_adsorbate
    always builds from its own pristine self.slab, so this is independent of any
    other adsorbates placed elsewhere — combining multiple requires copying just
    the new adsorbate sites out of the result (see combine_into_single_structure)."""
    struct = asf.add_adsorbate(orient_mol, site_coords, translate=True)
    ads_indices  = list(range(n_slab, len(struct)))
    anchor_z_now = struct[n_slab].coords[2]
    dz           = (slab_z_max + h) - anchor_z_now
    struct.translate_sites(ads_indices, [0, 0, dz], frac_coords=False)
    return struct, ads_indices


def _place_adsorbates_slab(slab, adsorbate, adsorbate_name, heights, site_type,
                            site_element, orientation, out_prefix, formats,
                            all_symmetric_sites: bool = False,
                            combine_into_single_structure: bool = False,
                            coverage_percent: float = 100.0,
                            on_item_complete: Callable[[dict], None] = _ignore_completed_structure):
    from pymatgen.analysis.adsorption import AdsorbateSiteFinder

    invalid = [f for f in formats if f not in FORMAT_MAP]
    if invalid:
        raise ValueError(f"Unknown format(s): {invalid}. Choose from: {list(FORMAT_MAP)}")

    asf        = AdsorbateSiteFinder(slab)
    slab_z_max = max(site.coords[2] for site in slab)
    n_slab     = len(slab)
    site_coords_list = _get_matching_sites(slab, asf, site_type, site_element, all_symmetric_sites,
                                            combine_into_single_structure, coverage_percent)
    oriented_mols    = _build_oriented_molecules(adsorbate, orientation)
    manifest: List[dict] = []

    if combine_into_single_structure:
        for h in heights:
            for orient_label, orient_mol in oriented_mols:
                elem_label = site_element.replace(",", "-") if site_element.strip() else "any"
                tag = f"{out_prefix}_{adsorbate_name}_{site_type}-{elem_label}_allsites_h{h:.2f}_{orient_label}"

                combined   = slab.copy()
                sites_used = []
                for site_idx, site_coords in enumerate(site_coords_list):
                    struct, ads_indices = _place_one_adsorbate_slab(
                        asf, slab_z_max, n_slab, orient_mol, site_coords, h
                    )
                    for i in ads_indices:
                        combined.append(struct[i].specie, struct[i].coords, coords_are_cartesian=True)
                    sites_used.append({"site_index": site_idx, "site_coords": site_coords.tolist()})

                written: Dict[str, str] = {}
                run_dir = Path(tag)
                run_dir.mkdir(exist_ok=True)
                for fmt in formats:
                    suffix, pmg_fmt = FORMAT_MAP[fmt]
                    fname  = "POSCAR" if fmt == "vasp" else f"{tag}{suffix}"
                    fpath  = run_dir / fname
                    combined.to(fmt=pmg_fmt, filename=str(fpath))
                    written[fmt] = str(fpath)

                n_placed = len(site_coords_list)
                dists = [min(combined.get_distance(ai, hi) for hi in range(n_slab))
                         for ai in range(n_slab, len(combined))]
                min_dist = round(min(dists), 4) if dists else None

                info = {
                    "tag": tag, "site_type": site_type, "site_element": site_element or "any",
                    "n_sites_used": n_placed, "coverage_percent_requested": coverage_percent,
                    "sites_used": sites_used,
                    "height_input": h, "orientation": orient_label,
                    "actual_bond_dist_min": min_dist, "files": written,
                }
                manifest.append(info)
                # ==================== MATTER TERMINATION RECOVERY: ITEM COMPLETE START ====================
                on_item_complete(info)
                # ==================== MATTER TERMINATION RECOVERY: ITEM COMPLETE END ======================
                logger.info("[OK] %s | h=%.2f A  orient=%s | %d adsorbates placed | min bond=%s A  (slab, combined)",
                            tag, h, orient_label, n_placed, min_dist)

        return manifest

    for site_idx, site_coords in enumerate(site_coords_list):
        site_tag = f"_site{site_idx}" if all_symmetric_sites else ""
        for h in heights:
            for orient_label, orient_mol in oriented_mols:
                elem_label = site_element.replace(",", "-") if site_element.strip() else "any"
                tag = f"{out_prefix}_{adsorbate_name}_{site_type}-{elem_label}{site_tag}_h{h:.2f}_{orient_label}"
                struct, _ = _place_one_adsorbate_slab(asf, slab_z_max, n_slab, orient_mol, site_coords, h)

                written: Dict[str, str] = {}
                run_dir = Path(tag)
                run_dir.mkdir(exist_ok=True)
                for fmt in formats:
                    suffix, pmg_fmt = FORMAT_MAP[fmt]
                    fname  = "POSCAR" if fmt == "vasp" else f"{tag}{suffix}"
                    fpath  = run_dir / fname
                    struct.to(fmt=pmg_fmt, filename=str(fpath))
                    written[fmt] = str(fpath)

                dists    = [struct.get_distance(n_slab, i) for i in range(n_slab)]
                min_dist = round(min(dists), 4)
                info     = {
                    "tag": tag, "site_type": site_type, "site_element": site_element or "any",
                    "site_index": site_idx, "site_coords": site_coords.tolist(), "height_input": h,
                    "orientation": orient_label, "actual_bond_dist": min_dist, "files": written,
                }
                manifest.append(info)
                # ==================== MATTER TERMINATION RECOVERY: ITEM COMPLETE START ====================
                on_item_complete(info)
                # ==================== MATTER TERMINATION RECOVERY: ITEM COMPLETE END ======================
                logger.info("[OK] %s | h=%.2f A  orient=%s | bond=%.3f A  (slab)", tag, h, orient_label, min_dist)

    return manifest


# ═════════════════════════════════════════════════════════════════════════════
# Placement — cluster (NEW)
# ═════════════════════════════════════════════════════════════════════════════

def _adsorbate_at_site(adsorbate: Molecule, orient_label: str, site_coords: np.ndarray, normal: np.ndarray, h: float):
    """Cartesian coords + species for one adsorbate oriented+placed at one cluster site."""
    _, orient_mol = _oriented_molecules_for_normal(adsorbate, orient_label, normal)[0]
    # the adsorbate's anchor atom (index 0) sits at the origin; rotations leave it
    # there, so translating by (site_coords + h*normal) places the anchor exactly there.
    ads_coords  = orient_mol.cart_coords + (site_coords + h * normal)
    ads_species = [str(s.specie) for s in orient_mol]
    return ads_coords, ads_species


def _write_cluster_structure(combined: Molecule, tag: str, formats, needs_padding: bool) -> Dict[str, str]:
    from ase.io import write as ase_write

    written: Dict[str, str] = {}
    run_dir = Path(tag)
    run_dir.mkdir(exist_ok=True)
    combined_ase = _pmg_to_ase(combined)
    padded_ase   = _pad_box(combined_ase) if needs_padding else None
    for fmt in formats:
        suffix, _ = FORMAT_MAP[fmt]
        fname = "POSCAR" if fmt == "vasp" else f"{tag}{suffix}"
        fpath = run_dir / fname
        write_atoms = padded_ase if fmt in _PERIODIC_FORMATS else combined_ase
        ase_write(str(fpath), write_atoms, format=fmt)
        written[fmt] = str(fpath)
    return written


def _place_adsorbates_cluster(cluster: Molecule, adsorbate: Molecule, adsorbate_name, heights,
                               site_type, site_element, orientation, out_prefix, formats,
                               cluster_site_params: ClusterSiteParams,
                               all_symmetric_sites: bool = False,
                               combine_into_single_structure: bool = False,
                               coverage_percent: float = 100.0,
                               on_item_complete: Callable[[dict], None] = _ignore_completed_structure):
    import numpy as np
    from pymatgen.core import Molecule

    invalid = [f for f in formats if f not in FORMAT_MAP]
    if invalid:
        raise ValueError(f"Unknown format(s): {invalid}. Choose from: {list(FORMAT_MAP)}")

    site_list = _get_matching_cluster_sites(
        cluster, site_type, site_element, cluster_site_params, all_symmetric_sites,
        combine_into_single_structure, coverage_percent,
    )

    n_host       = len(cluster)
    host_species = [str(s.specie) for s in cluster]
    host_coords  = cluster.cart_coords
    needs_padding = any(f in _PERIODIC_FORMATS for f in formats)
    orient_labels = list(_ORIENT_SPEC.keys()) if orientation == "all" else [orientation]

    manifest: List[dict] = []

    if combine_into_single_structure:
        for h in heights:
            for orient_label in orient_labels:
                elem_label = site_element.replace(",", "-") if site_element.strip() else "any"
                tag = f"{out_prefix}_{adsorbate_name}_{site_type}-{elem_label}_allsites_h{h:.2f}_{orient_label}"

                all_ads_coords, all_ads_species, sites_used = [], [], []
                for site_idx, site in enumerate(site_list):
                    site_coords = np.array(site["coords"])
                    normal      = np.array(site["normal"])
                    ads_coords, ads_species = _adsorbate_at_site(adsorbate, orient_label, site_coords, normal, h)
                    all_ads_coords.append(ads_coords)
                    all_ads_species.extend(ads_species)
                    sites_used.append({
                        "site_index": site_idx, "orbit_size": site["orbit_size"],
                        "site_coords": site_coords.tolist(), "site_normal": normal.tolist(),
                    })

                combined = Molecule(
                    species=host_species + all_ads_species,
                    coords=np.vstack([host_coords] + all_ads_coords),
                )
                n_combined = len(combined)
                written = _write_cluster_structure(combined, tag, formats, needs_padding)

                n_placed = len(site_list)
                dists = [min(combined.get_distance(ai, hi) for hi in range(n_host))
                         for ai in range(n_host, n_combined)]
                min_dist = round(min(dists), 4) if dists else None

                info = {
                    "tag": tag, "site_type": site_type, "site_element": site_element or "any",
                    "n_sites_used": n_placed, "coverage_percent_requested": coverage_percent,
                    "sites_used": sites_used,
                    "height_input": h, "orientation": orient_label,
                    "actual_bond_dist_min": min_dist, "files": written,
                }
                manifest.append(info)
                # ==================== MATTER TERMINATION RECOVERY: ITEM COMPLETE START ====================
                on_item_complete(info)
                # ==================== MATTER TERMINATION RECOVERY: ITEM COMPLETE END ======================
                logger.info("[OK] %s | h=%.2f A  orient=%s | %d adsorbates placed | min bond=%s A  "
                            "(cluster, n_atoms=%d, combined)", tag, h, orient_label, n_placed, min_dist, n_combined)

        return manifest

    for site_idx, site in enumerate(site_list):
        site_coords = np.array(site["coords"])
        normal      = np.array(site["normal"])
        orbit_size  = site["orbit_size"]
        site_tag    = f"_site{site_idx}" if all_symmetric_sites else ""

        for h in heights:
            for orient_label in orient_labels:
                elem_label = site_element.replace(",", "-") if site_element.strip() else "any"
                tag = f"{out_prefix}_{adsorbate_name}_{site_type}-{elem_label}{site_tag}_h{h:.2f}_{orient_label}"

                ads_coords, ads_species = _adsorbate_at_site(adsorbate, orient_label, site_coords, normal, h)
                combined = Molecule(
                    species=host_species + ads_species,
                    coords=np.vstack([host_coords, ads_coords]),
                )
                n_combined = len(combined)
                written = _write_cluster_structure(combined, tag, formats, needs_padding)

                dists    = [combined.get_distance(n_host, i) for i in range(n_host)]
                min_dist = round(min(dists), 4)
                info = {
                    "tag": tag, "site_type": site_type, "site_element": site_element or "any",
                    "site_index": site_idx, "orbit_size": orbit_size,
                    "site_coords": site_coords.tolist(), "site_normal": normal.tolist(),
                    "height_input": h, "orientation": orient_label,
                    "actual_bond_dist": min_dist, "files": written,
                }
                manifest.append(info)
                # ==================== MATTER TERMINATION RECOVERY: ITEM COMPLETE START ====================
                on_item_complete(info)
                # ==================== MATTER TERMINATION RECOVERY: ITEM COMPLETE END ======================
                logger.info("[OK] %s | h=%.2f A  orient=%s | bond=%.3f A  (cluster, n_atoms=%d, orbit_size=%d)",
                            tag, h, orient_label, min_dist, n_combined, orbit_size)

    return manifest


# ═════════════════════════════════════════════════════════════════════════════
# Recovery helpers
# ═════════════════════════════════════════════════════════════════════════════

@contextmanager
def _working_directory(path: str):
    """Placement writes each structure folder relative to the current directory."""
    previous = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def _primary_relative_path(entry: dict) -> str:
    """The file that represents one structure: its POSCAR, else its first file."""
    return entry["files"].get("vasp") or next(iter(entry["files"].values()))


# ==================== MATTER TERMINATION RECOVERY: ENGINE STOP START ====================
def _stop_placement() -> None:
    """Placement runs in this Python process and starts no child process.

    It stops because the termination handler never returns control to the
    interrupted structure, which stays in the staging folder and is never
    published.
    """
    logger.info("Adsorbate placement stopped; only completed structures are saved.")
# ==================== MATTER TERMINATION RECOVERY: ENGINE STOP END ======================


# ==================== MATTER TERMINATION RECOVERY: STRUCTURE FOLDERS START ====================
class _PlacementFolders:
    """Staging and published structure folders of one run, and its recovery metadata.

    Placement writes each structure in the staging folder. A structure moves to
    the published folder only after all of its files are written, so a
    recovery upload of that folder never contains a half-written structure.
    """

    def __init__(self, root: str, run_info: dict, checkpointing: bool) -> None:
        self.staging_dir = os.path.join(root, _STAGING_DIR_NAME)
        self.structures_dir = os.path.join(root, _STRUCTURES_DIR_NAME)
        self.metadata_path = os.path.join(root, _METADATA_FILE_NAME)
        self.run_info = run_info
        self.checkpointing = checkpointing
        self.completed: List[dict] = []
        self.stage = "setup"
        # A rerun in the same directory must not present structures from an
        # earlier run as completed.
        for folder in (self.staging_dir, self.structures_dir):
            shutil.rmtree(folder, ignore_errors=True)
            os.makedirs(folder)

    def interrupted_structures(self) -> List[str]:
        try:
            return sorted(os.listdir(self.staging_dir))
        except OSError:
            return []

    def write_metadata(self, error_code: str, error_message: str, signum: Optional[int] = None) -> None:
        """Describe only completed structures; one still in staging is interrupted."""
        write_json_atomically(self.metadata_path, {
            "success": False,
            "error_code": error_code,
            "error_message": error_message,
            "termination_signal": signum,
            "interrupted_stage": self.stage,
            "interrupted_structures": self.interrupted_structures(),
            "completed_structures": [entry["tag"] for entry in self.completed],
            "manifest": list(self.completed),
            **self.run_info,
            "n_structures": len(self.completed),
        })

    def complete(self, entry: dict) -> None:
        """Move one fully written structure folder from staging to the published folder."""
        source = os.path.join(self.staging_dir, entry["tag"])
        destination = os.path.join(self.structures_dir, entry["tag"])
        # A repeated height reuses a structure name; the newer files replace
        # the older ones, exactly as when both were written in one folder.
        shutil.rmtree(destination, ignore_errors=True)
        os.rename(source, destination)
        self.completed.append(entry)
        if self.checkpointing:
            self.write_metadata(
                "TASK_IN_PROGRESS",
                "Adsorbate placement was still running when this checkpoint was saved.",
            )

    def primary_structure(self) -> Optional[str]:
        if not self.completed:
            return None
        return os.path.join(self.structures_dir, _primary_relative_path(self.completed[0]))
# ==================== MATTER TERMINATION RECOVERY: STRUCTURE FOLDERS END ======================


class _PlacementRequest(NamedTuple):
    """Validated settings and the downloaded host for one placement run."""
    ads_params: AdsorbateParams
    cluster_site_params: ClusterSiteParams
    out_config: AdsorbateOutputConfig
    heights: List[float]
    formats: List[str]
    local_path: str
    raw_atoms: AseAtoms
    adsorbate: Molecule


def _validated_request(slab_file, ads_params, cluster_site_params, out_config) -> _PlacementRequest:
    """Every user-input check that needs no site search; raises structured user errors."""
    ads_params, cluster_site_params, out_config = _resolve_settings(
        ads_params, cluster_site_params, out_config,
    )
    _validate_placement_choices(ads_params)
    geometry = ads_params.geometry
    heights = _validated_heights(ads_params.height)
    formats = _validated_formats(out_config, geometry)
    if geometry == "cluster":
        _validate_cluster_site_params(cluster_site_params)
    if slab_file is None:
        raise_user_error(
            logger, "MISSING_HOST_STRUCTURE",
            "Upload a host slab or cluster structure file before starting the placement.",
        )

    local_path = os.path.abspath(slab_file.download())
    raw_atoms, is_periodic = _read_host_atoms(local_path)

    if geometry == "slab" and not is_periodic:
        raise_user_error(
            logger, "GEOMETRY_FILE_MISMATCH",
            "geometry slab was requested but the uploaded file has no periodic cell. "
            "Use geometry cluster for a finite cluster.",
        )

    adsorbate = _load_adsorbate(ads_params.adsorbate)
    return _PlacementRequest(
        ads_params, cluster_site_params, out_config, heights, formats, local_path, raw_atoms, adsorbate,
    )


def _prepare_host(request: _PlacementRequest):
    """Load the host, list its sites, and check the requested site exists on it."""
    ads_params = request.ads_params
    geometry = ads_params.geometry
    logger.info("Adsorbate placement  [geometry=%s]", geometry)
    logger.info("Adsorbate : %s", ads_params.adsorbate)
    logger.info("Site type : %s  [%s]", ads_params.site_type,
                'all symmetrically distinct sites' if ads_params.all_symmetric_sites else '1 representative site')
    logger.info("Height(s) : %s Ang", request.heights)
    logger.info("Orientation: %s", ads_params.orientation)

    if geometry == "slab":
        host            = _read_slab(request.local_path)
        available_sites = list_available_sites(host)
    else:
        host            = _ase_to_pmg(request.raw_atoms)
        available_sites = list_available_cluster_sites(host, request.cluster_site_params)
    formula = host.composition.reduced_formula
    logger.info("%s : %s  (%d atoms)", "Slab     " if geometry == "slab" else "Cluster  ", formula, len(host))
    logger.info("Available sites: %s", available_sites)
    if not _requested_site_available(available_sites, ads_params, geometry):
        _raise_no_matching_site(available_sites)

    run_info = {
        "geometry": geometry, "host_formula": formula, "n_host_atoms": len(host),
        "adsorbate": ads_params.adsorbate, "site_type": ads_params.site_type,
        "site_element": ads_params.site_element or "any", "available_sites": available_sites,
        "heights": request.heights, "orientation": ads_params.orientation,
        "formats": request.formats,
    }
    return host, run_info


def _run_placement(request: _PlacementRequest, host, on_item_complete: Callable[[dict], None]) -> List[dict]:
    ads_params = request.ads_params
    common = dict(
        adsorbate=request.adsorbate, adsorbate_name=ads_params.adsorbate,
        heights=request.heights, site_type=ads_params.site_type, site_element=ads_params.site_element,
        orientation=ads_params.orientation, out_prefix=request.out_config.output_prefix,
        formats=request.formats,
        all_symmetric_sites=ads_params.all_symmetric_sites,
        combine_into_single_structure=ads_params.combine_into_single_structure,
        coverage_percent=ads_params.coverage_percent,
        on_item_complete=on_item_complete,
    )
    if ads_params.geometry == "slab":
        return _place_adsorbates_slab(slab=host, **common)
    return _place_adsorbates_cluster(
        cluster=host, cluster_site_params=request.cluster_site_params, **common,
    )


def _build_output(manifest: List[dict], request: _PlacementRequest, run_info: dict,
                  structures_dir: str) -> AdsorbateOutput:
    if not manifest:
        raise RuntimeError("No structures generated. Check site_type is present on this structure.")

    all_files: Dict[str, FlyteFile] = {
        e["tag"]: FlyteFile(os.path.join(structures_dir, _primary_relative_path(e)))
        for e in manifest
    }
    primary     = next(iter(all_files.values()))
    encoded_xyz: Dict[str, str] = {}
    if "extxyz" in manifest[0]["files"]:
        encoded_xyz["extxyz"] = _encode_file(os.path.join(structures_dir, manifest[0]["files"]["extxyz"]))

    out_config = request.out_config
    if out_config.write_metadata:
        manifest_path = Path(structures_dir) / f"{out_config.output_prefix}_manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2))
        logger.info("Manifest written: %s", manifest_path.name)

    ads_params = request.ads_params
    geometry = run_info["geometry"]
    formula = run_info["host_formula"]
    job_meta = {**run_info, "n_structures": len(manifest)}
    summary = (
        f"[{geometry}] {len(manifest)} structure(s) | {ads_params.adsorbate} on {formula} | "
        f"site={ads_params.site_type} | height(s)={request.heights} A | orientation={ads_params.orientation}"
    )
    logger.info("Summary: %s", summary)

    return AdsorbateOutput(
        primary_structure=primary,
        all_structure_files=all_files,
        manifest=manifest,
        host_formula=formula,
        adsorbate_name=ads_params.adsorbate,
        n_structures=len(manifest),
        summary=summary,
        encoded_xyz=encoded_xyz,
        job_metadata=job_meta,
        geometry_used=geometry,
    )


# ═════════════════════════════════════════════════════════════════════════════
# Flyte Task
# ═════════════════════════════════════════════════════════════════════════════

@task(
    container_image=TASK_IMAGE,
    requests=_RESOURCES,
    limits=_RESOURCES,
    environment={"PYTHONUNBUFFERED": "1"},
)
def adsorbate_add_cluster(
    slab_file:           Optional[FlyteFile]             = None,
    ads_params:          Optional[AdsorbateParams]       = None,
    cluster_site_params: Optional[ClusterSiteParams]     = None,
    out_config:          Optional[AdsorbateOutputConfig] = None,
    # ==================== MATTER TERMINATION RECOVERY: INPUT START ====================
    timeout_minutes: Optional[int] = None,
    checkpointing: Optional[bool] = None,
    checkpoint_interval_minutes: Optional[int] = None,
    # ==================== MATTER TERMINATION RECOVERY: INPUT END ======================
) -> AdsorbateOutput:
    """Place an adsorbate molecule on a surface slab OR a finite cluster/nanoparticle
    at one representative site. ads_params.geometry ("slab" or "cluster") is
    required — there is no auto-detection (see module docstring for why).

    Args:
        slab_file:  Optional[FlyteFile], default None. Host structure file
                    (POSCAR, CIF, extxyz, xyz). Required in practice: a missing
                    file raises MISSING_HOST_STRUCTURE. geometry="slab" needs a
                    file with a real periodic cell.
        ads_params: Optional[AdsorbateParams], default None (AdsorbateParams()
                    defaults). Adsorbate name, site type, height(s),
                    orientation and the required geometry.
        cluster_site_params: Optional[ClusterSiteParams], default None
                    (ClusterSiteParams() defaults). Advanced surface/neighbor
                    detection tuning, used only when geometry is "cluster".
        out_config: Optional[AdsorbateOutputConfig], default None
                    (AdsorbateOutputConfig() defaults). Output format and
                    prefix settings. Slabs support only vasp and cif.
        timeout_minutes: Optional[int], default None. Platform runtime; the
                    backend aborts the run at this limit. Recorded only; the
                    task never shortens its own runtime from it.
        checkpointing: Optional[bool], default None (disabled). When true,
                    metadata.json and the completed structures are uploaded
                    periodically while placement runs.
        checkpoint_interval_minutes: Optional[int], default None (60 when
                    checkpointing is enabled). Must be at least 1.

    Returns:
        AdsorbateOutput NamedTuple — same shape as matterv1_adsorbate_add.py's,
        plus geometry_used ("slab" or "cluster").
    """
    logger.info("Validating inputs.")
    _validate_checkpoint_settings(checkpointing, checkpoint_interval_minutes)

    # ==================== MATTER TERMINATION RECOVERY: SESSION START ====================
    # Handlers are installed before setup so a signal at any point is handled.
    # Before arm() a signal exits immediately without publishing anything, so
    # before_termination is only ever called once ``folders`` exists.
    folders: Optional[_PlacementFolders] = None
    recovery = RecoverySession(
        output_type=AdsorbateOutput,
        logger=logger,
        termination_recovery=True,
        checkpointing=checkpointing,
        checkpoint_interval_minutes=checkpoint_interval_minutes,
        before_termination=lambda signum: folders.write_metadata(
            "TASK_TERMINATED",
            "The task was terminated; completed structures were saved.",
            signum=signum,
        ),
    )
    recovery.install_termination_handlers()
    # ==================== MATTER TERMINATION RECOVERY: SESSION END ======================

    request = _validated_request(slab_file, ads_params, cluster_site_params, out_config)
    host, run_info = _prepare_host(request)

    logger.info("Preparing the placement.")
    logger.info(
        "Timeout policy: timeout_minutes=%s; the platform owns the runtime limit.",
        timeout_minutes,
    )

    # ==================== MATTER TERMINATION RECOVERY: OUTPUT BINDING START ====================
    folders = _PlacementFolders(os.path.abspath(OUTPUT_ROOT), run_info, recovery.checkpointing)
    # Keys are the exact NamedTuple/manifest output names. The literal outputs
    # (manifest, host_formula, n_structures, ...) are recorded in metadata.json.
    recovery.bind_outputs(
        critical=("job_metadata",),
        primary_structure=folders.primary_structure,
        all_structure_files=folders.structures_dir,
        job_metadata=folders.metadata_path,
    )
    recovery.arm()
    # ==================== MATTER TERMINATION RECOVERY: OUTPUT BINDING END ======================

    try:
        folders.stage = "placement"
        # ==================== MATTER TERMINATION RECOVERY: MANAGED ENGINE START ====================
        with recovery.running_engine(stop_callback=_stop_placement), _working_directory(folders.staging_dir):
            manifest = _run_placement(request, host, folders.complete)
        # ==================== MATTER TERMINATION RECOVERY: MANAGED ENGINE END ======================
        folders.stage = "output_preparation"
        return _build_output(manifest, request, run_info, folders.structures_dir)
    except Exception as exc:
        # ==================== MATTER TERMINATION RECOVERY: FAILURE PUBLISH START ====================
        if USER_ERROR_MARKER not in str(exc):
            folders.write_metadata(
                "TASK_RUNTIME_FAILURE",
                f"Adsorbate placement stopped unexpectedly ({type(exc).__name__}); completed structures were saved.",
            )
        recovery.publish_failure(exc)
        # ==================== MATTER TERMINATION RECOVERY: FAILURE PUBLISH END ======================
        raise


# ═════════════════════════════════════════════════════════════════════════════
# Dynamic Wrapper — resource routing
# ═════════════════════════════════════════════════════════════════════════════

@dynamic
def adsorbate_add_cluster_dyn(
    # ==================== MATTER HARDWARE ROUTING: INPUTS START ====================
    # A whole number of cores as a string; memory and storage in GiB.
    cpu_request: str = "2",
    mem_request: int = 8,
    # This task runs on CPU only; RJSF restricts this to 0.
    gpu_request: int = 0,
    ephemeral_storage_request: int = 1,
    # ==================== MATTER HARDWARE ROUTING: INPUTS END ======================
    # Task parameters
    slab_file:           Optional[FlyteFile]             = None,
    ads_params:          Optional[AdsorbateParams]       = None,
    cluster_site_params: Optional[ClusterSiteParams]     = None,
    out_config:          Optional[AdsorbateOutputConfig] = None,
    # ==================== MATTER TERMINATION RECOVERY: DYNAMIC INPUT START ====================
    timeout_minutes: Optional[int] = None,
    checkpointing: Optional[bool] = None,
    checkpoint_interval_minutes: Optional[int] = None,
    # ==================== MATTER TERMINATION RECOVERY: DYNAMIC INPUT END ======================
) -> AdsorbateOutput:
    """Dynamic wrapper: applies resource overrides to adsorbate_add_cluster.

    Args:
        cpu_request: str, default "2". Whole number of CPU cores, e.g. "2".
        mem_request: int, default 8. Memory to request, in GiB.
        gpu_request: int, default 0. Must be 0; the placement never uses a GPU.
        ephemeral_storage_request: int, default 1. Ephemeral storage to
            request, in GiB.
        slab_file, ads_params, cluster_site_params, out_config: passed through
            unchanged to adsorbate_add_cluster.
        timeout_minutes, checkpointing, checkpoint_interval_minutes:
            optional lifecycle inputs forwarded unchanged to adsorbate_add_cluster.

    Returns:
        AdsorbateOutput from adsorbate_add_cluster with overridden resources.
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
            "GPU request must be 0; adsorbate placement runs on CPU only.",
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

    return adsorbate_add_cluster(
        slab_file=slab_file,
        ads_params=ads_params,
        cluster_site_params=cluster_site_params,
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
    parser = argparse.ArgumentParser(
        description="Place an adsorbate on a slab or a finite cluster/nanoparticle at one representative site."
    )
    parser.add_argument("--slab",         required=True, help="Host structure file (slab or cluster)")
    parser.add_argument("--adsorbate",    default="CO")
    parser.add_argument("--site-type",    default="ontop", choices=SITE_TYPE_KEYS)
    parser.add_argument("--site-element", default="")
    parser.add_argument("--height",       default="2.0")
    parser.add_argument("--orientation",  default="vertical", choices=ORIENTATION_KEYS)
    parser.add_argument("--geometry",     required=True, choices=GEOMETRY_KEYS,
                        help="Required — no auto-detection. See module docstring for why.")
    parser.add_argument("--formats",      nargs="+", default=["vasp"], choices=list(FORMAT_MAP))
    parser.add_argument("--prefix",       default="ads")
    parser.add_argument("--all-symmetric-sites", action="store_true",
                        help="Place on every symmetrically distinct site of site_type, not just the first match.")
    parser.add_argument("--combine-into-single-structure", action="store_true",
                        help="Fill ALL matching sites at once in one output structure instead of one per site. "
                             "Combine with --all-symmetric-sites for sparse symmetric coverage, or omit it for "
                             "true full coverage (every raw matching site, e.g. 122 CO on 122 ontop sites).")
    parser.add_argument("--coverage-percent", type=float, default=100.0,
                        help="Only used with --combine-into-single-structure. Fills this percentage of matching "
                             "sites (farthest-point sampling for even spread), e.g. 50 -> ~61/122 ontop sites.")
    parser.add_argument("--surface-eps-frac",     type=float, default=0.25)
    parser.add_argument("--neighbor-cutoff-frac", type=float, default=1.15)
    parser.add_argument("--symmetry-tol",         type=float, default=0.3,
                        help="Used only with --all-symmetric-sites on a cluster.")
    args = parser.parse_args()

    result = adsorbate_add_cluster(
        slab_file  = FlyteFile(args.slab),
        ads_params = AdsorbateParams(adsorbate=args.adsorbate, site_type=args.site_type,
                                     site_element=args.site_element, height=args.height,
                                     orientation=args.orientation, geometry=args.geometry,
                                     all_symmetric_sites=args.all_symmetric_sites,
                                     combine_into_single_structure=args.combine_into_single_structure,
                                     coverage_percent=args.coverage_percent),
        cluster_site_params = ClusterSiteParams(surface_eps_frac=args.surface_eps_frac,
                                                neighbor_cutoff_frac=args.neighbor_cutoff_frac,
                                                symmetry_tol=args.symmetry_tol),
        out_config = AdsorbateOutputConfig(output_prefix=args.prefix,
                                           output_formats=",".join(args.formats)),
    )
    print(f"  OK  [{result.geometry_used}]  {result.host_formula}  |  adsorbate={result.adsorbate_name}  |  n={result.n_structures}")
