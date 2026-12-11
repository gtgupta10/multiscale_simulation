"""
Adsorption-site ranking reducer: rank candidate adsorption sites by their MLFF
energy and hand the k most stable on to DFT.

This is a REDUCER task (common/dev/guides/workflow_rules.md §2.9), written for
wf_adsorption_screening and approved 2026-11-23 (formula, inputs, outputs, image
reducer_cpu). It runs between that workflow's MLFF screen and its DFT single points,
which need its choice of sites.

Every candidate is the same slab with the same adsorbate, only placed differently,
so all candidates have one composition and their total-energy differences are the
site-preference energies:

    dE_i = E_i - min_j E_j        (eV; 0 for the most stable candidate)

No slab or gas-phase reference is needed for the ranking.

Inputs are typed exactly like the upstream outputs: site_labels are the placement
tags (file stems), final_energies is opt_mlff's {name: eV}, optimized_structures its
folder of <name>_optimized.cif files.

Rules:
* Every candidate must have an MLFF energy and a relaxed CIF; a missing one stops the
  run with MISSING_SITE_ENERGY / MISSING_SITE_STRUCTURE, naming it (a gap would make
  the ranking silently incomplete).
* top_k below 1 stops with INVALID_TOP_K; above the number of candidates it is capped.

Test table: tests/data/tasks/adssiterank_reduce/.

# Registration: registered together with the workflow that calls it
# (common/dev/build_workflow.sh workflows/wf_adsorption_screening/matterv1_wf_adsorption_screening.py),
# or alone:
#   common/dev/register.sh tasks/reducers/adssiterank_reduce/matterv1_adssiterank_reduce.py
"""

import csv
import logging
import os
import shutil
from typing import Dict, List, NamedTuple, Optional

from flytekit import Resources, task
from flytekit.types.directory import FlyteDirectory
from flytekit.types.file import FlyteFile

from utils.task_errors import raise_user_error

logger = logging.getLogger(__name__)

# The shared light image of every reducer (workflow_rules.md 2.5): pure Python, flytekit, ASE.
TASK_IMAGE = "REGISTRY/matter-flyte-tasks/reducer_cpu:v1"


class SiteRankOutput(NamedTuple):
    ranked_labels: List[str]          # every candidate, most stable first
    ml_energies_eV: List[float]       # total MLFF energy of each, same order
    ml_delta_eV: List[float]          # energy above the most stable candidate, same order
    top_labels: List[str]             # the k most stable
    top_ml_delta_eV: List[float]      # their dE, same order
    top_structures: List[FlyteFile]   # their MLFF-relaxed CIFs, same order
    ml_ranking_csv: FlyteFile


@task(
    container_image=TASK_IMAGE,
    requests=Resources(cpu="1", mem="1Gi", gpu="0"),
    limits=Resources(cpu="1", mem="1Gi", gpu="0"),
)
def adssiterank_reduce(
    site_labels: List[str],
    final_energies: Dict[str, float],
    optimized_structures: Optional[FlyteDirectory],
    top_k: int = 3,
) -> SiteRankOutput:
    """Rank candidates by MLFF energy; return the k most stable with their relaxed structures."""
    if top_k < 1:
        raise_user_error(logger, "INVALID_TOP_K", "The number of sites checked with DFT must be at least 1.")
    if not site_labels:
        raise_user_error(logger, "NO_SITES", "No adsorption site was placed, so there is nothing to rank.")

    missing = [label for label in site_labels if final_energies.get(label) is None]
    if missing:
        raise_user_error(logger, "MISSING_SITE_ENERGY",
                         f"The MLFF relaxation returned no energy for {len(missing)} site(s): "
                         f"{', '.join(missing[:5])}{' ...' if len(missing) > 5 else ''}.")

    folder = optimized_structures.download() if optimized_structures is not None else None
    files = {}
    for label in site_labels:
        path = os.path.join(folder, f"{label}_optimized.cif") if folder else None
        if path is None or not os.path.isfile(path):
            raise_user_error(logger, "MISSING_SITE_STRUCTURE",
                             f"The MLFF relaxation returned no relaxed structure for site {label}.")
        files[label] = path

    ranked = sorted(site_labels, key=lambda label: (float(final_energies[label]), label))
    e_min = float(final_energies[ranked[0]])
    energies = [float(final_energies[label]) for label in ranked]
    deltas = [round(e - e_min, 6) for e in energies]
    k = min(top_k, len(ranked))
    logger.info("Most stable site (MLFF): %s; checking the %d most stable with DFT.", ranked[0], k)

    top_files = []
    for label in ranked[:k]:
        local = f"{label}_mlff.cif"
        shutil.copyfile(files[label], local)
        top_files.append(FlyteFile(local))

    csv_path = "mlff_site_ranking.csv"
    with open(csv_path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Rank", "Site", "E_MLFF_eV", "dE_MLFF_eV", "Checked_with_DFT"])
        for rank, (label, energy, delta) in enumerate(zip(ranked, energies, deltas), 1):
            writer.writerow([rank, label, energy, delta, rank <= k])

    return SiteRankOutput(
        ranked_labels=ranked,
        ml_energies_eV=energies,
        ml_delta_eV=deltas,
        top_labels=ranked[:k],
        top_ml_delta_eV=deltas[:k],
        top_structures=top_files,
        ml_ranking_csv=FlyteFile(csv_path),
    )
