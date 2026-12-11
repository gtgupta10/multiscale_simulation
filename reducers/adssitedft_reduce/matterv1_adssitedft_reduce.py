"""
Adsorption-site DFT reducer: rank the MLFF's most stable sites again with DFT
single-point energies, and say whether DFT agrees with the MLFF's choice.

This is a REDUCER task (common/dev/guides/workflow_rules.md §2.9), written for
wf_adsorption_screening and approved 2026-11-23 (formula, inputs, outputs, image
reducer_cpu). It runs at the end of that workflow.

The candidates share one composition, so (as in adssiterank_reduce) total-energy
differences are site-preference energies:

    dE_DFT_i = E_DFT_i - min_j E_DFT_j        (eV; 0 for the most stable)

The energies are single points on MLFF-relaxed geometries (no DFT relaxation), so
small DFT gaps can be within the geometry error; the gap between the best and the
runner-up is reported so the user can judge.

Inputs are typed like the upstream outputs: top_labels / top_ml_delta_eV /
top_structures from adssiterank_reduce, scf_results_metadata from pw_qe (one
results_metadata.json per site: success, energy_eV).

Rules:
* A site whose SCF failed (success false, or no energy) is skipped and listed under
  failed_sites; if every SCF failed, the run stops with DFT_SCF_FAILED.
* ml_dft_agree is true when DFT's most stable site is the MLFF's most stable site
  (top_labels[0]); false as well when that site's SCF failed.

Test table: tests/data/tasks/adssitedft_reduce/.

# Registration: registered together with the workflow that calls it, or alone:
#   common/dev/register.sh tasks/reducers/adssitedft_reduce/matterv1_adssitedft_reduce.py
"""

import csv
import json
import logging
import shutil
from typing import List, NamedTuple, Optional

from flytekit import Resources, task
from flytekit.types.file import FlyteFile

from utils.task_errors import raise_user_error

logger = logging.getLogger(__name__)

TASK_IMAGE = "REGISTRY/matter-flyte-tasks/reducer_cpu:v1"


class SiteDftOutput(NamedTuple):
    dft_ranked_labels: List[str]         # sites whose SCF succeeded, most stable first
    dft_delta_eV: List[float]            # energy above the most stable, same order
    best_site: str
    best_site_structure: FlyteFile       # its MLFF-relaxed geometry (the one DFT evaluated)
    best_gap_eV: Optional[float]         # runner-up minus best (None with one site)
    ml_dft_agree: bool
    results_json: FlyteFile
    results_csv: FlyteFile


def _energy(file: FlyteFile, label: str) -> Optional[float]:
    try:
        with open(file.download(), "r") as handle:
            meta = json.load(handle)
    except Exception:
        raise_user_error(logger, "UNREADABLE_RESULTS_METADATA",
                         f"The DFT results of site {label} could not be read.")
    if not meta.get("success", False) or meta.get("energy_eV") is None:
        return None
    return float(meta["energy_eV"])


@task(
    container_image=TASK_IMAGE,
    requests=Resources(cpu="1", mem="1Gi", gpu="0"),
    limits=Resources(cpu="1", mem="1Gi", gpu="0"),
)
def adssitedft_reduce(
    top_labels: List[str],
    top_ml_delta_eV: List[float],
    top_structures: List[FlyteFile],
    scf_results_metadata: List[FlyteFile],
) -> SiteDftOutput:
    """Rank the checked sites by DFT energy and compare with the MLFF ranking."""
    if not (len(top_labels) == len(top_ml_delta_eV) == len(top_structures) == len(scf_results_metadata)):
        raise_user_error(logger, "SITE_LIST_MISMATCH",
                         "Each checked site needs its label, MLFF energy, structure and DFT result.")
    if not top_labels:
        raise_user_error(logger, "NO_SITES", "No site was checked with DFT.")

    done, failed = [], []
    for label, ml_delta, structure, meta in zip(top_labels, top_ml_delta_eV, top_structures, scf_results_metadata):
        energy = _energy(meta, label)
        if energy is None:
            failed.append(label)
            logger.warning("Site %s skipped: its DFT single point did not finish with an energy.", label)
        else:
            done.append({"site": label, "E_DFT_eV": energy, "dE_MLFF_eV": ml_delta, "_file": structure})
    if not done:
        raise_user_error(logger, "DFT_SCF_FAILED",
                         f"The DFT single point failed for every checked site ({', '.join(failed)}).")

    done.sort(key=lambda r: (r["E_DFT_eV"], r["site"]))
    e_min = done[0]["E_DFT_eV"]
    for r in done:
        r["dE_DFT_eV"] = round(r["E_DFT_eV"] - e_min, 6)
    best = done[0]
    gap = done[1]["dE_DFT_eV"] if len(done) > 1 else None
    agree = best["site"] == top_labels[0]
    logger.info("Most stable site (DFT): %s; MLFF %s.", best["site"], "agrees" if agree else "disagrees")

    best_path = f"best_site_{best['site']}.cif"
    shutil.copyfile(best["_file"].download(), best_path)

    public = [{k: v for k, v in r.items() if k != "_file"} for r in done]
    json_path = "adsorption_site_results.json"
    with open(json_path, "w") as handle:
        json.dump({
            "method": "DFT single points on MLFF-relaxed geometries; dE relative to the most stable site",
            "mlff_best_site": top_labels[0],
            "dft_best_site": best["site"],
            "ml_dft_agree": agree,
            "best_gap_eV": gap,
            "sites": public,
            "failed_sites": failed,
        }, handle, indent=2)

    csv_path = "adsorption_site_results.csv"
    with open(csv_path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["DFT_Rank", "Site", "E_DFT_eV", "dE_DFT_eV", "dE_MLFF_eV"])
        for rank, r in enumerate(public, 1):
            writer.writerow([rank, r["site"], r["E_DFT_eV"], r["dE_DFT_eV"], r["dE_MLFF_eV"]])

    return SiteDftOutput(
        dft_ranked_labels=[r["site"] for r in public],
        dft_delta_eV=[r["dE_DFT_eV"] for r in public],
        best_site=best["site"],
        best_site_structure=FlyteFile(best_path),
        best_gap_eV=gap,
        ml_dft_agree=agree,
        results_json=FlyteFile(json_path),
        results_csv=FlyteFile(csv_path),
    )
