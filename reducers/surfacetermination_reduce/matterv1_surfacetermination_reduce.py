"""
Surface-termination reducer: surface energy of every relaxed termination, and the
most stable one, for the surface energy + work function workflow.

This is a REDUCER task (common/dev/guides/workflow_rules.md §2.9): a small,
pure-Python unit of work the workflow calls so the workflow file stays free of
logic.

Why it exists: surfaceenergy_reduce computes gamma for ONE slab from energies
given as {name: energy} dicts, while pw_qe returns its energy inside a
results_metadata JSON file, and the workflow needs to compare N terminations and
hand the winner on to the SCF + work-function steps. A workflow cannot open a file
or pick a minimum, so this task does it. The gamma formula, unit constant and rounding
are surfaceenergy_reduce's bulk mode (_surface_energy_bulk), restated here because the
workflow builder stages only the task modules a workflow imports, not a task's own
imports of other tasks:

    gamma = (E_slab - N_slab * E_bulk_per_atom) / (2 * A)

Rules:
* A termination whose relaxation failed (success: false, or no energy) is skipped
  and listed under failed_terminations in the results JSON.
* The bulk reference is only valid for a slab with the bulk's stoichiometry. A
  non-stoichiometric termination still gets a gamma, flagged stoichiometric=false,
  but it is not eligible to be the most stable one. If no termination is both
  successful and stoichiometric, the run fails with NO_VALID_TERMINATION.
* The 2A denominator assumes both slab faces are the same termination (the surface
  builder's symmetrize option, on by default).
* Geometries (N, area, stoichiometry, cell c, the chosen slab) are read from each
  run's pw.x output at its last ionic step: pw_qe always returns output_file, while
  relaxed_structure is optional and absent for a failed run.

Approved 2026-11-21 for wf_surface_workfunction (formula, inputs, outputs, image
reducer_cpu). It runs before that workflow's SCF and work-function steps, which need
its choice of termination. Test table: tests/data/tasks/surfacetermination_reduce/.

# Registration: registered together with the workflow that calls it
# (common/dev/build_workflow.sh workflows/wf_surface_workfunction/matterv1_wf_surface_workfunction.py),
# or alone:
#   common/dev/register.sh tasks/reducers/surfacetermination_reduce/matterv1_surfacetermination_reduce.py
"""

import csv
import json
import logging
from typing import List, NamedTuple, Optional

from flytekit import Resources, task
from flytekit.types.file import FlyteFile

from utils.task_errors import raise_user_error

logger = logging.getLogger(__name__)

# The shared light image of every reducer (workflow_rules.md 2.5): pure Python, flytekit, ASE.
TASK_IMAGE = "REGISTRY/matter-flyte-tasks/reducer_cpu:v1"

# Relative tolerance when comparing the slab's element ratios with the bulk's.
_STOICH_TOL = 1e-3
# Same constant as surfaceenergy_reduce.
EV_PER_A2_TO_J_PER_M2 = 16.0218


def _surface_energy_bulk(E_slab: float, N_atoms: int, E_bulk_per_atom: float, area: float) -> dict:
    """gamma = (E_slab - N * E_bulk_per_atom) / (2 * A), as surfaceenergy_reduce computes it."""
    gamma = (E_slab - (N_atoms * E_bulk_per_atom)) / (2 * area)
    return {"gamma_eV_A2": round(gamma, 8), "gamma_J_m2": round(gamma * EV_PER_A2_TO_J_PER_M2, 6)}


class SurfaceTerminationOutput(NamedTuple):
    termination_labels: List[str]          # successful terminations, in builder order
    surface_energies_J_m2: List[float]     # gamma of each label above
    best_termination: str
    best_surface_energy_J_m2: float
    best_surface_energy_eV_A2: float
    best_slab_structure: FlyteFile         # relaxed geometry of the most stable termination
    best_cell_c_ang: float                 # its c length (incl. vacuum), for the work function
    bulk_energy_per_atom_eV: float
    results_json: FlyteFile
    results_csv: FlyteFile


def _read_metadata(file: FlyteFile, what: str) -> dict:
    try:
        with open(file.download(), "r") as handle:
            return json.load(handle)
    except Exception:
        raise_user_error(logger, "UNREADABLE_RESULTS_METADATA",
                         f"The results metadata of {what} could not be read.")


def _energy(meta: dict) -> Optional[float]:
    if not meta.get("success", False):
        return None
    energy = meta.get("energy_eV")
    return float(energy) if energy is not None else None


def _final_geometry(output_file: FlyteFile, what: str):
    from ase.io import read

    try:
        return read(output_file.download(), format="espresso-out", index=-1)
    except Exception:
        raise_user_error(logger, "UNREADABLE_QE_OUTPUT",
                         f"The final geometry of {what} could not be read from its pw.x output.")


def _composition_ratios(atoms) -> dict:
    symbols = atoms.get_chemical_symbols()
    counts = {s: symbols.count(s) for s in set(symbols)}
    smallest = min(counts.values())
    return {s: n / smallest for s, n in counts.items()}


def _same_stoichiometry(slab_atoms, bulk_ratios: dict) -> bool:
    slab_ratios = _composition_ratios(slab_atoms)
    if set(slab_ratios) != set(bulk_ratios):
        return False
    return all(abs(slab_ratios[s] - bulk_ratios[s]) <= _STOICH_TOL * bulk_ratios[s] for s in bulk_ratios)


@task(
    container_image=TASK_IMAGE,
    requests=Resources(cpu="1", mem="1Gi", gpu="0"),
    limits=Resources(cpu="1", mem="1Gi", gpu="0"),
)
def surfacetermination_reduce(
    bulk_results_metadata: FlyteFile,
    bulk_output_file: FlyteFile,
    termination_labels: List[str],
    slab_results_metadata: List[FlyteFile],
    slab_output_files: List[FlyteFile],
    material_name: str = "Material",
) -> SurfaceTerminationOutput:
    """Rank the relaxed terminations by surface energy and return the most stable one.

    Geometries are read from the pw.x output files (the last ionic step), which
    pw_qe always returns, rather than from relaxed_structure, which is Optional and
    absent for a failed run.
    """
    import numpy as np
    from ase.io import write

    if not (len(termination_labels) == len(slab_results_metadata) == len(slab_output_files)):
        raise_user_error(logger, "TERMINATION_LIST_MISMATCH",
                         "Each termination needs a label, a results metadata file and a pw.x output file.")
    if not termination_labels:
        raise_user_error(logger, "NO_TERMINATIONS", "The surface builder produced no terminations.")

    # ── Bulk reference ──
    bulk_meta = _read_metadata(bulk_results_metadata, "the bulk relaxation")
    bulk_energy = _energy(bulk_meta)
    n_bulk = bulk_meta.get("n_atoms")
    if bulk_energy is None or not n_bulk:
        raise_user_error(logger, "BULK_RELAXATION_FAILED",
                         "The bulk relaxation did not finish with an energy, so no surface energy "
                         "can be computed. Check the bulk relaxation output.")
    e_bulk_per_atom = bulk_energy / int(n_bulk)
    bulk_ratios = _composition_ratios(_final_geometry(bulk_output_file, "the bulk relaxation"))

    # ── Each termination ──
    results, failed = [], []
    for label, meta_file, output_file in zip(termination_labels, slab_results_metadata, slab_output_files):
        meta = _read_metadata(meta_file, f"termination {label}")
        e_slab = _energy(meta)
        if e_slab is None:
            failed.append({"termination": label, "reason": meta.get("error_message") or "no energy"})
            logger.warning("Termination %s skipped: its relaxation did not finish with an energy.", label)
            continue

        atoms = _final_geometry(output_file, f"termination {label}")
        cell = atoms.get_cell()
        area = float(np.linalg.norm(np.cross(cell[0], cell[1])))
        n_slab = len(atoms)
        gamma = _surface_energy_bulk(E_slab=e_slab, N_atoms=n_slab, E_bulk_per_atom=e_bulk_per_atom, area=area)
        results.append({
            "termination": label,
            "E_slab_eV": e_slab,
            "N_atoms": n_slab,
            "formula": atoms.get_chemical_formula(),
            "area_A2": area,
            "cell_c_A": float(np.linalg.norm(cell[2])),
            "stoichiometric": _same_stoichiometry(atoms, bulk_ratios),
            "gamma_eV_A2": gamma["gamma_eV_A2"],
            "gamma_J_m2": gamma["gamma_J_m2"],
            "_atoms": atoms,
        })

    eligible = [r for r in results if r["stoichiometric"]]
    if not eligible:
        failed_names = ", ".join(f["termination"] for f in failed) or "none"
        raise_user_error(logger, "NO_VALID_TERMINATION",
                         "No termination both relaxed successfully and kept the bulk stoichiometry, "
                         f"so the bulk-referenced surface energy is not defined. Failed: {failed_names}.")
    best = min(eligible, key=lambda r: r["gamma_J_m2"])
    logger.info("Most stable termination: %s (gamma = %.4f J/m^2)", best["termination"], best["gamma_J_m2"])

    # ── Files ──
    best_path = f"best_slab_{best['termination']}.cif"
    write(best_path, best["_atoms"])

    public = [{k: v for k, v in r.items() if k != "_atoms"} for r in results]
    json_path = "surface_termination_results.json"
    with open(json_path, "w") as handle:
        json.dump({
            "material_name": material_name,
            "reference": "bulk",
            "formula": "gamma = (E_slab - N * E_bulk_per_atom) / (2 * A)",
            "E_bulk_eV": bulk_energy,
            "N_bulk_atoms": int(n_bulk),
            "E_bulk_per_atom_eV": e_bulk_per_atom,
            "terminations": public,
            "failed_terminations": failed,
            "best_termination": best["termination"],
            "best_gamma_J_m2": best["gamma_J_m2"],
        }, handle, indent=2)

    csv_path = "surface_termination_results.csv"
    with open(csv_path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Termination", "Formula", "N_atoms", "Area_A2", "E_slab_eV",
                         "Stoichiometric", "Gamma_eV_A2", "Gamma_J_m2"])
        for r in public:
            writer.writerow([r["termination"], r["formula"], r["N_atoms"], r["area_A2"], r["E_slab_eV"],
                             r["stoichiometric"], r["gamma_eV_A2"], r["gamma_J_m2"]])

    return SurfaceTerminationOutput(
        termination_labels=[r["termination"] for r in results],
        surface_energies_J_m2=[r["gamma_J_m2"] for r in results],
        best_termination=best["termination"],
        best_surface_energy_J_m2=best["gamma_J_m2"],
        best_surface_energy_eV_A2=best["gamma_eV_A2"],
        best_slab_structure=FlyteFile(best_path),
        best_cell_c_ang=best["cell_c_A"],
        bulk_energy_per_atom_eV=e_bulk_per_atom,
        results_json=FlyteFile(json_path),
        results_csv=FlyteFile(csv_path),
    )
