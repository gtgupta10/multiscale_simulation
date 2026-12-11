
"""
Surface energy calculation task.

This task computes the surface energy (γ) of a slab structure using one of two
reference schemes:

  bulk : γ = (E_slab - N * E_bulk_per_atom) / (2 * A)
  2d   : γ = (E_multilayer - N * E_monolayer) / (2 * A)

Units : Energies in eV, area in Å²
Output: eV/Å²  and  J/m²  (1 eV/Å² = 16.0218 J/m²)

------------------------------------------------------------------------------
# For Local Testing with Docker (run from this task's folder)
docker run -it --rm \
  -v $(pwd):/workspace \
  -v $(realpath ../../utils):/utils \
  -w /workspace \
  REGISTRY/matter-flyte-tasks/reducer_cpu:v1 \
  /bin/bash -c 'export PYTHONPATH=$PYTHONPATH:/; exec /bin/bash'

# Then inside the container:
python matterv1_surfaceenergy_reduce.py
------------------------------------------------------------------------------
"""
import json
import csv
import logging
import os
from typing import Dict, List, NamedTuple, Optional

import flytekit
from flytekit import Resources, task
from flytekit.types.file import FlyteFile
from flytekit.types.directory import FlyteDirectory

from utils.task_errors import raise_user_error

logger = logging.getLogger(__name__)



EV_PER_A2_TO_J_PER_M2 = 16.0218


# ---------------------------------------------------------------------------
# Output Schema
# ---------------------------------------------------------------------------

class SurfaceEnergyOutput(NamedTuple):
    gamma_eV_A2: Optional[float]
    gamma_J_m2: Optional[float]
    results_json: Optional[FlyteFile]
    results_csv: Optional[FlyteFile]


# ---------------------------------------------------------------------------
# Core calculators
# ---------------------------------------------------------------------------

def _surface_energy_bulk(E_slab: float, N_atoms: int, E_bulk_per_atom: float, area: float) -> dict:
    """γ = (E_slab - N_surface_atoms * E_bulk_per_atom) / (2 * A)"""
    gamma = (E_slab - (N_atoms * E_bulk_per_atom)) / (2 * area)
    return {
        "mode": "bulk",
        "gamma_eV_A2": round(gamma, 8),
        "gamma_J_m2": round(gamma * EV_PER_A2_TO_J_PER_M2, 6),
    }


def _surface_energy_2d(E_multilayer: float, N_layers: int, E_monolayer: float, area: float) -> dict:
    """γ = (E_multilayer - N_layers * E_monolayer) / (2 * A)"""
    gamma = (E_multilayer - (N_layers * E_monolayer)) / (2 * area)
    return {
        "mode": "2d",
        "gamma_eV_A2": round(gamma, 8),
        "gamma_J_m2": round(gamma * EV_PER_A2_TO_J_PER_M2, 6),
    }


def _check_required(required: list, kwargs: dict, mode: str) -> None:
    missing = [k for k in required if kwargs.get(k) is None]
    if missing:
        raise_user_error(logger, "MISSING_SURFACE_ENERGY_INPUTS", f"Mode '{mode}' requires: {', '.join(missing)}.")


def _calculate(mode: str, area: float, **kwargs) -> dict:
    if area <= 0:
        raise_user_error(logger, "INVALID_SURFACE_AREA", f"The surface area must be positive; got {area} A^2.")

    if mode == "bulk":
        _check_required(["E_slab", "N_atoms", "E_bulk_per_atom"], kwargs, mode)
        return _surface_energy_bulk(
            E_slab=kwargs["E_slab"],
            N_atoms=kwargs["N_atoms"],
            E_bulk_per_atom=kwargs["E_bulk_per_atom"],
            area=area,
        )
    elif mode == "2d":
        _check_required(["E_multilayer", "N_layers", "E_monolayer"], kwargs, mode)
        return _surface_energy_2d(
            E_multilayer=kwargs["E_multilayer"],
            N_layers=kwargs["N_layers"],
            E_monolayer=kwargs["E_monolayer"],
            area=area,
        )
    else:
        raise_user_error(logger, "INVALID_SURFACE_ENERGY_MODE", f"Unknown mode '{mode}'. Choose 'bulk' or '2d'.")


# ---------------------------------------------------------------------------
# Structure-derived quantities (N_atoms, area) via ASE
# ---------------------------------------------------------------------------

def _derive_from_structure(structure_file: FlyteFile) -> Dict[str, float]:
    from ase.io import read
    import numpy as np

    atoms = read(structure_file.download())
    n_atoms = len(atoms)

    cell = atoms.get_cell()
    a_vec, b_vec = cell[0], cell[1]
    area = float(np.linalg.norm(np.cross(a_vec, b_vec)))

    flytekit.logger.info(
        f"Derived from surface slab structure: N_atoms (surface)={n_atoms}, area={area:.6f} Å²"
    )
    return {"N_atoms": n_atoms, "area": area}


def _resolve_structure_files(
    slab_structure_folder: Optional[FlyteDirectory] = None,
    slab_structures: Optional[List[FlyteFile]] = None,
) -> Dict[str, "object"]:
    from ase.io import read as _read
    import numpy as np

    candidates: List[str] = []

    if slab_structure_folder is not None:
        folder_path = slab_structure_folder.download()
        candidates = [
            os.path.join(folder_path, fname)
            for fname in sorted(os.listdir(folder_path))
            if os.path.isfile(os.path.join(folder_path, fname))
        ]
    elif slab_structures is not None:
        candidates = [f.download() for f in slab_structures]

    lookup: Dict[str, object] = {}
    for p in candidates:
        try:
            atoms = _read(p)
        except Exception as e:
            flytekit.logger.info(f"Skipping '{os.path.basename(p)}' — not a readable structure ({e})")
            continue
        stem = os.path.splitext(os.path.basename(p))[0]
        lookup[stem] = atoms

    return lookup


# ---------------------------------------------------------------------------
# Energy Extractor Helper
# ---------------------------------------------------------------------------

def _extract_energy(val: Optional[Dict[str, float]]) -> Optional[float]:
    """Extracts the first float energy value from the upstream final_energies dictionary."""
    if isinstance(val, dict):
        if not val:
            return None
        return float(next(iter(val.values())))
    return None


# ---------------------------------------------------------------------------
# Flyte task — surface energy calculation
# ---------------------------------------------------------------------------

@task(
    container_image="REGISTRY/matter-flyte-tasks/reducer_cpu:v1",
    requests=Resources(cpu="1", mem="1Gi", gpu="0"),
    limits=Resources(cpu="1", mem="1Gi", gpu="0"),
)
def surfaceenergy_reduce(
    mode: str,
    material_name: str = "Material",
    area: Optional[float] = None,
    slab_structure: Optional[FlyteFile] = None,
    E_slab: Optional[Dict[str, float]] = None,
    N_atoms: Optional[int] = None,
    E_bulk_per_atom: Optional[Dict[str, float]] = None,
    E_bulk: Optional[Dict[str, float]] = None,
    N_bulk_atoms: Optional[int] = None,
    E_multilayer: Optional[Dict[str, float]] = None,
    N_layers: Optional[int] = None,
    E_monolayer: Optional[Dict[str, float]] = None,
    batch_inputs: Optional[FlyteFile] = None,
    slab_structure_folder: Optional[FlyteDirectory] = None,
    slab_structures: Optional[List[FlyteFile]] = None,
) -> SurfaceEnergyOutput:
    import numpy as np
    
    # 1. Extract raw floats from the input dictionaries
    parsed_E_slab = _extract_energy(E_slab)
    parsed_E_bulk = _extract_energy(E_bulk)
    parsed_E_bulk_per_atom = _extract_energy(E_bulk_per_atom)
    parsed_E_multilayer = _extract_energy(E_multilayer)
    parsed_E_monolayer = _extract_energy(E_monolayer)

    # 2. Derive E_bulk_per_atom from total bulk energy and bulk unit cell atom count
    if parsed_E_bulk_per_atom is None and parsed_E_bulk is not None and N_bulk_atoms is not None:
        parsed_E_bulk_per_atom = parsed_E_bulk / N_bulk_atoms

    # ── Batch mode ──
    if batch_inputs is not None:
        with open(batch_inputs.download(), "r") as f:
            entries: List[dict] = json.load(f)

        structure_lookup = _resolve_structure_files(slab_structure_folder, slab_structures)
        all_results = []
        
        for entry in entries:
            name = entry.get("material_name", "Material")
            entry_mode = entry["mode"]

            e_slab = entry.get("E_slab")
            e_bulk = entry.get("E_bulk")
            e_bulk_per_atom = entry.get("E_bulk_per_atom")
            n_bulk_atoms = entry.get("N_bulk_atoms")
            
            if e_bulk_per_atom is None and e_bulk is not None and n_bulk_atoms is not None:
                e_bulk_per_atom = e_bulk / n_bulk_atoms

            entry_area = entry.get("area")
            area_source = "explicit input"
            structure_key = entry.get("structure_file", name)

            entry_n_atoms = entry.get("N_atoms")

            if (entry_area is None or entry_n_atoms is None) and structure_key in structure_lookup:
                atoms = structure_lookup[structure_key]
                cell = atoms.get_cell()
                if entry_area is None:
                    entry_area = float(np.linalg.norm(np.cross(cell[0], cell[1])))
                if entry_n_atoms is None:
                    entry_n_atoms = len(atoms)
                area_source = f"structure file '{structure_key}'"

            if entry_area is None:
                raise_user_error(logger, "MISSING_SURFACE_AREA", f"Entry '{name}' has no area and no matching structure file was found.")

            kwargs = {
                "E_slab": e_slab,
                "N_atoms": entry_n_atoms,
                "E_bulk_per_atom": e_bulk_per_atom,
                "E_multilayer": entry.get("E_multilayer"),
                "N_layers": entry.get("N_layers"),
                "E_monolayer": entry.get("E_monolayer"),
            }

            res = _calculate(entry_mode, entry_area, **kwargs)
            all_results.append({
                "material_name": name, "area": entry_area, "area_source": area_source,
                **res, **kwargs,
            })

        csv_path = "surface_energies_batch.csv"
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "Material_Name", "Mode", "Area_A2", "Area_Source",
                "Gamma_eV_A2", "Gamma_J_m2",
            ])
            for res in all_results:
                writer.writerow([
                    res["material_name"], res["mode"], res["area"], res["area_source"],
                    res["gamma_eV_A2"], res["gamma_J_m2"],
                ])

        return SurfaceEnergyOutput(
            gamma_eV_A2=None, gamma_J_m2=None,
            results_json=None, results_csv=FlyteFile(csv_path),
        )

    # ── Single calculation mode ──
    if slab_structure is not None:
        derived = _derive_from_structure(slab_structure)
        if N_atoms is None:
            N_atoms = derived["N_atoms"]
        if area is None:
            area = derived["area"]

    if area is None:
        raise_user_error(logger, "MISSING_SURFACE_AREA", "Give the surface area, or a slab structure to take it from.")

    calc_kwargs = dict(
        E_slab=parsed_E_slab, 
        N_atoms=N_atoms,                   # This is N (number of surface/slab atoms)
        E_bulk_per_atom=parsed_E_bulk_per_atom, 
        E_multilayer=parsed_E_multilayer, 
        N_layers=N_layers, 
        E_monolayer=parsed_E_monolayer,
    )
    results = _calculate(mode, area, **calc_kwargs)

    json_path = "surface_energy_result.json"
    output_record = {
        "material_name": material_name,
        "mode": results["mode"],
        "area_A2": area,
        "gamma_eV_A2": results["gamma_eV_A2"],
        "gamma_J_m2": results["gamma_J_m2"],
        "inputs": {k: v for k, v in calc_kwargs.items() if v is not None},
        "N_atoms_area_source": "slab_structure file" if slab_structure is not None else "explicit input",
    }
    with open(json_path, "w") as f:
        json.dump(output_record, f, indent=2)

    return SurfaceEnergyOutput(
        gamma_eV_A2=results["gamma_eV_A2"],
        gamma_J_m2=results["gamma_J_m2"],
        results_json=FlyteFile(json_path),
        results_csv=None,
    )

# ---------------------------------------------------------------------------
# Local smoke-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":

    # Note: E_slab, E_bulk, etc. below are illustrative placeholders.
    # They are wrapped in dictionaries (e.g., {"name": -85.3}) to accurately 
    # simulate the Dict[str, float] output from the upstream opt_mlff_dyn task.

    # ── Example A: manual mode — no structure file, area/N_atoms typed in by hand ──
    # Use this when you only have scalar energies (e.g. from a report or a
    # colleague) and no structure file to derive area/N_atoms from.
    result_bulk_manual = surfaceenergy_reduce(
        mode="bulk",
        area=12.34,             # must be supplied — no structure file available
        material_name="Si (manual)",
        E_slab={"Si_slab": -85.3},
        N_atoms=16,             # must be supplied — no structure file available
        # Demonstrating the new bulk atom division feature:
        E_bulk={"Si_bulk": -43.44}, 
        N_bulk_atoms=8,         # Task will compute E_bulk_per_atom = -43.44 / 8 = -5.43
    )
    print("\n[SUCCESS] Manual-mode task completed!")
    print(f"γ (eV/Å²) : {result_bulk_manual.gamma_eV_A2}")
    print(f"γ (J/m²)  : {result_bulk_manual.gamma_J_m2}")
    print(f"JSON file : {result_bulk_manual.results_json}")

    # ── Example B: structure-derived mode — area/N_atoms auto-extracted ──
    # `Si_slab.cif` is a real 2x2x3 Si(111) slab (12 atoms, 10 Å vacuum along c).
    # Generate it once with:
    #   from ase.build import fcc111; from ase.io import write
    #   write("Si_slab.cif", fcc111("Si", size=(2, 2, 3), a=5.43, vacuum=10.0))
    # This gives N_atoms=12 and area≈51.069 Å² automatically — neither needs
    # to be typed in below.
    # result_bulk_from_structure = surfaceenergy_reduce(
    #     mode="bulk",
    #     material_name="Si (from structure)",
    #     slab_structure=FlyteFile("Si_slab.cif"),
    #     E_slab={"Si_slab": -85.3},
    #     E_bulk_per_atom={"Si_bulk": -5.43}, # You can still pass the per-atom energy directly
    #     # area and N_atoms omitted on purpose — derived from Si_slab.cif
    # )
    # print("\n[SUCCESS] Structure-derived task completed!")
    # print(f"γ (eV/Å²) : {result_bulk_from_structure.gamma_eV_A2}")
    # print(f"γ (J/m²)  : {result_bulk_from_structure.gamma_J_m2}")
    # print(f"JSON file : {result_bulk_from_structure.results_json}")

    # ── Example C: 2D mode, manual — no structure file, area typed in by hand ──
    # result_2d_manual = surfaceenergy_reduce(
    #     mode="2d",
    #     area=12.34,
    #     material_name="MoS2 (manual)",
    #     E_multilayer={"MoS2_3layer": -356.8},
    #     N_layers=3,
    #     E_monolayer={"MoS2_mono": -115.3},
    # )
    # print("\n[SUCCESS] 2D manual-mode task completed!")
    # print(f"γ (eV/Å²) : {result_2d_manual.gamma_eV_A2}")
    # print(f"γ (J/m²)  : {result_2d_manual.gamma_J_m2}")
    # print(f"JSON file : {result_2d_manual.results_json}")

    # ── Example D: 2D mode, structure-derived area ──
    # `MoS2_3layer.cif` is a real 3-layer 2H-MoS2 slab (9 atoms, ~8.648 Å² area).
    # Generate it once with:
    #   from ase.build import mx2; from ase.io import write
    #   mono = mx2(formula="MoS2", kind="2H", a=3.16, thickness=3.19, vacuum=10.0)
    #   ... (stack 3 copies along c with ~6.5 Å interlayer spacing) ...
    #   write("MoS2_3layer.cif", stacked_atoms)
    #
    # N_layers=3 is known from having built/uploaded this structure (visible in
    # the UI already) — area is derived automatically from the file, no need
    # to type it in.
    # result_2d_from_structure = surfaceenergy_reduce(
    #     mode="2d",
    #     material_name="MoS2 (3-layer, from structure)",
    #     slab_structure=FlyteFile("MoS2_3layer.cif"),
    #     E_multilayer={"MoS2_3layer": -356.8},
    #     N_layers=3,
    #     E_monolayer={"MoS2_mono": -115.3},
    #     # area omitted on purpose — derived from MoS2_3layer.cif
    # )
    # print("\n[SUCCESS] 2D structure-derived task completed!")
    # print(f"γ (eV/Å²) : {result_2d_from_structure.gamma_eV_A2}")
    # print(f"γ (J/m²)  : {result_2d_from_structure.gamma_J_m2}")
    # print(f"JSON file : {result_2d_from_structure.results_json}")

    # ── Example E: batch mode, multiple structures at once ──
    # `structures_folder/` contains Si_slab.cif and MoS2_3layer.cif (real files
    # from Examples B/D). `batch_inputs.json` lists each material's mode +
    # energies, with `material_name` matching each file's name (no extension)
    # — `area` is deliberately omitted from both entries and gets auto-derived
    # per structure. Contents of batch_inputs.json:
    #   [
    #     {"material_name": "Si_slab", "mode": "bulk",
    #      "E_slab": {"Si_slab": -85.3}, "E_bulk": {"Si_bulk": -43.44}, "N_bulk_atoms": 8},
    #     {"material_name": "MoS2_3layer", "mode": "2d",
    #      "E_multilayer": {"MoS2_3layer": -356.8}, "N_layers": 3, "E_monolayer": {"MoS2_mono": -115.3}}
    #   ]
    # result_batch = surfaceenergy_reduce(
    #     mode="bulk",   # ignored — batch_inputs drives everything
    #     batch_inputs=FlyteFile("/workspace/batch_inputs.json"),
    #     slab_structure_folder=FlyteDirectory("/workspace/structures_folder/"),
    # )
    # print("\n[SUCCESS] Batch task completed!")
    # print(f"Output CSV : {result_batch.results_csv}")
