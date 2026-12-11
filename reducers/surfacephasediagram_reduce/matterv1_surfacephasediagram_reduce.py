"""
tasks/reducers/surfacephasediagram_reduce/matterv1_surfacephasediagram_reduce.py

Reducer task for the surface phase diagram pipeline.

This file contains ONLY the reducer: a plain @task that consumes flattened,
parallel lists of the specific fields it needs, and performs all result
analysis: stoichiometry diffing against the 'clean' configuration, ideal-gas
chemical potentials for gas-phase references, DeltaG(T, P) surface
free-energy grid assembly, and CSV/JSON/summary/PNG/interactive-HTML output.

CHANGED FROM PRIOR VERSION:
    No new SCF is run to obtain structure/energy. Each configuration's
    relaxed structure AND total energy are parsed directly out of the
    uploaded, already-converged pw.x .out file (`scf_output_files`) via
    ASE. The previous `scf_input_files` (parsed .pwi) + `scf_results_metadata`
    (results_metadata.json produced by pw_qe) inputs are gone — replaced by
    a single `scf_output_files: List[FlyteFile]` pointing at each config's
    `.pwo`/`.out` file. Per-configuration gas-reference overrides
    (gas_formula / gas_symmetry_number / gas_spin_multiplicity, all
    optional, coming straight from the wizard's `configs` repeater) are now
    threaded through and take precedence over the hardcoded `_GAS_PROPS`
    lookup table when present.

This file does NOT import or call pw_qe / pw_qe_dyn / phononfd_qe /
phononfd_qe_dyn. It expects the caller's own dynamic/workflow to run the
phonon fan-out task and hand its resolved output fields to this reducer as
plain, flattened list inputs.

WHY THIS TASK TAKES FLATTENED List[FlyteFile]/List[float] INPUTS INSTEAD OF
List[QEOutputData]/List[PhononOutputData]:
A prior revision wrapped each fan-out iteration's task-output promises into a
user-defined @dataclass (QEOutputData / PhononOutputData) inside the calling
@dynamic, then appended those dataclass instances to a list. That fails at
compile time with:
    TypeError: Failed to Bind variable '...': 'Promise' object is not callable
because Flyte's compiler can bind a bare Promise placed DIRECTLY as a list
element (e.g. into a List[FlyteFile]), but it cannot reach INSIDE a
plain Python dataclass instance to find and bind Promises nested in its
fields — when the dataclass-holding-list is serialized (via mashumaro), it
finds raw Promise objects where concrete values are expected and fails.
The fix is to never nest a Promise inside a constructed Python object; only
ever place Promises as bare list elements. This reducer's signature reflects
that: one parallel List[...] per field it actually needs.

# For Registration (CI/CD with utils)
rm -rf ./utils
cp -r ../../utils ./
conda activate flyte
pyflyte register matterv1_surfacephasediagram_reduce.py --project flytesnacks --domain development
rm -rf ./utils
# or from the root of the repo:
# common/dev/register.sh tasks/reducers/surfacephasediagram_reduce/matterv1_surfacephasediagram_reduce.py --conda-env flyte
"""

import csv
import io
import json
import logging
import os
from collections import Counter
from typing import Dict, List, NamedTuple, Optional

from flytekit import Resources, task
from flytekit.types.file import FlyteFile

from utils.task_errors import raise_user_error

logger = logging.getLogger(__name__)


# -------------------------------------------------------------------------
# Output Schema — NamedTuple is fine here since it is used ONLY as this
# task's own return annotation (the one context where NamedTuple is safe
# in Flyte's type engine).
# -------------------------------------------------------------------------
class PhaseDiagramOutput(NamedTuple):
    results_csv:        FlyteFile            # DeltaG(T, P) table for all configs
    results_json:       FlyteFile            # Full grid + stable-phase map
    plot_png:           Optional[FlyteFile]  # 2-D phase map image (T vs logP); None if matplotlib unavailable
    summary_txt:        FlyteFile            # Human-readable summary
    phase_diagram_html: FlyteFile            # Interactive Chart.js HTML viewer


# -------------------------------------------------------------------------
# Physical constants
# -------------------------------------------------------------------------
_EV_TO_J     = 1.602176634e-19
_KB_EV       = 8.617333262e-5
_KB_J        = 1.380649e-23
_H_J         = 6.62607015e-34
_AMU_TO_KG   = 1.66053906660e-27
_P0_PA       = 101325.0
_C_CM_S      = 2.99792458e10
_KJMOL_TO_EV = 0.0103643  # 1 kJ/mol -> eV
_RY_TO_EV    = 13.605693009  # Rydberg -> eV, used only by the .pwo text-fallback parser

_GAS_PROPS = {
    "H2":  {"symmetry_number": 2,  "spin_multiplicity": 1},
    "O2":  {"symmetry_number": 2,  "spin_multiplicity": 3},
    "N2":  {"symmetry_number": 2,  "spin_multiplicity": 1},
    "CO":  {"symmetry_number": 1,  "spin_multiplicity": 1},
    "NH3": {"symmetry_number": 3,  "spin_multiplicity": 1},
    "CH4": {"symmetry_number": 12, "spin_multiplicity": 1},
    "CO2": {"symmetry_number": 2,  "spin_multiplicity": 1},
    "H2O": {"symmetry_number": 2,  "spin_multiplicity": 1},
}


def _formula_string(formula_dict: Dict[str, int]) -> str:
    return "".join(f"{el}{n if n > 1 else ''}" for el, n in sorted(formula_dict.items()))


def _parse_molecule_formula(s: str) -> Dict[str, int]:
    import re
    return {el: (int(n) if n else 1) for el, n in re.findall(r'([A-Z][a-z]?)(\d*)', s) if el}


def _canonical_formula(s: str) -> str:
    return _formula_string(_parse_molecule_formula(s))


_GAS_PROPS_CANONICAL = {_canonical_formula(name): props for name, props in _GAS_PROPS.items()}


def _read_atoms_and_energy_from_pwo(path: str):
    """Parses a converged QE .pwo file directly: returns (ase.Atoms, energy_eV).

    No SCF is launched here — this reads the already-converged relaxed
    structure and total energy straight out of the uploaded pw.x output
    file. Tries ASE's espresso-out reader first (it attaches a
    SinglePointCalculator with energy already in eV); falls back to a
    regex grab of the last '!    total energy' line (in Ry) if ASE's
    reader can't extract an energy for some reason.
    """
    from ase.io import read

    atoms = None
    energy_eV = None
    try:
        atoms = read(path, format="espresso-out", index=-1)  # final ionic step = relaxed geometry
        energy_eV = atoms.get_potential_energy()
    except Exception:
        pass

    if atoms is None:
        raise_user_error(logger, "INVALID_PW_OUTPUT_FILE", f"Could not read a structure from the pw.x output file {os.path.basename(str(path))}.")

    if energy_eV is None:
        with open(path) as f:
            lines = f.readlines()
        for line in reversed(lines):
            if "!" in line and "total energy" in line:
                try:
                    energy_eV = float(line.split("=")[1].split("Ry")[0].strip()) * _RY_TO_EV
                except Exception:
                    continue
                break

    if energy_eV is None:
        raise_user_error(logger, "INVALID_PW_OUTPUT_FILE", f"The pw.x output file {os.path.basename(str(path))} has no total energy.")

    return atoms, energy_eV


def _ideal_gas_mu(T, P_Pa, E_dft, freqs_cm1, mass_kg, I_kg_m2, sigma, spin_mult):
    """Ideal-gas chemical potential (eV) at temperature T (K) and pressure P_Pa (Pa)."""
    import numpy as np
    V = _KB_J * T / P_Pa
    q_trans = (2 * np.pi * mass_kg * _KB_J * T / (_H_J ** 2)) ** 1.5 * V
    I_A, I_B, I_C = (list(I_kg_m2) + [0.0, 0.0, 0.0])[:3] if len(I_kg_m2) < 3 else I_kg_m2
    if I_A < 1e-46:
        I_nz = I_B if I_B > 1e-46 else I_C
        q_rot = (8 * np.pi ** 2 * I_nz * _KB_J * T) / (sigma * _H_J ** 2) if I_nz > 1e-46 else 1.0
    else:
        q_rot = (np.sqrt(np.pi) / sigma) * ((8 * np.pi ** 2 * _KB_J * T / _H_J ** 2) ** 1.5) * np.sqrt(I_A * I_B * I_C)
    q_rot = max(1.0, q_rot)
    zpe = F_vib_therm = 0.0
    for f in freqs_cm1:
        if f > 50.0:
            e_J = f * _H_J * _C_CM_S
            zpe += 0.5 * e_J
            F_vib_therm += _KB_J * T * np.log(1 - np.exp(-e_J / (_KB_J * T)))
    G_J = E_dft * _EV_TO_J + zpe + F_vib_therm - _KB_J * T * np.log(q_trans * q_rot * spin_mult)
    return G_J / _EV_TO_J


def _parse_thermal_properties_file(path: str):
    """Parses phononfd_qe's thermal_properties.txt (T/F/S/Cv table, F in kJ/mol) into (T_arr, F_kJmol_arr)."""
    import numpy as np
    T_list, F_list = [], []
    with open(path) as f:
        lines = f.readlines()[1:]  # skip header
    for line in lines:
        parts = line.strip().split("\t")
        if len(parts) < 2:
            continue
        T_list.append(float(parts[0]))
        F_list.append(float(parts[1]))
    return np.array(T_list), np.array(F_list)


def _parse_representative_frequencies(path: str) -> List[float]:
    """Reads phononfd_qe's phonon_eigenvalues.txt and returns the frequencies (cm^-1) from the
    first k-point row, used as the representative vibrational mode set for a gas-phase reference."""
    with open(path) as f:
        lines = f.readlines()[1:]  # skip header
    if not lines:
        return []
    parts = lines[0].strip().split("\t")
    if len(parts) < 2:
        return []
    return [float(x) for x in parts[1].split()]


def _build_phase_diagram_html(
    labels: List[str],
    G: Dict[str, "object"],
    idx_p0_col: int,
    temp_grid,
    cell_area_ang2: float,
    system_label: str,
    logP_min: float,
    logP_max: float,
    out_path: str,
):
    """Renders an interactive Chart.js phase diagram (ΔG vs T at a fixed reference pressure)
    as a self-contained HTML file."""
    import math
    import json as _json
    colors = ["#5a8fd6", "#e07b3a", "#4caa72", "#c256b8", "#b5541c", "#2d8a6e"]
    dashes = [[], [6, 4], [2, 3], [8, 3, 2, 3], [4, 2], [10, 3]]
    datasets = []
    for i, lbl in enumerate(labels):
        vals = (G[lbl][:, idx_p0_col] * 1000.0).round(4).tolist()  # eV/Å² -> meV/Å²
        datasets.append({"label": lbl, "color": colors[i % len(colors)], "dash": dashes[i % len(dashes)], "data_1atm": vals})
    T_js = _json.dumps([float(t) for t in temp_grid])
    datasets_js = _json.dumps(datasets)
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>{system_label} — Surface Phase Diagram</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.js"></script>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: system-ui, sans-serif; background: #f8f8f6; color: #1a1a18; padding: 24px; }}
  h1 {{ font-size: 18px; font-weight: 500; margin-bottom: 4px; }}
  .subtitle {{ font-size: 12px; color: #666; margin-bottom: 20px; }}
  .card {{ background: #fff; border: 1px solid #ddd; border-radius: 10px; padding: 20px; }}
  .controls {{ display: flex; gap: 20px; align-items: center; flex-wrap: wrap; margin-bottom: 18px; }}
  .controls label {{ font-size: 13px; color: #555; }}
  .controls input[type=range] {{ width: 220px; }}
  .controls span {{ font-size: 13px; font-weight: 500; min-width: 130px; }}
  .chart-wrap {{ position: relative; height: 400px; width: 100%; }}
  .legend-row {{ display: flex; flex-wrap: wrap; gap: 16px; margin-top: 14px; }}
  .legend-item {{ display: flex; align-items: center; gap: 7px; font-size: 12px; color: #333; }}
  .legend-swatch {{ width: 28px; height: 3px; border-radius: 2px; flex-shrink: 0; }}
  .note {{ font-size: 11px; color: #999; margin-top: 12px; line-height: 1.6; }}
</style>
</head>
<body>
<h1>{system_label} — Surface Free Energy vs Temperature</h1>
<p class="subtitle">DFT (QE) &middot; F<sub>vib</sub> from phonopy &middot; &Delta;G = [E(config) - E(clean) + &Delta;F<sub>vib</sub> - &Sigma; n&middot;&mu;(T,P)] / A</p>
<div class="card">
  <div class="controls">
    <label>Reference pressure log&#8321;&#8320;(P / Pa):</label>
    <input type="range" id="logPslider" min="{logP_min}" max="{logP_max}" step="0.25" value="{math.log10(_P0_PA):.3f}" disabled>
    <span id="logPval"></span>
  </div>
  <div class="chart-wrap">
    <canvas id="dgChart"></canvas>
  </div>
  <div class="legend-row" id="dgLegend"></div>
  <p class="note">Units: meV &Aring;&#8315;&sup2; &middot; Cell area A = {cell_area_ang2:.4f} &Aring;&sup2; &middot; Full grid data (all T, all P) is available in the accompanying JSON output for offline re-plotting at any pressure.</p>
</div>
<script>
const DATASETS = {datasets_js};
const T_AXIS = {T_js};
const ctx = document.getElementById('dgChart').getContext('2d');
new Chart(ctx, {{
  type: 'line',
  data: {{
    labels: T_AXIS,
    datasets: DATASETS.map(d => ({{
      label: d.label, data: d.data_1atm, borderColor: d.color, backgroundColor: 'transparent',
      borderWidth: 2, borderDash: d.dash, pointRadius: 0, tension: 0.3
    }}))
  }},
  options: {{
    responsive: true, maintainAspectRatio: false,
    plugins: {{
      legend: {{ display: false }},
      tooltip: {{
        mode: 'index', intersect: false,
        callbacks: {{
          title: items => 'T = ' + Number(items[0].label).toFixed(0) + ' K',
          label: item => item.dataset.label + ': ' + Number(item.raw).toFixed(3) + ' meV/Å²'
        }}
      }}
    }},
    scales: {{
      x: {{ title: {{ display: true, text: 'Temperature (K)' }} }},
      y: {{ title: {{ display: true, text: 'ΔG (meV/Å²)' }} }}
    }}
  }}
}});
const legRow = document.getElementById('dgLegend');
DATASETS.forEach(d => {{
  const item = document.createElement('div');
  item.className = 'legend-item';
  item.innerHTML = '<span class="legend-swatch" style="background:' + d.color + '"></span><span>' + d.label + '</span>';
  legRow.appendChild(item);
}});
document.getElementById('logPval').textContent = document.getElementById('logPslider').value + ' (reference)';
</script>
</body>
</html>"""
    with open(out_path, "w") as f:
        f.write(html)


# -------------------------------------------------------------------------
# Reducer Task
# -------------------------------------------------------------------------
@task(
    container_image="REGISTRY/matter-flyte-tasks/reducer_cpu:v1",
    requests=Resources(cpu="1", mem="4Gi", gpu="0"),
    limits=Resources(cpu="1", mem="4Gi", gpu="0"),
)
def surface_phase_diagram_reducer(
    config_labels: List[str],
    config_roles: List[str],
    # --- Per-configuration gas-reference overrides, parallel to config_labels.
    #     All optional; None means "use the hardcoded _GAS_PROPS lookup by
    #     parsed formula instead". Only meaningful for role in (gas_ref, bulk_ref). ---
    config_gas_formula: List[Optional[str]],
    config_gas_symmetry_number: List[Optional[float]],
    config_gas_spin_multiplicity: List[Optional[float]],
    # --- Single field per configuration: the converged QE .pwo/.out file itself.
    #     No SCF is run — relaxed structure AND total energy are parsed directly
    #     out of this file. ---
    scf_output_files: List[FlyteFile],
    # --- Flattened per-configuration fields from PhononOutput (phononfd_qe_dyn) ---
    # Optional because phononfd_qe declares them Optional; a missing one is refused below.
    phonon_zero_point_energies: List[Optional[float]],     # PhononOutput.zero_point_energy, parallel to config_labels
    phonon_thermal_properties: List[Optional[FlyteFile]],  # PhononOutput.thermal_properties, parallel to config_labels
    phonon_eigenvalues: List[Optional[FlyteFile]],         # PhononOutput.eigenvalues, parallel to config_labels
    # --- Analysis grid ---
    temp_min_K: float = 200.0,
    temp_max_K: float = 900.0,
    temp_step_K: float = 100.0,
    logP_min: float = -15.0,
    logP_max: float = 5.0,
    logP_step: float = 0.25,
    normalization: str = "area",
    system_label: str = "Surface Phase Diagram",
    output_prefix: str = "phase_diagram",
) -> PhaseDiagramOutput:
    """Assembles the surface phase diagram from flattened, parallel per-configuration fields.

    This task performs the only data-dependent analysis in the pipeline: it must be called
    after a fan-out (e.g. a @dynamic looping over configurations and calling
    phononfd_qe_dyn) has resolved every configuration's phonon outputs. Each list argument
    here is a bare list of Promises/values for one specific field — never a list of a
    constructed Python object holding nested Promises, which Flyte's compiler cannot bind.
    This task does not call pw_qe / pw_qe_dyn / phononfd_qe / phononfd_qe_dyn itself — it
    only consumes phononfd_qe_dyn's output fields and each configuration's already-converged
    QE output file.

    Args:
        config_labels: Label per configuration, parallel to every list below.
        config_roles: Role per configuration ("clean" | "slab" | "gas_ref" | "bulk_ref"),
            parallel to config_labels. Exactly one "clean" entry is required as the
            DeltaG=0 reference.
        config_gas_formula: Optional gas-formula override per configuration (role=gas_ref
            only). None falls back to parsing the formula from the structure.
        config_gas_symmetry_number: Optional symmetry-number override per configuration
            (role=gas_ref only). None falls back to the hardcoded _GAS_PROPS lookup.
        config_gas_spin_multiplicity: Optional spin-multiplicity override per configuration
            (role=gas_ref only). None falls back to the hardcoded _GAS_PROPS lookup.
        scf_output_files: The converged pw.x .out/.pwo file per configuration. Parsed
            directly with ASE for both the relaxed structure and the total energy — no SCF
            is launched by this pipeline.
        phonon_zero_point_energies: PhononOutput.zero_point_energy per configuration.
        phonon_thermal_properties: PhononOutput.thermal_properties per configuration
            (T/F/S/Cv table used to interpolate F_vib(T)).
        phonon_eigenvalues: PhononOutput.eigenvalues per configuration (used to get
            representative vibrational frequencies for gas-phase references).
            The three phonon lists may hold None (phononfd_qe's outputs are Optional);
            any None fails with MISSING_PHONON_RESULT, naming the configuration.
        temp_min_K: Lower bound of the phase-diagram temperature grid (K).
        temp_max_K: Upper bound of the phase-diagram temperature grid (K).
        temp_step_K: Step size between temperature grid points (K).
        logP_min: Lower bound of the log10(pressure / Pa) grid.
        logP_max: Upper bound of the log10(pressure / Pa) grid.
        logP_step: Step size between pressure grid points.
        normalization: "area" to normalize DeltaG by the clean config's cell area (meV/Å²
            for slabs); anything else leaves DeltaG unnormalized (eV).
        system_label: Human-readable system name shown in the summary and HTML viewer.
        output_prefix: Filename stem for all output files.

    Returns:
        PhaseDiagramOutput: results_csv, results_json, plot_png (optional), summary_txt,
        phase_diagram_html.
    """
    import numpy as np

    n = len(config_labels)
    if not (n == len(config_roles) == len(config_gas_formula) == len(config_gas_symmetry_number)
            == len(config_gas_spin_multiplicity) == len(scf_output_files)
            == len(phonon_zero_point_energies) == len(phonon_thermal_properties) == len(phonon_eigenvalues)):
        # The workflow builds these lists together: a mismatch is a wiring bug, not user input.
        raise ValueError("All input lists to surface_phase_diagram_reducer must be the same length.")
    for i in range(n):
        missing = [what for what, value in (("zero-point energy", phonon_zero_point_energies[i]),
                                            ("thermal properties", phonon_thermal_properties[i]),
                                            ("eigenvalues", phonon_eigenvalues[i])) if value is None]
        if missing:
            raise_user_error(
                logger, "MISSING_PHONON_RESULT",
                f"Configuration '{config_labels[i]}' has no phonon {', '.join(missing)}: "
                "its phonon calculation did not produce them, so no phase diagram can be built.",
            )

    # ---- Parse per-configuration data directly from each .pwo — no SCF run --------------
    parsed = []
    for i in range(n):
        label = config_labels[i]
        role = config_roles[i]

        local_pwo = scf_output_files[i].download()
        atoms, energy_eV = _read_atoms_and_energy_from_pwo(local_pwo)

        formula_dict = dict(Counter(atoms.get_chemical_symbols()))
        cell = atoms.get_cell()
        cell_area_ang2 = float(np.linalg.norm(np.cross(cell[0], cell[1])))
        mass_amu = float(sum(atoms.get_masses()))
        I_amu_ang2 = atoms.get_moments_of_inertia()
        moments_SI = sorted((np.array(I_amu_ang2) * _AMU_TO_KG * (1e-10) ** 2).tolist())
        T_arr, F_kJmol_arr = _parse_thermal_properties_file(phonon_thermal_properties[i].download())
        parsed.append({
            "label": label, "role": role, "energy_eV": float(energy_eV),
            "formula_dict": formula_dict, "cell_area_ang2": cell_area_ang2,
            "mass_amu": mass_amu, "moments_SI": moments_SI,
            "T_arr": T_arr, "F_kJmol_arr": F_kJmol_arr,
            "zpe_eV": float(phonon_zero_point_energies[i]),
            "eigenvalues_path": phonon_eigenvalues[i].download(),
            "gas_formula_override": config_gas_formula[i],
            "gas_symmetry_number_override": config_gas_symmetry_number[i],
            "gas_spin_multiplicity_override": config_gas_spin_multiplicity[i],
        })

    clean = next((c for c in parsed if c["role"] == "clean"), None)
    if clean is None:
        raise_user_error(logger, "INVALID_CLEAN_CONFIG", "No configuration has the role 'clean'; a clean surface is required as the reference.")
    clean_formula = clean["formula_dict"]
    cell_area_ang2 = clean["cell_area_ang2"] or 1.0

    # ---- Stoichiometry (adsorbate coverage diff against 'clean', own formula for refs) ------
    for c in parsed:
        if c["role"] == "clean":
            c["stoich"] = {}
        elif c["role"] == "slab":
            c["stoich"] = {el: cnt - clean_formula.get(el, 0)
                           for el, cnt in c["formula_dict"].items() if cnt > clean_formula.get(el, 0)}
        else:  # gas_ref / bulk_ref
            c["stoich"] = dict(c["formula_dict"])

    # ---- Temperature grid + interpolated F_vib(T) for clean/slab configs -------------------
    temp_grid = np.arange(temp_min_K, temp_max_K + temp_step_K / 2.0, temp_step_K)
    kT = _KB_EV * temp_grid
    for c in parsed:
        if c["role"] in ("clean", "slab"):
            c["F_vib_eV"] = np.interp(temp_grid, c["T_arr"], c["F_kJmol_arr"]) * _KJMOL_TO_EV
    F_clean = next(c["F_vib_eV"] for c in parsed if c["role"] == "clean")

    # ---- Chemical potentials from gas/bulk references --------------------------------------
    mu_refs: Dict[str, "np.ndarray"] = {}
    for c in parsed:
        if c["role"] not in ("gas_ref", "bulk_ref"):
            continue
        freqs_cm1 = _parse_representative_frequencies(c["eigenvalues_path"])
        ref_el = list(c["stoich"].keys())[0] if c["stoich"] else list(c["formula_dict"].keys())[0]
        count = c["stoich"].get(ref_el, 1) or 1

        # Prefer the wizard-supplied gas_formula override for the lookup key;
        # fall back to the formula parsed straight from the structure.
        molecule = c["gas_formula_override"] or _formula_string(c["formula_dict"])
        default_props = _GAS_PROPS_CANONICAL.get(
            _canonical_formula(molecule), {"symmetry_number": 1, "spin_multiplicity": 1}
        )
        props = {
            "symmetry_number": (
                c["gas_symmetry_number_override"]
                if c["gas_symmetry_number_override"] is not None
                else default_props["symmetry_number"]
            ),
            "spin_multiplicity": (
                c["gas_spin_multiplicity_override"]
                if c["gas_spin_multiplicity_override"] is not None
                else default_props["spin_multiplicity"]
            ),
        }

        mass_kg = c["mass_amu"] * _AMU_TO_KG
        mu_grid = np.array([
            _ideal_gas_mu(T, _P0_PA, c["energy_eV"], freqs_cm1, mass_kg, c["moments_SI"],
                          props["symmetry_number"], props["spin_multiplicity"])
            for T in temp_grid
        ])
        mu_refs[ref_el] = mu_grid / count

    # ---- DeltaG(T, P) grid for clean/slab configs -------------------------------------------
    logP_array = np.arange(logP_min, logP_max + logP_step / 2.0, logP_step)
    G: Dict[str, "np.ndarray"] = {}
    for c in parsed:
        if c["role"] not in ("clean", "slab"):
            continue
        dFv = c["F_vib_eV"] - F_clean
        dG_TP = np.zeros((len(temp_grid), len(logP_array)))
        for j, logP in enumerate(logP_array):
            lnP = np.log(10) * logP - np.log(_P0_PA)
            dG_col = (c["energy_eV"] - clean["energy_eV"]) + dFv
            for el, cnt in c["stoich"].items():
                if el in mu_refs:
                    mu_el_P = mu_refs[el] + 0.5 * kT * lnP
                    dG_col = dG_col - cnt * mu_el_P
            dG_TP[:, j] = dG_col
        norm = cell_area_ang2 if normalization == "area" else 1.0
        G[c["label"]] = dG_TP / norm

    labels = list(G.keys())

    # ---- Write outputs ------------------------------------------------------------------
    outdir = "./outputs/phase_diagram"
    os.makedirs(outdir, exist_ok=True)
    pfx = os.path.join(outdir, output_prefix)

    csv_path = f"{pfx}.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["T_K", "log10_P_Pa"] + labels + ["stable"])
        for i, T in enumerate(temp_grid):
            for j, lP in enumerate(logP_array):
                row_g = [G[lbl][i, j] for lbl in labels]
                stable = labels[int(np.argmin(row_g))]
                writer.writerow([float(T), round(float(lP), 4)] + [round(float(v), 8) for v in row_g] + [stable])

    stable_map = [[labels[int(np.argmin([G[l][i, j] for l in labels]))] for j in range(len(logP_array))]
                  for i in range(len(temp_grid))]
    json_path = f"{pfx}.json"
    with open(json_path, "w") as f:
        json.dump({
            "T_K": temp_grid.tolist(), "logP_Pa": logP_array.tolist(),
            "configs": {lbl: G[lbl].tolist() for lbl in labels},
            "stable_phase": stable_map, "cell_area_ang2": cell_area_ang2,
            "system_label": system_label,
        }, f, indent=2)

    txt_path = f"{pfx}_summary.txt"
    buf = io.StringIO()
    buf.write(f"\n{'='*60}\n  PHASE DIAGRAM SUMMARY - {system_label}\n{'='*60}\n")
    buf.write(f"  {'Config':<22} {'Role':<10} {'E_DFT (eV)':>14} {'ZPE (eV)':>12}\n  {'-'*58}\n")
    for c in parsed:
        buf.write(f"  {c['label']:<22} {c['role']:<10} {c['energy_eV']:>14.6f} {c['zpe_eV']:>12.6f}\n")
    buf.write(f"\n  Normalization : {normalization}\n  Cell area     : {cell_area_ang2:.4f} A^2\n")
    buf.write(f"\n  {'T(K)':>8}  {'logP':>6}  {'Stable':>22}\n  {'-'*40}\n")
    sample_points = [
        (temp_grid[0], logP_array[len(logP_array) // 2]),
        (temp_grid[len(temp_grid) // 2], logP_array[0]),
        (temp_grid[-1], logP_array[-1]),
    ]
    for Tc, lPc in sample_points:
        i = int(np.argmin(np.abs(temp_grid - Tc)))
        j = int(np.argmin(np.abs(logP_array - lPc)))
        buf.write(f"  {temp_grid[i]:>8.0f}  {logP_array[j]:>6.1f}  {stable_map[i][j]:>22s}\n")
    buf.write(f"\n{'='*60}\n")
    summary = buf.getvalue()
    with open(txt_path, "w") as f:
        f.write(summary)
    print(summary)

    png_path = f"{pfx}.png"
    plot_png_out: Optional[FlyteFile] = None
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
        n_cfg = len(labels)
        cmap = plt.cm.get_cmap("tab10", max(n_cfg, 1))
        sidx = np.array([[int(np.argmin([G[l][i, j] for l in labels])) for j in range(len(logP_array))]
                         for i in range(len(temp_grid))])
        fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw={"width_ratios": [3, 1]})
        ax = axes[0]
        ax.imshow(sidx.T, origin="lower", aspect="auto",
                  extent=[temp_grid[0], temp_grid[-1], logP_array[0], logP_array[-1]],
                  cmap=cmap, vmin=-0.5, vmax=n_cfg - 0.5, interpolation="nearest")
        Tg, Pg = np.meshgrid(temp_grid, logP_array)
        ax.contour(Tg, Pg, sidx.T, levels=np.arange(-0.5, n_cfg, 1), colors="k", linewidths=0.8, alpha=0.5)
        ax.set_xlabel("Temperature (K)", fontsize=12)
        ax.set_ylabel("log10(P / Pa)", fontsize=12)
        ax.set_title(f"{system_label} - Surface Phase Diagram", fontsize=13, fontweight="bold")
        axes[1].axis("off")
        axes[1].legend(handles=[mpatches.Patch(color=cmap(k), label=labels[k]) for k in range(n_cfg)],
                       loc="upper left", fontsize=9)
        plt.tight_layout()
        plt.savefig(png_path, dpi=180, bbox_inches="tight")
        plt.close()
        plot_png_out = FlyteFile(png_path)
    except Exception as e:
        print(f"[WARN] Skipping PNG generation (matplotlib unavailable or failed): {e}")
        plot_png_out = None

    html_path = f"{pfx}.html"
    idx_p0_col = int(np.argmin(np.abs(logP_array - np.log10(_P0_PA))))
    _build_phase_diagram_html(
        labels=labels, G=G, idx_p0_col=idx_p0_col, temp_grid=temp_grid,
        cell_area_ang2=cell_area_ang2, system_label=system_label,
        logP_min=logP_min, logP_max=logP_max, out_path=html_path,
    )

    return PhaseDiagramOutput(
        results_csv=FlyteFile(csv_path),
        results_json=FlyteFile(json_path),
        plot_png=plot_png_out,
        summary_txt=FlyteFile(txt_path),
        phase_diagram_html=FlyteFile(html_path),
    )