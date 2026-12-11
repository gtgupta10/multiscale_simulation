#!/usr/bin/env python3
"""
parse_wf.py
-----------
Parses avg.dat (from average.x) and the pw.x output to extract:
  - V_vacuum  : electrostatic potential plateau in vacuum region
  - E_Fermi   : from pw.x SCF output
  - Phi = V_vac - E_Fermi  (work function, eV)

Writes three artifacts (in --out-dir):
  - work_function_result.txt   human-readable summary
  - work_function_result.json  structured result (for downstream chaining)
  - workfunction_plot.html     self-contained interactive Chart.js plot of
                                the planar-averaged potential vs z, with the
                                Fermi level, vacuum level, and the averaging
                                window used to detect it marked on the curve.

Usable both as a CLI (`python parse_wf.py <prefix> --pw-out <path>`) and as
a module (`from parse_wf import compute_work_function`).
"""

import argparse
import json
import os
import re
import sys

import numpy as np

RY_TO_EV = 13.6057039763
BOHR_TO_ANG = 0.529177


def parse_fermi(pw_out: str) -> float:
    pattern = re.compile(r"the Fermi energy is\s+([-\d.]+)\s+ev", re.IGNORECASE)
    matches = pattern.findall(pw_out)
    if not matches:
        raise ValueError("Fermi energy not found in pw.x output.")
    return float(matches[-1])


def parse_average(avg_out: str):
    lines = avg_out.strip().splitlines()
    z_vals, v_vals = [], []
    for line in lines:
        parts = line.split()
        # Handle both 2-column (z, v) and 3-column (z, v1, v2) formats
        # Use first and second columns only
        if len(parts) >= 2:
            try:
                z = float(parts[0])
                v = float(parts[1])
                z_vals.append(z)
                v_vals.append(v)
            except ValueError:
                continue
    if not z_vals:
        raise ValueError("No data found in avg.dat.")
    return np.array(z_vals), np.array(v_vals)


def _vacuum_mask(z: np.ndarray) -> np.ndarray:
    """Top 20% of the cell along z — the window used to locate the vacuum plateau."""
    z_min, z_max = z.min(), z.max()
    return z > z_min + 0.80 * (z_max - z_min)


def find_vacuum_level(z: np.ndarray, v: np.ndarray) -> float:
    """Max of macroscopic-averaged potential in top 20% of cell (Ry)."""
    return v[_vacuum_mask(z)].max()


# ==========================================================
# Interactive Chart.js plot
# ==========================================================

def _build_html_plot(
    z_ang: np.ndarray,
    v_ev: np.ndarray,
    vac_mask: np.ndarray,
    e_fermi_ev: float,
    v_vac_ev: float,
    phi_ev: float,
    prefix: str,
    out_path: str,
):
    """Renders the planar-averaged potential as a self-contained interactive HTML plot."""
    curve = [{"x": round(float(zz), 4), "y": round(float(vv), 5)} for zz, vv in zip(z_ang, v_ev)]
    vac_pts = [{"x": round(float(zz), 4), "y": round(float(vv), 5)}
               for zz, vv in zip(z_ang[vac_mask], v_ev[vac_mask])]
    z_min, z_max = float(z_ang.min()), float(z_ang.max())

    curve_js = json.dumps(curve)
    vac_js = json.dumps(vac_pts)
    fermi_line_js = json.dumps([{"x": z_min, "y": e_fermi_ev}, {"x": z_max, "y": e_fermi_ev}])
    vac_line_js = json.dumps([{"x": z_min, "y": v_vac_ev}, {"x": z_max, "y": v_vac_ev}])

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>{prefix} — Work Function</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.js"></script>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: system-ui, sans-serif; background: #f8f8f6; color: #1a1a18; padding: 24px; }}
  h1 {{ font-size: 18px; font-weight: 500; margin-bottom: 4px; }}
  .subtitle {{ font-size: 12px; color: #666; margin-bottom: 20px; }}
  .card {{ background: #fff; border: 1px solid #ddd; border-radius: 10px; padding: 20px; }}
  .stat-row {{ display: flex; gap: 14px; flex-wrap: wrap; margin-bottom: 18px; }}
  .stat {{ flex: 1; min-width: 150px; border: 1px solid #e5e5e2; border-radius: 8px; padding: 12px 16px; }}
  .stat .label {{ font-size: 11px; color: #888; text-transform: uppercase; letter-spacing: .04em; }}
  .stat .value {{ font-size: 20px; font-weight: 600; margin-top: 4px; }}
  .stat.phi {{ background: #f4f0fb; border-color: #d9cdf0; }}
  .chart-wrap {{ position: relative; height: 420px; width: 100%; }}
  .legend-row {{ display: flex; flex-wrap: wrap; gap: 16px; margin-top: 14px; }}
  .legend-item {{ display: flex; align-items: center; gap: 7px; font-size: 12px; color: #333; }}
  .legend-swatch {{ width: 22px; height: 3px; border-radius: 2px; flex-shrink: 0; }}
  .legend-swatch.dot {{ width: 10px; height: 10px; border-radius: 50%; }}
  .note {{ font-size: 11px; color: #999; margin-top: 12px; line-height: 1.6; }}
</style>
</head>
<body>
<h1>{prefix} — Work Function</h1>
<p class="subtitle">Planar-averaged electrostatic potential V(z) from pp.x + average.x &middot; &Phi; = V<sub>vacuum</sub> &minus; E<sub>Fermi</sub></p>
<div class="card">
  <div class="stat-row">
    <div class="stat"><div class="label">Fermi Energy</div><div class="value">{e_fermi_ev:+.4f} eV</div></div>
    <div class="stat"><div class="label">Vacuum Level</div><div class="value">{v_vac_ev:+.4f} eV</div></div>
    <div class="stat phi"><div class="label">Work Function &Phi;</div><div class="value">{phi_ev:.4f} eV</div></div>
  </div>
  <div class="chart-wrap">
    <canvas id="wfChart"></canvas>
  </div>
  <div class="legend-row" id="wfLegend"></div>
  <p class="note">
    Orange points mark the top-20% z-window used to locate the vacuum plateau.
    Dashed lines mark E<sub>Fermi</sub> and the detected V<sub>vacuum</sub>.
  </p>
</div>
<script>
const CURVE = {curve_js};
const VAC_PTS = {vac_js};
const FERMI_LINE = {fermi_line_js};
const VAC_LINE = {vac_line_js};

const DATASETS = [
  {{ key: 'V(z)', color: '#5a8fd6', kind: 'line' }},
  {{ key: 'Vacuum window', color: '#e07b3a', kind: 'dot' }},
  {{ key: 'E_Fermi', color: '#888888', kind: 'dash' }},
  {{ key: 'V_vacuum', color: '#4caa72', kind: 'dash' }},
];

const ctx = document.getElementById('wfChart').getContext('2d');
const chart = new Chart(ctx, {{
  type: 'line',
  data: {{
    datasets: [
      {{
        label: 'V(z)', data: CURVE, parsing: false,
        borderColor: '#5a8fd6', backgroundColor: 'transparent',
        borderWidth: 2, pointRadius: 0, tension: 0.15,
      }},
      {{
        label: 'Vacuum window', data: VAC_PTS, parsing: false,
        borderColor: '#e07b3a', backgroundColor: '#e07b3a',
        showLine: false, pointRadius: 3,
      }},
      {{
        label: 'E_Fermi', data: FERMI_LINE, parsing: false,
        borderColor: '#888888', backgroundColor: 'transparent',
        borderWidth: 1.5, borderDash: [6, 4], pointRadius: 0,
      }},
      {{
        label: 'V_vacuum', data: VAC_LINE, parsing: false,
        borderColor: '#4caa72', backgroundColor: 'transparent',
        borderWidth: 1.5, borderDash: [6, 4], pointRadius: 0,
      }},
    ],
  }},
  options: {{
    responsive: true,
    maintainAspectRatio: false,
    plugins: {{
      legend: {{ display: false }},
      tooltip: {{
        mode: 'nearest', intersect: false,
        callbacks: {{
          title: items => 'z = ' + Number(items[0].raw.x).toFixed(3) + ' Å',
          label: item  => item.dataset.label + ': ' + Number(item.raw.y).toFixed(4) + ' eV',
        }},
      }},
    }},
    scales: {{
      x: {{ type: 'linear', title: {{ display: true, text: 'z (Å)', font: {{ size: 13 }} }}, grid: {{ color: 'rgba(0,0,0,.06)' }} }},
      y: {{ title: {{ display: true, text: 'Electrostatic potential (eV)', font: {{ size: 13 }} }}, grid: {{ color: 'rgba(0,0,0,.06)' }} }},
    }},
  }},
}});

const legRow = document.getElementById('wfLegend');
DATASETS.forEach(d => {{
  const item = document.createElement('div');
  item.className = 'legend-item';
  const swatchClass = d.kind === 'dot' ? 'legend-swatch dot' : 'legend-swatch';
  const swatchStyle = d.kind === 'dash' ? 'background:transparent;border-top:2px dashed ' + d.color
                                         : 'background:' + d.color;
  item.innerHTML = '<span class="' + swatchClass + '" style="' + swatchStyle + '"></span><span>' + d.key + '</span>';
  legRow.appendChild(item);
}});
</script>
</body>
</html>"""

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)


# ==========================================================
# End-to-end result computation
# ==========================================================

def compute_work_function(pw_out_path: str, avg_out_path: str, prefix: str, out_dir: str = ".") -> dict:
    """Parses pw.x + average.x output, writes result.txt/json and an interactive HTML
    plot into out_dir, and returns a dict with the resolved values and output paths."""
    os.makedirs(out_dir, exist_ok=True)

    pw_out_text = open(pw_out_path, encoding="utf-8").read()
    avg_text = open(avg_out_path, encoding="utf-8").read()

    e_fermi_ev = parse_fermi(pw_out_text)
    z_bohr, v_ry = parse_average(avg_text)
    vac_mask = _vacuum_mask(z_bohr)

    v_vac_ev = v_ry[vac_mask].max() * RY_TO_EV
    phi_ev = v_vac_ev - e_fermi_ev

    z_ang = z_bohr * BOHR_TO_ANG
    v_ev = v_ry * RY_TO_EV

    txt_path = os.path.join(out_dir, "work_function_result.txt")
    json_path = os.path.join(out_dir, "work_function_result.json")
    html_path = os.path.join(out_dir, "workfunction_plot.html")

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(f"Prefix          : {prefix}\n")
        f.write(f"Fermi energy    : {e_fermi_ev:+.4f} eV\n")
        f.write(f"Vacuum level    : {v_vac_ev:+.4f} eV\n")
        f.write(f"Work function   : {phi_ev:.4f} eV\n")

    result = {
        "prefix": prefix,
        "e_fermi_eV": round(float(e_fermi_ev), 6),
        "v_vacuum_eV": round(float(v_vac_ev), 6),
        "work_function_eV": round(float(phi_ev), 6),
        "result_txt": txt_path,
        "result_json": json_path,
        "plot_html": html_path,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    _build_html_plot(z_ang, v_ev, vac_mask, e_fermi_ev, v_vac_ev, phi_ev, prefix, html_path)

    return result


# ==========================================================
# CLI entry
# ==========================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prefix", help="QE prefix")
    ap.add_argument("--pw-out", default=None, help="Path to pw.x stdout file")
    ap.add_argument("--avg-out", default="avg.dat", help="Path to avg.dat")
    ap.add_argument("--out-dir", default=".", help="Directory to write result.txt/json and the HTML plot")
    args = ap.parse_args()

    pw_out_file = args.pw_out or f"{args.prefix}.out"
    avg_out_file = args.avg_out

    for f in [pw_out_file, avg_out_file]:
        if not os.path.exists(f):
            print(f"[WF] ERROR: {f} not found.")
            sys.exit(1)

    result = compute_work_function(pw_out_file, avg_out_file, args.prefix, args.out_dir)

    print("=" * 50)
    print(f"  Fermi energy   : {result['e_fermi_eV']:+.4f} eV")
    print(f"  Vacuum level   : {result['v_vacuum_eV']:+.4f} eV")
    print(f"  Work function  : {result['work_function_eV']:.4f} eV")
    print("=" * 50)
    print(f"\nResults saved to {result['result_txt']}, {result['result_json']}")
    print(f"Interactive plot: {result['plot_html']}")


if __name__ == "__main__":
    main()
