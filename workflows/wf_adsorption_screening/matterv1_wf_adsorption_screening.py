"""Most stable adsorption site of a molecule on a surface: MLFF screen of every site, DFT check of the best.

Written 2026-11-23. Registered as matterv1_wf_adsorption_screening.adsorption_screening_wf.

Graph (a static @workflow, a small @dynamic that places the adsorbate, and the
fan-out @dynamic):

    builder_surface_dyn (one slab)
      -- primary_slab_file --> place_sites_dyn:
           3 x adsorbate_add_cluster_dyn (ontop, bridge, hollow; every symmetrically
                                          distinct site of each type)
      -- the three {site: CIF} maps --> adsorption_screening_dyn:
           opt_mlff_dyn                one job relaxes every candidate structure
           adssiterank_reduce          rank by MLFF energy, pick the top_k most stable
           top_k x pw_qe_dyn (scf)     DFT single point on each, at the MLFF geometry
           adssitedft_reduce           DFT ranking, gap to the runner-up, MLFF/DFT agreement

* Every candidate is the same slab with the same adsorbate placed differently, so all
  candidates share one composition and total-energy differences are site-preference
  energies (dE = E - E_min). No clean-slab or gas-phase reference is needed to find the
  most stable site, so none is computed (absolute adsorption energies are out of scope).
* DFT checks the MLFF's top_k sites with single points on the MLFF-relaxed geometries
  (no DFT relaxation; the developer chose speed over the last bit of accuracy). The
  ranking normally survives that; sites closer than the geometry error may swap, so the
  workflow reports the best site's gap to the runner-up and whether DFT agrees with
  the MLFF's choice.
* place_sites_dyn exists only because each placement needs its own AdsorbateParams
  (the user's adsorbate, height, orientation, element filter + a fixed site type) and a
  static workflow cannot build a dataclass from inputs. adsorption_screening_dyn is the
  fan-out: the number of candidates is known only after the placements.
* Both reducers are new (approved 2026-11-23); adssiterank_reduce runs before the DFT
  step because the DFT step needs its choice of sites.
* Fixed: the slab is the surface builder's first termination, written as CIF (one
  file); the placement geometry is "slab", every symmetrically distinct site of each
  type, one adsorbate per structure, CIF output named by site; the QE structure always
  comes from the MLFF relaxation (SCF mode, no uploaded QE input, no QE supercell, no
  continuation folder); QE output folders are named per checked site.

Hardware: one set of five inputs, named as in the tasks. cpu_request, mem_request,
gpu_request and ephemeral_storage_request go to the MLFF relaxation and to every DFT
single point (gpu_request follows the MLFF device: 1 for "cuda", which also runs QE on
its GPU build; 0 for "cpu"). The surface builder and the three placements get no
hardware arguments and keep their task defaults (2 CPU / 8 GiB / 1 GiB storage, no
GPU); the reducers are plain tasks on the light reducer image with their own 1 CPU /
1 GiB. Defaults are pw_qe_dyn's. timeout_minutes is the whole run's time limit, which
the platform enforces, so it is not forwarded to any task.

Depends on (staged by the builder):
- tasks/builder/surface_slab_builder/matterv1_builder_surface.py
- tasks/builder/adsorbate_placement_builder/matterv1_adsorbate_add_cluster.py
- tasks/machine_learning_force_field/geometry_optimization/matterv1_opt_mlff.py
- tasks/quantum_simulation/plane_wave_dft/dft_optimization/matterv1_pw_qe.py
- tasks/reducers/adssiterank_reduce, adssitedft_reduce

# For Registration (from the repository root)
common/dev/build_workflow.sh workflows/wf_adsorption_screening/matterv1_wf_adsorption_screening.py
"""

import logging
import os
from typing import Dict, List, NamedTuple, Optional

from flytekit import dynamic, workflow
from flytekit.types.file import FlyteFile

from matterv1_adsorbate_add_cluster import (
    AdsorbateOutputConfig, AdsorbateParams, TASK_IMAGE as SLAB_IMAGE, adsorbate_add_cluster_dyn,
)
from matterv1_adssitedft_reduce import adssitedft_reduce
from matterv1_adssiterank_reduce import adssiterank_reduce
from matterv1_builder_surface import (
    BinarySlabParams, CODSlabParams, MillerParams, MPSlabParams, ShortcutSlabParams, SlabOutputConfig,
    SupercellOptions, builder_surface_dyn,
)
from matterv1_opt_mlff import opt_mlff_dyn
from matterv1_pw_qe import TASK_IMAGE as QE_IMAGE, pw_qe_dyn
from utils.qe_pw_input_classes import QEKpoints, QE_CONTROL_Parameters, QE_ELECTRONS_Parameters, QE_SYSTEM_Parameters
from utils.task_errors import raise_user_error

logger = logging.getLogger(__name__)

SITE_TYPES = ("ontop", "bridge", "hollow")


class PlacedSites(NamedTuple):
    ontop_files: Dict[str, FlyteFile]
    bridge_files: Dict[str, FlyteFile]
    hollow_files: Dict[str, FlyteFile]


class AdsorptionScreeningOutput(NamedTuple):
    best_site: str
    best_gap_eV: Optional[float]
    ml_dft_agree: bool
    best_site_structure: FlyteFile
    ml_ranked_sites: List[str]
    ml_delta_eV: List[float]
    dft_ranked_sites: List[str]
    dft_delta_eV: List[float]
    slab_structure: FlyteFile
    ml_ranking_csv: FlyteFile
    site_results: FlyteFile
    site_results_csv: FlyteFile


# ---- graph code (input values only) ------------------------------------------
def _stem(file: FlyteFile) -> str:
    """The name opt_mlff gives a structure: its file name without the extension."""
    source = getattr(file, "remote_source", None) or str(file.path)
    return os.path.splitext(os.path.basename(source))[0]


# The graph code imports the placement task module, so it runs in that task's image.
@dynamic(container_image=SLAB_IMAGE)
def place_sites_dyn(
    slab_file: FlyteFile,
    adsorbate: str,
    site_element: str,
    height: str,
    orientation: str,
) -> PlacedSites:
    """Place the adsorbate on every symmetrically distinct ontop, bridge and hollow site."""
    placed = {
        site_type: adsorbate_add_cluster_dyn(
            slab_file=slab_file,
            ads_params=AdsorbateParams(
                adsorbate=adsorbate, site_type=site_type, site_element=site_element, height=height,
                orientation=orientation, geometry="slab", all_symmetric_sites=True,
                combine_into_single_structure=False, coverage_percent=100.0,
            ),
            out_config=AdsorbateOutputConfig(output_prefix="ads", output_formats="cif", write_metadata=False),
        )
        for site_type in SITE_TYPES
    }
    return PlacedSites(
        ontop_files=placed["ontop"].all_structure_files,
        bridge_files=placed["bridge"].all_structure_files,
        hollow_files=placed["hollow"].all_structure_files,
    )


# The graph code imports the QE and MLFF task modules, so it runs in the QE image,
# which the DFT single points pull anyway.
@dynamic(container_image=QE_IMAGE)
def adsorption_screening_dyn(
    ontop_files: Dict[str, FlyteFile],
    bridge_files: Dict[str, FlyteFile],
    hollow_files: Dict[str, FlyteFile],
    slab_structure: FlyteFile,
    top_k: int,
    calculator_type: str, device: str, optimizer: str, fmax: float, rattle_stdev: float,
    pseudopotentials_map: Optional[Dict[str, str]],
    control_params: Optional[QE_CONTROL_Parameters],
    system_params: Optional[QE_SYSTEM_Parameters],
    electrons_params: Optional[QE_ELECTRONS_Parameters],
    qe_kpoints: Optional[QEKpoints],
    nproc: Optional[int], nk: Optional[int], nd: Optional[int], threads: Optional[int],
    cpu_request: str, mem_request: int, gpu_request: int, ephemeral_storage_request: int,
) -> AdsorptionScreeningOutput:
    """MLFF-relax every candidate, rank, DFT single points on the top_k, final ranking.

    The MLFF job and every DFT single point get the user's cpu/mem/gpu/storage request;
    the reducers keep their own small resources. No timeout is forwarded.
    """
    if top_k < 1:
        raise_user_error(logger, "INVALID_TOP_K", "The number of sites checked with DFT must be at least 1.")
    files = [*ontop_files.values(), *bridge_files.values(), *hollow_files.values()]
    labels = [_stem(f) for f in files]
    k = min(top_k, len(files))
    hardware = dict(cpu_request=cpu_request, mem_request=mem_request, gpu_request=gpu_request,
                    ephemeral_storage_request=ephemeral_storage_request)

    # ---- 1. one MLFF job relaxes every candidate ----
    mlff = opt_mlff_dyn(calculator_type=calculator_type, device=device, optimizer=optimizer, fmax=fmax,
                        rattle_stdev=rattle_stdev, input_files=files, **hardware)

    # ---- 2. rank by MLFF energy; the top k go on ----
    ranked = adssiterank_reduce(site_labels=labels, final_energies=mlff.final_energies,
                                optimized_structures=mlff.optimized_structures, top_k=top_k)

    # ---- 3. DFT single point on each of the top k, at its MLFF geometry ----
    scfs = [
        pw_qe_dyn(calculation_mode="scf", input_file=ranked.top_structures[i],
                  pseudopotentials_map=pseudopotentials_map, qe_kpoints=qe_kpoints,
                  control_params=control_params, system_params=system_params,
                  electrons_params=electrons_params, nproc=nproc, nk=nk, nd=nd, threads=threads,
                  output_dir=f"./qe_output_scf_site_{i}", **hardware)
        for i in range(k)
    ]

    # ---- 4. final DFT ranking ----
    dft = adssitedft_reduce(top_labels=ranked.top_labels, top_ml_delta_eV=ranked.top_ml_delta_eV,
                            top_structures=ranked.top_structures,
                            scf_results_metadata=[s.results_metadata for s in scfs])
    return AdsorptionScreeningOutput(
        best_site=dft.best_site,
        best_gap_eV=dft.best_gap_eV,
        ml_dft_agree=dft.ml_dft_agree,
        best_site_structure=dft.best_site_structure,
        ml_ranked_sites=ranked.ranked_labels,
        ml_delta_eV=ranked.ml_delta_eV,
        dft_ranked_sites=dft.dft_ranked_labels,
        dft_delta_eV=dft.dft_delta_eV,
        slab_structure=slab_structure,
        ml_ranking_csv=ranked.ml_ranking_csv,
        site_results=dft.results_json,
        site_results_csv=dft.results_csv,
    )


@workflow
def adsorption_screening_wf(
    # ---- page 1: surface slab (builder_surface) ----
    shortcut_params: Optional[ShortcutSlabParams] = None,
    binary_params: Optional[BinarySlabParams] = None,
    miller_params: Optional[MillerParams] = None,
    input_file: Optional[FlyteFile] = None,
    mp_params: Optional[MPSlabParams] = None,
    cod_params: Optional[CODSlabParams] = None,
    supercell: SupercellOptions = SupercellOptions(nx=1, ny=1, supercell_matrix=None),
    # ---- page 2: adsorbate (adsorbate_add_cluster) ----
    adsorbate: str = "CO",
    site_element: str = "",
    height: str = "2.0",
    orientation: str = "vertical",
    # ---- page 3: MLFF screen (opt_mlff) ----
    calculator_type: str = "mace-medium",
    device: str = "cpu",
    optimizer: str = "BFGS",
    fmax: float = 0.01,
    rattle_stdev: float = 0.0,
    # ---- page 4: DFT check (pw_qe) ----
    top_k: int = 3,
    pseudopotentials_map: Optional[Dict[str, str]] = None,
    control_params: Optional[QE_CONTROL_Parameters] = None,
    system_params: Optional[QE_SYSTEM_Parameters] = None,
    electrons_params: Optional[QE_ELECTRONS_Parameters] = None,
    qe_kpoints: Optional[QEKpoints] = None,
    nproc: Optional[int] = None,
    nk: Optional[int] = None,
    nd: Optional[int] = None,
    threads: Optional[int] = None,
    # ---- page 5: hardware (one set; see the module docstring for where it goes) ----
    cpu_request: str = "2",
    mem_request: int = 8,
    gpu_request: int = 0,
    ephemeral_storage_request: int = 10,
    timeout_minutes: Optional[int] = None,
) -> AdsorptionScreeningOutput:
    """Find the most stable adsorption site of a molecule on a surface: MLFF screen of every site, DFT check of the best.

    Args:
        shortcut_params: Element + crystal + plane shortcut (used when the bulk source is "shortcut").
        binary_params: Compound prototype + plane (used when the bulk source is "binary").
        miller_params: Plane and slab settings for an uploaded bulk (used when the bulk source is "file").
        input_file: Uploaded bulk structure file (used when the bulk source is "file").
        mp_params: Materials Project bulk + plane (used when the bulk source is "mp").
        cod_params: Crystallography Open Database bulk + plane (used when the bulk source is "cod").
        supercell: In-plane repeats of the slab (sets how far apart periodic adsorbate images are).
        adsorbate: Molecule or atom to place (a molecule name, an element symbol, or CO / OH / H).
        site_element: Element(s) nearest to the site, for alloys; empty = any.
        height: Adsorption height(s) in Å above the top layer; several values give one candidate each.
        orientation: Adsorbate orientation: vertical, horizontal, tilted or all.
        calculator_type: MLFF model used to relax every candidate.
        device: Run the MLFF on "cpu" or on a GPU ("cuda").
        optimizer: ASE optimizer of the MLFF relaxation.
        fmax: Force threshold (eV/Å) of the MLFF relaxation.
        rattle_stdev: Random displacement (Å) applied before each MLFF relaxation; 0 = none.
        top_k: Number of the most stable MLFF sites checked with DFT.
        pseudopotentials_map: Pseudopotential file per element, for every DFT single point.
        control_params: CONTROL settings for every DFT single point.
        system_params: SYSTEM settings (cutoffs, smearing, spin) for every DFT single point.
        electrons_params: ELECTRONS settings for every DFT single point.
        qe_kpoints: k-mesh for every DFT single point.
        nproc: Parallel processes per DFT single point.
        nk: k-point pools per DFT single point.
        nd: Linear-algebra groups per DFT single point.
        threads: Threads per process in each DFT single point.
        cpu_request: CPU cores for the MLFF relaxation and each DFT single point.
        mem_request: Memory (GiB) for the MLFF relaxation and each DFT single point.
        gpu_request: GPUs for the MLFF relaxation and each DFT single point; follows the device.
        ephemeral_storage_request: Scratch disk (GiB) for the MLFF relaxation and each DFT single point.
        timeout_minutes: Time limit (minutes) for the whole run, enforced by the platform.
    """
    slab = builder_surface_dyn(
        shortcut_params=shortcut_params, binary_params=binary_params, miller_params=miller_params,
        input_file=input_file, mp_params=mp_params, cod_params=cod_params, supercell=supercell,
        out_config=SlabOutputConfig(output_prefix="slab", output_formats="cif", write_all_terminations=False),
    )
    sites = place_sites_dyn(slab_file=slab.primary_slab_file, adsorbate=adsorbate, site_element=site_element,
                            height=height, orientation=orientation)
    return adsorption_screening_dyn(
        ontop_files=sites.ontop_files, bridge_files=sites.bridge_files, hollow_files=sites.hollow_files,
        slab_structure=slab.primary_slab_file, top_k=top_k,
        calculator_type=calculator_type, device=device, optimizer=optimizer, fmax=fmax, rattle_stdev=rattle_stdev,
        pseudopotentials_map=pseudopotentials_map, control_params=control_params, system_params=system_params,
        electrons_params=electrons_params, qe_kpoints=qe_kpoints,
        nproc=nproc, nk=nk, nd=nd, threads=threads,
        cpu_request=cpu_request, mem_request=mem_request, gpu_request=gpu_request,
        ephemeral_storage_request=ephemeral_storage_request,
    )
