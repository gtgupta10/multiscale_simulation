"""Plane-wave DFT calculations with Quantum ESPRESSO (pw.x) through ASE.

Runs scf, nscf, relax, vc-relax, bands or dos calculations from a structure
file, a bulk element description, or an existing Quantum ESPRESSO input file.
Returns the generated input, the raw output, the QE outdir (for continuation),
a results metadata JSON, and, for relax and vc-relax, the relaxed structure.

Inputs added for the production lifecycle (all optional, default None):
- timeout_minutes: logged only. The platform backend owns the run-time limit.
- checkpointing: periodic saving of partial results; disabled by default.
- checkpoint_interval_minutes: minutes between saves when checkpointing is on.

Termination recovery: on manual or backend abort (SIGTERM) QE is stopped
through its EXIT file and the input, output, metadata and outdir written so
far are uploaded to ``partial_results/<execution_id>/<node_id>/<output_name>/``.

# For Local Testing with Docker (run from this task's folder)
docker run -it --rm \
  -v $(pwd):/workspace \
  -v "$(git rev-parse --show-toplevel)/common/utils":/utils \
  -w /workspace \
  REGISTRY/matter-flyte-tasks/qe_cpu:v2 \
  /bin/bash -c 'export PYTHONPATH=$PYTHONPATH:/; exec /bin/bash'

# Then inside the container:
python matterv1_pw_qe.py

# For Registration (from the repository root; packs the task with common/utils)
common/dev/register.sh tasks/quantum_simulation/plane_wave_dft/dft_optimization/matterv1_pw_qe.py
"""

import os
import shutil
from typing import NamedTuple, Optional, Dict
from flytekit import task, Resources, dynamic
from flytekit.types.file import FlyteFile
from flytekit.types.directory import FlyteDirectory
from utils.process_logging import follow_output_file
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
from utils.qe_recovery import stop_qe_cleanly
# ==================== MATTER TERMINATION RECOVERY: IMPORTS END ======================

from utils.qe_pw_input_classes import (
    QEKpoints,
    QE_CONTROL_Parameters, QE_SYSTEM_Parameters, QE_ELECTRONS_Parameters,
    QE_IONS_Parameters, QE_CELL_Parameters
)


logger = get_task_logger()

TASK_IMAGE = "REGISTRY/matter-flyte-tasks/qe_cpu:v2"
GPU_TASK_IMAGE = "REGISTRY/matter-flyte-tasks/qe_gpu:v2"


def _qe_started(output_path: str) -> bool:
    """Return whether the launched QE process wrote native output."""

    return os.path.isfile(output_path) and os.path.getsize(output_path) > 0


def _validate_checkpoint_settings(checkpointing, checkpoint_interval_minutes) -> None:
    """Reject malformed checkpoint inputs before the recovery session exists."""

    if checkpointing is not None and not isinstance(checkpointing, bool):
        raise_user_error(
            logger,
            "INVALID_CHECKPOINT_SETTINGS",
            "checkpointing must be true or false.",
        )
    if checkpointing and checkpoint_interval_minutes is not None and (
        isinstance(checkpoint_interval_minutes, bool)
        or not isinstance(checkpoint_interval_minutes, int)
        or checkpoint_interval_minutes < 1
    ):
        raise_user_error(
            logger,
            "INVALID_CHECKPOINT_SETTINGS",
            "checkpoint_interval_minutes must be a whole number of at least 1.",
        )


def _validate_pseudopotential_names(pseudopotentials_map) -> None:
    """Pseudopotential names become file names, so they must be plain names."""

    for element, filename in pseudopotentials_map.items():
        if (
            not isinstance(element, str)
            or not element.strip()
            or not isinstance(filename, str)
            or not filename.strip()
            or filename in {".", ".."}
            or filename != os.path.basename(filename)
            or "\\" in filename
        ):
            raise_user_error(
                logger,
                "INVALID_PSEUDOPOTENTIAL_NAME",
                "Each pseudopotential must be given as a plain file name without folders.",
            )


def _detect_structure_type(atoms, vacuum_thr_A: float = 8.0) -> str:
    """Heuristic: a large vacuum gap along c relative to the atomic thickness means it's a slab."""
    import numpy as np
    c_len = float(np.linalg.norm(atoms.get_cell()[2]))
    frac_z = atoms.get_scaled_positions(wrap=True)[:, 2]
    span_z = (float(frac_z.max()) - float(frac_z.min())) * c_len
    vacuum = c_len - span_z
    return "slab" if vacuum > vacuum_thr_A else "bulk"

class QEOutput(NamedTuple):
    input_file: FlyteFile                 # The generated .pwi file
    output_file: FlyteFile                # The raw .pwo output file
    outdir: FlyteDirectory                # The QE outdir (contains charge density for continuation)
    results_metadata: FlyteFile           # JSON with Energy, Forces, Stress, etc.
    relaxed_structure: Optional[FlyteFile] # CIF of the final structure (if relax/vc-relax)

@task(
    container_image=TASK_IMAGE,
    environment={"PYTHONUNBUFFERED": "1"},
    requests=Resources(cpu="2", mem="8Gi", gpu="0"),
    limits=Resources(cpu="2", mem="8Gi", gpu="0"),
)

def pw_qe(
    calculation_mode: str, # "scf", "nscf", "relax", "vc-relax", "bands", "dos"

    # --- Optional QE Input file ---
    qe_input_file: Optional[FlyteFile] = None, # If provided, will override all other input settings (except pseudopotentials)

    # --- State Transfer (For nscf/bands following an scf) ---
    previous_outdir: Optional[FlyteDirectory] = None,

    # --- Structure Parameters ---
    input_file: Optional[FlyteFile] = None,
    element: Optional[str] = None,
    crystal_structure: Optional[str] = None,
    lattice_parameter: Optional[float] = None,
    lattice_parameter_c: Optional[float] = None,  # c axis — required for tetragonal (rutile, TiO2) and hexagonal (HCP, wurtzite)
    supercell_size: Optional[str] = None,

    # --- Compute Parameters ---
    nproc: int = 1,
    nk: Optional[int] = None,
    nd: Optional[int] = None,
    threads: Optional[int] = None,

    # --- QE Settings Dataclasses ---
    pseudopotentials_map: Optional[Dict[str, str]] = None,
    pseudo_dir: Optional[FlyteDirectory] = None,
    qe_kpoints: Optional[QEKpoints] = None,
    control_params: Optional[QE_CONTROL_Parameters] = None,
    system_params: Optional[QE_SYSTEM_Parameters] = None,
    electrons_params: Optional[QE_ELECTRONS_Parameters] = None,
    ions_params: Optional[QE_IONS_Parameters] = None,
    cell_params: Optional[QE_CELL_Parameters] = None,
    advanced_parameters: Optional[Dict[str, Dict]] = None,
    output_dir: Optional[str] = "./qe_output",  # Output directory for all results
    # ==================== MATTER TERMINATION RECOVERY: INPUT START ====================
    timeout_minutes: Optional[int] = None,  # Logged only; the platform backend owns the limit
    checkpointing: Optional[bool] = None,
    checkpoint_interval_minutes: Optional[int] = None,
    # ==================== MATTER TERMINATION RECOVERY: INPUT END ======================
) -> QEOutput:
    from ase.io import read, write
    from ase.build import bulk
    from ase.calculators.calculator import all_changes

    # Import your finalized utilities
    from utils.qe_calculator_utils import resolve_pseudopotentials, QE_DFT_Calculator
    from utils.qe_pw_input_utils import generate_ase_qe_settings, _parse_koffset, _ints

    allowed_modes = {"scf", "nscf", "relax", "vc-relax", "bands", "dos"}
    if calculation_mode not in allowed_modes:
        raise_user_error(
            logger,
            "INVALID_CALCULATION_MODE",
            "Calculation mode must be one of scf, nscf, relax, vc-relax, bands, or dos.",
        )

    nproc = 1 if nproc is None else nproc
    parallel_values = {"nproc": nproc, "nk": nk, "nd": nd, "threads": threads}
    if any(
        value is not None
        and (isinstance(value, bool) or not isinstance(value, int) or value < 1)
        for value in parallel_values.values()
    ):
        raise_user_error(
            logger,
            "INVALID_PARALLEL_SETTINGS",
            "QE process, pool, task-group, and thread counts must be positive whole numbers.",
        )
    if nk is not None and nproc % nk != 0:
        raise_user_error(
            logger,
            "INVALID_PARALLEL_SETTINGS",
            "QE k-point pools must divide the MPI process count evenly.",
        )
    _validate_checkpoint_settings(checkpointing, checkpoint_interval_minutes)

    pseudopotentials_map = dict(pseudopotentials_map or {})
    qe_kpoints = qe_kpoints or QEKpoints()
    control_params = control_params or QE_CONTROL_Parameters()
    system_params = system_params or QE_SYSTEM_Parameters()
    electrons_params = electrons_params or QE_ELECTRONS_Parameters()
    ions_params = ions_params or QE_IONS_Parameters()
    cell_params = cell_params or QE_CELL_Parameters()

    # 1. Setup Output Directory
    if output_dir is None:
        output_dir = "./qe_output"
    work_dir = os.path.abspath(output_dir)
    os.makedirs(work_dir, exist_ok=True)

    logger.info("Created output directory: %s", work_dir)

    # 2. Prepare Local Environment for Continuation (QE's standard outdir is "tmp")
    local_outdir = os.path.join(work_dir, "tmp")
    os.makedirs(local_outdir, exist_ok=True)

    # ==================== MATTER TERMINATION RECOVERY: SESSION START ====================
    input_file_path = os.path.join(work_dir, "espresso.pwi")
    output_file_path = os.path.join(work_dir, "espresso.pwo")
    metadata_path = os.path.join(work_dir, "results_metadata.json")
    relaxed_cif_path = (
        os.path.join(work_dir, "relaxed_structure.cif")
        if calculation_mode in {"relax", "vc-relax"}
        else None
    )

    recovery_state = {"n_atoms": None, "qe_prefix": "pwscf", "stage": "setup"}

    def _write_recovery_metadata(error_code: str, message: str, **extra) -> None:
        write_json_atomically(
            metadata_path,
            {
                "calculation_mode": calculation_mode,
                "success": False,
                "error_code": error_code,
                "error_message": message,
                "n_atoms": recovery_state["n_atoms"],
                **extra,
            },
        )

    def _before_termination(signum: int) -> None:
        _write_recovery_metadata(
            "TASK_TERMINATED",
            "The task was terminated before completion. "
            "The output and calculation files produced so far have been saved.",
            termination_signal=signum,
            interrupted_stage=recovery_state["stage"],
        )

    recovery = RecoverySession(
        output_type=QEOutput,
        logger=logger,
        termination_recovery=True,
        checkpointing=checkpointing,
        checkpoint_interval_minutes=checkpoint_interval_minutes,
        before_termination=_before_termination,
    )
    recovery.install_termination_handlers()

    # timeout_minutes is logged only. The platform backend owns runtime T and
    # aborts after T; the fixed pod grace then covers recovery uploads.
    logger.info("Requested runtime limit (timeout_minutes): %s", timeout_minutes)
    # ==================== MATTER TERMINATION RECOVERY: SESSION END ======================

    # If this task depends on a previous SCF, restore the charge density folder!
    if previous_outdir is not None:
        logger.info("Restoring previous output directory for continuation.")
        downloaded_prev_dir = previous_outdir.download()
        shutil.copytree(downloaded_prev_dir, local_outdir, dirs_exist_ok=True)
        # Note: QE needs the exact same prefix to read the data correctly.
        # ASE defaults to prefix="espresso".

    # download custom QE input file early if present ──
    # Only treat it as a QE input file if it has a QE extension; CIF/POSCAR files
    # can leak into this field from the UI when qe_setup_mode is "manual".
    _QE_EXTENSIONS = (".pwi", ".in")
    local_qe_in_path = None
    if qe_input_file is not None:
        _qe_uri = str(getattr(qe_input_file, "path", qe_input_file))
        if any(_qe_uri.lower().endswith(ext) for ext in _QE_EXTENSIONS):
            local_qe_in_path = qe_input_file.download()
        else:
            logger.warning("Ignoring qe_input_file because it does not have a QE input extension.")

    try:

        if not (
            local_qe_in_path
            or input_file
            or (element and crystal_structure and lattice_parameter)
        ):
            raise_user_error(
                logger,
                "MISSING_STRUCTURE_INPUT",
                "Provide a structure or Quantum ESPRESSO input file before starting the calculation.",
            )

        try:
            if local_qe_in_path:
                logger.info("Extracting structure from the custom QE input file.")
                # ASE can natively read atomic positions and cell parameters from a .pwi file!
                atoms = read(local_qe_in_path, format="espresso-in")
            elif input_file:
                atoms = read(input_file.download())
            else:
                _bulk_kwargs = {"a": lattice_parameter}
                if lattice_parameter_c is not None:
                    _bulk_kwargs["c"] = lattice_parameter_c
                atoms = bulk(element, crystal_structure, **_bulk_kwargs)
        except Exception:
            # ASE readers raise assorted types (AssertionError, KeyError, ...)
            # on malformed files, so every read failure is a bad-input error.
            raise_user_error(
                logger,
                "INVALID_STRUCTURE_INPUT",
                "The supplied structure could not be read. Check the file and run again.",
            )

        if supercell_size:
            try:
                parsed_supercell = (
                    _ints(supercell_size)
                    if isinstance(supercell_size, str)
                    else supercell_size
                )
                if (
                    not isinstance(parsed_supercell, (list, tuple))
                    or len(parsed_supercell) != 3
                    or any(
                        isinstance(value, bool)
                        or not isinstance(value, int)
                        or value <= 0
                        for value in parsed_supercell
                    )
                ):
                    raise ValueError("invalid supercell dimensions")
                atoms = atoms * parsed_supercell
            except (TypeError, ValueError):
                raise_user_error(
                    logger,
                    "INVALID_SUPERCELL_SIZE",
                    "Supercell size must contain three positive whole numbers.",
                )

        recovery_state["n_atoms"] = len(atoms)


        if local_qe_in_path:
            logger.info("Parsing settings from the custom QE input file.")
            from pymatgen.io.pwscf import PWInput

            pw_in = PWInput.from_file(local_qe_in_path)
            pw_dict = pw_in.as_dict()

            # ── FIX: Dynamically search for and lowercase all namelists ──
            # ASE strictly requires lowercase namelists. This recursive search makes it
            # 100% crash-proof regardless of how pymatgen formats the dictionary.
            parsed_input_data = {"control": {}, "system": {}, "electrons": {}, "ions": {}, "cell": {}}

            def _extract_namelists(data_dict):
                for key, val in data_dict.items():
                    key_lower = str(key).lower()
                    if key_lower in parsed_input_data and isinstance(val, dict):
                        # Found a namelist! Force inner parameters to lowercase for ASE.
                        parsed_input_data[key_lower].update({str(k).lower(): v for k, v in val.items()})
                    elif isinstance(val, dict):
                        # Search nested dictionaries just in case
                        _extract_namelists(val)

            _extract_namelists(pw_dict)

            # Extract Cards (Pseudos & K-points)
            if not pseudopotentials_map:
                pseudopotentials_map = pw_dict.get("pseudo") or pw_dict.get("pseudopotentials") or {}

            custom_kpts = pw_dict.get("kpoints_grid") or (1, 1, 1)
            custom_koffset = pw_dict.get("kpoints_shift") or "0,0,0"

            # Ensure calculation mode matches Flyte task
            parsed_input_data["control"]["calculation"] = calculation_mode

            qe_settings_dict = {
                "input_data": parsed_input_data,
                "kpts": custom_kpts,
            }
            final_koffset = _parse_koffset(custom_koffset) if isinstance(custom_koffset, str) else custom_koffset

        else:
            logger.info("Generating QE settings from task parameters.")
            if qe_kpoints is not None and qe_kpoints.auto_detect:
                detected_type = _detect_structure_type(atoms)
                auto_kz = 1 if detected_type == "slab" else 6
                logger.info(
                    "K-point auto-detection classified the structure as %s; using 6x6x%d.",
                    detected_type,
                    auto_kz,
                )
                qe_kpoints = QEKpoints(auto_detect=True, kx=6, ky=6, kz=auto_kz, koffset=qe_kpoints.koffset)
            generated_settings = generate_ase_qe_settings(
                atoms=atoms,
                calculation_mode=calculation_mode,
                kpoints=qe_kpoints,
                control_params=control_params,
                system_params=system_params,
                electrons_params=electrons_params,
                ions_params=ions_params,
                cell_params=cell_params,
                advanced_parameters=advanced_parameters
            )
            qe_settings_dict = {
                "input_data": generated_settings.input_data,
                "kpts": generated_settings.kpts,
            }
            final_koffset = _parse_koffset(qe_kpoints.koffset) if isinstance(qe_kpoints.koffset, str) else qe_kpoints.koffset


        if not pseudopotentials_map:
            raise_user_error(
                logger,
                "MISSING_PSEUDOPOTENTIALS",
                "Provide a pseudopotential for every element in the structure.",
            )
        _validate_pseudopotential_names(pseudopotentials_map)

        pseudo_out = resolve_pseudopotentials(
            pseudopotentials_map=pseudopotentials_map,
            pseudo_dir=pseudo_dir,
            local_target_dir="/pseudo"
        )

        if nk and nd:
            logger.info("Using QE parallelization with nk=%s and nd=%s.", nk, nd)
            qe_parallel_flags = f"-nk {nk} -nd {nd}"
        elif nk and not nd:
            qe_parallel_flags = f"-nk {nk}"
        elif nd and not nk:
            qe_parallel_flags = f"-nd {nd}"
        else:
            qe_parallel_flags = ""

        if "control" not in qe_settings_dict["input_data"]:
            qe_settings_dict["input_data"]["control"] = {}

        # ── FIX: Aggressively override paths to match the container ──
        # Force outdir to be our Flyte-managed work_dir/tmp
        qe_settings_dict["input_data"]["control"]["outdir"] = local_outdir

        # ==================== MATTER DIRECT CONTINUATION START ====================
        if previous_outdir is not None:
            if calculation_mode in {"nscf", "bands", "dos"}:
                # State-transfer calculations read the prior charge density
                # but are new calculations, not interrupted-run restarts.
                restart_mode = "from_scratch"
            else:
                restart_mode = "restart"
            qe_settings_dict["input_data"]["control"]["restart_mode"] = restart_mode
            logger.info(
                "QE previous output directory restored with restart_mode=%s.",
                restart_mode,
            )
        # ==================== MATTER DIRECT CONTINUATION END ======================

        # Strip pseudo_dir from the namelist so it doesn't conflict with ASE
        # (ASE automatically manages pseudo_dir internally via the calculator_settings)
        qe_settings_dict["input_data"]["control"].pop("pseudo_dir", None)

        # 5. Build Calculator
        calculator_settings = {
            "nproc": nproc,
            "qe_parallel_flags": qe_parallel_flags,
            "pseudo_dir": pseudo_out.pseudo_dir,
            "pseudopotentials": pseudo_out.pseudopotentials,
            "kpts": qe_settings_dict["kpts"],
            "input_data": qe_settings_dict["input_data"],
            "koffset": final_koffset,
            "threads": threads,
            "directory": work_dir  # Write ASE outputs (espresso.pwi, espresso.pwo) here
        }

        # ==================== MATTER TERMINATION RECOVERY: OUTPUT BINDING START ====================
        recovery.bind_outputs(
            critical=(
                "input_file",
                "output_file",
                "results_metadata",
                "relaxed_structure",
            ),
            input_file=input_file_path,
            output_file=output_file_path,
            results_metadata=metadata_path,
            relaxed_structure=lambda: relaxed_cif_path,
            # Publish the potentially large QE state only after the small
            # files have established the recovery prefix.
            outdir=local_outdir,
        )
        recovery.arm()
        # ==================== MATTER TERMINATION RECOVERY: OUTPUT BINDING END ======================

        calc = QE_DFT_Calculator("QE", parameters=calculator_settings).get_calculator()
        atoms.calc = calc

        # ==================== MATTER TERMINATION RECOVERY: RESULT HELPERS START ====================
        def _return_incomplete(error_code: str, message: str) -> QEOutput:
            metadata = {
                "calculation_mode": calculation_mode,
                "success": False,
                "error_code": error_code,
                "error_message": message,
                "n_atoms": len(atoms),
            }
            write_json_atomically(metadata_path, metadata)

            # A native QE failure may still return recoverable files through
            # Flyte. Publish once and return the resulting remote URIs so the
            # potentially large outdir is not uploaded twice.
            published = recovery.publish_output_uris(
                f"controlled-return-{error_code.lower()}"
            )
            return QEOutput(
                input_file=FlyteFile(published.get("input_file") or input_file_path),
                output_file=FlyteFile(published.get("output_file") or output_file_path),
                outdir=FlyteDirectory(published.get("outdir") or local_outdir),
                results_metadata=FlyteFile(
                    published.get("results_metadata") or metadata_path
                ),
                relaxed_structure=(
                    FlyteFile(
                        published.get("relaxed_structure") or relaxed_cif_path
                    )
                    if relaxed_cif_path and os.path.isfile(relaxed_cif_path)
                    else None
                ),
            )
        # ==================== MATTER TERMINATION RECOVERY: RESULT HELPERS END ======================

        # 6. Execute Calculation
        logger.info("Starting Quantum ESPRESSO calculation in %s mode.", calculation_mode)

        # ==================== MATTER TERMINATION RECOVERY: RECOVERABLE EXECUTION START ====================
        try:
            # ASE writes pw.x stdout to espresso.pwo instead of the container's
            # stdout. Follow that file while calculate() blocks so QE iterations
            # are visible in Stackdriver as they are produced.
            _qe_prefix = qe_settings_dict["input_data"]["control"].get("prefix", "pwscf")
            recovery_state["qe_prefix"] = _qe_prefix
            recovery_state["stage"] = "qe_calculation"
            if recovery.checkpointing:
                _write_recovery_metadata(
                    "TASK_IN_PROGRESS",
                    "The calculation was still running when this checkpoint was saved.",
                )
            # ==================== MATTER TERMINATION RECOVERY: MANAGED ENGINE START ====================
            with recovery.running_engine(
                stop_callback=lambda: stop_qe_cleanly(
                    local_outdir,
                    _qe_prefix,
                    logger,
                    wait_seconds=60,
                )
            ):
                with follow_output_file(output_file_path, logger):
                    calc.calculate(
                        atoms=atoms,
                        properties=["energy", "forces", "stress"],
                        system_changes=all_changes,
                    )
            # ==================== MATTER TERMINATION RECOVERY: MANAGED ENGINE END ======================
        except Exception:
            # A QE-native failure is returned as a normal result only after QE
            # has produced output. Startup/configuration failures still fail Flyte.
            if not _qe_started(output_file_path):
                raise

            message = (
                "Quantum ESPRESSO stopped before completion. "
                "The full output and available calculation files will be returned."
            )
            error_code = "QE_RUN_FAILED"

            logger.error(message, exc_info=True)
            return _return_incomplete(error_code, message)

        # ==================== MATTER TERMINATION RECOVERY: RECOVERABLE EXECUTION END ======================

        # 7. Extract Results
        recovery_state["stage"] = "result_extraction"
        metadata = {
            "calculation_mode": calculation_mode,
            "success": True,
            "n_atoms": len(atoms),
            "energy_eV": None,
            "forces_eV_A": None,
            "stress": None
        }

        # Safely extract properties if they exist (nscf/bands don't produce forces)
        try:
            metadata["energy_eV"] = atoms.get_potential_energy()
            control_settings = qe_settings_dict["input_data"]["control"]
            if control_settings.get("tprnfor", True):
                metadata["forces_eV_A"] = atoms.get_forces().tolist()
            if control_settings.get("tstress", True):
                metadata["stress"] = atoms.get_stress().tolist()
        except Exception:
            logger.warning("Some optional calculation properties could not be extracted.")

        # Write metadata to work_dir
        write_json_atomically(metadata_path, metadata)

        # 8. Handle Relaxed Structure Output
        if relaxed_cif_path is not None:
            # calc.calculate() only stores energy/forces/stress; it never moves
            # `atoms`, so the relaxed geometry (and, for vc-relax, the relaxed
            # cell) has to be read back from the QE output.
            try:
                relaxed_atoms = read(output_file_path, format="espresso-out", index=-1)
            except Exception:
                logger.error("The relaxed structure could not be read from the QE output.", exc_info=True)
                return _return_incomplete(
                    "RELAXED_STRUCTURE_UNREADABLE",
                    "The calculation finished, but the relaxed structure could not be read "
                    "from the Quantum ESPRESSO output. The full output is returned.",
                )
            write(relaxed_cif_path, relaxed_atoms)

        # 9. Package standard ASE outputs (all in work_dir with absolute paths)
        logger.info("Quantum ESPRESSO calculation completed successfully.")

        return QEOutput(
            input_file=FlyteFile(input_file_path),
            output_file=FlyteFile(output_file_path),
            outdir=FlyteDirectory(local_outdir),        # The holy grail for continuation
            results_metadata=FlyteFile(metadata_path),
            relaxed_structure=FlyteFile(relaxed_cif_path) if relaxed_cif_path else None
        )

    # ==================== MATTER TERMINATION RECOVERY: FAILURE PUBLISH START ====================
    except Exception as exc:
        if USER_ERROR_MARKER not in str(exc):
            _write_recovery_metadata(
                "TASK_RUNTIME_FAILURE",
                f"The calculation stopped unexpectedly ({type(exc).__name__}); "
                "the files produced so far have been saved.",
            )
        recovery.publish_failure(exc)
        raise
    # ==================== MATTER TERMINATION RECOVERY: FAILURE PUBLISH END ======================

@dynamic()
def pw_qe_dyn(
    # --- Override/Hardware Parameters ---
    cpu_request: str = "2",
    mem_request: int = 8,
    gpu_request: int = 0,
    ephemeral_storage_request: int = 10,
    # ==================== MATTER TERMINATION RECOVERY: DYNAMIC INPUT START ====================
    timeout_minutes: Optional[int] = None,
    checkpointing: Optional[bool] = None,
    checkpoint_interval_minutes: Optional[int] = None,
    # ==================== MATTER TERMINATION RECOVERY: DYNAMIC INPUT END ======================
    # ==================== MATTER HARDWARE ROUTING ====================
    # gpu_request selects both the GPU resource and the matching image;
    # separate hardware-selection boolean switches are intentionally absent.

    # --- Standard pw_qe Parameters ---
    calculation_mode: str = "relax",
    qe_input_file: Optional[FlyteFile] = None,
    previous_outdir: Optional[FlyteDirectory] = None,
    input_file: Optional[FlyteFile] = None,
    element: Optional[str] = None,
    crystal_structure: Optional[str] = None,
    lattice_parameter: Optional[float] = None,
    lattice_parameter_c: Optional[float] = None,
    supercell_size: Optional[str] = None,
    nproc: Optional[int] = None,
    nk: Optional[int] = None,
    nd: Optional[int] = None,
    threads: Optional[int] = None,
    pseudopotentials_map: Optional[Dict[str, str]] = None,
    pseudo_dir: Optional[FlyteDirectory] = None,
    qe_kpoints: Optional[QEKpoints] = None,
    control_params: Optional[QE_CONTROL_Parameters] = None,
    system_params: Optional[QE_SYSTEM_Parameters] = None,
    electrons_params: Optional[QE_ELECTRONS_Parameters] = None,
    ions_params: Optional[QE_IONS_Parameters] = None,
    cell_params: Optional[QE_CELL_Parameters] = None,
    advanced_parameters: Optional[Dict[str, Dict]] = None,
    output_dir: Optional[str] = "./qe_output",
) -> QEOutput:
    """Dynamic wrapper: selects CPU or GPU container and applies resource overrides to pw_qe.

    Args:
        cpu_request  : CPU cores to request, as a whole-number string (e.g. "2").
        mem_request  : Memory to request in GiB (e.g. 8).
        gpu_request  : Number of GPUs to request (e.g. 0). One or more selects
            the GPU image.
        ephemeral_storage_request : Scratch storage to request in GiB (e.g. 10).
        timeout_minutes: Optional, default None. Logged only; the platform
            backend owns the run-time limit and aborts the run at that time.
        checkpointing: Optional bool, default None (disabled). Periodically
            saves partial results while QE runs.
        checkpoint_interval_minutes: Optional int, default None (60 when
            checkpointing is on). Minutes between saves.
        (all remaining args) : Passed through unchanged to pw_qe.

    Returns:
        QEOutput: Result from pw_qe with overridden resources.
    """

    user_resources, cpu_cores = build_user_resources(
        logger,
        cpu_request=cpu_request,
        mem_request=mem_request,
        gpu_request=gpu_request,
        ephemeral_storage_request=ephemeral_storage_request,
    )
    # The GPU request selects the matching image.
    target_image = GPU_TASK_IMAGE if gpu_request >= 1 else TASK_IMAGE

    effective_nproc = cpu_cores if nproc is None else nproc
    if (
        isinstance(effective_nproc, bool)
        or not isinstance(effective_nproc, int)
        or effective_nproc < 1
        or effective_nproc > cpu_cores
    ):
        raise_user_error(
            logger,
            "INVALID_PARALLEL_SETTINGS",
            "QE MPI process count must be a positive whole number no greater than requested CPU cores.",
        )

    termination_grace_seconds = DEFAULT_TERMINATION_GRACE_SECONDS

    logger.info(
        "Resource selection: cpu=%s, memory=%sGi, "
        "ephemeral_storage=%sGi, gpu=%s, nproc=%s, timeout_minutes=%s, termination_grace_seconds=%s.",
        cpu_request,
        mem_request,
        ephemeral_storage_request,
        gpu_request,
        effective_nproc,
        timeout_minutes,
        termination_grace_seconds,
    )

    # ==================== MATTER TERMINATION RECOVERY: DYNAMIC OVERRIDES START ====================
    _overrides = dict(
        container_image=target_image,
        requests=user_resources,
        limits=user_resources,
        pod_template=termination_grace_pod_template(),
    )
    # The platform backend owns the chargeable runtime clock and terminates
    # this execution after the full active runtime T; no task timeout is set.
    # ==================== MATTER TERMINATION RECOVERY: DYNAMIC OVERRIDES END ======================

    return pw_qe(
        calculation_mode=calculation_mode,
        qe_input_file=qe_input_file,
        previous_outdir=previous_outdir,
        input_file=input_file,
        element=element,
        crystal_structure=crystal_structure,
        lattice_parameter=lattice_parameter,
        lattice_parameter_c=lattice_parameter_c,
        supercell_size=supercell_size,
        nproc=effective_nproc,
        nk=nk,
        nd=nd,
        threads=threads,
        pseudopotentials_map=pseudopotentials_map,
        pseudo_dir=pseudo_dir,
        qe_kpoints=qe_kpoints,
        control_params=control_params,
        system_params=system_params,
        electrons_params=electrons_params,
        ions_params=ions_params,
        cell_params=cell_params,
        advanced_parameters=advanced_parameters,
        output_dir=output_dir,
        # ==================== MATTER TERMINATION RECOVERY: TIMEOUT FORWARDING START ====================
        timeout_minutes=timeout_minutes,
        checkpointing=checkpointing,
        checkpoint_interval_minutes=checkpoint_interval_minutes,
        # ==================== MATTER TERMINATION RECOVERY: TIMEOUT FORWARDING END ======================
    ).with_overrides(**_overrides)

if __name__ == "__main__":
    print("--- Testing standard_qe_job locally ---")

    # 1. Setup explicit dataclass parameters for the test
    my_kpts = QEKpoints(auto_detect=False, kx=2, ky=2, kz=2, koffset="0,0,0")

    my_system = QE_SYSTEM_Parameters(
        ecutwfc=30,  # Lowering cutoffs just for a fast local test
        ecutrho=240,
        smearing="mp",
        degauss=0.02,
        # conv_thr=1e-2,
    )

    my_control = QE_CONTROL_Parameters(
        # calculation="scf",
        tprnfor=True,
        tstress=True
    )

    my_electrons = QE_ELECTRONS_Parameters(
        conv_thr=1e-2,  # Loosening convergence for a quick test
        diagonalization="davidson"
    )

    my_cell = QE_CELL_Parameters(
        cell_dynamics="bfgs",
        press=0.0
    )

    my_ions = QE_IONS_Parameters(
        ion_dynamics="bfgs"
    )

    # 2. Setup mapping (Will download from QE repo if not present)
    user_pseudos = {"Si": "Si.pbe-n-kjpaw_psl.1.0.0.UPF"}
    # user_pseudos = None

    # 3. Add an advanced parameter just to test the catch-all
    advanced_overrides = {
        "electrons": {"diagonalization": "cg"}
    }

    qe_input_file = "/workspace/pwscf_scf.in"
    # 4. Execute the task locally
    # try:
    result = pw_qe(
        calculation_mode="scf",
        # qe_input_file=FlyteFile(qe_input_file),  # Testing with a custom QE input file
        element="Si",
        crystal_structure="diamond",
        lattice_parameter=5.43,
        nproc=2, # Serial run for local testing
        pseudopotentials_map=user_pseudos,
        qe_kpoints=my_kpts,
        control_params=my_control,
        system_params=my_system,
        electrons_params=my_electrons,
        supercell_size="1,1,1",
        cell_params=my_cell,
        ions_params=my_ions,
        advanced_parameters=advanced_overrides,
        output_dir="./qe_test_output"  # Customize output directory for local testing
    )

    print("\n[SUCCESS] Task Completed!")
    print(f"Input File: {result.input_file}")
    print(f"Output File: {result.output_file}")
    print(f"Outdir (for continuation): {result.outdir}")
    print(f"Metadata: {result.results_metadata}")

    # except Exception as e:
    #     print("\n[NOTE] Execution stopped")
    #     print(f"Error: {e}")
