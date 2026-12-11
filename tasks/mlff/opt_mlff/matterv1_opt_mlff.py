#!/usr/bin/env python
"""Geometry-optimize one or more structures with a single MLFF calculator.

Lifecycle summary:
- Structures are an independent batch: on abort the completed CIF files,
  trajectories and summaries are published, and the structure that was being
  optimized is reported as interrupted rather than completed.
- The platform backend owns the runtime limit. The pod uses the shared
  20-minute termination grace; the task sets no timeout of its own.
- Periodic checkpointing is available but disabled by default.

# For Local Testing with Docker (run from this task's folder)
docker run -it --rm \
  -v $(pwd):/workspace \
  -v "$(git rev-parse --show-toplevel)/common/utils":/utils \
  -w /workspace \
  REGISTRY/matter-flyte-tasks/mace:v2 \
  /bin/bash -c 'export PYTHONPATH=$PYTHONPATH:/; exec /bin/bash'

# Then inside the container:
python matterv1_opt_mlff.py

# Special: UMA / NequIP need a local checkpoint folder. Mount the folder that
# holds the checkpoint files and point MLFF_CKPT_DIR at it, so the shared
# calculator helper finds them without an extra nested mount.
docker run -it --rm \
  -v $(pwd):/workspace \
  -v "$(git rev-parse --show-toplevel)/common/utils":/utils \
  -v <local ckpoints folder>:/ckpoints:ro \
  -e MLFF_CKPT_DIR=/ckpoints \
  -w /workspace \
  REGISTRY/matter-flyte-tasks/uma:v3 \
  /bin/bash -c 'export PYTHONPATH=$PYTHONPATH:/; exec /bin/bash'

# For Registration (run from the repository root; the script packs
# the task folder with common/utils in a temporary folder)
conda activate flyte
common/dev/register.sh tasks/machine_learning_force_field/geometry_optimization/matterv1_opt_mlff.py \
  --version opt-mlff-prod-ready-20260930-01
"""

import os
import time
import json
import csv
from typing import Dict, List, Optional, NamedTuple
from flytekit import task, Resources, dynamic
from flytekit.types.file import FlyteFile
from flytekit.types.directory import FlyteDirectory
from utils.ase_logging import attach_ase_optimizer_logger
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


logger = get_task_logger()

# Registration-time default. opt_mlff_dyn overrides it per calculator_type with
# get_image_for_calculator, which resolves the same immutable registry tags.
# A module constant keeps the image visible to SBOM inventory.
TASK_IMAGE = "REGISTRY/matter-flyte-tasks/mace:v2"


class OptimizationOutput(NamedTuple):
    # Exactly one of these will be set depending on the input type:
    #   input_file                 → optimized_structure (FlyteFile, easy to download)
    #   input_files / input_folder → optimized_structures (FlyteDirectory, one CIF per structure)
    optimized_structure: Optional[FlyteFile]
    optimized_structures: Optional[FlyteDirectory]
    final_energies: Dict[str, float]      # name → energy in eV
    calculation_times: Dict[str, float]   # name → seconds
    trajectory_files: Optional[FlyteDirectory] = None  # Optional directory of ASE trajectory files (.traj) for each optimization
    trajectory_file: Optional[FlyteFile] = None  # Optional single ASE trajectory file (.traj) if only one structure optimized
    energies_json: Optional[FlyteFile] = None
    energies_csv:Optional[FlyteFile] = None
    execution_metadata: Optional[FlyteFile] = None


def _safe_item_name(name: str, index: int) -> str:
    basename = os.path.basename(str(name))
    if (
        not basename
        or len(basename) > 255
        or any(ord(character) < 32 or ord(character) == 127 for character in basename)
    ):
        return f"structure_{index}"
    return basename


def _unique_structure_names(
    structures: List[tuple],
) -> List[tuple]:
    """Keep every structure addressable when two inputs share a file stem.

    A folder holding both ``a.cif`` and ``a.xyz`` collapses to one name, and the
    second optimization would silently overwrite the first CIF, trajectory and
    energy entry. Later duplicates get a ``_2``, ``_3`` suffix instead, so every
    requested structure is reported. The optimization itself is unchanged.
    """

    seen: Dict[str, int] = {}
    renamed: List[tuple] = []
    for name, atoms in structures:
        if name not in seen:
            seen[name] = 1
            renamed.append((name, atoms))
            continue
        seen[name] += 1
        unique = f"{name}_{seen[name]}"
        while unique in seen:
            seen[name] += 1
            unique = f"{name}_{seen[name]}"
        seen[unique] = 1
        logger.warning(
            "Two input structures share the name '%s'; the later one is reported as '%s'.",
            name,
            unique,
        )
        renamed.append((unique, atoms))
    return renamed


def _validate_checkpoint_settings(
    checkpointing: Optional[bool],
    checkpoint_interval_minutes: Optional[int],
) -> None:
    """Turn unusable checkpoint settings into a user error, not a ValueError."""

    if checkpointing is not None and not isinstance(checkpointing, bool):
        raise_user_error(
            logger,
            "INVALID_CHECKPOINT_SETTINGS",
            "Checkpointing must be true or false.",
        )
    if checkpointing and checkpoint_interval_minutes is not None and (
        isinstance(checkpoint_interval_minutes, bool)
        or not isinstance(checkpoint_interval_minutes, int)
        or checkpoint_interval_minutes < 1
    ):
        raise_user_error(
            logger,
            "INVALID_CHECKPOINT_SETTINGS",
            "Checkpoint interval must be a whole number of minutes of at least 1.",
        )


@task(
    container_image=TASK_IMAGE,  # overridden at runtime by opt_mlff_dyn
    environment={"PYTHONUNBUFFERED": "1"},
    requests=Resources(cpu="1", mem="4Gi", gpu="0"),
    limits=Resources(cpu="1", mem="4Gi", gpu="0"),
)
def opt_mlff(
    calculator_type: str = "mace-medium",
    device: str = "cpu",
    optimizer: str = "BFGS",
    fmax: float = 0.01,
    rattle_stdev: float = 0.0,
    input_file: Optional[FlyteFile] = None,
    input_files: Optional[List[FlyteFile]] = None,
    input_folder: Optional[FlyteDirectory] = None,
    # ==================== MATTER TERMINATION RECOVERY: INPUT START ====================
    timeout_minutes: Optional[int] = None,
    checkpointing: Optional[bool] = None,
    checkpoint_interval_minutes: Optional[int] = None,
    # ==================== MATTER TERMINATION RECOVERY: INPUT END ======================
) -> OptimizationOutput:
    """Geometry-optimize one or more structures with a single MLFF calculator.

    Exactly one structure source must be supplied: input_folder, input_files,
    or input_file.

    The model is loaded ONCE and reused across all structures.

    Args:
        calculator_type : MLFF model key (e.g. "mace-medium", "orb-v2", "uma-s").
                          Determines the container image via get_image_for_calculator.
        device          : Compute device — "cpu" or "cuda".
        optimizer       : ASE optimizer class: "BFGS" | "FIRE" | "LBFGS". Default "BFGS".
        fmax            : Force convergence threshold in eV/Å. Default 0.01.
        rattle_stdev    : If > 0, randomly displaces atoms by this std dev (Å) before optimizing.
        input_file      : Single structure FlyteFile (CIF, POSCAR, extxyz, etc.).
        input_files     : List of structure FlyteFiles.
        input_folder    : FlyteDirectory containing multiple structure files.
        timeout_minutes : Optional[int], default None. The platform runtime; it is
                          logged only and never applied as a task-side timeout.
        checkpointing   : Optional[bool], default None (disabled). When true,
                          completed structures are published periodically.
        checkpoint_interval_minutes : Optional[int], default None (60 minutes when
                          checkpointing is enabled). Must be at least 1.

    Returns:
        OptimizationOutput: NamedTuple containing:
            optimized_structure  — FlyteFile (CIF) for a single input_file.
            optimized_structures — FlyteDirectory of CIF files for multi-structure inputs.
            final_energies       — dict: structure name → final potential energy in eV.
            calculation_times    — dict: structure name → wall-clock time in seconds.
            trajectory_files     — FlyteDirectory of .traj files for multi-structure inputs.
            trajectory_file      — FlyteFile (.traj) for single-structure inputs.
    """
    from ase.io import read, write
    from ase.optimize import BFGS, FIRE, LBFGS
    from utils.mlff_calculator_utils import MultiCalculator, _is_structure_file, load_structures

    selected_inputs = sum(
        source is not None
        for source in (input_file, input_files, input_folder)
    )
    if selected_inputs != 1:
        raise_user_error(
            logger,
            "INVALID_STRUCTURE_INPUT_SELECTION",
            "Provide exactly one structure input source: file, file list, or folder.",
        )
    if optimizer not in {"BFGS", "FIRE", "LBFGS"}:
        raise_user_error(
            logger,
            "INVALID_OPTIMIZER",
            "Optimizer must be BFGS, FIRE, or LBFGS.",
        )
    if (
        isinstance(fmax, bool)
        or not isinstance(fmax, (int, float))
        or fmax <= 0
        or isinstance(rattle_stdev, bool)
        or not isinstance(rattle_stdev, (int, float))
        or rattle_stdev < 0
    ):
        raise_user_error(
            logger,
            "INVALID_OPTIMIZATION_PARAMETERS",
            "Force threshold must be positive and rattle standard deviation cannot be negative.",
        )
    if device not in {"cpu", "cuda"}:
        raise_user_error(
            logger,
            "INVALID_COMPUTE_DEVICE",
            "MLFF compute device must be cpu or cuda.",
        )
    # ==================== MATTER TERMINATION RECOVERY: CHECKPOINT VALIDATION START ====================
    _validate_checkpoint_settings(checkpointing, checkpoint_interval_minutes)
    logger.info(
        "Timeout policy: timeout_minutes=%s; the platform owns the runtime limit.",
        timeout_minutes,
    )
    # ==================== MATTER TERMINATION RECOVERY: CHECKPOINT VALIDATION END ======================

    # 1. Resolve structures — track whether input was single so output type matches
    multi_input = False
    skipped_inputs = []
    if input_folder is not None:
        # MATTER ERROR HANDLING: Folder mode intentionally skips unreadable
        # files and records their safe basenames; valid structures still run.
        folder_path = input_folder.download()
        structures = []
        structure_index = 0
        for filename in sorted(os.listdir(folder_path)):
            if not _is_structure_file(filename):
                continue
            structure_index += 1
            local_path = os.path.join(folder_path, filename)
            safe_name = _safe_item_name(filename, structure_index)
            try:
                atoms = read(local_path)
            except Exception:
                skipped_inputs.append(safe_name)
                continue
            stem = os.path.splitext(filename)[0] if os.path.splitext(filename)[1] else filename
            structures.append((stem, atoms))
        if not structures:
            raise_user_error(
                logger,
                "NO_VALID_STRUCTURES",
                "No readable structure files were found. Correct the folder contents and run again.",
            )
        multi_input = True
    elif input_files is not None:
        downloaded_paths = [file.download() for file in input_files]
        try:
            structures = load_structures(file_paths=downloaded_paths)
        except Exception:
            raise_user_error(
                logger,
                "INVALID_STRUCTURE_INPUT",
                "One or more structure files could not be read. Correct them and run again.",
            )
        multi_input = True
    else:
        # Exactly one source is present, so this is the single-file case.
        downloaded_path = input_file.download()
        try:
            structures = load_structures(file_path=downloaded_path)
        except Exception:
            raise_user_error(
                logger,
                "INVALID_STRUCTURE_INPUT",
                "The supplied structure file could not be read. Correct it and run again.",
            )

    # MATTER ERROR HANDLING: structure names become output file names, so two
    # inputs sharing a stem must not overwrite each other's results.
    structures = _unique_structure_names(structures)

    logger.info(
        "Loaded %d structure(s). Using %s on %s.",
        len(structures),
        calculator_type,
        device,
    )

    # ==================== MATTER TERMINATION RECOVERY: SESSION START ====================
    out_dir = os.path.abspath(os.path.join("run_outputs", "structures"))
    traj_dir = os.path.abspath(os.path.join("run_outputs", "trajectories"))
    opt_e_dir = os.path.abspath(os.path.join("run_outputs", "opt_energies"))
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(traj_dir, exist_ok=True)
    os.makedirs(opt_e_dir, exist_ok=True)
    final_energies: Dict[str, float] = {}
    calc_times: Dict[str, float] = {}
    energies_json_path = os.path.join(opt_e_dir, "final_energies.json")
    energies_csv_path = (
        os.path.join(opt_e_dir, "final_energies.csv") if multi_input else None
    )
    execution_metadata_path = os.path.join(opt_e_dir, "execution_metadata.json")

    def _first_existing_file(directory: str, suffix: str) -> Optional[str]:
        if not os.path.isdir(directory):
            return None
        matches = sorted(
            os.path.join(directory, filename)
            for filename in os.listdir(directory)
            if filename.endswith(suffix)
        )
        return matches[0] if matches else None

    # The optimization loop updates this so termination metadata can name the
    # structure that was interrupted instead of claiming it completed.
    progress: Dict[str, Optional[str]] = {"stage": "setup", "active_structure": None}

    def _completed_item_names() -> List[str]:
        return [
            _safe_item_name(name, index)
            for index, name in enumerate(final_energies, start=1)
        ]

    def _write_summary_files() -> None:
        """Rewrite the JSON/CSV summaries from completed records only."""

        write_json_atomically(energies_json_path, final_energies)
        if energies_csv_path is not None:
            with open(energies_csv_path, "w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(
                    ["structure_name", "final_energy_eV", "calculation_time_seconds"]
                )
                for structure_name, energy in final_energies.items():
                    writer.writerow(
                        [structure_name, energy, calc_times.get(structure_name)]
                    )

    def _write_recovery_files(
        error_code: str,
        error_message: str,
        signum: Optional[int] = None,
    ) -> None:
        """Materialize current in-memory summaries immediately before upload."""

        _write_summary_files()
        write_json_atomically(execution_metadata_path, {
            "success": False,
            "error_code": error_code,
            "error_message": error_message,
            "termination_signal": signum,
            "interrupted_stage": progress["stage"],
            "interrupted_file": progress["active_structure"],
            "completed_files": _completed_item_names(),
            "skipped_files": list(skipped_inputs),
        })

    def _publish_runtime_failure(exc: Exception) -> None:
        """Record a safe failure summary, then publish what already exists."""

        # MATTER ERROR HANDLING: a user-validation error must not publish
        # partial results, and raw exception text can carry internal paths.
        if USER_ERROR_MARKER not in str(exc):
            _write_recovery_files(
                "TASK_RUNTIME_FAILURE",
                f"Optimization stopped unexpectedly ({type(exc).__name__}); "
                "completed structures were saved.",
            )
        recovery.publish_failure(exc)

    recovery = RecoverySession(
        output_type=OptimizationOutput,
        logger=logger,
        termination_recovery=True,
        checkpointing=checkpointing,
        checkpoint_interval_minutes=checkpoint_interval_minutes,
        before_termination=lambda signum: _write_recovery_files(
            "TASK_TERMINATED",
            "The task was terminated; completed structures were saved.",
            signum=signum,
        ),
    )
    # Handlers are installed before arming: a signal that arrives now exits
    # without publishing, and they stay active through output serialization.
    recovery.install_termination_handlers()
    recovery.bind_outputs(
        critical=("energies_json", "execution_metadata"),
        energies_json=energies_json_path,
        energies_csv=energies_csv_path,
        execution_metadata=execution_metadata_path,
        optimized_structure=(
            (lambda: _first_existing_file(out_dir, ".cif"))
            if not multi_input
            else None
        ),
        optimized_structures=out_dir if multi_input else None,
        trajectory_file=(
            (lambda: _first_existing_file(traj_dir, ".traj"))
            if not multi_input
            else None
        ),
        trajectory_files=traj_dir if multi_input else None,
    )
    recovery.arm()
    # ==================== MATTER TERMINATION RECOVERY: SESSION END ======================

    # 2. Load model once
    logger.info("Loading calculator %s.", calculator_type)
    progress["stage"] = "calculator_loading"
    try:
        calculator = MultiCalculator(
            calculator_type,
            parameters={"device": device},
        ).get_calculator()
    except Exception as exc:
        # ==================== MATTER TERMINATION RECOVERY: FAILURE PUBLISH START ====================
        _publish_runtime_failure(exc)
        # ==================== MATTER TERMINATION RECOVERY: FAILURE PUBLISH END ======================
        raise
    logger.info("Calculator %s is ready.", calculator_type)
    optimizer_class = {"BFGS": BFGS, "FIRE": FIRE, "LBFGS": LBFGS}.get(optimizer, BFGS)

    # 3. Loop over structures, reusing same calculator
    with recovery.running_engine(stop_callback=lambda: None):
        for name, atoms in structures:
            logger.info("[%s] Starting optimization.", name)
            progress.update(stage="optimization", active_structure=name)
            t0 = time.time()

            # Required by ORB;
            if calculator_type.startswith("orb"):
                if "charge" not in atoms.info:
                    atoms.info["charge"] = 0.0
                if "spin" not in atoms.info:
                    atoms.info["spin"] = 0.0
            elif calculator_type.startswith("uma"):
                # UMA models also expect charge/spin in atoms.info; set to 0 if missing
                if "charge" not in atoms.info:
                    atoms.info["charge"] = 0
                if "spin" not in atoms.info:
                    atoms.info["spin"] = 0

            atoms.calc = calculator

            if rattle_stdev > 0.0:
                atoms.rattle(rattle_stdev)

            # ==================== MATTER TERMINATION RECOVERY: RECOVERABLE ITEM START ====================
            try:
                initial_energy = float(atoms.get_potential_energy())
                logger.info("[%s] Initial energy: %.6f eV", name, initial_energy)

                traj_path = os.path.join(traj_dir, f"{name}.traj")

                # Disable ASE's own stdout table. In a non-interactive pod that table
                # can be block-buffered and released only when the task ends. The
                # attached callback emits the same useful progress through our
                # line-flushed task logger after every optimizer step.
                dyn = optimizer_class(atoms, trajectory=traj_path, logfile=None)

                # MATTER LOGGING: The shared ASE callback flushes every optimization
                # step and is reusable by all MLFF optimization tasks.
                attach_ase_optimizer_logger(dyn, logger, label=name, interval=1)
                dyn.run(fmax=fmax)

                final_energy = float(atoms.get_potential_energy())
                elapsed = time.time() - t0

                write(os.path.join(out_dir, f"{name}_optimized.cif"), atoms, format="cif")
                final_energies[name] = final_energy
                calc_times[name] = elapsed
                # This structure's files are final, so it is now a completed
                # item and no longer the interrupted one.
                progress["active_structure"] = None

                logger.info(
                    "[%s] Completed in %.2fs. Final energy: %.6f eV",
                    name,
                    elapsed,
                    final_energy,
                )
                if recovery.checkpointing:
                    _write_recovery_files(
                        "TASK_IN_PROGRESS",
                        "Optimization was still running when this checkpoint was saved.",
                    )
            except Exception as exc:
                _publish_runtime_failure(exc)
                raise
            # ==================== MATTER TERMINATION RECOVERY: RECOVERABLE ITEM END ======================

    progress["stage"] = "output_preparation"
    _write_summary_files()

    completed_items = _completed_item_names()
    if skipped_inputs:
        # MATTER ERROR HANDLING: This is a partial batch result, not a failed
        # optimization and not a restart workflow. Return all valid outputs.
        partial_code = "INVALID_STRUCTURE_INPUT"
        partial_message = "One or more structure files could not be read. Valid structures were processed and the skipped files are listed in execution metadata."
        logger.error(partial_message)
        execution_metadata = {
            "success": False,
            "error_code": partial_code,
            "error_message": partial_message,
            "completed_files": completed_items,
            "skipped_files": skipped_inputs,
        }
        logger.warning(
            "Completed %d structure(s); skipped %d unreadable input file(s).",
            len(completed_items),
            len(skipped_inputs),
        )
    else:
        execution_metadata = {
            "success": True,
            "completed_files": completed_items,
            "skipped_files": [],
        }
    write_json_atomically(execution_metadata_path, execution_metadata)

    if skipped_inputs:
        logger.info("Optimization task completed with skipped inputs.")
    else:
        logger.info("Optimization task completed successfully.")

    if multi_input:
        return OptimizationOutput(
            optimized_structure=None,
            optimized_structures=FlyteDirectory(out_dir),
            final_energies=final_energies,
            calculation_times=calc_times,
            trajectory_files=FlyteDirectory(traj_dir),
            trajectory_file=None,
            energies_json=FlyteFile(energies_json_path),
            energies_csv=FlyteFile(energies_csv_path),
            execution_metadata=FlyteFile(execution_metadata_path),
        )
    else:
        # Single structure — return the CIF file directly for easy download
        cif_files = [f for f in os.listdir(out_dir) if f.endswith(".cif")]
        traj_files = [f for f in os.listdir(traj_dir) if f.endswith(".traj")]
        return OptimizationOutput(
            optimized_structure=FlyteFile(os.path.join(out_dir, cif_files[0])),
            optimized_structures=None,
            final_energies=final_energies,
            calculation_times=calc_times,
            trajectory_files=None,
            trajectory_file=FlyteFile(os.path.join(traj_dir, traj_files[0])),
            energies_json=FlyteFile(energies_json_path),
            execution_metadata=FlyteFile(execution_metadata_path),
        )


@dynamic
def opt_mlff_dyn(
    calculator_type: str = "mace-medium",
    device: str = "cpu",
    # ==================== MATTER HARDWARE ROUTING: INPUTS START ====================
    cpu_request: str = "4",
    mem_request: int = 16,
    gpu_request: int = 0,
    ephemeral_storage_request: int = 10,
    # gpu_request controls resource allocation directly; calculator_type keeps
    # selecting the model-compatible image. No hardware boolean flags exist.
    # ==================== MATTER HARDWARE ROUTING: INPUTS END ======================
    # ==================== MATTER TERMINATION RECOVERY: DYNAMIC INPUT START ====================
    timeout_minutes: Optional[int] = None,
    checkpointing: Optional[bool] = None,
    checkpoint_interval_minutes: Optional[int] = None,
    # ==================== MATTER TERMINATION RECOVERY: DYNAMIC INPUT END ======================

    optimizer: str = "BFGS",
    fmax: float = 0.01,
    rattle_stdev: float = 0.0,
    input_file: Optional[FlyteFile] = None,
    input_files: Optional[List[FlyteFile]] = None,
    input_folder: Optional[FlyteDirectory] = None,
) -> OptimizationOutput:
    """Dynamic wrapper: routes to the correct container image based on calculator_type and applies resource overrides.

    Args:
        calculator_type : MLFF model key; determines the Docker image via get_image_for_calculator.
        device          : Compute device — "cpu" or "cuda".
        cpu_request     : str, default "4". CPU cores to request.
        mem_request     : int, default 16. Memory to request in GiB.
        gpu_request     : int, default 0. Use 0 for CPU execution or 1 for GPU;
                          device="cuda" requires 1, and 2 or more is rejected.
        ephemeral_storage_request : int, default 10. Scratch storage in GiB.
        timeout_minutes, checkpointing, checkpoint_interval_minutes :
                          Optional lifecycle inputs, default None, forwarded
                          unchanged to opt_mlff.
        (all remaining args) : Passed through unchanged to opt_mlff.

    Returns:
        OptimizationOutput: Result from opt_mlff with the appropriate image and resources.
    """
    from utils.mlff_calculator_utils import get_image_for_calculator

    try:
        target_image = get_image_for_calculator(calculator_type)
    except ValueError:
        raise_user_error(
            logger,
            "INVALID_CALCULATOR_TYPE",
            "The selected MLFF calculator is not supported by a configured task image.",
        )

    # ==================== MATTER HARDWARE ROUTING: RESOURCES START ====================
    resources, _cpu_cores = build_user_resources(
        logger,
        cpu_request=cpu_request,
        mem_request=mem_request,
        gpu_request=gpu_request,
        ephemeral_storage_request=ephemeral_storage_request,
    )
    if device == "cuda" and gpu_request < 1:
        raise_user_error(
            logger,
            "INVALID_RESOURCE_REQUEST",
            "CUDA execution requires at least one requested GPU.",
        )
    if gpu_request > 1:
        raise_user_error(
            logger,
            "INVALID_RESOURCE_REQUEST",
            "GPU request must be 0 or 1; one MLFF calculator uses a single device.",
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

    _overrides = dict(
        container_image=target_image,
        requests=resources,
        limits=resources,
        pod_template=termination_grace_pod_template(),
    )
    # ==================== MATTER TERMINATION RECOVERY: DYNAMIC OVERRIDES END ======================

    return opt_mlff(
        calculator_type=calculator_type,
        device=device,
        optimizer=optimizer,
        fmax=fmax,
        rattle_stdev=rattle_stdev,
        input_file=input_file,
        input_files=input_files,
        input_folder=input_folder,
        # ==================== MATTER TERMINATION RECOVERY: TIMEOUT FORWARDING START ====================
        timeout_minutes=timeout_minutes,
        checkpointing=checkpointing,
        checkpoint_interval_minutes=checkpoint_interval_minutes,
        # ==================== MATTER TERMINATION RECOVERY: TIMEOUT FORWARDING END ======================
    ).with_overrides(**_overrides)


if __name__ == "__main__":
    import torch
    import torch._dynamo
    if not torch.cuda.is_available():
        torch._dynamo.config.suppress_errors = True

    # Swap input_file for input_folder=FlyteDirectory("input_folder") to try a batch.
    result = opt_mlff(
        calculator_type="pet-oam-l",
        device="cpu",
        fmax=0.05,
        input_file=FlyteFile("/workspace/CoCuGaNiZn_111_DFTa.cif")
    )
    print(f"Final energies:     {result.final_energies}")
    print(f"Calc times:         {result.calculation_times}")
    print(f"Optimized structure: {result.optimized_structure}")
    print(f"Optimized structures: {result.optimized_structures}")  # FlyteDirectory for multiple inputs
