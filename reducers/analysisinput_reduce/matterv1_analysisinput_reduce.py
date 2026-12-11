"""
Analysis-input reducer: the file outputs of a simulation as the path strings the
analysis task reads.

This is a REDUCER task (common/dev/guides/workflow_rules.md §2.9): a
small, pure-Python unit of work a workflow calls so that the workflow file itself
stays free of logic.

Why it exists: analysis_qsim takes its trajectory and topology as *path strings*
(the platform's upload widgets submit a storage URI), while a simulation task
returns *files*. Handing a file straight to a string input compiles but dies at
run time ("Cannot convert literal ... blob ... to <class 'str'>"), so one task
has to name the files. It reports each file's storage URI without downloading
it, which the analysis task then fetches itself, so a multi-GB trajectory is
never copied through this pod.

It also carries the workflow's "use the files this run produced / use my own
uploads" choice, so the analysis step is one node instead of two near-identical
branches.

# Registration: the workflow build registers it with the workflow's version
# (common/dev/build_workflow.sh workflows/wf_dpd_simulation/matterv1_wf_dpd_simulation.py).
"""

from typing import NamedTuple, Optional

from flytekit import Resources, task
from flytekit.types.file import FlyteFile

# MATTER ERROR HANDLING: single shared error helper, no custom exception class.
from utils.task_errors import raise_user_error
from utils.task_logging import get_task_logger

logger = get_task_logger(__name__)

# The shared light image of every reducer (workflow_rules.md 2.5): pure Python, flytekit.
TASK_IMAGE = "REGISTRY/matter-flyte-tasks/reducer_cpu:v1"
_RESOURCES = Resources(cpu="1", mem="1Gi", gpu="0")


class AnalysisInputPaths(NamedTuple):
    """
    Paths the analysis task should read.

    Attributes:
        trajectory_path : Storage URI (or local path) of the trajectory to analyse.
        topology_path   : Storage URI (or local path) of the topology/structure
                          file, or "" when the trajectory carries its own.
    """
    trajectory_path: str
    topology_path: str


def _locate(handle: Optional[FlyteFile]) -> str:
    """Where a file lives, without fetching it.

    ``remote_source`` is the storage URI the file came from, which is what the
    analysis task needs; it is empty only when the file is already local (a
    local run), and then the local path is the answer.
    """
    if handle is None:
        return ""
    return str(getattr(handle, "remote_source", None) or handle.path or "")


@task(
    container_image=TASK_IMAGE,
    requests=_RESOURCES,
    limits=_RESOURCES,
)
def analysisinput_reduce(
    use_run_files: bool = True,
    trajectory_file: Optional[FlyteFile] = None,
    topology_file: Optional[FlyteFile] = None,
    trajectory_path_upload: str = "",
    topology_path_upload: str = "",
) -> AnalysisInputPaths:
    """Name the trajectory and topology the analysis step should read.

    Args:
        use_run_files          : True to analyse the files this run produced
                                 (trajectory_file, topology_file); False to
                                 analyse the user's own uploads.
        trajectory_file        : Trajectory written by the simulation step.
        topology_file          : Topology/structure file built by the builder step.
        trajectory_path_upload : Trajectory supplied by the user, used when
                                 use_run_files is False.
        topology_path_upload   : Topology supplied by the user, used when
                                 use_run_files is False (may be empty).

    Returns:
        AnalysisInputPaths: trajectory_path and topology_path for the analysis step.
    """
    if use_run_files:
        trajectory = _locate(trajectory_file)
        topology = _locate(topology_file)
        if not trajectory:
            # MATTER ERROR HANDLING: deterministic and user-correctable -- the
            # simulation stopped before it wrote a trajectory (too few steps for
            # one dump, or an aborted run), so there is nothing to analyse.
            raise_user_error(
                logger,
                "MISSING_TRAJECTORY",
                "The simulation produced no trajectory to analyse. Run at least "
                "one dump interval, or analyse your own uploaded trajectory.",
            )
    else:
        trajectory = trajectory_path_upload.strip()
        topology = topology_path_upload.strip()
        if not trajectory:
            # MATTER ERROR HANDLING: the user chose their own files but gave none.
            raise_user_error(
                logger,
                "MISSING_UPLOADED_TRAJECTORY",
                "Upload a trajectory file, or switch back to analysing the "
                "files this run produced.",
            )

    logger.info(
        "Analysis inputs: use_run_files=%s, trajectory=%s, topology=%s.",
        use_run_files,
        trajectory,
        topology or "(none)",
    )
    return AnalysisInputPaths(trajectory_path=trajectory, topology_path=topology)


if __name__ == "__main__":
    print(analysisinput_reduce(
        use_run_files=False,
        trajectory_path_upload="gs://bucket/run/trajectory.lammpstrj",
        topology_path_upload="gs://bucket/run/system.data",
    ))
