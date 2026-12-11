"""
Binding-energy reducer task (pure-Python glue for the binding-energy workflow).

This is a REDUCER task: a small, pure-Python unit of work that a workflow calls to
combine upstream results. Per dev/workflow_dev/workflow_development_brief.md, workflows contain no
executable logic — computations like this live in a registered task.

# For Registration (from the repository root; packs the task with common/utils)
common/dev/register.sh tasks/reducers/bindingenergy_reduce/matterv1_bindingenergy_reduce.py
"""

import logging
from typing import Dict, List, NamedTuple, Optional

from flytekit import Resources, task

from utils.task_errors import raise_user_error

logger = logging.getLogger(__name__)


class BE_Output(NamedTuple):
    n_layers: int
    n_interfaces: int
    BE_total: float
    BE_per_interface: Optional[float] = None
    BE_incremental: Optional[List[float]] = None


def _scalar(energy: Dict[str, float]) -> float:
    """opt_mlff returns final_energies as {name: energy}. For a single-structure
    optimization that dict has one entry — return it (sum handles the 1-entry case)."""
    if not energy:
        raise_user_error(logger, "MISSING_RELAXATION_ENERGY",
                         "A relaxation returned no energy, so the binding energy cannot be computed. "
                         "Check the relaxation runs.")
    return float(sum(energy.values()))


@task(
    container_image="REGISTRY/matter-flyte-tasks/reducer_cpu:v1",  # any image with flytekit; reducer is pure-python
    requests=Resources(cpu="1", mem="1Gi", gpu="0"),
    limits=Resources(cpu="1", mem="1Gi", gpu="0"),
)
def bindingenergy_reduce(
    e_stack: Dict[str, float],
    e_mono_a: Dict[str, float],
    e_mono_b: Dict[str, float],
    n_layers: int,
    slab_type: str = "same",
) -> BE_Output:
    """Compute layer binding energy from stack and monolayer total energies.

    Mirrors the original inline `calculate_binding_energy_task`, adapted to consume
    opt_mlff's `final_energies` dicts (each a single-structure {name: energy}).

    Args:
        e_stack   : final_energies dict of the optimized multilayer stack.
        e_mono_a  : final_energies dict of optimized monolayer A.
        e_mono_b  : final_energies dict of optimized monolayer B
                    (equals e_mono_a when slab_type == "same").
        n_layers  : number of layers in the stack.
        slab_type : "same" (all layers = A) | "diff" (alternating A, B).

    Returns:
        BE_Output: n_layers, n_interfaces, BE_total, and (for 3+ alternating
        layers) BE_per_interface.
    """
    ea = _scalar(e_mono_a)
    eb = _scalar(e_mono_b)
    es = _scalar(e_stack)

    if slab_type == "same":
        slab_energies = [ea] * n_layers
        all_same = True
    else:
        slab_energies = [ea if i % 2 == 0 else eb for i in range(n_layers)]
        all_same = False

    n = len(slab_energies)
    be_total = es - sum(slab_energies)

    if n <= 2 or all_same:
        return BE_Output(
            n_layers=n,
            n_interfaces=n - 1,
            BE_total=round(be_total, 6),
            BE_per_interface=None,
            BE_incremental=None,
        )

    return BE_Output(
        n_layers=n,
        n_interfaces=n - 1,
        BE_total=round(be_total, 6),
        BE_per_interface=round(be_total / (n - 1), 6),
        BE_incremental=None,
    )


if __name__ == "__main__":
    print(bindingenergy_reduce(
        e_stack={"stack": -100.0},
        e_mono_a={"a": -45.0},
        e_mono_b={"a": -45.0},
        n_layers=2,
        slab_type="same",
    ))
