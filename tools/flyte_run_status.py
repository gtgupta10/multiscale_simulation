"""Print every step of a Flyte execution with its phase and duration (no console needed).

Usage, on the VM from the repo root (same Flyte config the registration uses):
    python flyte_run_status.py a8vhv8sxgx6wm9rzzk68

Read-only: it only fetches the execution, it never launches or aborts anything.
"""
import sys

from flytekit.configuration import Config
from datetime import datetime, timezone

from flytekit.models.core.execution import NodeExecutionPhase, TaskExecutionPhase, WorkflowExecutionPhase
from flytekit.remote import FlyteRemote

name = sys.argv[1]
project = sys.argv[2] if len(sys.argv) > 2 else "flytesnacks"
domain = sys.argv[3] if len(sys.argv) > 3 else "development"

remote = FlyteRemote(Config.auto(), default_project=project, default_domain=domain)
execution = remote.sync_execution(remote.fetch_execution(name=name), sync_nodes=True)
print(f"execution {name}: {WorkflowExecutionPhase.enum_to_string(execution.closure.phase)}")

NEVER = datetime.max.replace(tzinfo=timezone.utc)


def show(nodes, depth=0):
    for node_id, node in sorted(nodes.items(), key=lambda kv: kv[1].closure.started_at or NEVER):
        if node_id in ("start-node", "end-node"):
            continue
        c = node.closure
        phase = NodeExecutionPhase.enum_to_string(c.phase)
        started = c.started_at.strftime("%H:%M:%S") if c.started_at else "-"
        minutes = f"{c.duration.total_seconds() / 60:6.1f} min" if c.duration else "     -    "
        tasks = [TaskExecutionPhase.enum_to_string(t.closure.phase) for t in (node.task_executions or [])]
        line = f"{'  ' * depth}{node_id:<28} {phase:<10} start {started}  {minutes}"
        if tasks:
            line += f"  pod tries: {', '.join(tasks)}"
        print(line)
        if c.error is not None:
            print(f"{'  ' * depth}  error: {c.error.message[:300]}")
        children = getattr(node, "subworkflow_node_executions", None) or {}
        if children:
            show(children, depth + 1)


show(execution.node_executions)
