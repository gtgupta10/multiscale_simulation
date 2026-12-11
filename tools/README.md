# Tools

`flyte_run_status.py`: prints every step of a Flyte execution with its phase and duration,
including nested `@dynamic` steps. It only reads; it never launches or aborts anything.

```bash
python tools/flyte_run_status.py <execution-id> [project] [domain]   # default flytesnacks development
```

It uses the same Flyte config as `pyflyte` (`FLYTECTL_CONFIG`).
