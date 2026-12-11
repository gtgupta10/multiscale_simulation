# Tests

`data/tasks/<task>/cases.py` and `data/workflows/<workflow>/cases.py` each define a table of
test cases for one task or workflow, next to the fixtures they use (structures, pw.x outputs,
results JSONs). A case gives:
- its inputs;
- where it runs: locally in the task's Docker image, on a cluster, or both;
- the expected outcome: success with checks on the outputs, or a named user error
  (`INVALID_...`);
- for lifecycle cases, an abort partway through and the partial results that must survive it.

The runner that reads these tables (`_lib.cases`, a pytest plugin) belongs to the platform's
test harness and is not included here. The tables still show, for each task, which inputs are
covered and what each one must produce.

| Cases for | Covers |
|---|---|
| `bands_qe` | bands, DOS and both from a Si SCF; a user k-path; bad inputs (k-path, DOS mesh, resources, missing SCF); abort during a dense DOS |
| `surfacetermination_reduce` | Cu and NaCl terminations, a failed termination, a failed bulk, non-stoichiometric slabs |
| `adssiterank_reduce`, `adssitedft_reduce` | CO on ontop/bridge/hollow sites; a missing site; a failed SCF; MLFF/DFT disagreement |
| workflows | surface work function, adsorption screening, cutoff and k-point convergence: end-to-end runs and the settings that must be refused before any job starts |
