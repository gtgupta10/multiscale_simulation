# Reducers

A reducer is a small, pure-Python `@task` that a workflow calls to combine results: open a
results file, compare energies, pick a winner, turn a recommendation into the next step's
settings. Workflow files can't run code themselves, so every piece of logic between two
heavy steps is a reducer. All reducers run on the light `reducer_cpu` image (1 CPU, 1 GiB).

| Reducer | Used by | What it does |
|---|---|---|
| `ecut_reduce` (`ecutoff_reduce`) | cutoff convergence | Energy per atom vs ecutwfc; recommends the first converged cutoff; lists failed points; fails with `CUTOFF_SCAN_FAILED` if the top cutoffs failed |
| `kpointconv_reduce` | k-point convergence | The same for Monkhorst-Pack meshes (`KPOINT_SCAN_FAILED`) |
| `qeconvsettings_reduce` | equation-of-state workflow | Turns the convergence recommendations (JSON) into the `QE_SYSTEM_Parameters` / `QEKpoints` the next DFT steps take |
| `surfacetermination_reduce` | surface energy + work function | γ for every relaxed termination from the pw_qe results; picks the lowest-γ stoichiometric one and hands its relaxed slab on |
| `surfaceenergy_reduce` | standalone | γ of one slab: bulk reference γ = (E_slab − N·E_bulk/atom)/2A, or 2D reference γ = (E_multilayer − N·E_monolayer)/2A; eV/Å² and J/m² |
| `adssiterank_reduce` | adsorption screening | Ranks candidate sites by MLFF energy (ΔE = E − E_min) and passes the top k to DFT |
| `adssitedft_reduce` | adsorption screening | Re-ranks those sites by DFT energy; gap to the runner-up; whether DFT agrees with the MLFF |
| `surfacephasediagram_reduce` | surface phase diagram | ΔG(T, P) of each surface configuration, with ideal-gas chemical potentials for the gas references; CSV, JSON, PNG and interactive HTML |
| `bindingenergy_reduce` | layer binding energy | Interlayer binding energy of a stack from the MLFF energies of the stack and its monolayers (same or alternating layers); total and per interface |
| `analysisinput_reduce` | MD analysis | Passes a simulation's output files on as the storage paths the analysis task takes |

`surfaceenergy_reduce/surface_energy_result.json` is an example output.
