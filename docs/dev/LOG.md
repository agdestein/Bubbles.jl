# Log (newest on top)

## 2026-12-24, phase 0: baseline

Environment: Julia 1.12.7, NS.jl 4.0.0, CUDA.jl 5.11.3 (`Manifest.toml` committed; it was in `.gitignore`).

Time per stage of the present CPU code (24 threads, rising bubble, box 8R; 3 stages per step):

| Part | 40^3 [ms] | 80^3 [ms] |
|---|---|---|
| Pressure solve (10 / 13 CG iterations) | 77 | 831 |
| One AMG rebuild (only when CG needs > 20 iterations or after a window shift) | 100 | 951 |
| Velocity to surface (spline) | 3.8 | 33 |
| Convection-diffusion | 2.2 | 17 |
| Face densities + jumps | 2.5 | 13 |
| Projection | 0.8 | 6.0 |
| Distance + fractions | 0.7 | 2.8 |
| Bubble (Y2r, volume, time_step) | 1.8 | 2.4 |
| **Whole step** | **304** | **2904** |

So the pressure solve is about 90 % of the step, as expected from reading the code: AlgebraicMultigrid.jl and the sparse products are serial. At 80^3, 300,000 steps would take 10 days.

Changes to the original code (no change of results): parameters can be passed as `params` (default `getparams()`), `poisson_scratch_mat` taken out of `solveandplot_mat`, CG tolerances in `scr`, cubature files found from any folder.
