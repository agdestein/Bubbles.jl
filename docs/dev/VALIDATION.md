# Validation cases

Cases are defined in `tests/cases.jl`. References: `tests/reference/<case>_<steps>.bin` (final u, c, centroid) and `.txt` (history: step, t, centroid, coefficients), made by the CPU code (`rk3step_SH_mat!`, commit in RUNS.md) with the pressure tolerance at 1e-12 relative (abstol 0).

| Case | Grid | dt | Source |
|---|---|---|---|
| `static` | 25^3, R/dx = 5 | 2.3e-3 | Spurious currents, thesis 4.3.1 (full length 360 steps) |
| `lamb` | 40^3, R/dx = 10 | 1e-3 | Oscillating drop, thesis 4.3.2 (full length 10,000 steps) |
| `rise` | 24x24x48, R/dx = 6 | 4e-6 | Air bubble in water, thesis 4.4 (full length 20,000 steps) |

Pass criterion for short runs: u, c and centroid within 1e-6 relative of the reference. Long runs: rise velocity, shape, volume.

## Results
