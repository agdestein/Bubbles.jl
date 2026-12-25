# Validation cases

Cases are defined in `tests/cases.jl`. References: `tests/reference/<case>_<steps>.bin` (final u, c, centroid) and `.txt` (history: step, t, centroid, coefficients), made by the CPU code (`rk3step_SH_mat!`, commit in RUNS.md) with the pressure tolerance at 1e-12 relative (abstol 0).

| Case | Grid | dt | Source |
|---|---|---|---|
| `static` | 25^3, R/dx = 5 | 2.3e-3 | Spurious currents, thesis 4.3.1 (full length 360 steps) |
| `lamb` | 40^3, R/dx = 10 | 1e-3 | Oscillating drop, thesis 4.3.2 (full length 10,000 steps) |
| `rise` | 24x24x48, R/dx = 6 | 4e-6 | Air bubble in water, thesis 4.4 (full length 20,000 steps) |

Pass criterion for short runs: u, c and centroid within 1e-6 relative of the reference. Long runs: rise velocity, shape, volume.

## Results

| Check | Result (2026-12-24, RTX 5080) |
|---|---|
| 100 steps, GPU against CPU, `static`, `lamb`, `rise` | pass: u < 3e-10, c and centroid < 2e-12 (`static`: u is round-off, 5e-13) |
| Developed flow, 60 steps across a window shift | pass: u 2e-11, c 2e-13 |
| `lamb` full length | largest error 0.056 % of R (thesis: 0.06 %) |
| `rise` full length | 0.25 m/s, aspect ratio 1.42, volume +4.6 % (thesis: 0.25, about 1.4, +4 %) |
| FT3D `i200`, 100^3 | uz within 3 % (lmax 10), aspect ratio 0.65 against 0.54, volume +7 %: **differs**, see LOG.md phase 6 |

The table above is for the thesis method (branch `gpu`, or `method=original`). Branch `fixes`:

| Check | Result (2026-12-24, RTX 5080) |
|---|---|
| `tests/test_fixes.jl` | pass: extension exact for a linear field, liquid convection independent of gas velocity, volume, restart, time step, south pole, VTK |
| FT3D `i200` (2 mm) | uz 0.331 (0.331), E 0.514 (0.537) at 0.2 s |
| FT3D `i400` (4 mm) | mean uz 0.269 (0.286), E 0.312 (0.316) at 0.2 s; 15 % volume corrected. **Fails** with lmax >= 20 or 150^3 (unstable) |
| 2 mm, lmax 14 / 20 / 150^3 | mean uz 0.332 / 0.328 / 0.338 (0.331), E 0.508 / 0.528 / 0.481 (0.537): stable. FT3D on 150^3: 0.340 and 0.497, so same grid effect; neither is grid-converged |
| `lamb`, `static`, `rise` full length | 0.057 % of R; 3.4e-11; 0.259 m/s and aspect ratio 1.79 |
