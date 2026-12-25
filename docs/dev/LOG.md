# Log (newest on top)

## Status and next steps (2026-12-24, branch `fixes`)

The rounder shape than FT3D is explained and corrected (METHOD.md, 1). Report for collaborators (methods, graphs): https://claude.ai/artifact/93DFTfUP1vpiAuhbDdVvwr; data and scripts in `docs/report/`.
**Valid range of `fixes`: 2 mm bubbles. Do not use it for 4 mm (METHOD.md, 5).** `gpu` keeps the thesis method.
Open:
- **Decision for Ivo:** remedy for strongly flattened bubbles: filter on the shape (proposed first), pressure that opposes the unresolved normal velocity, implicit viscosity. None is tested.
- 2 mm: FRESH and FT3D agree on 100^3 and 150^3 and change equally with the grid, but neither is grid-converged. A third grid is needed for a convergence estimate.
- FT3D has implicit viscosity, FRESH explicit: next step for fine grids and viscous liquids (F.4).
- A30, L4 and A5000: untested (`hpc/README.md`).
- Compare with experiments in a wide box (Ellingsen and Risso; Duineveld 1995 for 2 mm).

## 2026-12-25: FT3D 2 mm on 150^3: same grid effect as FRESH

Means over 0.14-0.2 s (`docs/report/data/ft3d_i200_n150.csv`), change from 100^3 to 150^3 in brackets:

| Code | uz 100^3 | uz 150^3 | E 100^3 | E 150^3 |
|---|---|---|---|---|
| FT3D | 0.3311 | 0.3396 (+2.6 %) | 0.537 | 0.497 (-7.6 %) |
| FRESH lmax 10 | 0.3310 | 0.3383 (+2.2 %) | 0.516 | 0.481 (-6.8 %) |

- FRESH against FT3D: uz -0.4 % and E -3.1 % on 150^3; 0.0 % and -4.0 % on 100^3. The agreement holds on both grids.
- Neither code is grid-converged on 150^3. The remaining difference in E (3-4 %) hardly depends on the grid; cause not known.
- FRESH adds 4.5 % volume on 150^3 (0.5 % on 100^3); cause not known.

## 2026-12-24, branch `fixes`: more harmonics and finer grid

Means over 0.14-0.2 s (`docs/report/reduce.py`):

| Run | uz | E | volume added |
|---|---|---|---|
| 2 mm FT3D 100^3 | 0.3311 | 0.537 | |
| 2 mm 100^3 lmax 10 / 14 / 20 | 0.3310 / 0.3323 / 0.3275 | 0.516 / 0.508 / 0.528 | 0.5 / 0.3 / -2.4 % |
| 2 mm 150^3 lmax 10 | 0.3383 | 0.481 | 4.5 % |
| 4 mm FT3D 100^3 | 0.2861 | 0.328 | |
| 4 mm 100^3 lmax 10 / 14 | 0.2687 / 0.2690 | 0.335 / 0.313 | 15.5 / 12.2 % |
| 4 mm 100^3 lmax 20 / 28; 150^3 lmax 10 | unstable at 0.067 / 0.034; 0.071 s | | |
| 4 mm thesis method 100^3 lmax 10 | 0.2768 | 0.575 | sideways up to 0.09 m/s |

- Thesis method, 4 mm, lmax 20 (100^3) and 150^3: stable to 0.08 s (end of the run), but E 0.390 and 0.526 (FT3D 0.344).
- Rejected as remedy: more harmonics, dt / 2, constant extrapolation (convection and wet faces, separately and together; lmax 28). Rejected as cause of the volume loss: (F.3).
- Volume loss, 4 mm: the spline velocity is not divergence-free (-50 to -60 %/s) and the projection on the harmonics adds -25 to -55 %/s. That equals about 0.7 mm/s of surface velocity, so it is not the likely cause of the low rise velocity.
- Liquid velocity through the surface that the harmonics cannot follow (rms / rise velocity): 2 mm 0.02-0.08, 4 mm 0.20-0.37 (peaks up to 2.9).
- FT3D 4 mm on 150^3: within about 1 % of 100^3 up to 0.03 s (stopped at 0.035 s).

## 2026-12-24, branch `fixes`: why the bubble was too round

One change at a time, 2 mm bubble, box 8R, R/dx = 10, against FT3D (E = 0.678 at 0.03 s, 0.621 at 0.04 s):

| Change | E 0.03 s | E 0.04 s | Conclusion |
|---|---|---|---|
| none | 0.717 | 0.678 | |
| volume rescaling | 0.718 | 0.679 | volume gain is not the cause |
| RT0 interpolation (volume within 0.2 %) | 0.718 | 0.684 | interpolation is not the cause |
| dt / 2 | 0.716 | 0.675 | nor the time step |
| gas viscosity / 10 | 0.699 | 0.649 | the liquid feels the gas far too much |
| R/dx = 16 | 0.698 | | discretization error, first order |
| convection with extended liquid velocity | 0.721 | 0.667 | not enough, can be unstable |
| new liquid faces get the liquid velocity | 0.587 | 0.554 | too much |
| **both** | **0.686** | **0.627** | independent of gas viscosity |

My earlier suspicion (LOG phase 6: the spline) was wrong for the shape; the spline only explains the volume gain.

Full runs (`main_gpu.jl`, 100^3, lmax 10, dt 1e-5), uz [m/s] and E, FT3D / here:

| t [s] | 2 mm uz | 2 mm E | 4 mm uz | 4 mm E |
|---|---|---|---|---|
| 0.02 | 0.237 / 0.236 | 0.772 / 0.775 | 0.198 / 0.201 | 0.602 / 0.607 |
| 0.04 | 0.300 / 0.298 | 0.621 / 0.624 | 0.245 / 0.243 | 0.417 / 0.408 |
| 0.08 | 0.327 / 0.326 | 0.548 / 0.531 | 0.277 / 0.268 | 0.344 / 0.308 |
| 0.12 | 0.331 / 0.330 | 0.539 / 0.516 | 0.281 / 0.277 | 0.321 / 0.355 |
| 0.20 | 0.331 / 0.331 | 0.537 / 0.514 | 0.288 / 0.262 | 0.316 / 0.312 |
| mean 0.14-0.2 | 0.331 / 0.331 | | 0.286 / 0.269 | |

- The 4 mm case was not used to develop the change. Sideways velocity: at most about 0.003 (2 mm) and 0.005 m/s (4 mm) at the times compared; was up to 0.05.
- Grid: R/dx = 16 gives E = 0.672 and 0.605 at 0.03 and 0.04 s, against 0.684 and 0.624 at R/dx = 10 (box 8R and 10R).
- Thesis cases: static mu u/sigma 3.4e-11 (was 2.2e-11); Lamb error 0.057 % of R (0.056 %); rising bubble 0.259 m/s and aspect ratio 1.79 (0.25 and 1.42; experiment about 0.3 and 2.05).
- Cost: 25.1 against 24.1 ms/step (96^3).
- Time step: 1e-5 s at R/dx = 20 for the 2 mm bubble is unstable although the thesis limits allow it; explained by viscosity on cut faces (METHOD.md, 3). The step I suggested in phase 5 lacked this limit.
- FT3D's 0.1 Pa s cases (`v200`-`v600`) were not run: dt would be 6e-7 s.

## 2026-12-24, phase 6: 2 mm air bubble at 100^3 against FT3D (`i200`, serial reference)

R = 1 mm, R/dx = 10, box 10R, dt = 1e-5 s, 0.2 s. E = height / width (FT3D: from maximum dimensions; here from the zonal harmonics).

| t [s] | uz FT3D | uz lmax 10 | uz lmax 6 | E FT3D | E lmax 10 | E lmax 6 |
|---|---|---|---|---|---|---|
| 0.01 | 0.155 | 0.158 | 0.157 | 0.906 | 0.905 | 0.906 |
| 0.02 | 0.237 | 0.242 | 0.243 | 0.772 | 0.779 | 0.780 |
| 0.04 | 0.300 | 0.306 | 0.302 | 0.621 | 0.675 | 0.687 |
| 0.08 | 0.327 | 0.323 | 0.300 | 0.548 | 0.653 | 0.717 |
| 0.12 | 0.331 | 0.321 | 0.253 | 0.539 | 0.648 | 0.757 |
| 0.20 | 0.331 | 0.321 | 0.285 | 0.537 | 0.651 | 0.714 |

- Same start (until 0.03 s within 3 % in uz); then FRESH stays rounder, drifts sideways (up to 0.05 m/s; FT3D < 0.001) and gains volume: +7 % at 0.2 s.
- lmax 6 is not enough: the velocity drops to 0.11 m/s at 0.15 s. lmax 10 is much closer. Higher lmax not tried.
- Not the port: GPU and CPU agree to 2e-11 over 60 steps from a developed state across a window shift (`tests/test_developed.jl`).
- Not the time step: dt = 2.5e-6 gives at 0.06 s uz 0.322 (against 0.319), c20/c00 -0.127 (-0.123), volume +2.01 % (+2.03 %).
- Candidates, not tested: velocity interpolation (spline is not divergence-free; `:rt0` exists on the CPU), grid, lmax, neglected viscous part of the pressure jump (thesis 4.19), non-conservative convection. FT3D itself restores the volume, FRESH does not.
- Speed: 32 ms/step in developed flow (~10 iterations per solve), i.e. 0.2 s in about 11 minutes. Two runs at once on the GPU: 60 ms/step each.
- Each process needs only 2 CPU cores; many BLAS threads slow down runs side by side.

## 2026-12-24, phase 5: how large can the time step be?

Small rising bubble (24x24x48, thesis 4.4, dt = 4e-6, 0.08 s) and Lamb drop (40^3, dt = 1e-3, 10 time units), GPU, larger dt (`tests/run_long.jl <case> <steps> <factor>`):

| Factor on dt | Rising bubble | Lamb drop |
|---|---|---|
| 1 | peak 0.2558 m/s, mean 0.2520 m/s (0.03-0.08 s) | error 0.0559 % of R |
| 2, 3 | 3x: same | 2x: same |
| 5, 6 | 6x: same (mean 0.2524) | 5x: same (0.0559 %) |
| 10 | same (0.2517) | **unstable** |
| 15, 20, 30 | same (0.2520, 0.2531, 0.2513) | 20x, 40x unstable |

- Up to 0.03 s all rise velocities agree within 0.0005 m/s. Later, small shape oscillations drift apart (up to 0.0036 m/s, no trend with dt). One run per step size, so this scatter is not quantified further.
- The thesis limit (4.37, density of the lighter phase only) is far too strict for the rising bubble: 30x the thesis step = 1.2e-4 s is just below sqrt((rho_l + rho_g) dx^3 / 2 pi sigma) = 1.4e-4 s.
- That formula is **not** the only limit: for the Lamb drop it gives 0.04, but 0.01 fails. Probably the explicit viscous term on faces between a viscous and a light phase (mu of one phase over rho of the other), which scales with dx^2. Not proven.
- Finer grids are not tested at the limit. Suggested for a rising bubble in water: dt = 0.25 sqrt((rho_l + rho_g) dx^3 / (2 pi sigma)), i.e. 1.2e-5 s at dx = 1e-4 m, 1.6e-5 s at R/dx = 10 for R = 1.25 mm. **Ivo decides.**

## 2026-12-24, phase 4: full step on the GPU

`rk3step_SH_gpu!` = `rk3step_SH_mat!` with the flow fields on the device. After 100 steps, pressure tolerance 1e-12, against the CPU reference: velocity within 2.5e-10 relative, coefficients and centroid within 2e-12 R (`tests/test_step.jl`). With the production tolerance (1e-8): 1.1e-7 and 1e-11.

Time per step, rising bubble in a box of 8R, RTX 5080, 8 Julia threads:

| Grid | CPU (24 threads) [ms] | GPU [ms] | Speed-up |
|---|---|---|---|
| 40^3 | 304 | 13.8 | 22 |
| 80^3 | 2904 | 19.3 | 150 |
| 96^3 | - | 20.7 | |
| 128^3 | - | 37.6 | |
| 192^3 | - | 117 (2.6 GB) | |

Measured in the first steps after rest, where the pressure needs 3-4 iterations; a developed flow needs up to ~11 (thesis case: 17.5 ms/step over 20,000 steps on 24x24x48). The CPU timing is also from the first steps.

What mattered:
- Loops over linear indices (`AK.foreachindex` + `CartesianIndices(f)[i]`) are slow on the GPU: projection 7 ms against 0.15 ms per stage as a cell-wise kernel (96^3).
- One kernel with a rare expensive branch is slow everywhere: the bisection on cut faces now runs only in a box around the bubble.
- The bubble update on the CPU (1.8 ms) runs at the same time as the pressure solve. On small grids it is what remains.

Full-length runs, production tolerance, against the thesis (`tests/run_long.jl`):

| Case | Here | Thesis | Wall time |
|---|---|---|---|
| Static bubble, R/dx = 5 | mu u/sigma = 2.2e-11 | read from fig. 4.3 only | 21 s |
| Lamb drop | largest error 0.056 % of R | "0.06 %" | 2 min |
| Rising bubble | plateau 0.25 m/s, aspect ratio 1.42, volume +4.6 % | 0.25 m/s, about 1.4, +4 % | 6 min |

**Lamb error:** 0.056 % is relative to R; relative to the initial amplitude it is 2.2 %. The thesis compares its 0.06 % with the 3 % amplitude error of Dijkhuizen: check that both use the same measure.

## 2026-12-24, phase 3: kernels

All kernels equal the CPU functions to round-off (< 2e-14; `tests/test_kernels.jl`).

Found in the existing code, **not changed** (the CPU code is the reference):
- *Curvature at the south pole* (`surface_curvature`, single point): the limit is only taken for phi = 0; at phi = pi exactly the curvature is 1-18 % off (`tests/test_SH_point.jl`). It concerns one face, and only while the vertical axis through the centroid runs exactly through cell centres (centred bubble, odd number of cells such as 75^3). `SH_point.jl` has no special points.
- *Cell-centred velocity in the VTK files* (`write_vtk_snapshot!`): averages u[i] and u[i+1], but u[i] sits on the right face of cell i, so u[i-1] and u[i] are needed. The centred output is shifted by one cell; staggered output and restart are not affected.
- *Logged centroid velocity* contains the window shift as a spike (corrected in `solveandplot_gpu`).

## 2026-12-24, phase 2: pressure solver

`src/multigrid.jl`: CG + geometric multigrid V(2,2), matrix-free. 6-9 iterations to 1e-8, 9-14 to 1e-12, equal on CPU and GPU; Float32 in the preconditioner costs no iterations. Checked against the assembled matrix, including an odd grid and an oblate bubble with lmax = 14 (`tests/test_multigrid.jl`). At 96^3: 4.4 ms from a zero guess, against ~1 s for the CPU solver.
Only walls and symmetry planes are implemented (no periodic or outlet boundaries).

## 2026-12-24, NS.jl v5

Bubbles.jl now uses NS.jl 5.0.0; results equal v4 to round-off. `IterativeSolvers` became a direct dependency and `sparseadapt` (a no-op on the CPU) was removed.

## 2026-12-23, phase 0: baseline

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
