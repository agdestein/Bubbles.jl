# FRESH: start here

FRESH = FRont tracking by Expansion in Spherical Harmonics (Julia code: `Bubbles.jl`; the package keeps that name).
The flow solver runs on GPUs; this branch (`fixes`) also corrects the method.

1. `docs/dev/LOG.md`: where we are, what was learned, results. Newest entry on top: **read this first**.
2. `docs/dev/PLAN.md`: the approved plan (phases, gates, pass criteria).
3. `docs/dev/RUNS.md`: runs that are active now or finished, with folder, command and commit.
4. `docs/dev/METHOD.md`: what differs from the thesis method, in the style of the thesis.
5. `docs/dev/VALIDATION.md`: validation cases, references and results.

## Branches

| Branch | What it holds | Use it for |
|---|---|---|
| `main`, `origin/validation` | Code of Maurik and Syver (CPU); `validation` (486bf5b) is the version behind the thesis | Origin, not changed |
| `gpu` | **Same numerical method**, about 150x faster (80^3): GPU step, multigrid pressure solver, restart, tests against the CPU code | Reproducing thesis results |
| `fixes` (from `gpu`) | **Changed method**: liquid velocity across the interface, volume rescaling, time step from the thesis limits; errors in curvature, VTK and log corrected. Described in `docs/dev/METHOD.md` | **Further work; production for about 2 mm only** (4 mm is unstable: METHOD.md, 5) |

On `fixes`, `method=original` still gives the thesis method. `gpu` and `fixes` are also on `origin` (since 2026-12-25).

## Map

| Path | What |
|---|---|
| `src/SH.jl` | Spherical harmonics, bubble geometry and bubble update (CPU, unchanged) |
| `src/time_stepping.jl` | Distance function, densities and jumps, convection-diffusion, drivers |
| `src/matrix_based.jl` | CPU reference step `rk3step_SH_mat!` (AMG + CG). **Keep intact: it is the reference** |
| `src/multigrid.jl` | New pressure solver: matrix-free CG + geometric multigrid, CPU and GPU |
| `src/SH_point.jl`, `src/spline_gpu.jl` | Harmonics, curvature and velocity interpolation inside GPU kernels |
| `src/rk3_gpu.jl` | GPU time step `rk3step_SH_gpu!` and production loop `solveandplot_gpu` |
| `src/liquid_extension.jl` | Liquid velocity across the interface (METHOD.md, 1) |
| `src/time_step_limits.jl` | Limits on the time step (METHOD.md, 3) |
| `src/restart.jl` | Restart from the output files |
| `main_gpu.jl` | **Production driver on a GPU** (settings as arguments; same command again = restart) |
| `docs/report/` | Data, scripts and figures of the report for collaborators (https://claude.ai/artifact/93DFTfUP1vpiAuhbDdVvwr) |
| `src/Bubbles.jl`, `main.jl` | Old 2D front tracking, not used by FRESH |
| `main_SH.jl` | Driver of the CPU reference |
| `tests/` | `runtests.jl` (all checks), `cases.jl` (small cases), `run_long.jl` (full-length cases), `test_fixes.jl` (changes of this branch), `benchmark.jl` (GPU), `benchmark_cpu.jl`, `make_reference.jl`, `reference/` |

Outside this repository: `../reference/` (NS.jl v5 source, MSc thesis of Maurik, PhD thesis of Ivo), `../../ft3d-dev` (FT3D, the front-tracking predecessor; `validation/reference` has single-bubble results).

## Commands

    export PATH=$HOME/.juliaup/bin:$PATH
    julia -t 8 --project tests/runtests.jl            # every check after a change (about 2 minutes)
    julia -t 8 --project tests/benchmark.jl 96        # time per part of a step
    julia -t 2 --project main_gpu.jl n=96 out=output/test tend=1e-3

## Rules

- Work on `fixes`; keep `gpu` as the unchanged-method version. Commit after each phase or main edit. **Never push** without asking Ivo.
- NS.jl is a dependency and is not changed. Keep `Bubbles.jl` close to the original: same function names and order.
- Must run on RTX 5080 (here), A30, L4 and RTX A5000 (HPC): KernelAbstractions/CUDA.jl only, nothing tuned to one card.
- Lean tests: small grids, about a minute. No CPU runs above 80^3 for more than ~20 steps.
- Report failures as they are; never loosen a tolerance to pass. Mark estimates as estimates.
- Julia 1.12 (`juliaup override` on `~/src/FRESH`); `export PATH=$HOME/.juliaup/bin:$PATH`. The committed `Manifest.toml` fixes the package versions.
- Before stopping: update `LOG.md` (and `RUNS.md`) and commit.
