# FRESH: start here

FRESH = FRont tracking by Expansion in Spherical Harmonics (Julia code: `Bubbles.jl`; the package keeps that name).
Current work: make the flow solver fast on GPUs without changing the numerical method.

1. `docs/dev/LOG.md`: where we are, what was learned, results. Newest entry on top: **read this first**.
2. `docs/dev/PLAN.md`: the approved plan (phases, gates, pass criteria).
3. `docs/dev/RUNS.md`: runs that are active now or finished, with folder, command and commit.
4. `docs/dev/VALIDATION.md`: validation cases, references and results.

## Map

| Path | What |
|---|---|
| `src/SH.jl` | Spherical harmonics, bubble geometry and bubble update (CPU, unchanged) |
| `src/time_stepping.jl` | Distance function, densities and jumps, convection-diffusion, drivers |
| `src/matrix_based.jl` | CPU reference step `rk3step_SH_mat!` (AMG + CG). **Keep intact: it is the reference** |
| `src/multigrid.jl` | New pressure solver: matrix-free CG + geometric multigrid, CPU and GPU |
| `src/Bubbles.jl`, `main.jl` | Old 2D front tracking, not used by FRESH |
| `main_SH.jl` | Production driver |
| `tests/` | `cases.jl` (small cases), `make_reference.jl`, `benchmark_cpu.jl`, `reference/` |

Outside this repository: `../reference/` (NS.jl v5 source, MSc thesis of Maurik, PhD thesis of Ivo), `../../ft3d-dev` (FT3D, the front-tracking predecessor; `validation/reference` has single-bubble results).

## Rules

- Branch `gpu` (from `origin/validation` 486bf5b). Commit after each phase or main edit. **Never push** without asking Ivo.
- NS.jl is a dependency and is not changed. Keep `Bubbles.jl` close to the original: same function names and order.
- Must run on RTX 5080 (here), A30, L4 and RTX A5000 (HPC): KernelAbstractions/CUDA.jl only, nothing tuned to one card.
- Lean tests: small grids, about a minute. No CPU runs above 80^3 for more than ~20 steps.
- Report failures as they are; never loosen a tolerance to pass. Mark estimates as estimates.
- Julia 1.12 (`juliaup override` on `~/src/FRESH`); `export PATH=$HOME/.juliaup/bin:$PATH`. The committed `Manifest.toml` fixes the package versions.
- Before stopping: update `LOG.md` (and `RUNS.md`) and commit.
