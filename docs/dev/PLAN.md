# FRESH on the GPU: work plan

FRESH = FRont tracking by Expansion in Spherical Harmonics (code: `Bubbles.jl`).

## Context

Bubbles.jl gives good results, but a rising-bubble run at about 100³ cells takes weeks. The time step is explicit and small (3e-6 s), so a run needs 20,000 to 300,000 steps of 3 stages, each with a pressure solve. Goal: the same numerical method on one RTX 5080, with a 100³ run in hours, and with Bubbles.jl and IncompressibleNavierStokes.jl (NS.jl) changed as little as possible.

**Decided**
- Viscosity: port the code as it is in the repository (thesis eq. 4.29-4.30: sharp at cell centres, harmonic mean at corners).
- No output from Maurik is available: all references are generated here, from short CPU runs and thesis figures.

- Hardware: develop on the RTX 5080; production runs go to HPC nodes with A30, L4 and RTX A5000 GPUs. The code must run on all of them.
- Priority: the flow solver. Success is measured by comparing the current code with each new version, on results and on time per step.
- **Status:** approved by Ivo on 2026-12-23; progress in `LOG.md`.

**Portability rules that follow**
- KernelAbstractions/CUDA.jl only; nothing specific to one card, no hard-coded memory size or tuning. The card is whatever the job gets.
- Precision of the preconditioner (Float32 or Float64) is a setting, with the solution itself always in Float64. The A30 has fast Float64; the other three do not, so the best setting may differ per card.
- Memory: 16 GB on the 5080 is the smallest (the others have 24 GB), so what fits here fits there.
- The L4 has roughly a third of the 5080's memory bandwidth, so I expect it to be the slowest; A30 and A5000 should be closer to the 5080. `tests/benchmark.jl` runs on each card to replace this expectation with numbers.
- Phase 4 adds a Slurm example job and install notes for the cluster. You run it there, or give me access.

**My calls, correct them if wrong**
- Start from `origin/validation` (486bf5b, 21 Dec 2026), not the checked-out `main`. Only `validation` has gravity switched on, window shifting, the AMG rebuild rule and the faster distance function.
- One bubble, uniform grid, Float64. The Julia package keeps the name `Bubbles`, so diffs with Maurik's and Syver's repository stay readable.
- Work on a local branch `gpu` in `Bubbles.jl`. Nothing is pushed without your OK.

## What I found

From reading the code; nothing is timed yet, because Julia is not installed here.

| Part of a stage | Now | Consequence |
|---|---|---|
| Pressure solve (`src/matrix_based.jl`) | Sparse matrix rebuilt every stage; CG with algebraic multigrid (AMG); starts from zero; AMG rebuilt after >20 iterations or a window shift | These Julia libraries run **serially**. Probably most of the run time |
| Distance function (`compute_fractions_SH!`) | 9 harmonic evaluations per cell near the interface | 8 of the 9 only serve the phase fraction, which is **used only for output** |
| Interface faces (`potential_and_var_ρ!`) | 30 bisections + curvature per cut face, with allocations | Few faces (~1000), but cannot run on a GPU as written |
| Velocity to surface (`map_velocity_cubic`) | Spline built over the whole domain, on the CPU | Would force a full copy from the GPU every stage |
| Convection, diffusion, projection | `AK.foreachindex` kernels on NS.jl functions | Close to GPU-ready |
| Bubble update (`Y2r`, `time_step`) | Small dense products on 8066 points | Cheap: **can stay on the CPU unchanged** |

Other points:
- **NS.jl versions differ.** Bubbles.jl requires v4; the reference folder holds v5.0.1. v5 removed two things Bubbles.jl uses (`NS.IterativeSolvers`, `NS.sparseadapt`).
- **The time step limit may be too strict.** The thesis uses the capillary limit with the gas density only, and notes that its exact form is debatable. With the sum of both densities it is about 28x larger. By my estimate, viscosity at mixed faces then limits first, at roughly 4e-5 s for 75³: about 10x the present step. Unproven, so it gets its own test (phase 5).

### Pressure solver: tested before planning

CG iterations to 1e-8 on ghost-fluid bubble matrices (48³-96³, density ratio 800-1000, spherical and deformed), in a throwaway Python test:

| Preconditioner | Iterations |
|---|---|
| Jacobi | 215-632 |
| Fast cosine transform (as in NS.jl) | 121-225 |
| **Geometric multigrid, V(2,2), damped coarse grid** | **8-11, hardly grid dependent** |
| Same, started from the previous pressure | 6-9 |

## Approach

**Chosen: hybrid port.** Flow fields live on the GPU. The bubble update stays in `SH.jl` on the CPU. Per stage only the coefficients and centroid go up (a few kB) and 8066 x 3 surface velocities come down (~0.2 MB). The pressure solver becomes matrix-free CG with geometric multigrid: the same equations and tolerance, a different route to the solution.

Not chosen:
- *Existing AMG on the GPU (AMGX)*: least new code, but the matrix and AMG setup are repeated as the bubble moves, and it adds an external library. This is the fallback.
- *Constant-coefficient pressure splitting with FFT*: fastest per step, but changes the method and its accuracy.
- *Implicit surface tension and viscosity*: a research topic of its own; reconsider after phase 5.

**Code layout**
- NS.jl: no changes, no fork.
- `src/time_stepping.jl`: same function names and order; kernels made GPU-safe in place (no allocation, no `maximum` or `@assert` inside kernels). `getparams()` stays the default, but parameters can be passed in, so tests need no source edits.
- New: `src/SH_point.jl` (allocation-free harmonics and curvature at one point), `src/spline_gpu.jl`, `src/multigrid.jl`, `src/rk3_gpu.jl` (`rk3step_SH_gpu!`, a mirror of `rk3step_SH_mat!`).
- The CPU path `rk3step_SH_mat!` stays intact as the reference.

## Phases

Each phase ends with a short report and your go-ahead.

**0. Baseline**
- Install Julia (juliaup), create the `gpu` branch, instantiate with NS.jl v4, and commit a Manifest on that branch.
- Run the three cases below on the CPU and save small reference files. Time each part of a step at 40³ and 80³ (20 steps).
- Move to NS.jl v5: add `IterativeSolvers` as a direct dependency and replace `sparseadapt`. Results must match v4 to round-off; otherwise stay on v4.
- *Gate:* measured time split. If the pressure solve is not dominant, I reorder the phases.

**1. Cheap gains on the CPU**
- Compute phase fractions only when writing output. Start CG from the previous pressure.
- First time step test on the Lamb drop at 40³: 2, 5, 10 and 20x the present step.

**2. Pressure solver** (largest risk, so first)
- `multigrid.jl`: red-black smoothing, coarse face coefficients summed from fine ones, any grid size (75 is odd). KernelAbstractions, so it runs on CPU and GPU.
- *Gate:* same pressure gradient as AMG-CG at tight tolerance; at most ~15 iterations at 40³-128³. If it fails: AMGX.

**3. Remaining kernels**
- Point harmonics and curvature, checked against `get_SH_der2`, including both poles. The present single-point code treats only the north pole specially; I will check whether the south pole gives wrong curvature, and report before changing anything.
- Distance function, face densities and jumps, convection-diffusion, gravity, window shift (with a scratch array, as Maurik's comment asks), cubic spline (batched line solves; `:rt0` also kept).
- *Gate:* every kernel equal on CPU and GPU to round-off, or to a stated tolerance.

**4. Full GPU step**
- Assemble `rk3step_SH_gpu!`, keep VTK, log and restart formats, then profile and remove remaining copies.
- *Gate:* all three cases pass; time per step at 80³, 100³ and 128³.
- My estimate is ~0.1 s per step at 100³, so 0.2 s of physical time at 3e-6 s takes about 2 hours. To be replaced by measurement.

**5. Time step study** (your decision, no code change)
- Rising bubble on the small grid at 1, 3, 10 and 20x the present step. Compare rise velocity, shape and volume. I recommend a limit; you choose.

**6. Acceptance**
- One rising bubble at 80³ against the thesis, and one 2 mm bubble at 100³ against the existing FT3D reference `ft3d-dev/validation/reference/i200` (rise velocity, aspect ratio; no new FT3D run). Only if phase 4 shows it fits in a night.

## Test cases

| Case | Grid | Checks | Use |
|---|---|---|---|
| Static bubble (thesis 4.3.1) | 25³, 360 steps | Spurious velocity, no shape modes | Every change |
| Lamb drop (4.3.2) | 40³; 100 steps, full 10,000 on GPU only | Period, damping; thesis error 0.06% | Short: every change. Full: end of phase |
| Rising bubble (4.4), R/Δx = 6 | 24x24x48; 100 steps from rest and 100 from a developed state across a window shift | Gravity, density ratio 800, window shift | Short: every change. Full 20,000: on GPU, end of phases 4 and 5 |

The developed state comes from the CPU code on this small grid, run in the background during phases 1-3. No CPU run above 80³, and those last 20 steps at most.

**Pass criteria**
- Short runs, GPU against CPU, both with the pressure tolerance tightened to 1e-12: velocity, coefficients and centroid within 1e-6 relative.
- Long runs: compared on rise velocity, shape and volume, not cell by cell.
- Failures are reported as they are; tolerances are not loosened to pass.

**How to run:** `julia --project tests/runtests.jl` (kernel tests and short cases, CPU and GPU, target a few minutes) and `julia --project tests/benchmark.jl` (time per part of a step).

## Risks

- **Multigrid worse on real runs** than in my test (strongly deformed bubble, `ℓmax` 14-20): tested early in phase 2, AMGX as fallback.
- **Float64 on a GeForce card** is slow for pure arithmetic. The flow kernels should be limited by memory speed instead; phase 2 measures this. Option: Float32 inside the preconditioner only, which leaves the converged answer unchanged.
- **Existing physics limits stay**: 4% volume gain and a rise velocity below experiment in the thesis. The port reproduces these; faster runs make the grid study possible that the thesis recommends.

## Documentation

Nothing is missing to start. Useful later: Maurik's `Manifest.toml` or a run log with time per step (for an honest speed-up figure), and the settings behind thesis figure 4.5 if they differ from section 4.4.
