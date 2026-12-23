# Runs

Active runs on top. Machine: tue053134 (Threadripper PRO 7965WX, RTX 5080) unless stated.

## Active

| Started | What | Command (in `Bubbles.jl`) | Output |
|---|---|---|---|
| 2026-12-24 00:33 | 2 mm air bubble, 100^3, comparison with FT3D `i200`, lmax 6 and 10 | `julia -t 2 --project main_gpu.jl n=100 width=10 height=10 zc=0.666667 R=1e-3 sigma=0.073 dt=1e-5 tend=0.2 vtk_every=5000 log_every=20 lmax=<6,10> out=output/i200_l<6,10>` | `output/i200_l6`, `output/i200_l10`, `.log` |

A stopped run continues with the same command (from the last VTK snapshot). `output/` is not in git.

## Finished

| Date | What | Command | Commit | Result |
|---|---|---|---|---|
| 2026-12-23 | Short CPU references (100 steps each) | `julia -t 8 --project tests/make_reference.jl <case> 100` | phase 0 | 0.45, 0.79, 0.61 s/step (static, lamb, rise; three at once, tight tolerance) |
| 2026-12-23 | Time split of the CPU step | `julia -t 24 --project tests/benchmark_cpu.jl 40` and `80 4` | phase 0 | 0.30 and 2.90 s/step; LOG.md |
| 2026-12-24 | Full validation cases on the GPU | `julia -t 4 --project tests/run_long.jl static 360`, `lamb 10000`, `rise 20000` | after 'Production driver' | LOG.md, phase 4; histories in `output/validation` |
| 2026-12-24 | Time step study | `tests/run_long.jl lamb 10000 <2,5,10,20,40> lamb_dt<f>`, `rise 20000 <3,6,10,15,20,30> rise_dt<f>` | same | LOG.md, phase 5 |
| 2026-12-24 | GPU timings | `julia -t 8 --project tests/benchmark.jl` | same | LOG.md, phase 4 |
