# Runs

Active runs on top. Machine: tue053134 (Threadripper PRO 7965WX, RTX 5080) unless stated.

## Active

| Date | What | Where | Remark |
|---|---|---|---|
| 2026-12-24 | FT3D, 2 mm on 150^3, 20 ranks (cores 0-19), about 4 s/step, dt 1e-5, 20000 steps | `output/ft3d/i200_n150`: `OMP_NUM_THREADS=1 mpirun -np 20 --bind-to core ../GLS3D-03779a0 --infile case.json` | Passed 0.05 s at 20:59 (LOG.md); continues to 0.2 s for the final shape, ready about midday 25 Dec (estimate). Stop: SIGTERM to mpirun; continue: add `--restart case/ft3/<newest F*.vtkhdf>`. Then `docs/report/reduce_ft3d.py` |

A stopped run of `main_gpu.jl` continues with the same command (from the last VTK snapshot). `output/` is not in git.

## Finished

| Date | What | Command | Commit | Result |
|---|---|---|---|---|
| 2026-12-23 | Short CPU references (100 steps each) | `julia -t 8 --project tests/make_reference.jl <case> 100` | phase 0 | 0.45, 0.79, 0.61 s/step (static, lamb, rise; three at once, tight tolerance) |
| 2026-12-23 | Time split of the CPU step | `julia -t 24 --project tests/benchmark_cpu.jl 40` and `80 4` | phase 0 | 0.30 and 2.90 s/step; LOG.md |
| 2026-12-24 | Full validation cases on the GPU | `julia -t 4 --project tests/run_long.jl static 360`, `lamb 10000`, `rise 20000` | after 'Production driver' | LOG.md, phase 4; histories in `output/validation` |
| 2026-12-24 | Time step study | `tests/run_long.jl lamb 10000 <2,5,10,20,40> lamb_dt<f>`, `rise 20000 <3,6,10,15,20,30> rise_dt<f>` | same | LOG.md, phase 5 |
| 2026-12-24 | GPU timings | `julia -t 8 --project tests/benchmark.jl` | same | LOG.md, phase 4 |
| 2026-12-24 | 2 mm bubble, 100^3, lmax 6 and 10, 0.2 s | `julia -t 2 --project main_gpu.jl n=100 width=10 height=10 zc=0.666667 R=1e-3 sigma=0.073 dt=1e-5 tend=0.2 vtk_every=5000 log_every=20 lmax=<l> out=output/i200_l<l>` | 60a08d7 | LOG.md, phase 6; `output/i200_l6`, `output/i200_l10` |
| 2026-12-24 | Same, lmax 10, dt = 2.5e-6, 0.06 s | same with `dt=2.5e-6 tend=0.06 log_every=80 vtk_every=100000` | 60a08d7 | `output/i200_l10_dt25` |
| 2026-12-24 | `fixes`: 2 mm and 4 mm bubble, 100^3, 0.2 s | `julia -t 2 --project main_gpu.jl width=10 height=10 zc=0.666667 sigma=0.073 n=100 lmax=10 vtk_every=5000 log_every=20 tend=0.2 R=<1e-3,2e-3> out=output/<i200,i400>_fixed` | dbb80bc | LOG.md |
| 2026-12-24 | `fixes`: 2 mm, R/dx = 16, 0.04 s | `main_gpu.jl n=128 width=8 height=8 zc=0.6 R=1e-3 sigma=0.073 lmax=10 tend=0.04 log_every=20 out=output/i200_fixed_r16` | dbb80bc | LOG.md |
| 2026-12-24 | `fixes`: thesis cases | `tests/run_long.jl lamb 10000 1 lamb_fixed`, `static 360 1 static_fixed`, `rise 20000 2.5 rise_fixed` | dbb80bc | LOG.md |
| 2026-12-24 | `fixes`: 2 mm and 4 mm with more harmonics or 150^3 | as the row 'fixes: 2 mm and 4 mm', with `lmax=<14,20,28>` or `n=150`; `out=output/<i200,i400>_n<n>_l<lmax>` | 34632e7 | LOG.md; three 4 mm runs unstable |
| 2026-12-24 | Thesis method, 4 mm: 100^3 lmax 10 (0.2 s) and 20, 150^3 lmax 10 (0.08 s) | same with `method=original`; `output/i400_thesis`, `_l20`, `_n150` | 34632e7 | LOG.md |
| 2026-12-24 | FT3D, 4 mm on 150^3, to 0.035 s | `output/ft3d/i400_n150` | FT3D 03779a0 | LOG.md; stopped on purpose |
