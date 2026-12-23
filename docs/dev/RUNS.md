# Runs

Active runs on top. Machine: tue053134 (Threadripper PRO 7965WX, RTX 5080) unless stated.

## Active

None.

## Finished

| Date | What | Command | Commit | Result |
|---|---|---|---|---|
| 2026-12-24 | Short CPU references (100 steps each) | `julia -t 8 --project tests/make_reference.jl <case> 100` | phase 0 | 0.45, 0.79, 0.61 s/step (static, lamb, rise; three at once, tight tolerance) |
| 2026-12-24 | Time split of the CPU step | `julia -t 24 --project tests/benchmark_cpu.jl 40` and `80 4` | phase 0 | 0.30 and 2.90 s/step; LOG.md |
