# Running on a cluster with GPUs (A30, L4, RTX A5000)

**Not tested yet** on these cards: written on the RTX 5080 workstation.

Once, on a login node (Julia 1.12 from juliaup, or a module):

    git clone <repository> && cd Bubbles.jl && git switch fixes
    julia --project -e 'using Pkg; Pkg.instantiate()'       # versions from Manifest.toml

Then on a GPU node, first the checks and the timing on that card:

    julia --project tests/runtests.jl
    julia -t 4 --project tests/benchmark.jl 96 128

CUDA.jl downloads its own CUDA libraries for the driver it finds. If the login node has no GPU, do the first `using CUDA` on a GPU node with internet access, or set the version with `CUDA.set_runtime_version!`.

Submit: `sbatch hpc/job.sh n=128 lmax=10 out=output/rise_128 ...` (settings of `main_gpu.jl`). The job stops in time, and submitting the same line again continues the run.

- One GPU and 2-4 CPU cores per run; more cores do not help.
- `precision=Float64` (preconditioner) may be as fast on the A30, which has fast double precision. The solution itself is always Float64.
- Memory: 2.6 GB for 192^3.
