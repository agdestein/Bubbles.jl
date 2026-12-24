# Rising bubble on a GPU. Settings are command-line arguments `name=value`, for example
#   julia -t 4 --project main_gpu.jl n=96 lmax=6 R=1.25e-3 dt=3e-6 tend=0.2 out=output/rise_96
# Running the same command again continues from the last snapshot in `out`.
import IncompressibleNavierStokes as N
include("src/time_stepping.jl")
include("src/multigrid.jl"); include("src/SH_point.jl"); include("src/spline_gpu.jl")
include("src/liquid_extension.jl"); include("src/time_step_limits.jl"); include("src/rk3_gpu.jl"); include("src/restart.jl")

# The bubble update uses small matrix products: more BLAS threads than Julia threads only waste cores.
BLAS.set_num_threads(Threads.nthreads())

defaults = Dict(
    "n" => "96",          # cells across the box (any number; even numbers coarsen best)
    "width" => "10",      # box width and height in bubble radii
    "height" => "10",
    "zc" => "0.6667",     # bubble position as a fraction of the height; the window keeps it there
    "R" => "1.25e-3", "sigma" => "0.0728", "lmax" => "6", "ncub" => "8066",
    "rho_l" => "1000", "nu_l" => "1e-6", "rho_g" => "1.25", "nu_g" => "1.44e-5", "g" => "9.81",
    "dt" => "auto", "tend" => "0.2",   # auto: half the limits of thesis 4.2.7, at most dtmax
    "dtmax" => "1e-5", "umax" => "0.5",   # accuracy limit (as FT3D); velocity scale for the limits
    "method" => "improved",   # docs/dev/METHOD.md; "original": the method of the thesis
    "vtk_every" => "2000", "log_every" => "10", "walltime" => "Inf",   # wall time in seconds
    "out" => "output/rise", "device" => "gpu", "precision" => "Float32",   # precision of the preconditioner
)
args = merge(defaults, Dict(map(a -> Pair(split(a, "="; limit = 2)...), ARGS)))
unknown = setdiff(keys(args), keys(defaults)); isempty(unknown) || error("unknown settings: $unknown")
num(k) = parse(Float64, args[k]); int(k) = parse(Int, args[k])

R, n = num("R"), int("n")
Δ = num("width") * R / n
nz = round(Int, num("height") * R / Δ)
L = (n * Δ, n * Δ, nz * Δ)
params = (; gravity = (0.0, 0.0, -num("g")), densities = (; liquid = num("rho_l"), gas = num("rho_g")),
    viscosities = (; liquid = num("nu_l"), gas = num("nu_g")))
limits = time_step_limits(params, Δ, num("sigma"); umax = num("umax"))
dt = args["dt"] == "auto" ? production_time_step(limits; dtmax = num("dtmax")) : num("dt")
args["dt"] = string(dt)
params = (; params..., dt, nstep = round(Int, num("tend") / dt))
args["method"] in ("improved", "original") || error("method must be improved or original")

free_slip = (N.SymmetricBC(), N.SymmetricBC())
backend = args["device"] == "gpu" ? CUDABackend() : N.KernelAbstractions.CPU()
setup = N.Setup(; x = (LinRange(0.0, L[1], n + 1), LinRange(0.0, L[2], n + 1), LinRange(0.0, L[3], nz + 1)),
    boundary_conditions = (; u = (free_slip, free_slip, free_slip)), backend)
Bub, Precomp_SH = bubble_setup(int("ncub"), int("lmax"), R, num("sigma"), L[1])
Bub.centr .= (L[1] / 2, L[2] / 2, num("zc") * L[3])
centroid0 = copy(Bub.centr)
u = zeros(n + 2, n + 2, nz + 2, 3)

outdir = args["out"]
restart = isfile(joinpath(outdir, "bubble_history.txt"))
state = restart ? restart_from!(u, Bub, outdir) : (; t = 0.0, itime = 0)
N.apply_bc_u!(u, 0.0, merge(setup, (; backend = N.KernelAbstractions.CPU())))
mkpath(outdir); open(io -> foreach(k -> println(io, k, "=", args[k]), sort(collect(keys(args)))), joinpath(outdir, "settings.txt"), "w")
args["device"] == "gpu" && @info "GPU: $(CUDA.name(CUDA.device()))"
@info "time step limits (thesis 4.34-4.38)" limits...
@info "cells $((n, n, nz)), R/Δx = $(R / Δ), dt = $dt, $(params.nstep) steps, starting at step $(state.itime)"
solveandplot_gpu(u, Bub, setup, Precomp_SH; params, outdir, centroid0, restart, t0 = state.t, itime0 = state.itime,
    vtk_every = int("vtk_every"), log_every = int("log_every"), walltime = num("walltime"), improved = args["method"] == "improved",
    T = args["precision"] == "Float32" ? Float32 : Float64)
