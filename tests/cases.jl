# Small validation cases (docs/dev/VALIDATION.md) and a runner for the CPU reference step.
# Usage: include("cases.jl") from any directory.
include(joinpath(@__DIR__, "..", "src", "time_stepping.jl"))
using Logging, DelimitedFiles

BLAS.set_num_threads(min(8, BLAS.get_num_threads()))

const REFDIR = joinpath(@__DIR__, "reference")

"Spurious currents, thesis 4.3.1, R/Δx = 5."
case_static() = (;
    name = "static", n = (25, 25, 25), L = (5.0, 5.0, 5.0), R = 1.0, σ = 0.6, ℓₘ = 2, ncub = 8066,
    centr = [2.5, 2.5, 2.5], coefs = (), dt = 2.3e-3,
    params = (; gravity = (0.0, 0.0, 0.0), densities = (; liquid = 1e-2, gas = 1e-2), viscosities = (; liquid = 1e-1, gas = 1e-1)),
)

"Oscillating drop (Lamb), thesis 4.3.2; `n` cells over L = 4."
case_lamb(; n = 40, dt = 1e-3) = (;
    name = "lamb", n = (n, n, n), L = (4.0, 4.0, 4.0), R = 1.0, σ = 10.0, ℓₘ = 2, ncub = 8066,
    centr = [2.0, 2.0, 2.0], coefs = (7 => 0.025,), dt,
    params = (; gravity = (0.0, 0.0, 0.0), densities = (; liquid = 0.1, gas = 100.0), viscosities = (; liquid = 1e-5, gas = 0.35e-2)),
)

"Rising air bubble in water, thesis 4.4: R/Δx = `res`, box `W` R wide and `H` R high."
function case_rise(; res = 6, W = 4, H = 8, ℓₘ = 6, dt = 4e-6, ncub = 8066, R = 1.25e-3, zc = 5 / 8)
    L = (W * R, W * R, H * R)
    return (;
        name = "rise", n = (W * res, W * res, H * res), L, R, σ = 0.0728, ℓₘ, ncub,
        centr = [L[1] / 2, L[2] / 2, zc * L[3]], coefs = (), dt,
        params = (; gravity = (0.0, 0.0, -9.81), densities = (; liquid = 1e3, gas = 1.25), viscosities = (; liquid = 1e-6, gas = 1.44e-5)),
    )
end

function case_setup(case; backend = NS.KernelAbstractions.CPU())
    free_slip = (NS.SymmetricBC(), NS.SymmetricBC())
    return NS.Setup(;
        x = ntuple(d -> collect(LinRange(0.0, case.L[d], case.n[d] + 1)), 3),
        boundary_conditions = (; u = (free_slip, free_slip, free_slip)), backend)
end

function case_bubble(case)
    (; ncub, ℓₘ, R, σ) = case
    _, ϕ, θ = get_points_spc(ncub)
    c = zeros((ℓₘ + 1)^2)
    c[1] = R * sqrt(4π)
    foreach(((i, v),) -> c[i] = v, case.coefs)
    Precomp_SH = (; ϕ, θ, get_SH_der2(ℓₘ, ϕ, θ)...)
    V = volume(Y2r((; c), Precomp_SH))
    return (; c, centr = copy(case.centr), V, σ, R), Precomp_SH
end

"State and work arrays of the CPU reference step (`rk3step_SH_mat!`). `state` = (; u, c, centr) to continue from."
function cpu_init(case; state = nothing, abstol = 1e-12, reltol = 1e-8)
    setup = case_setup(case)
    Bub, Precomp_SH = case_bubble(case)
    u = NS.vectorfield(setup)
    if state !== nothing
        u .= state.u; Bub.c .= state.c; Bub.centr .= state.centr
    end
    U = (; u, Bub.c, Bub.centr)
    U0 = deepcopy(U); F = deepcopy(U)
    p, fractions, sdf, ψ = ntuple(_ -> NS.scalarfield(setup), 4)
    ρ_eff = similar(u); jumps = similar(u)
    compute_fractions_SH!(fractions, sdf, Bub, Precomp_SH, setup)
    potential_and_var_ρ!(ψ, jumps, ρ_eff, sdf, Bub, Precomp_SH, setup; case.params)
    scr = quiet(() -> poisson_scratch_mat(setup, ρ_eff, copy(case.centr); abstol, reltol))
    return (; case, setup, Bub, Precomp_SH, U, U0, F, p, fractions, sdf, ψ, ρ_eff, jumps, scr)
end

function cpu_step!(s, t)
    (; case, setup, Bub, Precomp_SH, U, U0, F, p, fractions, sdf, ψ, ρ_eff, jumps, scr) = s
    rk3step_SH_mat!(F, U0, U, t, case.dt, fractions, sdf, p, setup, Bub, Precomp_SH; ρ_eff, jumps, ψ, scr, case.params)
end

quiet(f) = redirect_stdout(() -> with_logger(f, NullLogger()), devnull)

"Run `nstep` steps; returns (; hist, state), rows of `hist`: step, t, centroid, coefficients."
function run_case!(step!, s, nstep; t0 = 0.0, callback = (i, t) -> nothing)
    (; U, case) = s
    hist = zeros(nstep + 1, 5 + length(U.c))
    record(i, t) = hist[i + 1, :] .= vcat(i, t, Array(U.centr), Array(U.c))
    record(0, t0)
    t = t0
    for i in 1:nstep
        quiet(() -> step!(s, t))
        t += case.dt
        record(i, t)
        callback(i, t)
    end
    return (; hist, state = (; u = Array(U.u), c = Array(U.c), centr = Array(U.centr)))
end

"State files: raw little-endian Float64 (u, c, centr) next to a text history."
function save_state(path, state)
    open(path, "w") do io
        write(io, Int64.(collect(size(state.u))), Int64(length(state.c)), state.u, state.c, state.centr)
    end
end
function load_state(path)
    open(path) do io
        n = Tuple(read!(io, zeros(Int64, 4))); m = read(io, Int64)
        (; u = read!(io, zeros(n)), c = read!(io, zeros(m)), centr = read!(io, zeros(3)))
    end
end

"Largest velocity, coefficient and centroid differences, relative to velocity maximum and radius."
function compare_states(a, b, R)
    umax = maximum(abs, b.u[2:end-1, 2:end-1, 2:end-1, :])
    du = maximum(abs, (a.u.-b.u)[2:end-1, 2:end-1, 2:end-1, :])
    return (; u = du / umax, c = maximum(abs, a.c .- b.c) / R, centr = maximum(abs, a.centr .- b.centr) / R, umax)
end

# Multigrid step on any backend (rk3step_SH_gpu!) ##########################################
include(joinpath(@__DIR__, "..", "src", "multigrid.jl"))
include(joinpath(@__DIR__, "..", "src", "SH_point.jl"))
include(joinpath(@__DIR__, "..", "src", "spline_gpu.jl"))
include(joinpath(@__DIR__, "..", "src", "liquid_extension.jl"))
include(joinpath(@__DIR__, "..", "src", "time_step_limits.jl"))
include(joinpath(@__DIR__, "..", "src", "rk3_gpu.jl"))

function gpu_init(case; backend = CUDABackend(), state = nothing, kwargs...)
    setup = case_setup(case; backend)
    Bub, Precomp_SH = case_bubble(case)
    u = NS.vectorfield(setup)
    if state !== nothing
        copyto!(u, state.u); Bub.c .= state.c; Bub.centr .= state.centr
    end
    U = (; u, Bub.c, Bub.centr)
    U0 = (; u = copy(u), c = copy(Bub.c), centr = copy(Bub.centr)); F = deepcopy(U0)
    p, sdf = NS.scalarfield(setup), NS.scalarfield(setup)
    ρ_eff = similar(u); jumps = similar(u)
    scr = gpu_scratch(setup, Bub, Precomp_SH, copy(case.centr); kwargs...)
    return (; case, setup, Bub, Precomp_SH, U, U0, F, p, sdf, ρ_eff, jumps, scr)
end

function gpu_step!(s, t)
    (; case, setup, Bub, Precomp_SH, U, U0, F, p, sdf, ρ_eff, jumps, scr) = s
    rk3step_SH_gpu!(F, U0, U, t, case.dt, sdf, p, setup, Bub, Precomp_SH; ρ_eff, jumps, scr, case.params)
end
