# Multigrid pressure solver against the matrix of the CPU reference, on CPU and (if present) GPU.
# julia -t 8 --project tests/test_multigrid.jl
include("cases.jl"); include("../src/multigrid.jl")
using Random, Test

backends = Any[NS.KernelAbstractions.CPU()]
CUDA.functional() && push!(backends, CUDABackend())
deform(case, c) = merge(case, (; coefs = c))
cases = [
    case_static(), case_lamb(), case_rise(),
    # odd grid, off-centre, strongly oblate bubble with higher modes
    merge(deform(case_rise(; res = 5, W = 5, H = 7, ℓₘ = 14), (7 => -1.2e-3, 21 => 2e-4, 40 => 1e-4)), (; centr = [3.1e-3, 3.2e-3, 4.6e-3])),
]
@testset "multigrid" begin
    for case in cases
        s = cpu_init(case; reltol = 1e-10)
        (; setup, ρ_eff, jumps, scr) = s
        Random.seed!(1)
        Rinv = Diagonal(vec(1 ./ ρ_eff))
        A = -(scr.Left * Rinv * scr.Right)
        f = NS.scalarfield(setup)
        noise = randn(size(ρ_eff)) .* sum(abs, jumps) ./ max(count(!iszero, jumps), 1)
        for d in 1:3   # random face flux on interior faces only
            mask = falses(size(noise)); mask[setup.Iu[d], d] .= true
            noise[:, :, :, d] .*= mask[:, :, :, d]
        end
        f[setup.Ip] .= -reshape(scr.Left * Rinv * vec(jumps .+ noise), Tuple(setup.Np))
        fv = vec(f[setup.Ip])
        for backend in backends, T in (Float64, Float32)
            st = case_setup(case; backend)
            mg = multigrid_cg(st; T, reltol = 1e-8, abstol = 0.0)
            update!(mg, adapt(backend, ρ_eff))
            p = NS.scalarfield(st); fb = adapt(backend, f)
            out = solve!(p, mg, fb)
            res = norm(A * vec(Array(p)[setup.Ip]) - fv) / norm(fv)
            # tight solve, as in the reference comparisons
            mg12 = multigrid_cg(st; T, reltol = 1e-12, abstol = 0.0); update!(mg12, adapt(backend, ρ_eff))
            p12 = NS.scalarfield(st); out12 = solve!(p12, mg12, fb)
            res12 = norm(A * vec(Array(p12)[setup.Ip]) - fv) / norm(fv)
            println(rpad("$(case.name) $(case.n)", 24), rpad(nameof(typeof(backend)), 13), T, ": ", out.iters, " it, true residual ", round(res; sigdigits = 2),
                " | 1e-12: ", out12.iters, " it, ", round(res12; sigdigits = 2))
            @test out.converged && res < 1.1e-8 && out.iters <= 15
            @test out12.converged && res12 < 3e-12
        end
    end
end
