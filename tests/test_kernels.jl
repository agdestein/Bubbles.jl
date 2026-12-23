# Every kernel of the GPU step against the CPU reference functions.
# julia -t 8 --project tests/test_kernels.jl
include("cases.jl")
using Random, Test
CUDA.allowscalar(false)
backends = Any[NS.KernelAbstractions.CPU()]
CUDA.functional() && push!(backends, CUDABackend())
rel(a, b) = maximum(abs, Array(a) .- b) / maximum(abs, b)
cases = [case_lamb(), case_rise(),
    merge(case_rise(; res = 5, W = 5, H = 7, ℓₘ = 14), (; coefs = (7 => -1.2e-3, 21 => 2e-4, 40 => 1e-4), centr = [3.1e-3, 3.2e-3, 4.6e-3]))]
@testset "kernels" begin
    for case in cases, backend in backends
        Random.seed!(3)
        s = cpu_init(case); (; params) = case
        g = gpu_init(case; backend)
        (; setup, Bub, Precomp_SH) = s
        # random smooth-ish velocity with proper boundary values
        u = 0.1 .* randn(size(s.U.u)); NS.apply_bc_u!(u, 0.0, setup); ug = adapt(backend, u)
        update_interface!(g.sdf, g.ρ_eff, g.jumps, g.Bub, g.Precomp_SH, g.setup, g.scr; params)
        e_sdf = rel(g.sdf, s.sdf); e_ρ = rel(g.ρ_eff, s.ρ_eff); e_j = rel(g.jumps, s.jumps)
        f = zero(u); convectiondiffusion_nonconstant_SH!(f, u, s.sdf, s.ρ_eff, setup; params); applygravity!(f; params)
        fg = zero(ug); convectiondiffusion_nonconstant_SH!(fg, ug, adapt(backend, s.sdf), adapt(backend, s.ρ_eff), g.setup; params); applygravity!(fg; params)
        e_f = rel(fg, f)
        # kernels of the GPU step for the same terms (interior velocity unknowns)
        inner(q) = (h = Array(q); [h[I, d] for d in 1:3 for I in setup.Iu[d]])
        fk = zero(ug); explicit_terms!(fk, ug, adapt(backend, s.sdf), adapt(backend, s.ρ_eff), g.setup, g.scr; params)
        e_k = rel(inner(fk), inner(f))
        ρg, jg = adapt(backend, s.ρ_eff), adapt(backend, s.jumps)
        a = 8 / 15, 5 / 12, 3 / 4; adt = a[1] * case.dt
        pc, uc = NS.scalarfield(setup), copy(u)
        quiet(() -> poisson_var_ρ_mat!(pc, s.jumps, s.ρ_eff, setup, uc, a, case.dt, 1, merge(s.scr, (; abstol = 0.0, reltol = 1e-12))))
        project_var_ρ_mat!(uc, pc, s.ρ_eff, s.jumps, setup, a, case.dt, 1, s.scr)
        pg, up = NS.scalarfield(g.setup), copy(ug)
        g13 = merge(g.scr, (; mg = multigrid_cg(g.setup; abstol = 0.0, reltol = 1e-12)))
        pressure_step!(up, pg, ρg, jg, adt, g.setup, g13)
        e_p = rel(inner(up), inner(uc))
        # surface points, plus random points near the domain edge
        r = Y2r(Bub, Precomp_SH).r
        pts = stack(spc2cart(r, Precomp_SH.ϕ, Precomp_SH.θ)) .+ Bub.centr'
        pts[1:2000, :] .= rand(2000, 3) .* collect(case.L)'
        v = map_velocity_cubic(u, setup, pts[:, 1], pts[:, 2], pts[:, 3])
        e_v = rel(map_velocity_spline!(g.scr.spline, ug, pts, g.setup), v)
        println(rpad("$(case.name) $(case.n) $(nameof(typeof(backend)))", 34), "distance ", e_sdf, ", density ", e_ρ, ", jump ", e_j, ", convection-diffusion ", e_f, ", explicit terms ", e_k, ", pressure step ", e_p, ", spline ", e_v)
        @test e_sdf < 1e-12
        @test e_ρ < 1e-7      # bisection stops at 2^-30 of a cell
        @test e_j < 1e-7
        @test e_f < 1e-12
        @test e_v < 1e-12
        @test e_k < 1e-12
        @test e_p < 1e-10
    end
end
