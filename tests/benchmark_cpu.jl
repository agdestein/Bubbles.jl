# Time per part of one stage of the CPU reference step, on the rising bubble.
# julia -t 24 --project tests/benchmark_cpu.jl <cells across> [ncheck steps]
include("cases.jl")
n = parse(Int, ARGS[1]); nstep = length(ARGS) > 1 ? parse(Int, ARGS[2]) : 6
# Box 8R wide (as the production runs: 7.5 cells per R at 75^3 with 10R)
case = case_rise(; res = n ÷ 8, W = 8, H = 8, zc = 2 / 3)
warm = cpu_init(case_rise(; res = 3)); run_case!(cpu_step!, warm, 2)   # compile
s = cpu_init(case)
run_case!(cpu_step!, s, 1)
el = @elapsed run_case!(cpu_step!, s, nstep)
println("cells $(case.n), threads $(Threads.nthreads()): $(round(el / nstep; digits = 3)) s/step")

(; setup, Bub, Precomp_SH, U, U0, F, p, fractions, sdf, ψ, ρ_eff, jumps, scr) = s
(; params) = case
a = 8 / 15, 5 / 12, 3 / 4
report(name, t) = println(rpad(name, 34), lpad(round(1e3t; digits = 1), 9), " ms per stage")
t3(f) = minimum(@elapsed(f()) for _ in 1:3)
report("distance + fractions", t3(() -> compute_fractions_SH!(fractions, sdf, Bub, Precomp_SH, setup)))
report("face densities + jumps", t3(() -> potential_and_var_ρ!(ψ, jumps, ρ_eff, sdf, Bub, Precomp_SH, setup; params)))
report("convection-diffusion", t3(() -> (fill!(F.u, 0); convectiondiffusion_nonconstant_SH!(F.u, U.u, sdf, ρ_eff, setup; params))))
report("gravity", t3(() -> applygravity!(F.u; params)))
D = Y2r(Bub, Precomp_SH)
report("bubble: Y2r + volume", t3(() -> volume(Y2r(Bub, Precomp_SH))))
x, y, z = spc2cart(D.r, Precomp_SH.ϕ, Precomp_SH.θ)
uc = Ref{Any}()
report("velocity to surface (spline)", t3(() -> uc[] = map_velocity_cubic(U.u, setup, x .+ Bub.centr[1], y .+ Bub.centr[2], z .+ Bub.centr[3])))
report("bubble: time_step", t3(() -> time_step(Bub, Precomp_SH, D, uc[], Bub.V)))
ustar = copy(U.u); @. ustar += a[1] * case.dt * F.u; NS.apply_bc_u!(ustar, 0.0, setup)
its = Ref(0)
report("pressure: matrix + rhs + CG", t3(() -> quiet(() -> its[] = poisson_var_ρ_mat!(p, jumps, ρ_eff, setup, ustar, a, case.dt, 1, scr)[3].iters)))
Rinv = Diagonal(vec(1 ./ ρ_eff))
report("  of which matrix product", t3(() -> scr.Left * Rinv * scr.Right))
println("  CG iterations: ", its[])
A = sparse(-(scr.Left * Rinv * scr.Right))
report("  one AMG rebuild", t3(() -> init_AMGCache(Symmetric(A))))
report("projection", t3(() -> project_var_ρ_mat!(ustar, p, ρ_eff, jumps, setup, a, case.dt, 1, scr)))
