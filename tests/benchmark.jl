# Time per step and per part of the GPU step, rising bubble in a box of 8R (as benchmark_cpu.jl).
# julia -t 8 --project tests/benchmark.jl [cells across ...]
include("cases.jl")
CUDA.allowscalar(false)
println(CUDA.name(CUDA.device()), ", Julia threads ", Threads.nthreads())
sync(f) = (r = f(); CUDA.synchronize(); r)
t5(f) = (sync(f); round(1e3 * minimum(@elapsed(sync(f)) for _ in 1:7); digits = 2))
for n in (isempty(ARGS) ? [40, 80, 96, 128, 192] : parse.(Int, ARGS))
    case = case_rise(; res = n ÷ 8, W = 8, H = 8, zc = 2 / 3)
    s = gpu_init(case)
    run_case!(gpu_step!, s, 5)
    el = @elapsed run_case!(gpu_step!, s, 20)
    CUDA.synchronize()
    (; setup, Bub, Precomp_SH, U, U0, F, p, sdf, ρ_eff, jumps, scr) = s
    (; params) = case
    D = Y2r(Bub, Precomp_SH)
    pts = stack(spc2cart(D.r, Precomp_SH.ϕ, Precomp_SH.θ)) .+ Bub.centr'
    uc = map_velocity_spline!(scr.spline, U.u, pts, setup)
    us = copy(U.u); adt = 8 / 15 * case.dt
    @. us += adt * F.u; NS.apply_bc_u!(us, 0.0, setup)
    parts = [
        "bubble on CPU" => t5(() -> (D = Y2r(Bub, Precomp_SH); stack(spc2cart(D.r, Precomp_SH.ϕ, Precomp_SH.θ)) .+ Bub.centr'; time_step(Bub, Precomp_SH, D, uc, volume(D)))),
        "spline" => t5(() -> map_velocity_spline!(scr.spline, U.u, pts, setup)),
        "interface" => t5(() -> update_interface!(sdf, ρ_eff, jumps, Bub, Precomp_SH, setup, scr; params)),
        "explicit terms" => t5(() -> explicit_terms!(F.u, U.u, sdf, ρ_eff, setup, scr; params)),
        "boundary conditions" => t5(() -> NS.apply_bc_u!(us, 0.0, setup)),
        "pressure: setup" => t5(() -> update!(scr.mg, ρ_eff)),
        "pressure: rhs" => t5(() -> (_poisson_rhs!(setup.backend)(scr.rhs, us, ρ_eff, jumps, inv(adt), scr.area; ndrange = Tuple(setup.Np)); remove_mean!(scr.rhs, setup))),
        "pressure: CG from zero" => t5(() -> (fill!(p, 0); solve!(p, scr.mg, scr.rhs))),
        "projection" => t5(() -> _project!(setup.backend)(us, p, ρ_eff, jumps, adt, scr.h1, setup.Iu; ndrange = Tuple(setup.Np))),
    ]
    println("$(n)^3: ", round(1e3 * el / 20; digits = 1), " ms/step, iterations ", scr.iters, ", GPU memory ", round(CUDA.used_memory() / 1e9; digits = 2), " GB")
    foreach(((k, v),) -> println("    ", rpad(k, 26), lpad(v, 7), " ms per stage"), parts)
    s = nothing; GC.gc(); CUDA.reclaim()
end
