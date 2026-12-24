# Full GPU step against the CPU references of 100 steps (tolerance 1e-12), and with production tolerance.
# The original method: `improved = false`.
# julia -t 8 --project tests/test_step.jl
include("cases.jl")
using Test
CUDA.allowscalar(false)
@testset "100 steps, GPU against CPU reference" begin
    for case in (case_static(), case_lamb(), case_rise()), (label, tol) in (("1e-12", (; abstol = 0.0, reltol = 1e-12)), ("production", (;)))
        ref = load_state(joinpath(REFDIR, "$(case.name)_100.bin"))
        s = gpu_init(case; improved = false, tol...)
        run_case!(gpu_step!, s, 2)
        s = gpu_init(case; improved = false, tol...)
        el = @elapsed r = run_case!(gpu_step!, s, 100)
        e = compare_states(r.state, ref, case.R)
        println(rpad("$(case.name) $label", 20), "u ", e.u, " (max ", e.umax, "), coefficients ", e.c, ", centroid ", e.centr, "; ", round(10el; digits = 1), " ms/step, iterations ", s.scr.iters)
        # static bubble: velocities are round-off, so compare with the capillary velocity σ/μ instead
        scale = case.name == "static" ? e.umax / (case.σ / 1e-3) : 1.0
        label == "1e-12" && @test e.u * scale < 1e-6 && e.c < 1e-6 && e.centr < 1e-6
    end
end
