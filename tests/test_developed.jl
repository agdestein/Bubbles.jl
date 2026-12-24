# Developed flow: GPU run of the rising bubble until just before a window shift, then `nstep` steps
# with the CPU reference and the GPU step from the same state, across the shift (tolerance 1e-12).
# The original method: `improved = false`.
# julia -t 8 --project tests/test_developed.jl
include("cases.jl")
using Test
CUDA.allowscalar(false)
case = merge(case_rise(), (; dt = 2e-5))
g = gpu_init(case; improved = false)
nshift = 0
for i in 1:4000   # until 0.06 s at most: shapes well away from a sphere
    z = g.U.centr[3]
    quiet(() -> gpu_step!(g, 0.0))
    g.U.centr[3] < z - g.scr.Δz / 2 && (global nshift += 1)
    left = (case.centr[3] + g.scr.Δz - g.U.centr[3]) / 0.25   # time until the next shift
    i * case.dt > 0.05 && 0 < left < 1.5e-4 && break
end
state = (; u = Array(g.U.u), c = copy(g.U.c), centr = copy(g.U.centr))
println("state after $nshift shifts; c20/c00 = ", state.c[7] / state.c[1], ", max|u| = ", maximum(abs, state.u))
case = merge(case, (; dt = 4e-6)); nstep = 60
tol = (; abstol = 0.0, reltol = 1e-12)
a = cpu_init(case; state, tol...); ra = run_case!(cpu_step!, a, nstep)
b = gpu_init(case; state, improved = false, tol...); rb = run_case!(gpu_step!, b, nstep)
e = compare_states(rb.state, ra.state, case.R)
shifted = any(<(-b.scr.Δz / 2), diff(ra.hist[:, 5]))
println("after $nstep steps: ", e, ", window shift included: ", shifted)
@testset "developed flow" begin
    @test shifted
    @test e.u < 1e-6 && e.c < 1e-6 && e.centr < 1e-6
end
