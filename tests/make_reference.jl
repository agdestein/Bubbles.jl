# CPU reference states: julia -t 12 --project tests/make_reference.jl <case> <nstep> [loose]
# Tolerance 1e-12 relative (abstol 0) unless "loose" (the production tolerance).
include("cases.jl")
name, nstep = ARGS[1], parse(Int, ARGS[2])
tag = "loose" in ARGS ? "_loose" : ""
tol = "loose" in ARGS ? (;) : (; abstol = 0.0, reltol = 1e-12)
case = (; static = case_static, lamb = case_lamb, rise = case_rise)[Symbol(name)]()
s = cpu_init(case; tol...)
cpu = @elapsed r = run_case!(cpu_step!, s, nstep)
base = joinpath(REFDIR, "$(name)_$(nstep)$(tag)")
save_state(base * ".bin", r.state)
writedlm(base * ".txt", r.hist)
println("$base: $(round(cpu; digits = 1)) s, $(round(cpu / nstep; digits = 3)) s/step, max|u| = $(maximum(abs, r.state.u)), centroid = $(r.state.centr)")
