# Full-length validation runs on the GPU: julia -t 4 --project tests/run_long.jl <case> <nstep> [dt factor] [label]
# Writes output/validation/<label>.txt (history: step, t, centroid, coefficients); prints the thesis quantities.
include("cases.jl")
CUDA.allowscalar(false)
name, nstep = ARGS[1], parse(Int, ARGS[2])
fdt = length(ARGS) > 2 ? parse(Float64, ARGS[3]) : 1.0
label = length(ARGS) > 3 ? ARGS[4] : name
case = (; static = case_static, lamb = case_lamb, rise = case_rise)[Symbol(name)]()
case = merge(case, (; dt = fdt * case.dt)); nstep = round(Int, nstep / fdt)
s = gpu_init(case)
outdir = joinpath(@__DIR__, "..", "output", "validation"); mkpath(outdir)
rows, its = Vector{Float64}[], Int[]
z_shift = Ref(0.0); zprev = Ref(case.centr[3])
every = max(1, nstep ÷ 2000)
el = @elapsed run_case!(gpu_step!, s, nstep; callback = (i, t) -> begin
    z = s.U.centr[3]
    z < zprev[] - s.scr.Δz / 2 && (z_shift[] += s.scr.Δz)
    zprev[] = z
    push!(its, maximum(s.scr.iters))
    all(isfinite, s.U.c) || error("not finite at step $i")
    i % every == 0 && push!(rows, vcat(i, t, s.U.centr[1:2], z + z_shift[], s.U.c, volume((; r = s.Precomp_SH.Y * s.U.c)) / s.Bub.V - 1))
end)
H = reduce(hcat, rows)'
writedlm(joinpath(outdir, label * ".txt"), H)
println("$label: $nstep steps, dt = $(case.dt), $(round(el; digits = 1)) s, $(round(1e3el / nstep; digits = 2)) ms/step, iterations mean $(round(sum(its) / length(its); digits = 1)) max $(maximum(its))")
t, vol = H[:, 2], H[:, end]
println("volume change at the end: ", vol[end])
if name == "static"
    umax = maximum(abs, Array(s.U.u))
    println("spurious velocity μ|u|/σ = ", umax * 1e-3 / case.σ, ", largest non-spherical coefficient ", maximum(abs, s.U.c[2:end]))
elseif name == "lamb"
    (; densities, viscosities) = case.params
    ω = sqrt(24 * case.σ / (case.R^3 * (3 * densities.gas + 2 * densities.liquid)))
    τ = case.R^2 / (5 * viscosities.gas)
    c20 = H[:, 5+7]
    lamb = @. 0.025 * exp(-t / τ) * cos(ω * t)
    e = c20 .- lamb
    println("Lamb: largest |c20 - theory| / R = ", maximum(abs, e), " (", 100maximum(abs, e) / 0.025, " % of the amplitude)")
elseif name == "rise"
    w = [(H[i+20, 5] - H[i, 5]) / (t[i+20] - t[i]) for i in 1:size(H, 1)-20]
    println("rise velocity: max ", maximum(w), " m/s, at the end ", w[end], " m/s")
    ϕ = range(0, π, 181); θ = range(0, 2π, 73)
    c = H[end, 6:end-1]
    pts = [SH_radius_point(c, SH_tables(case.ℓₘ), case.ℓₘ, sin(a) * cos(b), sin(a) * sin(b), cos(a)) .* (sin(a) * cos(b), sin(a) * sin(b), cos(a)) for a in ϕ, b in θ]
    ext = [maximum(getindex.(pts, d)) - minimum(getindex.(pts, d)) for d in 1:3]
    println("extents x, y, z / 2R: ", ext ./ 2case.R, "; aspect ratio (x + y)/2z = ", (ext[1] + ext[2]) / 2ext[3])
end
