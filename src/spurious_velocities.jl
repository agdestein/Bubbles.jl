include("logging.jl")
using Makie, CairoMakie

densities = (; liquid = 1e-2, gas = 1e-2)
viscosities = (; liquid = 1e-1, gas = 1e-1)  # kinematic!

μ = densities.liquid * viscosities.liquid
σ = 0.6 

(; time, itime, coef_names, coefs, com, vcom) = read_bubble_history_log("output/bubble_sc5/bubble_history.txt")
coefs5 = coefs
(; time, itime, coef_names, coefs, com, vcom) = read_bubble_history_log("output/bubble_sc6/bubble_history.txt")
coefs6 = coefs
(; time, itime, coef_names, coefs, com, vcom) = read_bubble_history_log("output/bubble_sc8/bubble_history.txt")
coefs8 = coefs
(; time, itime, coef_names, coefs, com, vcom) = read_bubble_history_log("output/bubble_sc10/bubble_history.txt")
coefs10 = coefs

c_5 = maximum(abs, coefs5[end, 2:end])
c_6 = maximum(abs, coefs6[end, 2:end])
c_8 = maximum(abs, coefs8[end, 2:end])
c_10 = maximum(abs, coefs10[end, 2:end])

vtk_file5 = joinpath(@__DIR__, "..", "output", "vtk_sc5")
vtk_file6 = joinpath(@__DIR__, "..", "output", "vtk_sc6")
vtk_file8 = joinpath(@__DIR__, "..", "output", "vtk_sc8")
vtk_file10 = joinpath(@__DIR__, "..", "output", "vtk_sc10")

vels5 = read_all_staggered_vtk_velocities(vtk_file5)
vels6 = read_all_staggered_vtk_velocities(vtk_file6)
vels8 = read_all_staggered_vtk_velocities(vtk_file8)
vels10 = read_all_staggered_vtk_velocities(vtk_file10)

set_theme!(Theme(fontsize = 25))

fig = Figure(backgroundcolor = :transparent)
# ax = Axis(fig[1, 1], xlabel = L"\Delta x/R", ylabel = L"\frac{\mu|u|_{\max}}{\sigma}\text{, }|c_\ell^m|_{\max}", backgroundcolor = :transparent,
#     yscale=log10, yticks=LogTicks(-16:-4))
ax = Axis(fig[1, 1], xlabel = L"\Delta x/R", ylabel = "Dimensionless absolute velocity", backgroundcolor = :transparent,
    yscale=log10, yticks=LogTicks(-16:2:-4))

hs = [1/5, 1/6, 1/8, 1/10]
cs = [c_5, c_6, c_8, c_10]
errx = [maximum(abs, vels5[end].ux)*μ/σ, maximum(abs, vels6[end].ux)*μ/σ, maximum(abs, vels8[end].ux)*μ/σ, maximum(abs, vels10[end].ux)*μ/σ]
erry = [maximum(abs, vels5[end].uy)*μ/σ, maximum(abs, vels6[end].uy)*μ/σ, maximum(abs, vels8[end].uy)*μ/σ, maximum(abs, vels10[end].uy)*μ/σ]
errz = [maximum(abs, vels5[end].uz)*μ/σ, maximum(abs, vels6[end].uz)*μ/σ, maximum(abs, vels8[end].uz)*μ/σ, maximum(abs, vels10[end].uz)*μ/σ]

scatterlines!(ax, hs, errx, marker = :circle, linestyle = :dash, label = L"u_x", markersize=15, linewidth = 3)
scatterlines!(ax, hs, erry, marker = :circle, linestyle = :dash, label = L"u_y", markersize=15, linewidth = 3)
scatterlines!(ax, hs, errz, marker = :circle, linestyle = :dash, label = L"u_z", markersize=15, linewidth = 3)
# scatterlines!(ax, hs, cs, marker = :circle, linestyle = :dash, label = L"c_{\ell>0}^m", markersize=15, linewidth = 3)

axislegend(ax, position = :rb, backgroundcolor = :transparent)
# display(fig)
save("Spurious_velocities.eps", fig)