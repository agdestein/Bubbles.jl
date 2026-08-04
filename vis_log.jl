include("src/time_stepping.jl")
# include("src/SH.jl")    # import source code

using CairoMakie
using LinearAlgebra
import AcceleratedKernels as AK

# densities = (; liquid = 0.1, gas = 100.0)
# viscosities = (; liquid = 1e-5, gas = 0.35e-2)  # kinematic!
# σ = 10.0; R = 1.0

# ω₂ = sqrt(24.0 * σ / (R^3 * (3.0 * densities.gas + 2.0 * densities.liquid)))  # Lamb osc freq for dominant mode ℓ=2
# T₂ = 2π / ω₂
# τ₂ = R^2 / viscosities.gas / 5.0    # viscous damping time scale for ℓ=2 mode

# # (; time, itime, coef_names, coefs, com, vcom) = read_bubble_history_log("output/bubble1/bubble_history.txt")
# # time1 = time; coefs1 = coefs
# # (; time, itime, coef_names, coefs, com, vcom) = read_bubble_history_log("output/bubble2/bubble_history.txt")
# # time2 = time; coefs2 = coefs
# # (; time, itime, coef_names, coefs, com, vcom) = read_bubble_history_log("output/bubble3/bubble_history.txt")
# # time3 = time; coefs3 = coefs
# # (; time, itime, coef_names, coefs, com, vcom) = read_bubble_history_log("output/bubble4/bubble_history.txt")
# # time4 = time; coefs4 = coefs
# # (; time, itime, coef_names, coefs, com, vcom) = read_bubble_history_log("output/bubble5/bubble_history.txt")
# # time5 = time; coefs5 = coefs
# # (; time, itime, coef_names, coefs, com, vcom) = read_bubble_history_log("output/bubble6/bubble_history.txt")
# # time6 = time; coefs6 = coefs
# # (; time, itime, coef_names, coefs, com, vcom) = read_bubble_history_log("output/bubble7/bubble_history.txt")
# # time7 = time; coefs7 = coefs
# # (; time, itime, coef_names, coefs, com, vcom) = read_bubble_history_log("output/bubble8/bubble_history.txt")
# # time8 = time; coefs8 = coefs
# # (; time, itime, coef_names, coefs, com, vcom) = read_bubble_history_log("output/bubble9/bubble_history.txt")
# # time9 = time; coefs9 = coefs
# # (; time, itime, coef_names, coefs, com, vcom) = read_bubble_history_log("output/bubble37/bubble_history.txt")
# # time37 = time; coefs37 = coefs
# # (; time, itime, coef_names, coefs, com, vcom) = read_bubble_history_log("output/bubble40/bubble_history.txt")
# # time40 = time; coefs40 = coefs
# # (; time, itime, coef_names, coefs, com, vcom) = read_bubble_history_log("output/bubble/bubble_history.txt")
# (; time, itime, coef_names, coefs, com, vcom) = read_bubble_history_log("output/bubble_Lamb1/bubble_history.txt")

# analytical = cos.(ω₂ .* time) .* exp.(-time ./ τ₂) * 0.025

# set_theme!(Theme(fontsize = 25))


# fig = Figure(backgroundcolor = :transparent)
# ax = Axis(fig[1, 1], xlabel = "Time", ylabel = L"c_7", backgroundcolor = :transparent)

# scatterlines!(ax, time, coefs[:, 7], label="simulation", markersize=3, linewidth=3, color=:orange)
# lines!(ax, time, analytical, label="analytical", linestyle=:dash, linewidth=3, color=:black)
# # plot!(ax, time, coefs[:, 7], label="linear velocity interpolation")
# # plot!(ax, time1, coefs1[:, 7], label="cubic velocity interpolation")
# # plot!(ax, time2, coefs2[:, 7], label="tighter CG tol, μ inside div, cubic")
# # plot!(ax, time3, coefs3[:, 7], label="n=60 grid (i.o. 40), cubic, tol, μ")
# # plot!(ax, time4, coefs4[:, 7], label="L=6 (i.o. L=4), n=60, cubic, tol, μ")
# # plot!(ax, time5, coefs5[:, 7], label="L=4, n=100, cubic, tol, μ")
# # plot!(ax, time6, coefs6[:, 7], label="L=4, n=100, cubic, tol, μ")
# # plot!(ax, time7, coefs7[:, 7], label="L=4, n=100, cubic, tol, μ")
# # plot!(ax, time8, coefs8[:, 7], label="L=4, n=100, cubic, tol, μ", color=:magenta)
# # plot!(ax, time9, coefs9[:, 7], label="L=4, n=100, cubic, tol, μ", color=:blue)
# # plot!(ax, time37, coefs37[:, 7], label="L=4, n=40, fixed", color=:red)

# axislegend(ax, position = :rt, backgroundcolor = :transparent)

# # display(fig)
# save("Lamb.eps", fig)

############################################################
Δx = 5e-3/32    # [m]


# (; time, itime, coef_names, coefs, com, vcom) = read_bubble_history_log("bub_history_1_25_mm_ws.txt")
(; time, itime, coef_names, coefs, com, vcom) = read_bubble_history_log("bub_history_1_25_mm_ws_fine.txt")

z_path = zeros(length(time))

let z_prev = 0, counter = 0
    for i in eachindex(time)
        if com[i, 3] + Δx * counter < z_prev
            # println("Window shifted at i=$i")
            # @show z_prev 
            # @show (com[i, 3] + Δx * counter)
            counter += 1
        end
        z_path[i] = com[i, 3] + Δx * counter
        z_prev = z_path[i]
    end
end



ℓₘ = 15
N = 1059

_, ϕ, θ = get_points_spc(N)

Y = get_SH(ℓₘ, ϕ, θ)

V = zeros(Float64, (length(time)))
M = zeros(Float64, (length(time), 3, 3))
λ = zeros(Float64, (length(time), 3))
axes = zeros(Float64, (length(time), 3))
AK.foreachindex(time) do i 
    r_i = Y * coefs[i, :]
    M[i, 1, 1] = 4π/N * sum(r_i.^5 .* sin.(ϕ).^2 .* cos.(θ).^2) / 5.0
    M[i, 1, 2] = 4π/N * sum(r_i.^5 .* sin.(ϕ).^2 .* cos.(θ) .* sin.(θ)) / 5.0
    M[i, 1, 3] = 4π/N * sum(r_i.^5 .* sin.(ϕ) .* cos.(ϕ) .* cos.(θ)) / 5.0
    M[i, 2, 1] = M[i, 1, 2]
    M[i, 2, 2] = 4π/N * sum(r_i.^5 .* sin.(ϕ).^2 .* sin.(θ).^2) / 5.0
    M[i, 2, 3] = 4π/N * sum(r_i.^5 .* sin.(ϕ) .* cos.(ϕ) .* sin.(θ)) / 5.0
    M[i, 3, 1] = M[i, 1, 3]
    M[i, 3, 2] = M[i, 2, 3]
    M[i, 3, 3] = 4π/N * sum(r_i.^5 .* cos.(ϕ).^2) / 5.0

    F = eigen(Symmetric(M[i, :, :]))
    λ[i, :] .= F.values

    V[i] = 4π/N * sum(r_i.^3) / 3.0

    axes[i, :] .= sqrt.(5.0 * λ[i, :] ./ V[i])
end

v_z = diff(z_path) ./ diff(time)
v_x = diff(com[:, 1]) ./ diff(time)
v_y = diff(com[:, 2]) ./ diff(time)

# v_mag = sqrt.(v_x.^2 .+ v_y.^2 .+ v_z.^2)

# R_equiv = (3.0/(4.0*π) .* V).^(1/3)
# We = 1e3 * v_mag.^2 * 2.0 .* R_equiv[2:end] ./ 0.0728 

set_theme!(Theme(fontsize = 25))

fig = Figure(figure_padding = (5, 30, 5, 5), backgroundcolor = :transparent)
# ax = Axis(fig[1,1], xlabel= L"t\,[\mathrm s]", ylabel=L"z_c", backgroundcolor=:transparent)
# ax = Axis(fig[1,1], xlabel= "Time [s]", ylabel="Centroid velocity [m/s]", backgroundcolor=:transparent)
ax = Axis(fig[1,1], xlabel= "Time [s]", ylabel="Axes ratios [-]", backgroundcolor=:transparent, yticks = 1:0.2:2)
scatterlines!(ax, time, axes[:,3]./axes[:,2], label=L"a_1/a_2", markersize=3, linewidth=3)
scatterlines!(ax, time, axes[:,3]./axes[:,1], label=L"a_1/a_3", markersize=3, linewidth=3)
# scatterlines!(ax, time[2:end], We, label=L"\text{We}", markersize=3, linewidth=3)
# scatterlines!(ax, time, V / V[1], label=L"V/V_0", markersize=3, linewidth=3)
# scatterlines!(ax, time, z_path, label="simulation", markersize=3, linewidth=3)
# scatterlines!(ax, time[2:end], v_mag, label="|u|", markersize=3, linewidth=3)
# scatterlines!(ax, time[2:end], v_z, label=L"u_z", markersize=3, linewidth=3)
# scatterlines!(ax, time[2:end], v_y, label=L"u_y", markersize=3, linewidth=3)
# scatterlines!(ax, time[2:end], v_x, label=L"u_x", markersize=3, linewidth=3)
# scatterlines!(ax, time, com[:, 1], label="x", markersize=3, linewidth=3)
# scatterlines!(ax, time, com[:, 2], label="y", markersize=3, linewidth=3)

ylims!(ax, .95, 2.05)
# ylims!(ax, -.02, 0.31)

axislegend(axes=ax, position=:lt, backgroundcolor=:transparent)

display(fig)
save("Axes_ratios_fine.eps", fig)
# save("Centroid_velocity_fine.eps", fig)