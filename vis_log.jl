include("src/time_stepping.jl")
using Makie, CairoMakie

(; time, itime, coef_names, coefs, com, vcom) = read_bubble_history_log("output/bubble_rise_ws/bubble_history.txt")

# println(time[end-3:end])
# println(size(com))
# println(com[end-3:end, :])
# println(coefs[end-3:end, :])

fig = Figure()
ax = Axis(fig[1, 1], xlabel="time", ylabel="position")

tend = 2800

@show size(coefs)

L = 6e-3
ncub, ℓₘ, R, σ = 8066, 22, 2e-3, 0.0728
# ncub, ℓₘ, R, σ = 8066, 2, 1.0, 10.0
Bub, Precomp_SH = bubble_setup(ncub, ℓₘ, R, σ, L)

# volumes = similar(time[1:tend])
# for i in 1:tend
#     c = coefs[i, :]
#     volumes[i] = volume(Y2r((; c), Precomp_SH))
# end

means = zeros(size(coefs, 2))
for i in 1:size(coefs, 2)
    means[i] = sum(abs.(coefs[1:tend, i])) / length(time[1:tend])
end

println(means)

# fig = Figure()
# ax = Axis(fig[1, 1], xlabel="time", ylabel="|c|", yscale=log10)

# for i in 1:size(coefs, 2)
#     lines!(ax, time[1:tend], abs.(coefs[1:tend, i]), label=coef_names[i])
# end

# lines!(ax, time[1:tend], com[1:tend, 1], label="x")
# lines!(ax, time[1:tend], com[1:tend, 2], label="y")
# lines!(ax, time[1:tend], com[1:tend, 3], label="z")
# lines!(ax, time[1:tend], volumes, label="volume")

# display(plot)
# save("output/bubble_rise_ws/coefs.png", fig)