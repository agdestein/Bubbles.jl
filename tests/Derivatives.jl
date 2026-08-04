using Makie, CairoMakie
# using ForwardDiff
# using Makie, GLMakie
include("../src/SH.jl")    # import source code

"""
Verify accuracy of 1st and 2nd order partial derivatives of spherical harmonics w.r.t. the polar and azimuthal coordinate ϕ and θ, respectively.
We compare the results against finite differences.
"""

N = 8066
ℓₘ = 22

_, ϕ, θ = get_points_spc(N)

Y, dY_dϕ, dY_dθ, d²Y_dϕ², d²Y_dθdϕ, d²Y_dθ², ℓs, ms, one, mone, zero = get_SH_der2(ℓₘ, ϕ, θ)

hs = [1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6]   # roundoff error wins from truncation error at low h
err_t = zeros(length(hs))
err_p = similar(err_t)
err_tt = similar(err_t)
err_pp = similar(err_t)
err_pt = similar(err_t)

T = eltype(Y)

let i = 1;
    for h = hs
        Y_ϕ_left = get_SH(ℓₘ, ϕ[2:end-1] .- h, θ[2:end-1])
        Y_ϕ_right = get_SH(ℓₘ, ϕ[2:end-1] .+ h, θ[2:end-1])
        Y_θ_left = get_SH(ℓₘ, ϕ[2:end-1], θ[2:end-1] .- h) 
        Y_θ_right = get_SH(ℓₘ, ϕ[2:end-1], θ[2:end-1] .+ h)
        Y_rr = get_SH(ℓₘ, ϕ[2:end-1] .+ h, θ[2:end-1] .+ h)
        Y_ll = get_SH(ℓₘ, ϕ[2:end-1] .- h, θ[2:end-1] .- h)
        Y_rl = get_SH(ℓₘ, ϕ[2:end-1] .+ h, θ[2:end-1] .- h)
        Y_lr = get_SH(ℓₘ, ϕ[2:end-1] .- h, θ[2:end-1] .+ h)

        Y_ϕ = (Y_ϕ_right - Y_ϕ_left) / (2. * h)
        Y_θ = (Y_θ_right - Y_θ_left) / (2. * h)
        Y_ϕϕ = (Y_ϕ_right - 2. * Y[2:end-1, :] + Y_ϕ_left) / (h ^ 2)
        Y_θθ = (Y_θ_right - 2. * Y[2:end-1, :] + Y_θ_left) / (h ^ 2)
        Y_ϕθ = (Y_rr - Y_rl - Y_lr + Y_ll) / (4. * h ^ 2)

        # MARE_t = abs.((dY_dθ[2:end-1, :] - Y_θ) ./ (dY_dθ[2:end-1, :] .+ eps(T)))
        # MARE_p = abs.((dY_dϕ[2:end-1, :] - Y_ϕ) ./ (dY_dϕ[2:end-1, :] .+ eps(T)))
        # MARE_tt = abs.((d²Y_dθ²[2:end-1, :] - Y_θθ) ./ (d²Y_dθ²[2:end-1, :] .+ eps(T)))
        # MARE_pp = abs.((d²Y_dϕ²[2:end-1, :] - Y_ϕϕ) ./ (d²Y_dϕ²[2:end-1, :] .+ eps(T)))
        # MARE_pt = abs.((d²Y_dθdϕ[2:end-1, :] - Y_ϕθ) ./ (d²Y_dθdϕ[2:end-1, :] .+ eps(T)))
        MAE_t = abs.((dY_dθ[2:end-1, :] - Y_θ))
        MAE_p = abs.((dY_dϕ[2:end-1, :] - Y_ϕ))
        MAE_tt = abs.((d²Y_dθ²[2:end-1, :] - Y_θθ))
        MAE_pp = abs.((d²Y_dϕ²[2:end-1, :] - Y_ϕϕ))
        MAE_pt = abs.((d²Y_dθdϕ[2:end-1, :] - Y_ϕθ))

        # print indices of largest error:
        println("θ: ", argmax(MAE_t))
        println("ϕ: ", argmax(MAE_p))
        println("θθ: ", argmax(MAE_tt))
        println("ϕϕ: ", argmax(MAE_pp))
        println("ϕθ: ", argmax(MAE_pt))

        err_t[i] = sum(MAE_t) / N
        err_p[i] = sum(MAE_p) / N
        err_tt[i] = sum(MAE_tt) / N
        err_pp[i] = sum(MAE_pp) / N
        err_pt[i] = sum(MAE_pt) / N

        # println(Y_ϕϕ[2, 1:10])

        i = i + 1
        println(i)
    end
end



# println(d²Y_dϕ²[3, 1:10])

# println(err_p)
# println(err_t)
# println(err_pp)
# println(err_tt)
# println(err_pt)

set_theme!(Theme(fontsize = 20))

fig = Figure()
ax = Axis(fig[1,1], xlabel = L"Finite difference spacing $h$", ylabel = L"\text{Mean absolute error}", xscale=log10, yscale=log10, 
        xticks = LogTicks(-6:-1), yticks = LogTicks(-14:4), backgroundcolor = :transparent)
scatterlines!(ax, hs, err_p, marker = :circle, linestyle = :dash, label = "ϕ", markersize=15, linewidth = 3)
scatterlines!(ax, hs, err_t, marker = :circle, linestyle = :dash, label = "θ", markersize=15, linewidth = 3)
scatterlines!(ax, hs, err_pp, marker = :circle, linestyle = :dash, label = "ϕϕ", markersize=15, linewidth = 3)
scatterlines!(ax, hs, err_tt, marker = :circle, linestyle = :dash, label = "θθ", markersize=15, linewidth = 3)
scatterlines!(ax, hs, err_pt, marker = :circle, linestyle = :dash, label = "ϕθ", markersize=15, linewidth = 3)
axislegend(ax, position = :rb, backgroundcolor = :transparent)
# display(fig)
save("Partials_check.eps", fig)
save("Partials_check.png", fig)