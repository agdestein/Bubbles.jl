using CairoMakie

# μ = 1e-3
# ρ = 1e-2
# R = 1
# σ = 6e-1

# Δxs = [R/5, R/6, R/8, R/10, R/20, R/40]

# for Δx in Δxs
#     Δt_σ = sqrt(ρ * Δx^3 / (2*π*σ))
#     Δt_ν = Δx^2 / (6*μ/ρ)
#     char_time_250 = 250*2*R*μ/σ
#     Nt = char_time_250 / min(Δt_σ, Δt_ν) * 2
#     La = 2*R*σ*ρ/μ^2
#     @show Δx Δt_σ Δt_ν char_time_250 Nt La
# end

# Spurious oscillations
###############################
# Lamb

# μ_in = 0.35
# μ_out = 1e-6
# ρ_in = 100
# ρ_out = 0.1
# R = 1
# σ = 10

# ω₂ = sqrt(24*σ / (R^3 * (3*ρ_in + 2*ρ_out)))
# τ₂ = R^2 / (5*μ_in/ρ_in)

# @show ω₂ τ₂ 2π/ω₂ 1/τ₂

# Δxs = [0.1, 0.05, 0.025]

# for Δx in Δxs
#     Δt_σ = sqrt(ρ_out * Δx^3 / (2*π*σ))
#     Δt_ν = Δx^2 / (6*μ_in/ρ_in)
#     Δt = min(Δt_σ, Δt_ν)/2
#     Nt = 2π/ω₂/Δt
#     @show Δx Δt_σ Δt_ν Δt Nt
# end

######################################################
# Rising bubble

μ_in = 1.8e-5
μ_out = 1e-3
ρ_in = 1.25
ρ_out = 1000
R = 1.25e-3
# R = 5e-6
σ = .0728

Δxs = [R/5, R/6, R/8]
# Δxs = [1e-6]

for Δx in Δxs
    Δt_σ = sqrt((ρ_in) * Δx^3 / (2*π*σ))
    Δt_ν = Δx^2 / (6*μ_in/ρ_in)
    Δt_g = sqrt(Δx / 9.81)
    Δt = min(Δt_σ, Δt_ν, Δt_g)/2
    @show Δx Δt_σ Δt_ν Δt_g Δt
end


fig = Figure(backgroundcolor = :transparent)

save("empty.eps", fig)