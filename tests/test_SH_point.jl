# Point-wise harmonics and curvature against SH.jl. julia --project tests/test_SH_point.jl
include("cases.jl")
using Random, Test
Random.seed!(2)
unit(ϕ, θ) = (sin(ϕ) * cos(θ), sin(ϕ) * sin(θ), cos(ϕ))
function curvature_SH(c, ℓₘ, ϕ, θ)
    P = (; ϕ = [ϕ], θ = [θ], get_SH_der2(ℓₘ, ϕ, θ)...)
    D = Y2r((; c), P)
    surface_curvature(P, D, surface_element(P, D))[1]
end
@testset "SH_point" begin
    for ℓₘ in (0, 2, 6, 14, 22)
        c = [0.05 * randn() / (1 + ℓ)^2 for ℓ in 0:ℓₘ for m in -ℓ:ℓ]
        c[1] = sqrt(4π)
        tab = SH_tables(ℓₘ)
        er = ek = 0.0
        for _ in 1:2000
            ϕ, θ = acos(2rand() - 1), 2π * rand() - π
            er = max(er, abs(SH_radius_point(c, tab, ℓₘ, unit(ϕ, θ)...) - dot(c, get_SH(ℓₘ, ϕ, θ))))
            ℓₘ >= 2 && (ek = max(ek, abs(SH_curvature_point(c, tab, ℓₘ, unit(ϕ, θ)) - curvature_SH(c, ℓₘ, ϕ, θ))))
        end
        println("ℓmax $ℓₘ: radius error $(round(er; sigdigits = 2)), curvature difference $(round(ek; sigdigits = 2))")
        @test er < 1e-13
        @test ek < 1e-8
        ℓₘ >= 2 || continue
        # poles: compare with the limit from nearby points (mean of opposite sides)
        for (name, ϕ0, s) in (("north", 0.0, 1), ("south", 1.0π, -1))
            κ = SH_curvature_point(c, tab, ℓₘ, (0.0, 0.0, Float64(s)))
            h = 1e-4
            near = sum(curvature_SH(c, ℓₘ, ϕ0 + s * h, θ) for θ in (0.0, π / 2, 1.0π, -π / 2)) / 4
            println("   $name pole: point-wise $κ, SH.jl at distance 1e-4 $near, SH.jl at the pole $(curvature_SH(c, ℓₘ, ϕ0, 0.0))")
            @test κ ≈ near rtol = 1e-5
        end
    end
end
