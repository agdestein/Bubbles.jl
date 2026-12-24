# The changes of branch `fixes` (docs/dev/METHOD.md). julia -t 4 --project tests/test_fixes.jl
include("cases.jl")
using Random, Test
CUDA.allowscalar(false)
inner(q, I) = q[I, :]

@testset "time step" begin
    air(R) = case_rise(; R).params
    lim(Δ) = time_step_limits(air(1e-3), Δ, 0.073; umax = 0.5)
    @test lim(1e-4).capillary_min_density ≈ sqrt(1.25 * 1e-12 / (2π * 0.073))   # (4.37)
    @test lim(1e-4).viscous ≈ 1e-8 / (6 * 1.44e-5)
    @test production_time_step(lim(1e-4)) == 1e-5       # 2 mm bubble, 100^3: accuracy limit of FT3D
    @test production_time_step(lim(5e-5)) < 5e-6        # 1e-5 is unstable here, 5e-6 is not
    lamb = case_lamb()
    @test time_step_limits(lamb.params, 0.1, 10.0; umax = 0.1).viscous_cut_face < 5e-3   # 1e-2 fails
end

@testset "south pole" begin
    ℓₘ = 6; Random.seed!(4)
    c = [0.05 * randn() / (1 + ℓ)^2 for ℓ in 0:ℓₘ for m in -ℓ:ℓ]; c[1] = sqrt(4π)
    P = (; ϕ = [0.0], θ = [0.0], get_SH_der2(ℓₘ, 0.0, 0.0)...)
    D = Y2r((; c = mirror_z(c, P.ℓs, P.ms)), P)
    @test surface_curvature(P, D, surface_element(P, D))[1] ≈ SH_curvature_point(c, SH_tables(ℓₘ), ℓₘ, (0.0, 0.0, -1.0)) rtol = 1e-10
    # in the step: a face exactly below the centroid (odd grid, centred bubble)
    case = merge(case_static(), (; ℓₘ = 6, coefs = (7 => 0.1, 9 => 0.05, 13 => 0.04)))
    s = cpu_init(case); g = gpu_init(case)
    update_interface!(g.sdf, g.ρ_eff, g.jumps, g.Bub, g.Precomp_SH, g.setup, g.scr; case.params)
    @test maximum(abs, Array(g.jumps) .- s.jumps) < 1e-7 * maximum(abs, s.jumps)
end

@testset "centred VTK velocity" begin
    s = cpu_init(case_static())
    u = s.U.u; for I in CartesianIndices(u); d = I[4]; u[I] = d * s.setup.xu[d][d][I[d]]; end   # u_d = d x_d
    dir = mktempdir()
    write_vtk_snapshot!(dir, 0, 0.0, s.setup, s.U, s.fractions, s.ρ_eff, zeros(4), zeros(4), zeros(4), 2)
    v = read_vtk_velocity_components(joinpath(dir, "flow_centered_000000.vtr"))
    xp = s.setup.xp[1][2:end-1]
    @test v.ux[:, 3, 3] ≈ xp
    @test v.uy[3, :, 3] ≈ 2xp
    @test v.uz[3, 3, :] ≈ 3xp
end

@testset "liquid velocity across the interface" begin
    for backend in (NS.KernelAbstractions.CPU(), CUDABackend())
        case = merge(case_rise(; res = 8), (; coefs = (7 => -5e-4,)))
        g = gpu_init(case; backend)
        (; setup, scr, sdf, Bub, Precomp_SH, ρ_eff, jumps) = g; (; params) = case
        box = update_interface!(sdf, ρ_eff, jumps, Bub, Precomp_SH, setup, scr; params)
        sd = Array(sdf)
        liquid(q, I, d) = q[I] + q[I+_e(d)] > 0
        # linear velocity in the liquid, another one in the gas
        A = [0.3 -0.2 0.5; 0.1 0.4 -0.6; -0.3 0.2 -0.7]
        x(I, d) = ntuple(e -> setup.xu[d][e] isa Array ? setup.xu[d][e][I[e]] : Array(setup.xu[d][e])[I[e]], 3) ./ case.R
        ulin, ukink = zeros(size(ρ_eff)), zeros(size(ρ_eff))
        for d in 1:3, I in setup.Ip
            ulin[I, d] = 0.1 + sum(A[d, :] .* x(I, d))
            ukink[I, d] = liquid(sd, I, d) ? ulin[I, d] : -0.4
        end
        ul = Array(extend_liquid!(scr.ext, adapt(backend, ukink), sdf, sdf, box, backend))
        far = CartesianIndices(ntuple(d -> 4:setup.N[d]-4, 3))
        near(I, d) = any(e -> liquid(sd, I + e, d), CartesianIndices((-1:1, -1:1, -1:1)))
        faces = [CartesianIndex(I, d) for d in 1:3 for I in far if !liquid(sd, I, d) && near(I, d)]
        @test length(faces) > 100
        @test maximum(abs(ul[F] - ulin[F]) for F in faces) < 1e-12     # exact for a linear field
        # convection in the liquid does not see the gas
        conv(v, improved) = (f = NS.vectorfield(setup); vb = adapt(backend, v); explicit_terms!(f, vb, sdf, fill!(copy(ρ_eff), 1e30), setup, scr; params);
            improved && liquid_convection!(f, vb, sdf, box, setup, scr); Array(f))
        ref, new, old = conv(ulin, false), conv(ukink, true), conv(ukink, false)
        cut = [CartesianIndex(I, d) for d in 1:3 for I in far if liquid(sd, I, d) && any(e -> !liquid(sd, I + e, d), CartesianIndices((-1:1, -1:1, -1:1)))]
        @test maximum(abs(new[F] - ref[F]) for F in cut) < 1e-9 * maximum(abs(ref[F]) for F in cut)
        @test maximum(abs(old[F] - ref[F]) for F in cut) > 0.1 * maximum(abs(ref[F]) for F in cut)   # the original method does
        # moving bubble: newly wetted faces take the liquid velocity, all others keep theirs
        sdf_old = copy(sdf); Bub.centr[3] += 0.4 * scr.Δz
        _, r_hi = update_distance!(sdf, Bub, Precomp_SH, setup, scr)
        sn = Array(sdf); un = adapt(backend, ukink)
        wet_new_faces!(un, sdf, sdf_old, bubble_box(Bub, r_hi, setup, scr), setup, scr); un = Array(un)
        fresh = [CartesianIndex(I, d) for d in 1:3 for I in far if liquid(sn, I, d) && !liquid(sd, I, d)]
        @test length(fresh) > 10
        @test maximum(abs(un[F] - ulin[F]) for F in fresh) < 1e-12
        un[fresh] .= ukink[fresh]
        @test un == ukink
    end
end

@testset "volume and restart" begin
    case = merge(case_rise(), (; dt = 2e-5))
    a = gpu_init(case); run_case!(gpu_step!, a, 200)
    @test volume((; r = a.Precomp_SH.Y * a.U.c)) ≈ a.Bub.V rtol = 1e-13
    @test 0 < a.scr.volume_removed[1] < 0.02
    # no hidden state: continuing from u, c and centroid gives the same result
    state = (; u = Array(a.U.u), c = copy(a.U.c), centr = copy(a.U.centr))
    b = gpu_init(case; state, abstol = 0.0, reltol = 1e-12); c = gpu_init(case; state, abstol = 0.0, reltol = 1e-12)
    rb = run_case!(gpu_step!, b, 40)
    half = run_case!(gpu_step!, c, 20).state
    c2 = gpu_init(case; state = half, abstol = 0.0, reltol = 1e-12)
    rc = run_case!(gpu_step!, c2, 20)
    e = compare_states(rc.state, rb.state, case.R)
    println("restart: ", e)
    @test e.u < 1e-7 && e.c < 1e-9 && e.centr < 1e-9
end
