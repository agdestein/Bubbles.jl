# The time step of `rk3step_SH_mat!` with all flow fields on the backend of `setup` (GPU or CPU).
# Same equations and order of operations; differences:
# - pressure: `multigrid_cg` (multigrid.jl) instead of assembled matrices with AMG, started from the
#   pressure of the previous stage;
# - distance function, face densities and jumps: point-wise harmonics (SH_point.jl);
# - phase fractions are not computed (only output uses them, see `solveandplot_gpu`).
# The bubble itself (Bub, Precomp_SH and the functions of SH.jl) stays on the CPU: per stage, the
# coefficients and centroid go to the device and the velocities at the surface points come back.

"Signed distance to the bubble along the ray from its centroid, as `compute_fractions_SH!`."
@kernel function _distance!(sdf, xp, c, tab, ℓₘ, centr, r_lo, r_hi, band)
    I = @index(Global, NTuple)
    @inbounds dx, dy, dz = xp[1][I[1]] - centr[1], xp[2][I[2]] - centr[2], xp[3][I[3]] - centr[3]
    rp = sqrt(dx^2 + dy^2 + dz^2)
    # Far from the interface a bound with the correct sign is enough (see `compute_fractions_SH!`)
    @inbounds sdf[I...] = rp > r_hi + band ? rp - r_hi :
                          rp < r_lo - band ? rp - r_lo : _signed_distance(c, tab, ℓₘ, dx, dy, dz)
end

@inline function _signed_distance(c, tab, ℓₘ, dx, dy, dz)
    rp = sqrt(dx^2 + dy^2 + dz^2)
    n = rp > 0 ? (dx / rp, dy / rp, dz / rp) : (zero(rp), zero(rp), one(rp))
    return rp - SH_radius_point(c, tab, ℓₘ, n...)
end

"Face densities and pressure jumps, as `potential_and_var_ρ!`."
@kernel function _face_densities!(ρ_eff, jumps, @Const(sdf), xp, xu, Δu, Iu, c, tab, ℓₘ, centr, σ, ρl, ρg)
    i, j, k, dim = @index(Global, NTuple)
    I = CartesianIndex(i, j, k)
    ρ, jump = oftype(ρg, ρl), zero(ρg)
    @inbounds if I in Iu[dim]
        left_inside = sdf[I] < 0
        if left_inside == (sdf[right(I, dim)] < 0)
            ρ = left_inside ? ρg : ρl
        else
            # bisection for the interface between the two cell centres
            a = I[dim]
            xf = (xu[dim][1][i] - centr[1], xu[dim][2][j] - centr[2], xu[dim][3][k] - centr[3])
            lo, hi = xp[dim][a] - centr[dim], xp[dim][a+1] - centr[dim]
            x1, h = lo, hi - lo
            for _ in 1:30
                mid = (lo + hi) / 2
                x = ntuple(e -> e == dim ? mid : xf[e], Val(3))
                if left_inside == (_signed_distance(c, tab, ℓₘ, x...) < 0)
                    lo = mid
                else
                    hi = mid
                end
            end
            xs = (lo + hi) / 2
            x = ntuple(e -> e == dim ? xs : xf[e], Val(3))
            rs = sqrt(x[1]^2 + x[2]^2 + x[3]^2)
            κ = SH_curvature_point(c, tab, ℓₘ, (x[1] / rs, x[2] / rs, x[3] / rs))
            frac_left = (xs - x1) / h
            ρ = left_inside ? frac_left * ρg + (1 - frac_left) * ρl : frac_left * ρl + (1 - frac_left) * ρg
            p_jump = -σ * κ / Δu[dim][a]
            jump = left_inside ? -p_jump : p_jump   # signs consistent with ∇p, **not** -∇p
        end
    end
    @inbounds ρ_eff[I, dim] = ρ
    @inbounds jumps[I, dim] = jump
end

# Kernels over cells instead of `AK.foreachindex` over linear indices (much faster on a GPU) ####

"""
Explicit terms: convection, diffusion and gravity, as `convectiondiffusion_nonconstant_SH!` followed by
`applygravity!`, with the stresses of NS.jl and `diffstress_var_ρ` for a uniform grid.
Overwrites `f` (interior cells; zero on faces without a velocity unknown).
"""
@kernel function _explicit_terms!(f, @Const(u), @Const(sdf), @Const(ρ_eff), Iu, h1, μl, μg, iμl, iμg, g)
    I = @index(Global, Cartesian) + oneunit(CartesianIndex{3})
    @inbounds begin
        f[I, 1] = _explicit_term(u, sdf, ρ_eff, Iu, h1, μl, μg, iμl, iμg, g, Val(1), I)
        f[I, 2] = _explicit_term(u, sdf, ρ_eff, Iu, h1, μl, μg, iμl, iμg, g, Val(2), I)
        f[I, 3] = _explicit_term(u, sdf, ρ_eff, Iu, h1, μl, μg, iμl, iμg, g, Val(3), I)
    end
end

@inline function _explicit_term(u, sdf, ρ_eff, Iu, h1, μl, μg, iμl, iμg, g, ::Val{i}, I) where {i}
    I in Iu[i] || return zero(eltype(u))
    c1, d1 = _stress_difference(u, sdf, h1, μl, μg, iμl, iμg, Val(i), Val(1), I)
    c2, d2 = _stress_difference(u, sdf, h1, μl, μg, iμl, iμg, Val(i), Val(2), I)
    c3, d3 = _stress_difference(u, sdf, h1, μl, μg, iμl, iμg, Val(i), Val(3), I)
    @inbounds return -(c1 + c2 + c3) + (d1 + d2 + d3) / ρ_eff[I, i] + g[i]
end

"Differences over direction `j` of the convective flux uᵢuⱼ and the viscous stress τᵢⱼ, over h."
@inline function _stress_difference(u, sdf, h1, μl, μg, iμl, iμg, ::Val{i}, ::Val{j}, I) where {i,j}
    Ia = i == j ? I : I - _e(j)
    Ib = i == j ? I + _e(j) : I
    ca, da = _stress(u, sdf, h1, μl, μg, iμl, iμg, Val(i), Val(j), Ia)
    cb, db = _stress(u, sdf, h1, μl, μg, iμl, iμg, Val(i), Val(j), Ib)
    return (cb - ca) * h1[j], (db - da) * h1[j]
end

"Convective flux and viscous stress at the centre of cell I (i = j) or at the edge right of I in i and j."
@inline function _stress(u, sdf, h1, μl, μg, iμl, iμg, ::Val{i}, ::Val{j}, I) where {i,j}
    @inbounds if i == j
        a, b = u[I-_e(i), i], u[I, i]
        μ_eff = sdf[I] < 0 ? μg : μl
        um = (a + b) / 2
        return um * um, 2μ_eff * (b - a) * h1[i]
    else
        Ii, Ij = I + _e(i), I + _e(j)
        uI, uJ, vI, vJ = u[I, i], u[Ij, i], u[I, j], u[Ii, j]
        s = (sdf[I] + sdf[Ii] + sdf[Ij] + sdf[Ii+_e(j)]) / 4
        θ = clamp(oftype(s, 0.5) - s * h1[i], zero(s), one(s))   # corner_θ_surf
        μ_eff = θ == 0 ? μl : θ == 1 ? μg : inv(θ * iμg + (1 - θ) * iμl)
        return (uI + uJ) / 2 * ((vI + vJ) / 2), μ_eff * ((uJ - uI) * h1[j] + (vJ - vI) * h1[i])
    end
end

function explicit_terms!(f, u, sdf, ρ_eff, setup, scr; params)
    (; backend, Iu, Np) = setup
    (; densities, viscosities, gravity) = params
    μl, μg = float(viscosities.liquid * densities.liquid), float(viscosities.gas * densities.gas)
    _explicit_terms!(backend)(f, u, sdf, ρ_eff, Iu, scr.h1, μl, μg, inv(μl), inv(μg), float.(gravity); ndrange = Tuple(Np))
    return f
end

"""
Right-hand side of A p = f (A = -L): minus the volume-weighted divergence of u/(a dt) + jump/ρ, as
`poisson_rhs_var_ρ!`. Faces without a velocity unknown carry no jump.
"""
@kernel function _poisson_rhs!(f, @Const(u), @Const(ρ_eff), @Const(jumps), iadt, area)
    I = @index(Global, Cartesian) + oneunit(CartesianIndex{3})
    s = zero(eltype(f))
    @inbounds for d in 1:3
        L = I - _e(d)
        s += area[d] * ((u[I, d] - u[L, d]) * iadt + (jumps[I, d] / ρ_eff[I, d] - jumps[L, d] / ρ_eff[L, d]))
    end
    @inbounds f[I] = -s
end

"u - a dt (∇p - jump)/ρ on all velocity unknowns, as `project_var_ρ!`."
@kernel function _project!(u, @Const(p), @Const(ρ_eff), @Const(jumps), adt, h1, Iu)
    I = @index(Global, Cartesian) + oneunit(CartesianIndex{3})
    @inbounds for d in 1:3
        if I in Iu[d]
            u[I, d] -= adt * ((p[I+_e(d)] - p[I]) * h1[d] - jumps[I, d]) / ρ_eff[I, d]
        end
    end
end

"Work arrays for `rk3step_SH_gpu!`. `centroid0` is the window anchor; `T`: precision of the preconditioner."
function gpu_scratch(setup, Bub, Precomp_SH, centroid0; T = Float32, abstol = 1e-12, reltol = 1e-8)
    (; backend, x) = setup
    ℓₘ = isqrt(length(Bub.c)) - 1
    spline = spline_cache(setup, length(Precomp_SH.ϕ))   # also checks that the grid is uniform
    h = spline.h
    return (;
        spline, h1 = inv.(h), area = prod(h) ./ h,
        ℓₘ, tab = adapt(backend, SH_tables(ℓₘ)), c = adapt(backend, copy(Bub.c)),
        band = 2 * maximum(d -> maximum(diff(Array(d))), x), Δz = Array(setup.Δ[3])[2],
        mg = multigrid_cg(setup; T, abstol, reltol),
        rhs = NS.scalarfield(setup),
        centroid0, iters = zeros(Int, 3),
    )
end

"Distance function, face densities and jumps for the present bubble."
function update_interface!(sdf, ρ_eff, jumps, Bub, Precomp_SH, setup, scr; params)
    (; backend, xp, xu, Δu, Iu) = setup
    (; c, tab, ℓₘ, band) = scr
    (; densities) = params
    copyto!(c, Bub.c)
    centr = Tuple(Bub.centr)
    r_lo, r_hi = radius_bounds_SH(Bub, Precomp_SH)
    _distance!(backend)(sdf, xp, c, tab, ℓₘ, centr, r_lo, r_hi, band; ndrange = size(sdf))
    _face_densities!(backend)(ρ_eff, jumps, sdf, xp, xu, Δu, Iu, c, tab, ℓₘ, centr, Bub.σ, float(densities.liquid), float(densities.gas); ndrange = size(ρ_eff))
    return nothing
end

"Solve for the pressure (initial guess in `p`) and project `u`: `poisson_var_ρ_mat!` + `project_var_ρ_mat!`."
function pressure_step!(u, p, ρ_eff, jumps, adt, setup, scr)
    (; mg, rhs, h1, area) = scr
    (; backend, Np, Iu) = setup
    update!(mg, ρ_eff)
    _poisson_rhs!(backend)(rhs, u, ρ_eff, jumps, inv(adt), area; ndrange = Tuple(Np))
    remove_mean!(rhs, setup)
    out = solve!(p, mg, rhs)
    out.converged || @warn "Pressure solver not converged" out.iters out.resnorm
    # ghost pressures are not read: walls have no velocity unknown
    _project!(backend)(u, p, ρ_eff, jumps, adt, h1, Iu; ndrange = Tuple(Np))
    return out.iters
end

"Subtract the interior mean; ghost cells must be zero and stay zero."
function remove_mean!(q, setup)
    m = sum(q) / length(setup.Ip)
    view(q, setup.Ip) .-= m
    return q
end

"""
One time step; see `rk3step_SH_mat!`. `U` = (; u, c, centr) with `u` on the device and `c`, `centr`
(shared with `Bub`) on the CPU. `scr` from `gpu_scratch`.
"""
function rk3step_SH_gpu!(F, U0, U, t, dt, sdf, p, setup, Bub, Precomp_SH; ρ_eff, jumps, scr, params = getparams())
    # RK coefficients
    a = 8 / 15, 5 / 12, 3 / 4
    b = 1 / 4, 0.0
    rk_c = 0.0, 8 / 15, 2 / 3
    nstage = length(a)
    (; ϕ, θ) = Precomp_SH

    t0 = t
    foreach(copyto!, U0, U)

    for i in 1:nstage
        # Bubble: velocity at the surface points, at the start of the stage
        Dynamic_SH = Y2r(Bub, Precomp_SH)
        pts = stack(spc2cart(Dynamic_SH.r, ϕ, θ)) .+ Bub.centr'
        u_cub = map_velocity_spline!(scr.spline, U.u, pts, setup)
        dc_dt, dcentr_dt = time_step(Bub, Precomp_SH, Dynamic_SH, u_cub, volume(Dynamic_SH))

        # Flow: explicit terms
        update_interface!(sdf, ρ_eff, jumps, Bub, Precomp_SH, setup, scr; params)
        explicit_terms!(F.u, U.u, sdf, ρ_eff, setup, scr; params)
        t = t0 + rk_c[i] * dt
        @. U.u = U0.u + a[i] * dt * F.u
        NS.apply_bc_u!(U.u, t, setup)

        # Pressure solve and projection
        scr.iters[i] = pressure_step!(U.u, p, ρ_eff, jumps, a[i] * dt, setup, scr)
        NS.apply_bc_u!(U.u, t, setup)

        # Evolve bubble
        @. U.c = U0.c + a[i] * dt * dc_dt
        @. U.centr = U0.centr + a[i] * dt * dcentr_dt

        # Evolve U0; skip for last stage
        if i < nstage
            @. U0.u += (b[i] / a[i]) * (U.u - U0.u)
            @. U0.c += b[i] * dt * dc_dt
            @. U0.centr += b[i] * dt * dcentr_dt
        end
    end

    # Window shifting, as in `rk3step_SH_mat!` (F.u is the scratch array)
    if U.centr[3] > scr.centroid0[3] + scr.Δz
        U.centr[3] -= scr.Δz
        copyto!(F.u, U.u)
        @views U.u[:, :, 2:end-2, :] .= F.u[:, :, 3:end-1, :]
        @views U.u[:, :, end-1, :] .= U.u[:, :, end-2, :]
        NS.apply_bc_u!(U.u, t, setup)
        # shift the pressure too: it is the initial guess of the next solve
        copyto!(sdf, p)
        @views p[:, :, 2:end-2] .= sdf[:, :, 3:end-1]
    end
    return nothing
end
