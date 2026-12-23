function p_jump_mat(f, sdf, Bub, Precomp_SH, setup)
    (; Iu, Δu) = setup
    (; densities) = getparams()

    jumps = similar(f)
    fill!(jumps, 0.0)
    ρ_eff = similar(f)
    fill!(ρ_eff, densities.liquid)  # for boundary values (I **not** in Iu[dim])

    AK.foreachindex(f) do ilin
        II = CartesianIndices(f)[ilin]
        i, j, k, dim = II.I
        I = CartesianIndex(i, j, k)
        I in Iu[dim] || return nothing

        u_point = setup.xu[dim][dim][II.I[dim]]
        
        if u_point > 0 && u_point < maximum(setup.x[dim]) && sdf[i,j,k] * sdf[right(I,dim,1)] < 0
            x_surf = [setup.xu[dim][1][i], setup.xu[dim][2][j], setup.xu[dim][3][k]]
            # x_surf[dim] = x_surf[dim] - 
            #         (setup.xp[dim][II.I[dim]+1] - setup.xp[dim][II.I[dim]]) / (sdf[right(I,dim,1)] - sdf[I]) * sdf[I]
            frac_left = abs(sdf[I]) / (abs(sdf[I]) + abs(sdf[right(I,dim,1)]))
            x_surf[dim] = setup.xp[dim][II.I[dim]] + frac_left * (setup.xp[dim][II.I[dim]+1] - setup.xp[dim][II.I[dim]]) 

            _, ϕ_surf, θ_surf = cart2spc(x_surf[1] - Bub.centr[1], x_surf[2] - Bub.centr[2], x_surf[3] - Bub.centr[3])
            (; Y, dY_dϕ, dY_dθ, d²Y_dϕ², d²Y_dθdϕ, d²Y_dθ², ℓs, ms, one, mone, zero) = get_SH_der2(maximum(Precomp_SH.ℓs), ϕ_surf, θ_surf)
            Precomp_SH_temp = (; ϕ = [ϕ_surf], θ = [θ_surf], Y, dY_dϕ, dY_dθ, d²Y_dϕ², d²Y_dθdϕ, d²Y_dθ², ℓs, ms, one, mone, zero)
            Dynamic_SH_temp = Y2r(Bub, Precomp_SH_temp)

            dS = surface_element(Precomp_SH_temp, Dynamic_SH_temp)
            κ = surface_curvature(Precomp_SH_temp, Dynamic_SH_temp, dS)[1]  # vector to scalar

            # add pressure jump correction to pressure gradient in momentum equation:
            # Use local face density consistent with project_vd!
            # a_face = (fractions[I] + fractions[right(I, dim, 1)]) / 2
            # ρ_face = (1 - a_face) * densities.liquid + a_face * densities.gas
            left_inside = sdf[I] < 0
            ρ_eff[II] = left_inside * (frac_left * densities.gas + (1 - frac_left) * densities.liquid) + 
                    (1 - left_inside) * (frac_left * densities.liquid + (1 - frac_left) * densities.gas)
            # p_jump = - Bub.σ * κ / Δu[dim][II.I[dim]] / ρ_eff[II]   # κ is negative (outward-facing normal)

            # `p_jump` is positive and is added to ∇p (subtracted from -∇p in momentum eqn) if left cell is liquid
            # f[II] += (1 - left_inside) * p_jump - left_inside * p_jump

            # jumps[II] = (1 - left_inside) * p_jump - left_inside * p_jump
            p_jump = - Bub.σ * κ / Δu[dim][II.I[dim]]
            jumps[II] = left_inside ? - p_jump : p_jump # signs consistent with ∇p, **not** -∇p

        else
            frac_left = abs(sdf[I]) / (abs(sdf[I]) + abs(sdf[right(I,dim,1)]))
            ρ_left = (sdf[I] < 0) ? densities.gas : densities.liquid
            ρ_right = (sdf[right(I,dim,1)] < 0) ? densities.gas : densities.liquid
            @assert ρ_left == ρ_right "interface should not cross, left, right = $((ρ_left, ρ_right))"
            ρ_eff[II] = ρ_left
        end
        return nothing
    end

    # println("ρ_eff min, max: $(minimum(ρ_eff)), $(maximum(ρ_eff))")
    return jumps, ρ_eff
end

####### Matrix-based Poisson solver and velocity projection ################################################################
# function laplacian_mat_variable_ρ(setup, ρ_eff)
#     P = NS.pad_scalarfield_mat(setup)
#     Bp = NS.bc_p_mat(setup)
#     Bu = NS.bc_u_mat(setup)
#     G = NS.pressuregradient_mat(setup)
#     M = NS.divergence_mat(setup)
#     Ω = NS.volume_mat(setup)
#     # Rinv = inv_ρ_eff_mat(setup, ρ_eff)  # accounts for variable density
#     Rinv = Diagonal(vec(adapt(Array, 1 ./ ρ_eff)))  # accounts for variable density
#     return P' * Ω * M * Rinv * Bu * G * Bp * P
# end

function psolver_direct_matrix_variable_ρ(setup, Rinv, scr) # ; kwargs...
    (; x, Np, Ip, boundary_conditions, backend) = setup 
    (; Left, Right, LeftReduced, RightReduced, LeftPin, RightPin, cache) = scr
    T = eltype(x[1])
    # asymm = norm(Lp - Lp', 1)/norm(Lp, 1)  # relative asymmetry, check before using conjugate gradient
    # @info "Laplacian relative asymmetry" asymm
    # L0 = NS.laplacian_mat(setup) # original, non-variable ρ, for comparison
    # @assert sign(sum(diag(Lp))) == sign(sum(diag(L0))) "Laplacian has flipped definiteness"

    # Without a PressureBC on any side the pressure is only defined up to a constant (all-Neumann),
    # so the full Poisson matrix is singular. We then "pin" one pressure DOF (p[pin] = 0) and drop
    # its row AND column, leaving an SPD reduced system of size N-1 for CG/AMG.
    isdefinite = any(bc -> bc[1] isa NS.PressureBC || bc[2] isa NS.PressureBC, boundary_conditions.u)
    ftemp = fill!(similar(x[1], prod(Np)), 0)
    ptemp = fill!(similar(x[1], prod(Np)), 0)
    needzeromean = !isdefinite
    pin = needzeromean ? cache.pin : nothing
    @assert cache.pin == pin "AMG cache pressure pin does not match the pressure boundary conditions"
    keep = cache.keep  # all DOFs except `pin` (or 1:N when unpinned)
    # Contiguous work vectors for the reduced system. Do NOT pass `view(v, keep)` to CG: a view
    # with an index vector is not a strided array, so `mul!(y, A, x)` falls back to the generic
    # dense matvec that calls A[i,j] for every entry: O(N²) per CG iteration.
    bred = similar(ftemp, length(keep))
    xred = similar(ptemp, length(keep))

    # The matrix depends on ρ_eff, so it is reassembled on every call; only the sparsity
    # patterns of Left/Right (and their pinned slices) are precomputed in `scr`.
    if pin === nothing
        Lp = NS.sparseadapt(backend, Left * Rinv * Right)
        # Symmetry check + explicit symmetrization disabled for speed (~1.3 s per solve at n=100):
        # Left*Rinv*Right is symmetric by construction up to round-off, and CG only needs mul!.
        # maximum(abs, Lp - Lp') < sqrt(eps(T)) * maximum(abs, Lp) || error("Matrix not symmetric")
        # Lp = @. (Lp + Lp') / 2
        Ared = sparse(-Lp)
        pinned_row = nothing
    else
        # Lp[keep, keep] assembled directly, without forming the full N×N Laplacian.
        Lpred = LeftReduced * Rinv * RightReduced
        Lpred = NS.sparseadapt(backend, Lpred)
        # Disabled for speed, see unpinned branch above.
        # maximum(abs, Lpred - Lpred') < sqrt(eps(T)) * maximum(abs, Lpred) || error("Reduced matrix not symmetric")
        # Lpred = @. (Lpred + Lpred') / 2
        Ared = sparse(-Lpred)  # -Lp is positive (semi)definite, as CG requires
        # Row `pin` of -Lp restricted to the kept columns (symmetrized like Ared). The pinned
        # equation is not solved by CG; it is only used afterwards to check the residual.
        pinned_row = vec(-(
            LeftPin * Rinv * RightReduced +
            adjoint(LeftReduced * Rinv * RightPin)
        ) / 2)
    end

    function psolve!(p)
        # RHS for CG is exactly the interior pressure RHS currently stored in p[Ip].
        rhs_view = view(view(p, Ip), :)
        copyto!(view(ftemp, :), rhs_view)
        # Singular case: the RHS must sum to zero (compatibility). Removing the mean guarantees
        # this, so the dropped pinned equation is then satisfied automatically.
        needzeromean && (ftemp .-= sum(ftemp) / length(ftemp))

        fill!(ptemp, zero(T))  # also sets p[pin] = 0
        @assert length(ftemp) == prod(Np)
        @assert length(rhs_view) == length(ftemp) "CG RHS length mismatch with interior pressure RHS"
        bred .= view(ftemp, keep)  # gather into contiguous buffers (see comment above)
        fill!(xred, zero(T))
        if cache.needs_rebuild
            # Window shift moved the interface a full cell relative to the stale AMG hierarchy,
            # which would leave CG unconverged at maxiter. Rebuild from the current matrix first.
            @info "Rebuilding AMG preconditioner after window shift" cg_calls = cache.n_calls
            new_cache = init_AMGCache(Symmetric(Ared))
            cache.ml = new_cache.ml
            cache.Pl = new_cache.Pl
            cache.last_rebuild_call = cache.n_calls
            cache.needs_rebuild = false
        end
        println("Start CG solve")
        _, hist = IS.cg!(
            xred,
            Ared,
            bred;
            Pl = cache.Pl,
            abstol = T(scr.abstol),
            reltol = T(scr.reltol),
            maxiter = 1000,
            log = true,
        )
        println("CG solve finished")
        view(ptemp, keep) .= xred  # scatter back; ptemp[pin] stays 0

        if pin !== nothing
            # Residual of the dropped equation: (-Lp x)[pin] - b[pin], with x[pin] = 0.
            pinned_residual = dot(pinned_row, xred) - ftemp[pin]
            rhs_norm = norm(bred)
            residual_tolerance = T(10) * (T(1e-12) + T(1e-8) * rhs_norm)
            @info "Pinned pressure equation residual" pinned_index = pin abs_residual = abs(pinned_residual) rhs_norm relative_residual = abs(pinned_residual) / max(rhs_norm, eps(T)) tolerance = residual_tolerance
            if !isfinite(pinned_residual) || abs(pinned_residual) > residual_tolerance
                @warn "Pinned pressure equation is not satisfied; check RHS compatibility and CG convergence" pinned_index = pin pinned_residual residual_tolerance cg_converged = hist.isconverged cg_iters = hist.iters
            end
        end

        ptemp .*= -one(T)  # solve (-Lp) x = rhs -> physical pressure is p = -x
        cache.n_calls += 1

        # No zero-mean shift: the gauge is fixed by p[pin] = 0 (only ∇p enters the projection).

        copyto!(view(view(p, Ip), :), view(ptemp, :))

        if hist.iters > 20 # && cache.n_calls - cache.last_rebuild_call >= 5
            @info "Rebuilding AMG preconditioner after slow CG convergence" cg_iters = hist.iters cg_calls = cache.n_calls
            # Ared is already reduced, so no pin here; keep the original cache.pin/keep.
            new_cache = init_AMGCache(Symmetric(Ared))
            cache.ml = new_cache.ml
            cache.Pl = new_cache.Pl
            cache.last_rebuild_call = cache.n_calls
        else
            @info "Not rebuilding" cg_iters = hist.iters cg_calls = cache.n_calls last_rebuild_call = cache.last_rebuild_call
        end
        return hist
    end
end

function poisson_var_ρ_mat!(p, jumps, ρ_eff, setup, u, a, dt, stage, scr)
    (; Ip) = setup
    (; Left, Bu) = scr

    Rinv = Diagonal(vec(1 ./ ρ_eff))
    jump_vec = vec(jumps)

    # P = NS.pad_scalarfield_mat(setup); Bp = NS.bc_p_mat(setup)
    # Bu = NS.bc_u_mat(setup); G = NS.pressuregradient_mat(setup)
    # M = NS.divergence_mat(setup); Ω = NS.volume_mat(setup)

    # RHS:
    u_vec = vec(u)
    div_jump = Left * Rinv * jump_vec
    rhs = (Left * Bu * u_vec) ./ (a[stage] * dt) .+ div_jump

    # println("min, max ρ_eff: $(minimum(ρ_eff)), $(maximum(ρ_eff))")
    # println("min, max jump: $(minimum(jump_vec)), $(maximum(jump_vec))")

    # # check: jump divergence should be zero-mean:
    # @info "jump divergence mean:" abs(sum(div_jump))
    # @info "1e-10 * norm:" 1e-10 * norm(div_jump)
    # @assert abs(sum(div_jump)) < 1e-10 * norm(div_jump) "jump not zero-mean, sign error? (rhs must be orthogonal to nullspace of Lp: sum to zero over interior)"

    # load rhs to p over Ip:
    @assert length(rhs) == length(setup.Ip)
    copyto!(view(p, Ip), rhs)
    psolver = psolver_direct_matrix_variable_ρ(setup, Rinv, scr)    # abstol = 1e-12, reltol = 1e-12, maxiter = 1000
    hist = psolver(p)

    return Rinv, jump_vec, hist
end

# function project_var_ρ_mat!(u, p, Rinv, jump_vec, setup, a, dt, stage, scr)
#     (; N, dimension, Ip) = setup 
#     D = dimension()
#     (; Right, gp) = scr

#     # u_vec = vec(adapt(Array, u))
#     # p_vec = vec(view(p, Ip))
#     mul!(vec(gp), Right, vec(view(p, Ip))) # gradient on velocity grid, without jump
#     println("Finished pressure gradient computation")
#     # corr = Rinv * (gp .- jump_vec)
#     u .= reshape(vec(u) .- (a[stage] * dt) .* (Rinv * (vec(gp) .- jump_vec)), N..., D)
#     return nothing
# end

function project_var_ρ_mat!(u, p, ρ_eff, jumps, setup, a, dt, stage, scr)
    (; flux) = scr
    project_var_ρ!(u, p, ρ_eff, jumps, a[stage] * dt, flux, setup)
    return nothing
end

"""
Perform one time step for the total state `U = (; u, x)`, where
`u` is the velocity field and `x` are the control points defining the bubble.
Wray's low-storage RK3 method is used, which only relies on two 
temporary registers `F` and `U0` (same size as `U`).
In addition, we need a pressure register `p` and a surface tension register `tension`.
"""
function rk3step_SH_mat!(F, U0, U, t, dt, fractions, sdf, p, setup, Bub, Precomp_SH; ρ_eff, jumps, ψ, scr, velocity_map=map_velocity_cubic, params=getparams())
    # RK coefficients
    a = 8 / 15, 5 / 12, 3 / 4
    b = 1 / 4, 0.0
    rk_c = 0.0, 8 / 15, 2 / 3
    nstage = length(a)

    # (; Ip, dimension, N) = setup
    # D = dimension()

    # Update current solution
    t0 = t
    foreach(copyto!, U0, U)

    # @info "#Julia threads:" Threads.nthreads()

    # RK3 substeps
    for i in 1:nstage
        Dynamic_SH = Y2r(Bub, Precomp_SH)
        # println("coefs: $(Bub.c)")
        vol = volume(Dynamic_SH)
        println("volume change [%]: $((vol/(4/3* π *Bub.R^3) - 1.0)*100)")
        # Apply right-hand side function to current state U, put in F
        compute_fractions_SH!(fractions, sdf, Bub, Precomp_SH, setup) # Current phase fractions

        potential_and_var_ρ!(ψ, jumps, ρ_eff, sdf, Bub, Precomp_SH, setup; params)

        fill!(F.u, 0) # Initialize with 0
        # NS.convectiondiffusion!(F.u, U.u, setup, viscosity) # This adds to existing force
        convectiondiffusion_nonconstant_SH!(F.u, U.u, sdf, ρ_eff, setup; params) # This adds to existing force
        # NS.applypressure!(F.u, p, setup) # already inside `project!`
        # tension = surface_tension(Precomp_SH, Dynamic_SH, Bub.σ)
        # println(tension[1, 1:end])

        # jumps, ρ_eff = p_jump_mat(F.u, sdf, Bub, Precomp_SH, setup)
        # map_surface_tension!(F.u, setup, tension, Dynamic_SH.r, Precomp_SH.ϕ, Precomp_SH.θ, Bub, fractions)
        applygravity!(F.u; params)
        # apply_effective_gravity!(F.u, ρ_eff, setup)
        xcub, ycub, zcub = spc2cart(Dynamic_SH.r, Precomp_SH.ϕ, Precomp_SH.θ)
        xcub .= xcub .+ Bub.centr[1]
        ycub .= ycub .+ Bub.centr[2]
        zcub .= zcub .+ Bub.centr[3] 
        # u_cub = map_velocity(U.u, setup, xcub, ycub, zcub)
        u_cub = velocity_map(U.u, setup, xcub, ycub, zcub)

        # for testing surface divergence (solenoidal interpolation necessary or not)
        # flux = surface_flux(Precomp_SH, Dynamic_SH, u_cub)
        # coef_rate = 4 * π / length(Precomp_SH.ϕ) * Dynamic_SH.r.^2 
        # @info "bubble surface flux" stage = i outward_flux = flux relative_volume_rate = flux / vol
        ######################
        dc_dt, dcentr_dt = time_step(Bub, Precomp_SH, Dynamic_SH, u_cub, vol)

        # Evolve U: flow field
        t = t0 + rk_c[i] * dt
        @. U.u = U0.u + a[i] * dt * F.u
        NS.apply_bc_u!(U.u, t, setup)

        # div_pre_l2, div_pre_linf = divergence_stats!(scr.divbuf, U.u, setup)


        # BLAS.set_num_threads(6)
        ################## pressure solve:
        Rinv, jump_vec, hist = poisson_var_ρ_mat!(p, jumps, ρ_eff, setup, U.u, a, dt, i, scr)
        # println("Finished Poisson pressure solve")

        # velocity projection to ensure divergence free-ness:
        project_var_ρ_mat!(U.u, p, ρ_eff, jumps, setup, a, dt, i, scr)
        # println("Finished velocity projection")
        NS.apply_bc_u!(U.u, t, setup)
        # println("Setting up divergence stats")

        # div_post_l2, div_post_linf = divergence_stats!(scr.divbuf, U.u, setup)
        # cg_res = isempty(hist[:resnorm]) ? eltype(U.u)(NaN) : last(hist[:resnorm])
        # @info "projection (matrix)" stage = i cg_iters = hist.iters cg_converged = hist.isconverged cg_resnorm = cg_res div_pre_l2 = div_pre_l2 div_post_l2 = div_post_l2 div_pre_linf = div_pre_linf div_post_linf = div_post_linf
        ##################################################################################
        # BLAS.set_num_threads(1)     # avoid oversubscription of threads, competing with julia Threads
        # div_pre_l2, div_pre_linf = divergence_stats!(divbuf, U.u, setup)
        # u_before_proj = copy(U.u)
        # proj_stats = project_vd!(U.u, sdf, jumps, dt, setup; psolver, p)
        # div_post_l2, div_post_linf = divergence_stats!(divbuf, U.u, setup)
        # du_proj = U.u .- u_before_proj
        # du_proj_l2 = sqrt(sum(abs2, du_proj))
        # @info "divergence monitor" stage = i pre_l2 = div_pre_l2 pre_linf = div_pre_linf post_l2 = div_post_l2 post_linf = div_post_linf solver_iter = proj_stats.iter solver_rr0 = proj_stats.rr0 solver_rr = proj_stats.rr proj_method = proj_stats.method solver_converged = proj_stats.converged du_proj_l2 = du_proj_l2
        
        
        # Evolve U: bubble
        @. U.c = U0.c + a[i] * dt * dc_dt
        @. U.centr = U0.centr + a[i] * dt * dcentr_dt

        # Evolve U0
        # Skip for last iter
        if i < nstage
            # @. U0.u += b[i] * dt * F.u
            @. U0.u += (b[i] / a[i]) * (U.u - U0.u)
            @. U0.c += b[i] * dt * dc_dt
            @. U0.centr += b[i] * dt * dcentr_dt
        end

        # Fill boundary values at new time
        NS.apply_bc_u!(U.u, t, setup)
    end

    # # Enforce volume conservation after each full step:
    # Dynamic_SH = Y2r(Bub, Precomp_SH)
    # scale = ((4/3* π *Bub.R^3) / volume(Dynamic_SH))^(1 / 3)
    # @. U.c *= scale

    # Window shifting: check whether bubble centroid has moved up a cell
    if U.centr[3] > scr.centroid0[3] + setup.Δ[3][1]  # assuming uniform grid
        @info "Bubble centroid moved up a cell, shifting window" old_centr = scr.centroid0 new_centr = U.centr
        U.centr[3] -= setup.Δ[3][1]  # shift bubble centroid down by one cell
        # Add scratch temporary u if ever on GPU!
        @views U.u[:, :, 2:end-2, :] .= U.u[:, :, 3:end-1, :]   # shift velocity field down by one cell, don't touch ghost cells
        # New top interior layer: keep the pre-shift top-layer values (zero-gradient closure).
        # NOTE: do NOT linearly extrapolate here (2*u[end-2] - u[end-3]): each shift then fabricates
        # the new layer from the previously fabricated one, an amplifying recurrence that grew the
        # top-layer velocity exponentially (~x18 over 20 shifts) and eventually destroyed the run.
        # Zero-gradient is the non-amplifying approximation of the decaying far-field disturbance;
        # with a taller domain (bubble top far from the wall), quiescent inflow u .= 0 is the
        # physically exact far-field closure.
        @views U.u[:, :, end-1, :] .= U.u[:, :, end-2, :]
        NS.apply_bc_u!(U.u, t, setup)
        scr.cache.needs_rebuild = true  # density field shifted a cell; stale AMG preconditioner stalls CG
    end
    # Full time step
    t = t0 + dt

    return nothing
end