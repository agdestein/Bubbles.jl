# Time step restrictions of thesis section 4.2.7 (docs/dev/METHOD.md).

"""
Limits on the time step for cell size `Δ` (uniform) and velocity scale `umax` (per direction).
`tang`: largest tangential velocity at the interface.
"""
function time_step_limits(params, Δ, σ; umax, tang = umax)
    (; densities, viscosities, gravity) = params
    ρl, ρg = densities.liquid, densities.gas
    g = maximum(abs, gravity)
    return (;
        advection = Δ / 3umax,                                                              # (4.34)
        viscous = Δ^2 / (6 * max(viscosities.liquid, viscosities.gas)),                     # (4.35)
        gravity = g > 0 ? sqrt(Δ / g) : Inf,                                                # (4.36)
        capillary_min_density = sqrt(min(ρl, ρg) * Δ^3 / (2π * σ)),                         # (4.37), not used
        capillary = Δ / (sqrt(2π * σ / ((ρl + ρg) * Δ)) + tang),                            # (4.38)
        # Not in the thesis: explicit viscous stress of the viscous phase on a cut face, whose density
        # can approach that of the light phase. RK3 needs 2μ/(ρΔ²) Δt < 2.51.
        viscous_cut_face = 1.25 * min(ρl, ρg) * Δ^2 / max(ρl * viscosities.liquid, ρg * viscosities.gas),
    )
end

"""
Time step for production: half the smallest thesis limit, the limit for viscosity on cut faces, and at most
`dtmax` for accuracy.
"""
function production_time_step(limits; dtmax = 1e-5)
    (; advection, viscous, gravity, capillary, viscous_cut_face) = limits
    dt = min(dtmax, min(advection, viscous, gravity, capillary) / 2, viscous_cut_face)
    return round(dt * (1 + 1e-12), RoundDown; sigdigits = 2)
end
