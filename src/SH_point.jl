# Spherical harmonics and curvature at a single point, for use inside GPU kernels:
# no allocation, no angles, no trigonometry, regular at both poles.
#
# With the unit vector (x, y, z), every real harmonic is a polynomial:
#   Yₗₘ = Πₗₘ(z) Re (x + iy)^m  (m ≥ 0),   Yₗₘ = Πₗ|m|(z) Im (x + iy)^|m|  (m < 0),
# where Pₗₘ(cos ϕ) = sin(ϕ)^m Πₗₘ(cos ϕ). Πₗₘ follows from a three-term recurrence in ℓ, whose
# coefficients are tabulated once. Normalization and ordering are those of SphericalHarmonics.jl
# (`get_SH`): index ℓ² + ℓ + m + 1.
#
# The curvature is that of the level set |x| - r(x/|x|) = 0, equal to `surface_curvature` of SH.jl.

"Recurrence tables for degrees up to `ℓₘ`: Πₘₘ = seed[m+1], Πₗₘ = a z Πₗ₋₁ₘ - b Πₗ₋₂ₘ."
function SH_tables(ℓₘ; T = Float64)
    a, b = zeros(T, (ℓₘ + 1)^2), zeros(T, (ℓₘ + 1)^2)
    seed = zeros(T, ℓₘ + 1)
    s = sqrt(1 / 4π)
    for m in 0:ℓₘ
        # orthonormal real harmonics, including the Condon-Shortley phase of the package
        m > 0 && (s *= -sqrt((2m + 1) / 2m))
        seed[m+1] = m == 0 ? s : sqrt(2) * s
        for ℓ in m+1:ℓₘ
            i = ℓ^2 + ℓ + m + 1
            a[i] = sqrt((4ℓ^2 - 1) / (ℓ^2 - m^2))
            b[i] = ℓ == m + 1 ? 0.0 : sqrt((2ℓ + 1) * ((ℓ - 1)^2 - m^2) / ((2ℓ - 3) * (ℓ^2 - m^2)))
        end
    end
    return (; a, b, seed)
end

"Radius r at the unit vector (x, y, z)."
@inline function SH_radius_point(c, tab, ℓₘ, x, y, z)
    (; a, b, seed) = tab
    T = typeof(x)
    r = zero(T)
    C, S = one(T), zero(T)     # Re, Im of (x + iy)^m
    @inbounds for m in 0:ℓₘ
        Pp, P = zero(T), seed[m+1]
        cc, cs = zero(T), zero(T)
        for ℓ in m:ℓₘ
            i0 = ℓ^2 + ℓ + 1
            if ℓ > m
                Pp, P = P, a[i0+m] * z * P - b[i0+m] * Pp
            end
            cc += c[i0+m] * P
            m > 0 && (cs += c[i0-m] * P)
        end
        r += C * cc + S * cs
        C, S = x * C - y * S, x * S + y * C
    end
    return r
end

"Radius with gradient and Hessian of the polynomial Σ c Π(z) (x + iy)^m, at (x, y, z)."
@inline function SH_radius_der2_point(c, tab, ℓₘ, x, y, z)
    (; a, b, seed) = tab
    T = typeof(x)
    o = zero(T)
    g, gx, gy, gz, gxx, gxy, gxz, gyy, gyz, gzz = o, o, o, o, o, o, o, o, o, o
    C, S, C1, S1, C2, S2 = one(T), o, o, o, o, o   # powers m, m-1, m-2
    @inbounds for m in 0:ℓₘ
        Pp, P = o, seed[m+1]
        Dp, D, Ep, E = o, o, o, o                   # first and second derivative in z
        c0, c1, c2, s0, s1, s2 = o, o, o, o, o, o   # sums for Re and Im parts
        for ℓ in m:ℓₘ
            i0 = ℓ^2 + ℓ + 1
            if ℓ > m
                ai, bi = a[i0+m], b[i0+m]
                En = ai * (2D + z * E) - bi * Ep
                Dn = ai * (P + z * D) - bi * Dp
                Pn = ai * z * P - bi * Pp
                Pp, P, Dp, D, Ep, E = P, Pn, D, Dn, E, En
            end
            cp = c[i0+m]
            c0 += cp * P; c1 += cp * D; c2 += cp * E
            if m > 0
                cn = c[i0-m]
                s0 += cn * P; s1 += cn * D; s2 += cn * E
            end
        end
        # d/dx (x+iy)^m = m (x+iy)^(m-1), d/dy = i m (x+iy)^(m-1)
        m1 = T(m); m2 = T(m * (m - 1))
        g += C * c0 + S * s0
        gx += m1 * (C1 * c0 + S1 * s0)
        gy += m1 * (C1 * s0 - S1 * c0)
        gz += C * c1 + S * s1
        h = m2 * (C2 * c0 + S2 * s0)
        gxx += h; gyy -= h
        gxy += m2 * (C2 * s0 - S2 * c0)
        gxz += m1 * (C1 * c1 + S1 * s1)
        gyz += m1 * (C1 * s1 - S1 * c1)
        gzz += C * c2 + S * s2
        C2, S2, C1, S1 = C1, S1, C, S
        C, S = x * C - y * S, x * S + y * C
    end
    return g, (gx, gy, gz), (gxx, gxy, gxz, gyy, gyz, gzz)
end

"""
Twice the mean curvature of the bubble surface in the direction of the unit vector `n`,
negative for a sphere, as `surface_curvature`.
"""
@inline function SH_curvature_point(c, tab, ℓₘ, n)
    x, y, z = n
    r, G, (hxx, hxy, hxz, hyy, hyz, hzz) = SH_radius_der2_point(c, tab, ℓₘ, x, y, z)
    Gn = G[1] * x + G[2] * y + G[3] * z
    # Surface gradient of r on the unit sphere: t = P ∇g with P = I - n nᵀ
    t = (G[1] - Gn * x, G[2] - Gn * y, G[3] - Gn * z)
    tt = t[1]^2 + t[2]^2 + t[3]^2
    Hn = (hxx * x + hxy * y + hxz * z, hxy * x + hyy * y + hyz * z, hxz * x + hyz * y + hzz * z)
    nHn = Hn[1] * x + Hn[2] * y + Hn[3] * z
    # Laplacian of r on the unit sphere, and t·Hess(r)·t (tangential part of the Hessian)
    lap = hxx + hyy + hzz - nHn - 2Gn
    Ht = (hxx * t[1] + hxy * t[2] + hxz * t[3], hxy * t[1] + hyy * t[2] + hyz * t[3], hxz * t[1] + hyz * t[2] + hzz * t[3])
    tHt = t[1] * Ht[1] + t[2] * Ht[2] + t[3] * Ht[3] - Gn * tt
    # F = |x| - r(x/|x|) at |x| = r, with ∇F = n - t/r, q = |∇F|²
    q = 1 + tt / r^2
    ΔF = 2 / r - lap / r^2
    # ∇Fᵀ Hess(F) ∇F, using Hess(|x|) = P/r and
    # Hess(r(x/|x|)) = (P H P - (n·G) P - n tᵀ - t nᵀ)/r²
    FHF = tt / r^3 - (tHt / r^2 + 2tt / r) / r^2
    return -(ΔF - FHF / q) / sqrt(q)
end
