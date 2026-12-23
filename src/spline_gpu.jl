# Tricubic B-spline interpolation of the staggered velocity to surface points, on any backend.
# Same interpolant as `map_velocity_cubic` (Interpolations.jl: cubic B-spline, zero second derivative
# at the first and last grid point, constant extrapolation).
#
# In one direction, the coefficients c₀ ... cₙ₊₁ satisfy (cᵢ₋₁ + 4cᵢ + cᵢ₊₁)/6 = fᵢ. The end condition
# c₀ - 2c₁ + c₂ = 0 gives c₁ = f₁ and cₙ = fₙ, so a tridiagonal system remains for c₂ ... cₙ₋₁.

"Solve the tridiagonal systems along direction `dir` (Thomas algorithm, one line per work item), in place."
@kernel function _spline_lines!(c, @Const(w), ::Val{dir}, n) where {dir}
    J = @index(Global, NTuple)   # the two other space directions and the velocity component
    at(i) = dir == 1 ? CartesianIndex(i, J[1], J[2], J[3]) :
            dir == 2 ? CartesianIndex(J[1], i, J[2], J[3]) : CartesianIndex(J[1], J[2], i, J[3])
    @inbounds begin
        prev = c[at(1)]
        for i in 2:n-1
            f = 6 * c[at(i)]
            i == n - 1 && (f -= c[at(n)])
            prev = (f - prev) * w[i]
            c[at(i)] = prev
        end
        for i in n-2:-1:2
            prev = c[at(i)] - w[i] * prev
            c[at(i)] = prev
        end
    end
end

"Elimination weights 1/(4 - wᵢ₋₁) of the constant-coefficient system; w₁ = 0."
function _spline_weights(T, n)
    w = zeros(T, n)
    for i in 2:n-1
        w[i] = 1 / (4 - w[i-1])
    end
    return w
end

@inline _bspline(t) = ((1 - t)^3 / 6, 2 / 3 - t^2 + t^3 / 2, 2 / 3 - (1 - t)^2 + (1 - t)^3 / 2, t^3 / 6)

"Coefficient with the ghost values c₀ = 2c₁ - c₂ and cₙ₊₁ = 2cₙ - cₙ₋₁ in every direction."
@inline _ghost(i, n) = i == 0 ? ((1, 2), (2, -1)) : i == n + 1 ? ((n, 2), (n - 1, -1)) : ((i, 1), (i, 0))

@kernel function _spline_eval!(ucub, @Const(c), @Const(pts), x0, h, n)
    ip, d = @index(Global, NTuple)
    T = eltype(ucub)
    # grid coordinate in [1, n] (constant extrapolation), cell index and position within the cell
    s = ntuple(e -> clamp((pts[ip, e] - x0[d][e]) / h[e] + 1, T(1), T(n[e])), Val(3))
    i0 = ntuple(e -> min(floor(Int, s[e]), n[e] - 1), Val(3))
    W = ntuple(e -> _bspline(s[e] - i0[e]), Val(3))
    v = zero(T)
    interior = all(ntuple(e -> i0[e] > 1 && i0[e] + 2 <= n[e], Val(3)))
    @inbounds for kk in 1:4, jj in 1:4, ii in 1:4
        i, j, k = i0[1] + ii - 2, i0[2] + jj - 2, i0[3] + kk - 2
        if interior
            cc = c[i, j, k, d]
        else
            cc = zero(T)
            for (k1, wk) in _ghost(k, n[3]), (j1, wj) in _ghost(j, n[2]), (i1, wi) in _ghost(i, n[1])
                cc += wi * wj * wk * c[i1, j1, k1, d]
            end
        end
        v += W[1][ii] * W[2][jj] * W[3][kk] * cc
    end
    @inbounds ucub[ip, d] = v
end

"Work arrays and grid data for `map_velocity_spline!`, for `npoint` surface points."
function spline_cache(setup, npoint)
    (; N, x, xp, backend) = setup
    T = eltype(x[1])
    xh, xph = Array.(x), Array.(xp)
    h = ntuple(e -> xh[e][3] - xh[e][2], 3)
    for e in 1:3
        all(≈(h[e]), diff(xh[e])) || error("spline_cache: uniform grid required")
    end
    # first coordinate per component and direction: faces for the component itself, centres otherwise
    x0 = ntuple(d -> ntuple(e -> d == e ? xh[e][2] : xph[e][1], 3), 3)
    return (;
        c = NS.vectorfield(setup), w = ntuple(e -> adapt(backend, _spline_weights(T, N[e])), 3), x0, h,
        pts = NS.KernelAbstractions.zeros(backend, T, npoint, 3), ucub = NS.KernelAbstractions.zeros(backend, T, npoint, 3),
    )
end

"Velocity at the points in the rows of the host array `pts`; returns a host array (npoint, 3)."
function map_velocity_spline!(cache, u, pts, setup)
    (; backend, N) = setup
    (; c, w, x0, h) = cache
    copyto!(cache.pts, pts)
    copyto!(c, u)
    _spline_lines!(backend)(c, w[1], Val(1), N[1]; ndrange = (N[2], N[3], 3))
    _spline_lines!(backend)(c, w[2], Val(2), N[2]; ndrange = (N[1], N[3], 3))
    _spline_lines!(backend)(c, w[3], Val(3), N[3]; ndrange = (N[1], N[2], 3))
    _spline_eval!(backend)(cache.ucub, c, cache.pts, x0, h, Tuple(N); ndrange = size(cache.ucub))
    return Array(cache.ucub)
end
