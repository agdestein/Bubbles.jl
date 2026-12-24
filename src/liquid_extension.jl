# Liquid velocity across the interface (docs/dev/METHOD.md).
#
# The velocity is continuous at the interface, but its normal derivative is not: the gas follows its own,
# 800 times lighter, dynamics. Two parts of the original method mixed the two at full liquid density:
# - convection on liquid faces took fluxes from gas velocities;
# - a face passed by the interface kept its gas velocity when it became liquid.
# Both now use the liquid velocity, extrapolated linearly over the interface.
# A face is liquid if the mean signed distance of its two cells is positive.

@inline _face_distance(sdf, I, d) = @inbounds sdf[I] + sdf[I+_e(d)]

@kernel function _copy_known!(w, known, @Const(u), @Const(sdf), @Const(sdf_old), offset)
    i, j, k, d = @index(Global, NTuple)
    I = CartesianIndex(i + offset[1], j + offset[2], k + offset[3])
    @inbounds known[I, d] = _face_distance(sdf, I, d) > 0 && _face_distance(sdf_old, I, d) > 0
    @inbounds w[I, d] = u[I, d]
end

"One layer: linear extrapolation along the grid and diagonal directions that lead into the liquid."
@kernel function _extend_layer!(w, known_w, @Const(u), @Const(known), @Const(sdf), offset)
    i, j, k, d = @index(Global, NTuple)
    I = CartesianIndex(i + offset[1], j + offset[2], k + offset[3])
    T = eltype(u)
    s, sw = zero(T), zero(T)
    @inbounds if !known[I, d]
        for ek in -1:1, ej in -1:1, ei in -1:1
            e = CartesianIndex(ei, ej, ek)
            if e != zero(e) && known[I+e, d] && known[I+2e, d]
                # weight: squared slope of the distance, over the squared length of the direction
                slope = _face_distance(sdf, I + e, d) - _face_distance(sdf, I, d)
                if slope > 0
                    q = (slope / (ei^2 + ej^2 + ek^2))^2
                    s += q * (2u[I+e, d] - u[I+2e, d])
                    sw += q
                end
            end
        end
    end
    @inbounds w[I, d] = sw > 0 ? s / sw : u[I, d]
    @inbounds known_w[I, d] = known[I, d] || sw > 0
end

"""
Liquid velocity `ext.u`: `u` on liquid faces, extrapolated on the first two layers of other faces.
Known faces are liquid for both `sdf` and `sdf_old`. `box`: cells around the bubble; only valid there.
"""
function extend_liquid!(ext, u, sdf, sdf_old, box, backend)
    # `known` must be right two cells beyond the layers that are computed
    outer = map((b, n) -> max(first(b) - 4, 1):min(last(b) + 4, n - 1), box, size(sdf))
    inner = map((b, n) -> max(first(b) - 2, 3):min(last(b) + 2, n - 3), box, size(sdf))
    off(b) = map(r -> first(r) - 1, b)
    _copy_known!(backend)(ext.u, ext.known, u, sdf, sdf_old, off(outer); ndrange = (length.(outer)..., 3))
    _copy_known!(backend)(ext.w, ext.known_w, u, sdf, sdf_old, off(outer); ndrange = (length.(outer)..., 3))
    _extend_layer!(backend)(ext.w, ext.known_w, ext.u, ext.known, sdf, off(inner); ndrange = (length.(inner)..., 3))
    _extend_layer!(backend)(ext.u, ext.known, ext.w, ext.known_w, sdf, off(inner); ndrange = (length.(inner)..., 3))
    return ext.u
end

"Convective flux uᵢuⱼ, at the same places as in `_stress`."
@inline function _convective_flux(u, ::Val{i}, ::Val{j}, I) where {i,j}
    @inbounds i == j && return ((u[I-_e(i), i] + u[I, i]) / 2)^2
    @inbounds return (u[I, i] + u[I+_e(j), i]) / 2 * ((u[I, j] + u[I+_e(i), j]) / 2)
end
@inline function _convection(u, h1, ::Val{i}, I) where {i}
    s = zero(eltype(u))
    Base.Cartesian.@nexprs 3 j -> begin
        Ia_j = i == j ? I : I - _e(j)
        Ib_j = i == j ? I + _e(j) : I
        s += (_convective_flux(u, Val(i), Val(j), Ib_j) - _convective_flux(u, Val(i), Val(j), Ia_j)) * h1[j]
    end
    return s
end

"Replace the convection on liquid faces around the bubble by that of the extended liquid velocity `ul`."
@kernel function _liquid_convection!(f, @Const(u), @Const(ul), @Const(sdf), Iu, h1, offset)
    i0, j0, k0 = @index(Global, NTuple)
    I = CartesianIndex(i0 + offset[1], j0 + offset[2], k0 + offset[3])
    Base.Cartesian.@nexprs 3 d -> begin
        if I in Iu[d] && _face_distance(sdf, I, d) > 0
            @inbounds f[I, d] += _convection(u, h1, Val(d), I) - _convection(ul, h1, Val(d), I)
        end
    end
end

"Faces that became liquid since `sdf_old` take the extended liquid velocity."
@kernel function _wet_new_faces!(u, @Const(ul), @Const(sdf), @Const(sdf_old), offset)
    i, j, k, d = @index(Global, NTuple)
    I = CartesianIndex(i + offset[1], j + offset[2], k + offset[3])
    @inbounds if _face_distance(sdf, I, d) > 0 && !(_face_distance(sdf_old, I, d) > 0)
        u[I, d] = ul[I, d]
    end
end

function liquid_convection!(f, u, sdf, box, setup, scr)
    (; backend, Iu) = setup
    ul = extend_liquid!(scr.ext, u, sdf, sdf, box, backend)
    cells = map((b, n) -> max(first(b) - 1, 2):min(last(b) + 1, n - 1), box, size(sdf))
    _liquid_convection!(backend)(f, u, ul, sdf, Iu, scr.h1, map(b -> first(b) - 1, cells); ndrange = length.(cells))
    return f
end

function wet_new_faces!(u, sdf, sdf_old, box, setup, scr)
    ul = extend_liquid!(scr.ext, u, sdf, sdf_old, box, setup.backend)
    cells = map((b, n) -> max(first(b) - 1, 2):min(last(b) + 1, n - 1), box, size(sdf))
    _wet_new_faces!(setup.backend)(u, ul, sdf, sdf_old, map(b -> first(b) - 1, cells); ndrange = (length.(cells)..., 3))
    return u
end
