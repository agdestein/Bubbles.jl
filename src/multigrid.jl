# Matrix-free pressure solver for the variable-density Poisson equation: conjugate gradients
# preconditioned with one geometric multigrid V-cycle. Runs on every KernelAbstractions backend.
#
# Solves A p = f with A = -Ωₚ D(ρ⁻¹∇), i.e. minus the matrix `Left * Rinv * Right` of matrix_based.jl.
# Written per face: (A p)[I] = Σ_faces b_face (p[I] - p[neighbour]), b_face = area / (Δu ρ_eff),
# with b = 0 on walls (homogeneous Neumann pressure). A is symmetric, its nullspace the constants.
#
# Storage: all level arrays have one layer of padding, like the fields of NS.jl; `b[I, d]` is the
# face to the RIGHT of cell I in direction d. Padding always holds zeros, so kernels need no wall
# logic and dot products can run over whole arrays.
#
# Multigrid (see docs/dev/LOG.md for the tests behind these choices):
# - coarse cell = 2 x 2 x 2 fine cells (the last one is smaller if the number of cells is odd);
# - coarse face = sum of its fine faces, times 1/2 for the doubled distance between centres;
# - red-black Gauss-Seidel, ν sweeps before (red, black) and after (black, red): symmetric, so CG applies;
# - dense inverse on the coarsest grid (at most 4 x 4 x 4 cells).
# The preconditioner may use a lower precision `T` than the solution.

using KernelAbstractions: @kernel, @index, get_backend

struct MGLevel{B,X,N}
    n::N     # interior cells per direction
    b::B     # face coefficients (n .+ 2, 3)
    dinv::X  # inverse diagonal
    x::X
    r::X
end

function MGLevel(backend, T, n)
    N = n .+ 2
    field() = _zeros(backend, T, N...)
    return MGLevel(n, _zeros(backend, T, N..., 3), field(), field(), field())
end

_zeros(backend, T, n...) = fill!(NS.KernelAbstractions.allocate(backend, T, n...), zero(T))

struct MultigridCG{S,L,C,B,V}
    setup::S
    levels::L
    coarse_inv::C  # dense inverse on the coarsest level
    coarse_r::V    # its right-hand side and solution as vectors
    coarse_x::V
    b::B           # fine face coefficients in the precision of the solution
    r::Any
    q::Any
    Aq::Any
    f::Any
    ν::Int
    abstol::Float64
    reltol::Float64
    maxiter::Int
end

"""
Pressure solver for `setup` (walls or symmetry on all sides).
`T`: precision of the preconditioner. The iteration stops at `max(reltol * |f|, abstol)`.
"""
function multigrid_cg(setup; T = Float32, ν = 2, abstol = 1e-12, reltol = 1e-8, maxiter = 200)
    (; backend, Np, N, boundary_conditions) = setup
    all(bc -> all(b -> b isa Union{NS.SymmetricBC,NS.DirichletBC}, bc), boundary_conditions.u) ||
        error("multigrid_cg: only SymmetricBC and DirichletBC are implemented")
    levels = [MGLevel(backend, T, Tuple(Np))]
    while maximum(levels[end].n) > 4
        push!(levels, MGLevel(backend, T, map(n -> n > 4 ? cld(n, 2) : n, levels[end].n)))
    end
    nc = prod(levels[end].n)
    T64 = eltype(setup.x[1])
    field() = NS.scalarfield(setup)
    return MultigridCG(
        setup, levels,
        _zeros(backend, T, nc, nc), _zeros(backend, T, nc), _zeros(backend, T, nc),
        _zeros(backend, T64, N..., 3), field(), field(), field(), field(),
        ν, Float64(abstol), Float64(reltol), maxiter,
    )
end

# Kernels ##################################################################################
# Loops run over interior cells; `I = @index + 1` is the index in the padded arrays.

@inline _e(d) = CartesianIndex(d == 1, d == 2, d == 3)

"(A x)[I] without the diagonal: sum of b * neighbour."
@inline function _offdiag(b, x, I)
    @inbounds b[I, 1] * x[I+_e(1)] + b[I-_e(1), 1] * x[I-_e(1)] +
              b[I, 2] * x[I+_e(2)] + b[I-_e(2), 2] * x[I-_e(2)] +
              b[I, 3] * x[I+_e(3)] + b[I-_e(3), 3] * x[I-_e(3)]
end
@inline function _diag(b, I)
    @inbounds b[I, 1] + b[I-_e(1), 1] + b[I, 2] + b[I-_e(2), 2] + b[I, 3] + b[I-_e(3), 3]
end

@kernel function _fine_coefficients!(b, @Const(ρ_eff), Δ, Δu, n)
    J = @index(Global, Cartesian)
    i, j, k, d = Tuple(J)
    I = CartesianIndex(i + 1, j + 1, k + 1)
    @inbounds if (i, j, k)[d] < n[d]
        h = (Δ[1][i+1], Δ[2][j+1], Δ[3][k+1])
        b[I, d] = h[1] * h[2] * h[3] / h[d] / (Δu[d][I[d]] * ρ_eff[I, d])
    end
end

@kernel function _inverse_diagonal!(dinv, @Const(b))
    I = @index(Global, Cartesian) + oneunit(CartesianIndex{3})
    D = _diag(b, I)
    @inbounds dinv[I] = D > 0 ? inv(D) : zero(D)
end

"Coarse face = sum of fine faces between the two coarse cells, times 1/2 if direction `d` is coarsened."
@kernel function _coarsen_coefficients!(bc, @Const(b), n, nc)
    J = @index(Global, Cartesian)
    i, j, k, d = Tuple(J)
    c = (i, j, k)
    s = zero(eltype(bc))
    if c[d] < nc[d]
        half = nc[d] != n[d]
        ranges = ntuple(e -> e == d ? (half ? (2c[e]:2c[e]) : (c[e]:c[e])) : _children(c[e], n[e], nc[e]), Val(3))
        for kk in ranges[3], jj in ranges[2], ii in ranges[1]
            @inbounds s += b[ii+1, jj+1, kk+1, d]
        end
        half && (s /= 2)
        @inbounds bc[i+1, j+1, k+1, d] = s
    end
end
@inline _children(c, n, nc) = nc == n ? (c:c) : (2c-1:min(2c, n))
@inline _parent(i, n, nc) = nc == n ? i : (i + 1) >> 1

"Gauss-Seidel on the cells with (i + j + k + color) even."
@kernel function _smooth!(x, @Const(r), @Const(b), @Const(dinv), color, n1)
    J = @index(Global, Cartesian)
    ii, j, k = Tuple(J)
    i = 2ii - 1 + ((j + k + color + 1) & 1)
    if i <= n1
        I = CartesianIndex(i + 1, j + 1, k + 1)
        @inbounds x[I] = dinv[I] * (r[I] + _offdiag(b, x, I))
    end
end

"Restrict r - A x. After a sweep ending on color 1 the residual is zero there: only color 0 is summed."
@kernel function _restrict!(rc, @Const(x), @Const(r), @Const(b), n, nc)
    J = @index(Global, Cartesian)
    c = Tuple(J)
    s = zero(eltype(rc))
    for k in _children(c[3], n[3], nc[3]), j in _children(c[2], n[2], nc[2]), i in _children(c[1], n[1], nc[1])
        if iseven(i + j + k)
            I = CartesianIndex(i + 1, j + 1, k + 1)
            @inbounds s += r[I] + _offdiag(b, x, I) - _diag(b, I) * x[I]
        end
    end
    @inbounds rc[J+oneunit(J)] = s
end

@kernel function _prolong!(x, @Const(xc), n, nc)
    J = @index(Global, Cartesian)
    Jc = CartesianIndex(ntuple(d -> _parent(J[d], n[d], nc[d]) + 1, Val(3)))
    @inbounds x[J+oneunit(J)] += xc[Jc]
end

@kernel function _apply_A!(y, @Const(b), @Const(x))
    I = @index(Global, Cartesian) + oneunit(CartesianIndex{3})
    @inbounds y[I] = _diag(b, I) * x[I] - _offdiag(b, x, I)
end

@kernel function _coarse_solve!(x, @Const(M), @Const(r), m)
    i = @index(Global)
    s = zero(eltype(x))
    for j in 1:m
        @inbounds s += M[j, i] * r[j]   # M is symmetric
    end
    @inbounds x[i] = s
end

# Setup for a new density field ############################################################

"Update all levels for a new face density. Cheap: a few kernels and one small dense inverse."
function update!(mg::MultigridCG, ρ_eff)
    (; setup, levels, b, coarse_inv) = mg
    (; backend, Δ, Δu, Np) = setup
    _fine_coefficients!(backend)(b, ρ_eff, Δ, Δu, Tuple(Np); ndrange = (Np..., 3))
    levels[1].b .= b
    for l in eachindex(levels)
        lev = levels[l]
        if l > 1
            fine = levels[l-1]
            _coarsen_coefficients!(backend)(lev.b, fine.b, fine.n, lev.n; ndrange = (lev.n..., 3))
        end
        _inverse_diagonal!(backend)(lev.dinv, lev.b; ndrange = lev.n)
    end
    copyto!(coarse_inv, _coarse_inverse(Array(levels[end].b), levels[end].n, eltype(coarse_inv)))
    return mg
end

"Dense inverse of the coarsest operator; the constant nullspace is shifted by a rank-one term."
function _coarse_inverse(b, n, T)
    lin = LinearIndices(n)
    A = zeros(length(lin), length(lin))
    for I in CartesianIndices(n), d in 1:3
        I[d] < n[d] || continue
        i, j = lin[I], lin[I+_e(d)]
        w = Float64(b[I+oneunit(I), d])
        A[i, i] += w; A[j, j] += w; A[i, j] -= w; A[j, i] -= w
    end
    shift = tr(A) / length(lin)^2
    M = inv(cholesky!(Symmetric(A .+ shift)))
    return T.((M .+ M') ./ 2)
end

# Solve ####################################################################################

function vcycle!(mg::MultigridCG, l = 1)
    (; levels, setup, ν) = mg
    (; backend) = setup
    lev = levels[l]
    (; n, b, dinv, x, r) = lev
    if l == length(levels)
        I = CartesianIndices(map(m -> 2:m+1, n))
        copyto!(mg.coarse_r, view(r, I))
        _coarse_solve!(backend)(mg.coarse_x, mg.coarse_inv, mg.coarse_r, prod(n); ndrange = prod(n))
        copyto!(view(x, I), reshape(mg.coarse_x, n))
        return x
    end
    half = (cld(n[1], 2), n[2], n[3])
    smooth!(color) = _smooth!(backend)(x, r, b, dinv, color, n[1]; ndrange = half)
    fill!(x, 0)
    for _ in 1:ν
        smooth!(0); smooth!(1)
    end
    c = levels[l+1]
    _restrict!(backend)(c.r, x, r, b, n, c.n; ndrange = c.n)
    vcycle!(mg, l + 1)
    _prolong!(backend)(x, c.x, n, c.n; ndrange = n)
    for _ in 1:ν
        smooth!(1); smooth!(0)
    end
    return x
end

"""
Solve A p = f; `p` holds the initial guess on entry. `f` must have zeros in the ghost cells.
Returns (; iters, resnorm, converged). Only call after `update!`.
"""
function solve!(p, mg::MultigridCG, f)
    (; setup, b, r, q, Aq, levels, abstol, reltol, maxiter) = mg
    (; backend, Np) = setup
    fine = levels[1]
    n = Tuple(Np)
    clear_ghosts!(p)
    A!(y, x) = _apply_A!(backend)(y, b, x; ndrange = n)
    precondition!() = (fine.r .= r; vcycle!(mg))

    A!(Aq, p)
    @. r = f - Aq
    tol = max(reltol * _norm(f), abstol)
    res = _norm(r)
    iters = 0
    rz = α = one(res)
    fill!(q, 0)
    while res > tol && iters < maxiter
        z = precondition!()
        if iters == 0
            rz = _dot(r, z)
            q .= z
        else
            # Flexible CG (β from zₖ₊₁ · (rₖ₊₁ - rₖ)): tolerates round-off in a low-precision preconditioner.
            rz_new = _dot(r, z)
            β = -α * _dot(Aq, z) / rz
            @. q = z + β * q
            rz = rz_new
        end
        A!(Aq, q)
        α = rz / dot(q, Aq)
        @. p += α * q
        @. r -= α * Aq
        res = _norm(r)
        iters += 1
    end
    return (; iters, resnorm = res, converged = res <= tol)
end

_norm(a) = sqrt(dot(a, a))   # faster than CUBLAS nrm2
_dot(a::AbstractArray{T}, b::AbstractArray{T}) where {T} = dot(a, b)
_dot(a, b) = mapreduce((x, y) -> x * oftype(x, y), +, a, b)

function clear_ghosts!(p)
    for d in 1:3, i in (1, size(p, d))
        fill!(selectdim(p, d, i:i), 0)
    end
    return p
end
