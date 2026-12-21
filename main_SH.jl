import IncompressibleNavierStokes as N
include("src/time_stepping.jl")

ncub, ℓₘ, R, σ = 8066, 6, 1.25e-3, 0.0728
# ncub, ℓₘ, R, σ = 16382, 20, 1.25e-3, 0.0728
L = 10 * R            # 1.25e-2

n = 75 # bubble diameter 2R = 15 cells; shortest SH wavelength 2πR/ℓₘ ≈ 3.4Δ (stable ratio)
# nx = 20
# L = 1e-2
# L = 4.0
# ax = N.tanh_grid(0.0, L, n)
# x = LinRange(0.0, L, n+1), LinRange(0.0, L, n+1), LinRange(0.0, 2*L, 2*n+1);
x = LinRange(0.0, L, n+1), LinRange(0.0, L, n+1), LinRange(0.0, L, n+1);
setup = N.Setup(;
    x = x,
    boundary_conditions = (;
        u = (
            (N.SymmetricBC(), N.SymmetricBC()),   # free-slip
            (N.SymmetricBC(), N.SymmetricBC()),
            (N.SymmetricBC(), N.SymmetricBC()),
            # (N.DirichletBC(), N.DirichletBC()),   # no-slip
            # (N.DirichletBC(), N.DirichletBC()),
            # (N.DirichletBC(), N.DirichletBC()),
            # (N.PeriodicBC(), N.PeriodicBC()),
            # (N.PeriodicBC(), N.PeriodicBC()),
            # (N.PeriodicBC(), N.PeriodicBC()),
        ),
    ),
)

# @show minimum(setup.Δu[1]), any(iszero, setup.Δu[1])
# @show any(iszero, setup.Δ[1]), any(iszero, setup.Δ[2]), any(iszero, setup.Δ[3])
# @show minimum(setup.Δ[1]), setup.Δ[1]    # print the whole spacing vector

# psolver = N.default_psolver(setup)
# ncub, ℓₘ, R, σ = 8066, 2, 1.0, 10.0
# ncub, ℓₘ, R, σ = 8066, 15, 1.25e-3, 0.0728

# ncub, ℓₘ, R, σ = 8066, 2, 1.0, 10.0
Bub, Precomp_SH = bubble_setup(ncub, ℓₘ, R, σ, L)

# Velocity field
# u = zeros(n + 2, n + 2, 2*n + 2, 3);
u = zeros(n + 2, n + 2, n + 2, 3);

function restart_from_last!(u, Bub;
    vtk_dir = joinpath("output", "vtk_rise_75_6"),
    bubble_log_path = joinpath("output", "bubble_rise_75_6", "bubble_history.txt"),
    at_itime = nothing,  # restart from this specific saved itime instead of the latest one
)
    hist = read_bubble_history_log(bubble_log_path)
    nrow = length(hist.time)
    nrow > 0 || error("bubble history contains no data rows: $(bubble_log_path)")

    hist_by_itime = Dict{Int,Tuple{Float64,Int}}()
    for i in eachindex(hist.itime)
        hist_by_itime[hist.itime[i]] = (hist.time[i], i) # keep latest row for repeated itime
    end

    x_map = _series_suffix_map(vtk_dir; prefix = "staggered_x_")
    y_map = _series_suffix_map(vtk_dir; prefix = "staggered_y_")
    z_map = _series_suffix_map(vtk_dir; prefix = "staggered_z_")
    common_suffixes = intersect(intersect(keys(x_map), keys(y_map)), keys(z_map))
    suffix_by_itime = Dict(parse(Int, suffix) => suffix for suffix in common_suffixes)
    common_itimes = sort!(collect(intersect(keys(hist_by_itime), keys(suffix_by_itime))))
    isempty(common_itimes) && error("no common saved itime in bubble history and staggered VTK files")

    if at_itime !== nothing
        at_itime in common_itimes ||
            error("requested restart itime $(at_itime) has no matching bubble-history row and staggered VTK snapshot; available: $(first(common_itimes))..$(last(common_itimes)) (VTK saved every vtk_every steps)")
        common_itimes = [at_itime]
    end

    tol = 1e-8
    chosen_itime = nothing
    chosen_idx = nothing
    chosen_time = nothing
    chosen_suffix = nothing
    for it in reverse(common_itimes)
        htime, hidx = hist_by_itime[it]
        suffix = suffix_by_itime[it]
        vtime = _read_vtk_time(x_map[suffix])
        if vtime === nothing || isapprox(htime, vtime; atol = tol, rtol = tol)
            chosen_itime = it
            chosen_idx = hidx
            chosen_time = htime
            chosen_suffix = suffix
            break
        end
    end

    if chosen_itime === nothing
        it = common_itimes[end]
        htime, hidx = hist_by_itime[it]
        suffix = suffix_by_itime[it]
        vtime = _read_vtk_time(x_map[suffix])
        @warn "No time-aligned common itime found; restarting from latest common itime only" itime = it hist_time = htime vtk_time = vtime
        chosen_itime = it
        chosen_idx = hidx
        chosen_time = htime
        chosen_suffix = suffix
    end

    Bub.c .= vec(hist.coefs[chosen_idx, :])
    Bub.centr .= vec(hist.com[chosen_idx, :])

    face = read_staggered_vtk_velocity_components(vtk_dir, chosen_suffix)

    fill!(u, 0.0)
    u[2:end-1, 2:end-1, 2:end-1, 1] .= face.ux
    u[2:end-1, 2:end-1, 2:end-1, 2] .= face.uy
    u[2:end-1, 2:end-1, 2:end-1, 3] .= face.uz

    @info "Restart state selected" itime = chosen_itime time = chosen_time
    return (; t = chosen_time, itime = chosen_itime)
end

# solveandplot(u, Bub, setup, Precomp_SH, L);

restart = false
velocity_interpolation = :cubic  # Use :cubic to compare against the original interpolation, else :rt0
if restart
    state = restart_from_last!(u, Bub; at_itime = 105000)  # last snapshot before the top-layer instability took off
    solveandplot_mat(u, Bub, setup, Precomp_SH, L; restart = true, t0 = state.t, itime0 = state.itime, velocity_interpolation)
else
    solveandplot_mat(u, Bub, setup, Precomp_SH, L; velocity_interpolation)
end
