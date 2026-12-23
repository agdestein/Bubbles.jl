# Restart from the files of `solveandplot_mat` / `solveandplot_gpu` (adapted from main_SH.jl).

"""
Set `u` (host array) and `Bub` to the latest state (or step `at_itime`) that is in both the bubble history
and the staggered VTK files of `outdir`, and cut the history after it. Returns (; t, itime).
"""
function restart_from!(u, Bub, outdir; at_itime = nothing)
    vtk_dir, log = joinpath(outdir, "vtk"), joinpath(outdir, "bubble_history.txt")
    hist = read_bubble_history_log(log)
    maps = [_series_suffix_map(vtk_dir; prefix) for prefix in ("staggered_x_", "staggered_y_", "staggered_z_")]
    suffixes = Dict(parse(Int, s) => s for s in intersect(keys.(maps)...))
    common = filter(i -> haskey(suffixes, i), hist.itime)
    isempty(common) && error("no step in both the bubble history and the staggered VTK files of $outdir")
    itime = something(at_itime, maximum(common))
    itime in common || error("step $itime is not available; choose from $common")
    row = findlast(==(itime), hist.itime)
    face = read_staggered_vtk_velocity_components(vtk_dir, suffixes[itime])
    fill!(u, 0)
    foreach(((d, v),) -> u[2:end-1, 2:end-1, 2:end-1, d] .= v, enumerate((face.ux, face.uy, face.uz)))
    Bub.c .= hist.coefs[row, :]
    Bub.centr .= hist.com[row, :]
    lines = readlines(log)
    open(io -> foreach(l -> println(io, l), lines[1:row+1]), log, "w")
    return (; t = hist.time[row], itime)
end
