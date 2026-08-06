using CairoMakie
using LinearAlgebra

v(x,y,z) = Point3f(0,0,1-x^2/4)

# --- sampling grid ---
xs = range(-1.6, 1.6, length = 7)
ys = range(-2, 2, length = 5)
# zs = range(0, 4, length = 5)
z0 = 0.0

pts  = vec([Point3f(x, y, z0) for x in xs, y in ys])
vecs = [v(p...) for p in pts]
speed = norm.(vecs)                  # = |w|, used for color

set_theme!(Theme(fontsize = 25))

# --- figure, sized for a Beamer slide ---
fig = Figure(backgroundcolor = :transparent, figure_padding = (0,0,25,0))

ax = Axis3(fig[1, 1];
    xlabel = L"x", ylabel = L"y", zlabel = L"z",
    # title  = L"\mathbf{v} = (0,\, 0,\, 1 - x^2/4)",
    aspect = :data,
    backgroundcolor = :transparent,
    azimuth = 0.55π, elevation = 0.1π)

ax.limits[] = ((-2.1,2.1), (-2.1,2.2), (0,4))

arrows3d!(ax, pts, vecs;
    lengthscale = 3.5,                 # length = lengthscale * |vec| → magnitude-dependent
    tiplength   = 0.1,                # cone height
    tipradius   = 0.03,                # cone base radius
    shaftradius = 0.01,                # cylinder radius
    color       = speed,
    colormap    = :viridis,
    rasterize = 3)

# Colorbar(fig[1, 1], limits = extrema(speed), colormap = :viridis,
#          label = L"|\mathbf{u}|")

# colgap!(fig.layout, 8)

save("poiseuille.png", fig) 

fig