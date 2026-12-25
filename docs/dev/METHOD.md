# Method of branch `fixes`, compared with the thesis

Written as an addition to the MSc thesis of Maurik van Bevervoorde (chapter 4), with its notation. Everything not mentioned here is as in the thesis. `method=original` (`main_gpu.jl`) or `improved = false` (`gpu_scratch`) gives the thesis method on the same branch.

| Thesis | Here | Code |
|---|---|---|
| 4.2.4, 4.2.6 convection and new liquid faces | Liquid velocity extended across the interface | `src/liquid_extension.jl` |
| 3.1.4 volume rescaling, not used | Used after every time step | `rk3step_SH_gpu!` |
| 4.2.7 time step, (4.37) | (4.38), plus a viscous limit on cut faces | `src/time_step_limits.jl` |
| 4.2.5 Poisson solver: CG with algebraic multigrid | CG with geometric multigrid; same equations (also in branch `gpu`) | `src/multigrid.jl` |

## 1. Liquid velocity across the interface (addition to 4.2.4 and 4.2.6)

**Problem.** The velocity is continuous across the interface, but its normal derivative is not: tangential stress is continuous, so the derivatives differ by about the viscosity ratio µout/µin ≈ 55. The velocity thus has a kink, and a gas velocity one cell from the interface says little about the liquid. The thesis method uses gas velocities at the liquid density in two places:

1. *Convection.* The flux difference −∇·(uu) of a liquid velocity uses central averages over neighbouring faces, some of them in the gas. The liquid then exchanges velocity with the gas as if both had the same density, although the gas is 800 times lighter.
2. *Newly wetted faces.* When the interface passes a face, its density changes from ρin to ρout but its velocity stays that of the gas. Every bubble that rises one cell therefore leaves a layer of liquid with gas velocities in its wake.

Both errors are of the size of the velocity difference between gas and liquid over one cell, in a layer of one cell: first order in ∆x.

**Method.** A face is called liquid if the average signed distance of its two cell centers is positive. The liquid velocity u^ℓ equals u on liquid faces. On the first two layers of other faces it is extrapolated linearly over the 26 grid and diagonal directions e:

    u^ℓ(x) = Σe we [2u^ℓ(x + e) − u^ℓ(x + 2e)] / Σe we,     we = ( max(0, sdf(x + e) − sdf(x)) / |e|² )²,        (F.1)

where only directions with two known values count. The weights prefer directions along the interface normal. The second layer uses the values of the first. Equation (F.1) is exact for a linear velocity field.

Line 3 of Algorithm 1 then uses, for liquid faces only,

    Fi = −∇·(u^ℓ u^ℓ) + (viscous and gravity terms unchanged).                                                   (F.2)

Gas faces keep −∇·(uu), so the gas still feels the liquid. After line 10, with the new interface,

    u^{n+1} ← u^ℓ   on faces that were gas at t^n and are liquid at t^{n+1}.                                      (F.3)

The few changed faces are not divergence-free until the projection of the next stage. Pressure, surface tension, viscous stress and the velocity interpolation to the surface are unchanged.

Extending the liquid velocity is common in sharp interface methods, for example Sussman et al., J. Comput. Phys. 221 (2007) 469-505 (reference from memory, not looked up; check before citing). Sussman and Ohta (2007, "Improvements for calculating two-phase bubble and drop motion using an adaptive sharp interface method") state the property wanted here: for vanishing gas density and viscosity the result approaches that of a bubble with a uniform pressure.

**Both parts are needed.** 2 mm bubble, box 8R, R/∆x = 10, ℓmax = 10, height/width E (FT3D: box 10R, for orientation):

| | E at 0.03 s | E at 0.04 s |
|---|---|---|
| Thesis method | 0.717 | 0.678 |
| Thesis method, gas viscosity / 10 | 0.699 | 0.649 |
| Only (F.2) | 0.721 | 0.667; unstable with gas viscosity / 10 |
| Only (F.3) | 0.587 | 0.554 |
| **(F.2) and (F.3)** | **0.686** | **0.627** |
| (F.2) and (F.3), gas viscosity / 10 | 0.686 | 0.627 |
| Thesis method, R/∆x = 16 | 0.698 | not run |
| FT3D | 0.678 | 0.621 |

The gas viscosity should hardly matter for the shape of an air bubble in water; now it does not. The thesis method moves to the same answer on a finer grid, but slowly.

## 2. Volume rescaling (3.1.4, 5.2)

After each full time step all coefficients are scaled by λ of (3.34), with V0 the initial volume. The low-storage accumulator is not affected, because it is reset at the start of a step. The gain comes from the cubic spline, which is not divergence-free between the grid points: with the cellwise linear (RT0) interpolation the drift was at most 0.2 % instead of +1.7 % at 0.05 s, with the same shape. The spline is kept because it is smooth and is also what FT3D uses (with a volume correction).

The thesis leaves the rescaling out because the volume change shows an under-resolved interface. That information is kept: `volume_removed` in the log is the sum of the relative corrections since the start (or restart) of the run.

## 3. Time step (4.2.7)

The thesis uses the capillary limit (4.37) with the smallest density, and calls its form debatable. For a 2 mm bubble with ∆x = 0.1 mm it gives 1.7·10⁻⁶ s. Runs at 6-24 times (4.37) on R/∆x = 6-10 were stable with the same result, so it is far too strict here. The limit (4.38) of Denner and van Wachem, with the sum of the densities, replaces it.

The four limits of the thesis are not sufficient, however. Explicit viscosity gives a fifth. On a face cut by the interface, the viscous stress of the liquid cell (µ = µmax) acts on a density that can approach ρmin. With one-sided stress 2µ ∂u/∂x the decay rate is 2µmax/(ρmin ∆x²), and RK3 is stable up to 2.51 on the negative real axis:

    ∆tν,cut = 1.25 ρmin ∆x² / µmax.                                                                                (F.4)

This is an estimate for the worst case, not a proof. It agrees with the tests:

| Case | (F.4) | Stable | Unstable |
|---|---|---|---|
| 2 mm bubble, ∆x = 0.1 mm | 1.6·10⁻⁵ | up to 4·10⁻⁵ (short run) | not reached |
| 2 mm bubble, ∆x = 0.05 mm | 3.9·10⁻⁶ | 5·10⁻⁶ | 1·10⁻⁵ |
| Lamb drop, ∆x = 0.1 | 3.6·10⁻³ | 5·10⁻³ | 1·10⁻² |
| Lamb drop, viscosity / 100 | 0.36 | 2·10⁻² | not reached |

The step used (`dt=auto`) is

    ∆t = min( ½ min(∆tadv, ∆tν, ∆tg, ∆tσ̂), ∆tν,cut, 10⁻⁵ s ),                                                    (F.5)

with (4.34)-(4.36) and (4.38), velocity scale 0.5 m/s (`umax`), and 10⁻⁵ s for accuracy, as in FT3D (`dtmax`).

| Water, R/∆x | 10 | 15 | 20 | 30 |
|---|---|---|---|---|
| 2 mm bubble | 1.0e-5 | 6.9e-6 | 3.9e-6 | 1.7e-6 |
| 4 mm bubble | 1.0e-5 | 1.0e-5 | 1.0e-5 | 6.9e-6 |

On fine grids (F.4) decides and scales with ∆x². It is also severe for viscous liquids: at 0.1 Pa s and ∆x = 0.2 mm it gives 6·10⁻⁷ s. There, implicit viscosity (as in FT3D) would be the next step.

## 4. Corrected errors (no change of method)

- **Curvature at the south pole** (`potential_and_var_ρ!`, CPU). The limits of the curvature terms existed for φ = 0 only; at φ = π exactly κ was 1-18 % wrong. It is now the curvature of the shape mirrored in z at φ = 0. The GPU code was never affected.
- **Cell-centered velocity in VTK files** was the average over the wrong face pair, i.e. shifted by one cell.
- **Logged centroid velocity** of the CPU driver had a spike at every window shift.

## 5. Limits of the method

**4 mm bubble (height/width about 0.33).** With ℓmax ≥ 20 or R/∆x = 15 the corrected method becomes unstable after 0.03-0.07 s; with ℓmax 10 and 14 at R/∆x = 10 it completes, but needs 12-15 % volume correction. Halving ∆t does not help, so it is not a time step limit.

Likely cause: the surface moves with the velocity projected on the harmonics. Normal liquid velocity outside the span of the harmonics passes through the surface without any reaction. Its rms is 2-8 % of the rise velocity at 2 mm and 20-37 % at 4 mm. Before a failure, noise at the scale of the grid grows in all high harmonics. The thesis method is stable in these runs, probably because its excess coupling with the gas damps the noise, but its shape is wrong. FT3D smooths its mesh every 10 steps; nothing here plays that role.

**2 mm bubble.** Stable for ℓmax 10-20 and R/∆x = 10-15, but not grid-converged: at R/∆x = 15 the rise velocity is 2 % higher and E 7 % lower than at 10. FT3D changes equally (+3 % and -8 %).

**Viscosity** is explicit here and implicit in FT3D: see (F.4).
