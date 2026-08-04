# Bubbles

This code provides tools for simulating flows with immersed bubbles (or droplets) using two different interface tracking methods:
- Classical front tracking (2D only)
- Reduced order, using spherical harmonics basis functions (3D only)

Incompressible Navier-Stokes equations are solved by a staggered-grid finite volume method, using a one-fluid formulation for the two phases (background fluid and bubble), and a Ghost Fluid Method-like treatment of surface tension. The flow solver is adapted from the single-phase [IncompressibleNavierStokes.jl](https://github.com/agdestein/IncompressibleNavierStokes.jl) solver.

<img width="3000" height="2236" alt="2mm_free_mid_res_crop" src="https://github.com/user-attachments/assets/d358b2f6-6ffe-4419-bb15-67929ebd9232" />

Current limitations:
- No mass transfer between phases
- Isothermal
- No bubble coalescence/breakup
- Only star-shaped bubbles (due to spherical coordinate system)

To be implemented:
- Extension to more complex (non-star-shaped) bubbles
- Sharp viscosity field à la Ghost Fluid Method (density field is already sharp)
- Implicit time-stepping
- Solenoidal interpolation of grid velocity to bubble surface
