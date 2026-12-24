#!/usr/bin/env python3
"""Outlines of the FT3D bubble from the surface fits in its log -> data/ft3d_<name>_shape.csv, and history.
Needs h5py and the ft3d tools (branch viz-tools):
PYTHONPATH=~/src/ft3d-viz-tools/tools ~/src/ft3d-viz-tools/.venv/bin/python docs/report/reduce_ft3d.py <run.h5> <R> <name>"""
import sys, os
import numpy as np, h5py
from ft3d.sph import basis, lm
path, R, name = sys.argv[1], float(sys.argv[2]), sys.argv[3]
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
f = h5py.File(path, "r"); t = f["sph/time"][:]; w = f["sph/weights"][:, 0]
L = int(round(w.shape[1] ** 0.5)) - 1; l = np.array([lm(j)[0] for j in range(w.shape[1])])
a = np.linspace(0, np.pi, 181); B = [basis(L, np.full_like(a, q), a) for q in (0, np.pi)]
cols, names = [], []
for T in (0.0, 0.02, 0.04, 0.08, 0.2):
    i = np.argmin(abs(t - T))
    if abs(t[i] - T) > 1e-3: continue
    r = [b @ w[i] / R for b in B]
    x = np.r_[r[0] * np.sin(a), -(r[1] * np.sin(a))[::-1]]; z = np.r_[r[0] * np.cos(a), (r[1] * np.cos(a))[::-1]]
    zm = f["bubbles/pos"][np.argmin(abs(f["run/time"][:] - T)), 0, 2] - f["sph/centre"][i, 0, 2]  # centroid as origin, as FRESH
    cols += [x, z - zm / R]; names += [f"x_{T}", f"z_{T}"]
    print(f"t {T}: truncation error of this shape at l_max", {n: round(100 * max(abs(b @ (w[i] * (l > n))).max() for b in B) / R, 2) for n in (6, 8, 10, 12)}, "% of R")
np.savetxt(f"{OUT}/ft3d_{name}_shape.csv", np.array(cols).T, delimiter=",", header=",".join(names), comments="", fmt="%.5g")
v, s, tt = f["bubbles/vel"][:, 0], f["bubbles/size"][:, 0], f["run/time"][:]
k = slice(0, np.searchsorted(tt, 0.2001), 40)
np.savetxt(f"{OUT}/ft3d_{name}.csv", np.c_[tt, v[:, 2], np.hypot(v[:, 0], v[:, 1]), 2 * s[:, 2] / (s[:, 0] + s[:, 1])][k], delimiter=",", header="t,uz,u_lateral,E", comments="", fmt="%.6g")
m = (tt >= 0.14) & (tt <= 0.2)
if m.sum() > 10: print(name, "uz", v[m, 2].mean(), "E", (2 * s[:, 2] / (s[:, 0] + s[:, 1]))[m].mean())
