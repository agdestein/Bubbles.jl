#!/usr/bin/env python3
"""Runs in output/ -> small files in docs/report/data/: python3 docs/report/reduce.py
<run>.csv: t, uz, u_lateral, E (height / mean width), volume_added (relative, from the run log).
<run>_shape.csv: outline (x, z)/R in the plane y = 0 at a few times. FT3D references and Lamb/rise histories are copied, thinned."""
import gzip, os, re, sys
os.environ.setdefault("OMP_NUM_THREADS", "2"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
import numpy as np
from scipy.special import sph_harm

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
OUT = os.path.join(ROOT, "docs", "report", "data")
FT3D = os.path.expanduser("~/src/ft3d-dev/validation/reference")
RUNS = sys.argv[1:] or sorted(d for d in os.listdir(f"{ROOT}/output") if re.match(r"i[24]00_", d) and os.path.isdir(f"{ROOT}/output/{d}"))
TIMES = (0.0, 0.02, 0.04, 0.08, 0.2)


def basis(L, phi, theta):
    B = []
    for l in range(L + 1):
        for m in range(-l, l + 1):
            y = sph_harm(abs(m), l, theta, phi)
            B.append(y.real if m == 0 else np.sqrt(2) * (y.real if m > 0 else y.imag))
    return np.array(B)


ph, th = np.meshgrid(np.linspace(0, np.pi, 181), np.linspace(0, 2 * np.pi, 73), indexing="ij")
for run in RUNS:
    path = f"{ROOT}/output/{run}"
    rows = [l.split() for l in open(f"{path}/bubble_history.txt")][1:]
    n = len(rows[0]); H = np.array([[float(x) for x in r] for r in rows if len(r) == n])
    nc = n - 8; L = round(nc ** 0.5) - 1
    B = basis(L, ph, th)
    c, v = H[:, 2:2 + nc], H[:, -3:]
    E = []
    for ci in c:
        r = np.tensordot(ci, B, 1)
        x, y, z = r * np.sin(ph) * np.cos(th), r * np.sin(ph) * np.sin(th), r * np.cos(ph)
        E.append(np.ptp(z) / (0.5 * (np.ptp(x) + np.ptp(y))))
    added = np.full(len(H), np.nan)
    log = f"{path}.log"
    if os.path.exists(log):
        s = open(log).read()
        if "volume_removed" in s:
            tt = [float(x) for x in re.findall(r"\bt = (\S+)", s)]
            vr = [-float(x) for x in re.findall(r"volume_removed = (\S+)", s)]
            if any(vr): added = np.interp(H[:, 0], [0] + tt, [0] + vr)
    np.savetxt(f"{OUT}/{run}.csv", np.c_[H[:, 0], v[:, 2], np.hypot(v[:, 0], v[:, 1]), E, added][::2 if len(H) > 1500 else 1],
               delimiter=",", header="t,uz,u_lateral,E,volume_added", comments="", fmt="%.6g")
    a = np.linspace(0, np.pi, 181); R = c[0, 0] / np.sqrt(4 * np.pi); cols, names = [], []
    for t in TIMES:
        i = np.argmin(abs(H[:, 0] - t))
        if abs(H[i, 0] - t) > 1e-3: continue
        half = [np.tensordot(c[i], basis(L, a, np.full_like(a, q)), 1) / R for q in (0, np.pi)]
        x = np.r_[half[0] * np.sin(a), -(half[1] * np.sin(a))[::-1]]; z = np.r_[half[0] * np.cos(a), (half[1] * np.cos(a))[::-1]]
        cols += [x, z]; names += [f"x_{t}", f"z_{t}"]
    np.savetxt(f"{OUT}/{run}_shape.csv", np.array(cols).T, delimiter=",", header=",".join(names), comments="", fmt="%.5g")
    m = (H[:, 0] >= 0.14) & (H[:, 0] <= 0.2001)
    if m.any(): print(f"{run:18s} mean 0.14-0.2 s: uz {v[m, 2].mean():.4f}  E {np.mean(np.array(E)[m]):.3f}  lateral max {np.hypot(v[:, 0], v[:, 1]).max():.4f}  volume added {100 * added[-1]:.2f} %")
for case in ("i200", "i400"):
    d = np.array([[float(x) for x in l.split(",")] for l in gzip.open(f"{FT3D}/{case}/serial.csv.gz", "rt") if l[0].isdigit()])
    d = d[d[:, 0] <= 0.2001]; m = d[:, 0] >= 0.14
    print(f"FT3D {case}: uz {d[m, 4].mean():.4f} E {d[m, 5].mean():.3f}")
    np.savetxt(f"{OUT}/ft3d_{case}.csv", np.c_[d[:, 0], d[:, 4], np.hypot(d[:, 2], d[:, 3]), d[:, 5]][::2], delimiter=",", header="t,uz,u_lateral,E", comments="", fmt="%.6g")
for name in ("lamb_fixed",):
    H = np.loadtxt(f"{ROOT}/output/validation/{name}.txt")
    np.savetxt(f"{OUT}/{name}.csv", H[::4][:, [1, 11]], delimiter=",", header="t,c20", comments="", fmt="%.7g")
