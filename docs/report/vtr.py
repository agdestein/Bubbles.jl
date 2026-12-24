"""Read the .vtr files of write_vtk_snapshot! (appended raw data, zlib blocks), which the XML reader of vtk refuses."""
import re, zlib
import numpy as np


def read(path, names=None):
    b = open(path, "rb").read()
    i = b.index(b"<AppendedData"); start = b.index(b"_", b.index(b">", i)) + 1
    out = {}
    for name, off in re.findall(rb'Name="(\w+)"[^>]*offset="(\d+)"', b[:i]):
        name = name.decode()
        if names and name not in names: continue
        p = start + int(off)
        nb, size, last = np.frombuffer(b, "<u8", 3, p)
        comp = np.frombuffer(b, "<u8", int(nb), p + 24); q = p + 24 + 8 * int(nb); d = b""
        for c in comp: d += zlib.decompress(b[q:q + int(c)]); q += int(c)
        out[name] = np.frombuffer(d, "<f8")
    n = [len(out[k]) for k in "xyz"] if all(k in out for k in "xyz") else None
    if n:
        for k, v in out.items():
            if v.size == n[0] * n[1] * n[2]: out[k] = v.reshape(n[2], n[1], n[0])   # [z, y, x]
    return out
