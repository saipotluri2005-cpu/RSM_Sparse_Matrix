#!/usr/bin/env python3
"""Renumber the unknowns of a symmetric Matrix Market file at random (fixed seed).
usage:  python3 scramble_mtx.py in.mtx out.mtx [seed]
Generated with assistance of claude code
"""
import sys
import numpy as np

src, dst = sys.argv[1], sys.argv[2]
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 379
with open(src) as f:
    header = f.readline()
    line = f.readline()
    while line.startswith("%"):
        line = f.readline()
    n, _, nnz = (int(t) for t in line.split())
    try:
        import pandas as pd
        d = pd.read_csv(f, sep=r"\s+", header=None, names=["i", "j", "v"],
                        dtype={"i": np.int64, "j": np.int64, "v": np.float64}).to_numpy()
    except ImportError:
        d = np.loadtxt(f)
    i, j, v = d[:, 0].astype(np.int64), d[:, 1].astype(np.int64), d[:, 2]
perm = np.random.default_rng(seed).permutation(n) + 1
a, b = perm[i - 1], perm[j - 1]
lo, hi = np.minimum(a, b), np.maximum(a, b)
with open(dst, "w") as f:
    f.write(header)
    f.write(f"{n} {n} {len(v)}\n")
    np.savetxt(f, np.column_stack([hi, lo, v]), fmt=["%d", "%d", "%.17g"])
print(f"wrote {dst}  N = {n}, nnz stored = {len(v)}, seed = {seed}")
