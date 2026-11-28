#!/usr/bin/env python3
"""Quick look at the simulation without Blender: shaded water surface + foam, a few frames.

  python3 preview_water.py fluid_out --frames 0 60 120 180 --out preview.png
  python3 preview_water.py fluid_out --gif preview.gif            # every 3rd frame, low resolution

Reads water_NNNN.bin / foam_NNNN.bin written by flip (Blender axes: Z up).
Generated with assistance of claude code
"""
import argparse
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


def read_water(path):
    with open(path, "rb") as f:
        assert f.read(4) == b"WMSH", path
        nv, nq = np.frombuffer(f.read(8), np.int32)
        v = np.frombuffer(f.read(12 * nv), np.float32).reshape(nv, 3)
        q = np.frombuffer(f.read(16 * nq), np.int32).reshape(nq, 4)
    return v, q


def read_foam(path):
    with open(path, "rb") as f:
        assert f.read(4) == b"FOAM", path
        n = int(np.frombuffer(f.read(4), np.int32)[0])
        xyz = np.frombuffer(f.read(12 * n), np.float32).reshape(n, 3)
        typ = np.frombuffer(f.read(n), np.uint8)
        life = np.frombuffer(f.read(4 * n), np.float32)
    return xyz, typ, life


def scene(folder):
    s = {}
    for line in open(os.path.join(folder, "scene.txt")):
        p = line.split()
        try:
            s[p[0]] = [float(x) for x in p[1:]] if len(p) > 2 else float(p[1])
        except ValueError:
            s[p[0]] = p[1]
    return s


def draw(ax, folder, k, sc):
    v, q = read_water(os.path.join(folder, f"water_{k:04d}.bin"))
    xyz, typ, life = read_foam(os.path.join(folder, f"foam_{k:04d}.bin"))
    polys = v[q]
    nrm = np.cross(polys[:, 2] - polys[:, 0], polys[:, 3] - polys[:, 1])
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
    light = np.array([0.3, -0.5, 0.8]); light /= np.linalg.norm(light)
    shade = 0.35 + 0.65 * np.clip(nrm @ light, 0, 1)
    col = np.c_[0.15 + 0.35 * shade, 0.35 + 0.45 * shade, 0.55 + 0.4 * shade, np.full(len(shade), 0.9)]
    ax.add_collection3d(Poly3DCollection(polys, facecolors=col, edgecolors="none"))
    if len(xyz):
        ax.scatter(xyz[:, 0], xyz[:, 1], xyz[:, 2], s=1.5, c="white", alpha=0.8, depthshade=False)
    Lx, Ly, Lz = sc["Lx"], sc["Ly"], sc["Lz"]
    ax.set_xlim(0, Lx); ax.set_ylim(0, Ly); ax.set_zlim(0, Lz)
    ax.set_box_aspect((Lx, Ly, Lz))
    ax.view_init(elev=22, azim=-62)
    ax.set_axis_off()
    ax.set_title(f"frame {k}", fontsize=10)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--frames", type=int, nargs="*", default=None)
    ap.add_argument("--out", default="preview.png")
    ap.add_argument("--gif")
    a = ap.parse_args()
    sc = scene(a.folder)
    n = int(sc["frames"])
    if a.gif:
        from matplotlib import animation
        fig = plt.figure(figsize=(8, 4.5), dpi=90, facecolor="#20242a")
        ax = fig.add_axes([0, 0, 1, 1], projection="3d", facecolor="#20242a")
        ks = list(range(0, n, 3))
        def upd(i):
            ax.cla(); draw(ax, a.folder, ks[i], sc); return []
        animation.FuncAnimation(fig, upd, frames=len(ks)).save(a.gif, writer=animation.PillowWriter(fps=10))
        print("wrote", a.gif)
        return
    ks = a.frames or [0, n // 4, n // 2, 3 * n // 4]
    fig = plt.figure(figsize=(5 * len(ks), 4), dpi=110, facecolor="#20242a")
    for i, k in enumerate(ks):
        ax = fig.add_subplot(1, len(ks), i + 1, projection="3d", facecolor="#20242a")
        draw(ax, a.folder, k, sc)
        ax.title.set_color("#dddddd")
    fig.savefig(a.out, facecolor=fig.get_facecolor())
    print("wrote", a.out)


if __name__ == "__main__":
    main()
