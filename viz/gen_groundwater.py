#!/usr/bin/env python3
"""Generate a confined-aquifer pumping problem for gpu_cg's diffusion mode.

Positive drawdown s obeys S ds/dt - div(T grad(s)) = pumping density.
Units are metres and days. Linear triangles split each grid square along the
same diagonal; lumped storage at every interior node is S*dx**2. Dividing the
interior FEM equations by that constant gives ds/dt + K s = b, exactly the
equation implemented by HEAT_STEPS (the frame values are drawdown, not heat).
Boundary drawdown and initial drawdown are zero. Unknown x varies fastest.
"""
import argparse
import json
from pathlib import Path
import warnings

import numpy as np
from scipy import sparse
from scipy.io import mmwrite


def build(n=127, length=2000.0, transmissivity=200.0, storativity=0.001,
          pumping=500.0, sigma=30.0):
    if isinstance(n, bool) or int(n) != n or n < 3:
        raise ValueError("n must be an integer >= 3")
    parameters = (length, transmissivity, storativity, pumping, sigma)
    if not all(np.isfinite(v) and v > 0 for v in parameters):
        raise ValueError("length, transmissivity, storativity, pumping and sigma must be finite and positive")
    n = int(n)
    dx = length / (n + 1)
    axis = np.linspace(0, length, n + 2)
    xx, yy = np.meshgrid(axis, axis)
    xy = np.column_stack((xx.ravel(), yy.ravel()))
    corners = np.arange((n + 2)**2).reshape(n + 2, n + 2)[:-1, :-1].ravel()
    triangles = np.concatenate((np.column_stack((corners, corners + 1, corners + n + 3)),
                                np.column_stack((corners, corners + n + 3, corners + n + 2))))
    points = xy[triangles]
    twice_area = ((points[:, 1, 0] - points[:, 0, 0]) * (points[:, 2, 1] - points[:, 0, 1])
                  - (points[:, 2, 0] - points[:, 0, 0]) * (points[:, 1, 1] - points[:, 0, 1]))
    gradients = np.stack((points[:, [1, 2, 0], 1] - points[:, [2, 0, 1], 1],
                          points[:, [2, 0, 1], 0] - points[:, [1, 2, 0], 0]), axis=2)
    gradients /= twice_area[:, None, None]
    local = transmissivity * (twice_area / 2)[:, None, None] * np.einsum('tik,tjk->tij', gradients, gradients)
    stiffness = sparse.coo_matrix((local.ravel(),
                                  (np.repeat(triangles, 3, axis=1).ravel(),
                                   np.tile(triangles, (1, 3)).ravel())), shape=(len(xy), len(xy))).tocsr()
    lumped = np.bincount(triangles.ravel(), weights=np.repeat(storativity * twice_area / 6, 3),
                         minlength=len(xy))
    interior = np.arange(len(xy)).reshape(n + 2, n + 2)[1:-1, 1:-1].ravel()
    mass = storativity * dx**2
    if not np.allclose(lumped[interior], mass, rtol=1e-10, atol=0):
        raise ValueError("interior lumped storage is not uniform")
    K = stiffness[interior][:, interior] / mass
    K.eliminate_zeros()
    radius2 = np.sum((xy[interior] - length / 2)**2, axis=1)
    exponent = -(radius2 - radius2.min()) / (2 * sigma**2)
    weights = np.exp(exponent)
    b = pumping * weights / weights.sum() / mass
    return K, b, axis, mass


def generate(out, n=127, length=2000.0, transmissivity=200.0, storativity=0.001,
             pumping=500.0, sigma=30.0, steps=120, days=1.0):
    if isinstance(steps, bool) or int(steps) != steps or steps < 1 or not np.isfinite(days) or days <= 0:
        raise ValueError("steps must be an integer >= 1 and days must be finite and positive")
    K, b, axis, mass = build(n, length, transmissivity, storativity, pumping, sigma)
    if sigma < axis[1]:
        warnings.warn("pumping patch is narrower than one mesh spacing; increase --n or --sigma")
    out = Path(out)
    targets = [Path(str(out) + suffix) for suffix in ('.mtx', '_b.mtx', '_mesh.json')]
    if any(p.exists() for p in targets):
        raise FileExistsError(f"refusing to overwrite a case: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    mmwrite(str(targets[0]), sparse.tril(K), symmetry='symmetric', precision=17,
            comment='Mass-normalized linear triangular FEM confined-aquifer drawdown operator')
    mmwrite(str(targets[1]), b[:, None], symmetry='general', precision=17)
    meta = dict(schema=1, name=out.name, n=n, length=length, spacing=float(axis[1]),
                axis_m=axis.tolist(), numbering='interior x + n*y; boundary nodes eliminated',
                transmissivity=transmissivity, storativity=storativity, pumping=pumping,
                sigma=sigma, well_xy=[length / 2, length / 2], initial_head=0.0,
                lumped_storage=mass, steps=int(steps), days=days, dt=days / steps,
                frame_quantity='positive drawdown in metres', time_units='days')
    targets[2].write_text(json.dumps(meta, indent=2) + '\n')
    print(f"Wrote {out}: {K.shape[0]:,} unknowns, {K.nnz:,} nonzeros, "
          f"dx={axis[1]:.4g} m, {steps} steps over {days:g} day(s)")
    return meta


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', default='viz_out/groundwater/case/groundwater')
    ap.add_argument('--n', type=int, default=127, help='interior grid nodes per side')
    ap.add_argument('--length', type=float, default=2000.0, help='square side, m')
    ap.add_argument('--transmissivity', type=float, default=200.0, help='m^2/day')
    ap.add_argument('--storativity', type=float, default=0.001, help='dimensionless')
    ap.add_argument('--pumping', type=float, default=500.0, help='total extraction, m^3/day')
    ap.add_argument('--sigma', type=float, default=30.0, help='Gaussian pumping standard deviation, m')
    ap.add_argument('--steps', type=int, default=120)
    ap.add_argument('--days', type=float, default=1.0)
    args = ap.parse_args()
    try:
        generate(**vars(args))
    except (ValueError, FileExistsError) as exc:
        ap.error(str(exc))


if __name__ == '__main__':
    main()
