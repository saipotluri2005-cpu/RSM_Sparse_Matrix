#!/usr/bin/env python3
"""Validate and render groundwater drawdown frames produced by gpu_cg.

python3 viz/render_groundwater.py CASE_mesh.json --frames DIR --out groundwater.gif
Requires numpy, scipy, matplotlib and pillow; no display or ffmpeg is needed.
All time steps must be saved (FRAME_EVERY=1), including the initial zero frame.
"""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from scipy.io import mmread
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import Normalize


def load_frames(mesh, directory):
    mesh, directory = Path(mesh), Path(directory)
    meta = json.loads(mesh.read_text())
    n, steps, dt = meta['n'], meta['steps'], meta['dt']
    if (meta['schema'] != 1 or not isinstance(n, int) or n < 3
            or not isinstance(steps, int) or steps < 1 or not np.isfinite(dt) or dt <= 0):
        raise ValueError('unsupported mesh schema or invalid n, steps or dt')
    for key in ('length', 'spacing', 'transmissivity', 'storativity', 'pumping', 'sigma', 'lumped_storage'):
        if not np.isfinite(meta[key]) or meta[key] <= 0:
            raise ValueError(f'invalid mesh parameter: {key}')
    axis = np.asarray(meta['axis_m'])
    expected_axis = np.linspace(0, meta['length'], n + 2)
    if axis.shape != expected_axis.shape or not np.allclose(axis, expected_axis):
        raise ValueError('invalid mesh coordinates')
    if not np.isclose(meta['spacing'], expected_axis[1]):
        raise ValueError('invalid mesh spacing')
    if not np.isclose(meta['lumped_storage'], meta['storativity'] * meta['spacing']**2):
        raise ValueError('invalid lumped storage')
    if not np.isclose(meta['days'], steps * dt):
        raise ValueError('time span disagrees with time step')
    name = meta['name']
    if not name or Path(name).name != name:
        raise ValueError('invalid case name')
    rows = [line.split() for line in (directory / f'{name}_frames.txt').read_text().splitlines()
            if line.strip() and not line.lstrip().startswith('#')]
    if len(rows) != steps + 1:
        raise ValueError(f'expected {steps + 1} frames including step zero; found {len(rows)}')
    frames, iterations = [], []
    for step, row in enumerate(rows):
        if len(row) != 5 or int(row[0]) != step:
            raise ValueError('frame index must contain every step in order; use FRAME_EVERY=1')
        time, peak = float(row[1]), float(row[2])
        if not np.isfinite(time) or not np.isclose(time, step * dt, rtol=1e-5, atol=dt * 1e-3):
            raise ValueError(f'incorrect frame time at step {step}')
        filename = row[4]
        if Path(filename).name != filename or filename != f'{name}_frame_{step:04d}.bin':
            raise ValueError(f'unexpected frame filename at step {step}')
        path = directory / filename
        if path.stat().st_size != n * n * 4:
            raise ValueError(f'{path}: expected {n*n} float32 values')
        values = np.fromfile(path, dtype=np.float32).astype(float)
        if not np.isfinite(values).all():
            raise ValueError(f'{path}: nonfinite drawdown')
        if not np.isfinite(peak) or not np.isclose(values.max(), peak, rtol=1e-5, atol=1e-7):
            raise ValueError(f'{path}: peak disagrees with index')
        iterations.append(int(row[3]))
        if iterations[-1] < 0:
            raise ValueError('negative iteration count')
        frames.append(values)
    return meta, np.asarray(frames), iterations


def validate(mesh, meta, frames):
    """Check actual saved values, including the float32 rounding of GPU output."""
    mesh = Path(mesh)
    name, n, dt = meta['name'], meta['n'], meta['dt']
    K = mmread(str(mesh.parent / f'{name}.mtx')).tocsr()
    b = np.asarray(mmread(str(mesh.parent / f'{name}_b.mtx'))).ravel()
    if K.shape != (n*n, n*n) or b.shape != (n*n,) or not np.isfinite(K.data).all() or not np.isfinite(b).all():
        raise ValueError('invalid matrix or right-hand side')
    mass, pumping = meta['lumped_storage'], meta['pumping']
    if np.any(b < 0) or not np.isclose(mass * b.sum(), pumping, rtol=1e-10):
        raise ValueError('source does not integrate to the specified pumping rate')
    if np.max(np.abs(frames[0])) > 1e-12:
        raise ValueError('initial drawdown must be zero')
    tolerance = 2e-6 * max(1.0, float(frames.max()))
    if frames.min() < -tolerance or np.min(np.diff(frames, axis=0)) < -tolerance:
        raise ValueError('drawdown must be nonnegative and increase after pumping begins')
    if frames[-1].max() <= 0:
        raise ValueError('no drawdown was produced')
    worst_residual = worst_balance = 0.0
    for previous, current in zip(frames[:-1], frames[1:]):
        rate = (current - previous) / dt
        residual = np.linalg.norm(rate + K @ current - b) / np.linalg.norm(b)
        grid = current.reshape(n, n)
        # Independent boundary flux calculation: each boundary-facing edge
        # supplies T*s m^3/day from the fixed-head exterior to the aquifer.
        boundary_inflow = meta['transmissivity'] * (grid[0].sum() + grid[-1].sum()
                                                    + grid[:, 0].sum() + grid[:, -1].sum())
        balance = abs(mass * rate.sum() + boundary_inflow - pumping) / pumping
        worst_residual = max(worst_residual, float(residual))
        worst_balance = max(worst_balance, float(balance))
    if worst_residual > 5e-4 or worst_balance > 1e-3:
        raise ValueError(f'frame validation failed: equation residual={worst_residual:.3g}, '
                         f'water balance error={worst_balance:.3g}')
    return dict(max_relative_equation_residual=worst_residual,
                max_relative_water_balance_error=worst_balance,
                peak_drawdown_m=float(frames[-1].max()), steps=meta['steps'],
                equation_tolerance=5e-4, water_balance_tolerance=1e-3,
                storage_release_m3=float(mass * frames[-1].sum()),
                total_pumped_m3=float(pumping * meta['days']))


def report_stamp(path, name):
    if path is None:
        return 'Supplied simulation frames | Implicit Euler time stepping'
    gpu, active, info = None, False, {}
    for line in Path(path).read_text().splitlines():
        if line.startswith('GPU:'):
            gpu = line[4:].split(',')[0].strip()
        if line.startswith('Processing File:'):
            active = Path(line.split(':', 1)[1].strip()).name == name + '.mtx'
        if active and line.startswith('Solve Time:'):
            match = re.search(r'Solve Time:\s+([\deE.+-]+)', line)
            if match:
                info['ms'] = float(match[1])
        if active and line.startswith('Iterations Taken:'):
            info['iterations'] = line.split(':', 1)[1].strip()
    if gpu and 'ms' in info:
        return f"{gpu} | GPU CG: {info['ms']:.1f} ms | iterations: {info.get('iterations', '?')}"
    return 'GPU report supplied; device/timing unavailable | Implicit Euler time stepping'


def render(mesh, directory, out, report=None, fps=15, hold=1.5):
    if not isinstance(fps, int) or fps < 1 or not np.isfinite(hold) or hold < 0:
        raise ValueError('fps must be a positive integer and hold must be finite and nonnegative')
    out = Path(out)
    if out.suffix.lower() != '.gif':
        raise ValueError('--out must end in .gif')
    png, checks = out.with_suffix('.png'), out.with_name(out.stem + '_validation.json')
    if any(path.exists() for path in (out, png, checks)):
        raise FileExistsError(f'refusing to overwrite output: {out}')
    meta, frames, iterations = load_frames(mesh, directory)
    result = validate(mesh, meta, frames)
    print(json.dumps(result, indent=2))
    stamp = report_stamp(report, meta['name'])
    n, length = meta['n'], meta['length']
    axis = np.asarray(meta['axis_m'])
    xx, yy = np.meshgrid(axis, axis)
    peak = result['peak_drawdown_m']
    norm = Normalize(0, peak)
    levels = np.linspace(0, peak, 10)[1:]
    stride = max(1, int(np.ceil(n / 17)))
    selection = (slice(1, -1, stride), slice(1, -1, stride))
    fig = plt.figure(figsize=(10, 5.8), layout='constrained')
    layout = fig.add_gridspec(1, 2, width_ratios=[1.05, 1])
    ax_map, ax_section = fig.add_subplot(layout[0]), fig.add_subplot(layout[1])
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap='YlGnBu'), ax=ax_map,
                 label='Drawdown (m)', shrink=0.76)
    title = fig.suptitle('')
    fig.supxlabel(stamp + f'\n{n*n:,} FEM unknowns | Confined aquifer | Arrows show flow direction'
                  '\nHydraulic head is relative to the initial level', fontsize=8)

    def update(index):
        step = min(index, meta['steps'])
        field = np.pad(frames[step].reshape(n, n), 1)
        ax_map.clear()
        ax_section.clear()
        ax_map.pcolormesh(xx, yy, field, cmap='YlGnBu', norm=norm, shading='auto', rasterized=True)
        visible = levels[levels < field.max()]
        if len(visible):
            ax_map.contour(xx, yy, field, levels=visible, colors='#26516c', linewidths=0.65)
        gy, gx = np.gradient(field, meta['spacing'])
        speed = np.hypot(gx, gy)
        active = speed > peak / length * 1e-3
        # q = -T grad(head) = T grad(drawdown); display unit directions only.
        ux = np.divide(gx, speed, out=np.zeros_like(gx), where=active)
        uy = np.divide(gy, speed, out=np.zeros_like(gy), where=active)
        ax_map.quiver(xx[selection], yy[selection], ux[selection], uy[selection],
                      color='#334b59', angles='xy', scale_units='xy', scale=22 / length, width=0.003)
        ax_map.plot(*meta['well_xy'], marker='o', ms=6, color='#c24a30', mec='white', label='Pumping well')
        ax_map.axhline(length / 2, color='#c24a30', ls='--', lw=0.9)
        ax_map.set(xlim=(0, length), ylim=(0, length), xlabel='East (m)', ylabel='North (m)',
                   title='Drawdown and groundwater flow', aspect='equal')
        ax_map.legend(loc='upper right', fontsize=8)
        # Interpolate the central slice for both odd and even grid sizes.
        mid = (n + 1) / 2
        lower, upper = int(np.floor(mid)), int(np.ceil(mid))
        section = 0.5 * (field[lower] + field[upper])
        ax_section.axhline(0, color='#60747e', ls='--', lw=1, label='Initial hydraulic head')
        ax_section.fill_between(axis, -section, -1.15 * peak, color='#dcecf3')
        ax_section.plot(axis, -section, color='#2377a0', lw=2.5, label='Current hydraulic head')
        ax_section.axvline(length / 2, color='#c24a30', lw=2, alpha=0.7)
        ax_section.set(xlim=(0, length), ylim=(-1.15 * peak, 0.15 * peak), xlabel='East (m)',
                       ylabel='Hydraulic head change (m)', title='Section through the pumping well')
        ax_section.grid(alpha=0.2)
        ax_section.legend(loc='upper right', fontsize=8)
        ax_section.text(0.04, 0.04, f"Pumping: {meta['pumping']:g} m³/day\n"
                        f"Peak drawdown: {field.max():.3f} m",
                        transform=ax_section.transAxes, fontsize=9, va='bottom',
                        bbox=dict(facecolor='white', edgecolor='none', alpha=0.9))
        title.set_text(f"A pumping well switches on  |  Day {step * meta['dt']:.3f}")

    out.parent.mkdir(parents=True, exist_ok=True)
    count = len(frames) + round(hold * fps)
    animation = FuncAnimation(fig, update, frames=count, interval=1000 / fps, blit=False, repeat=False)
    try:
        animation.save(str(out), writer=PillowWriter(fps=fps), dpi=100)
        update(meta['steps'])
        fig.savefig(png, dpi=160)
        checks.write_text(json.dumps(result, indent=2) + '\n')
    finally:
        plt.close(fig)
    print(f'Wrote {out}, {png} and {checks}')
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mesh', help='generator output ending in _mesh.json')
    ap.add_argument('--frames', required=True)
    ap.add_argument('--report')
    ap.add_argument('--out', default='groundwater.gif')
    ap.add_argument('--fps', type=int, default=15)
    ap.add_argument('--hold', type=float, default=1.5, help='final hold in seconds')
    args = ap.parse_args()
    try:
        render(args.mesh, args.frames, args.out, args.report, args.fps, args.hold)
    except (ValueError, OSError, KeyError) as exc:
        ap.error(str(exc))


if __name__ == '__main__':
    main()
