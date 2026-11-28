#!/usr/bin/env python3
"""Validate, compress and assemble smoke outputs; rerender compact volumes on a GPU.

python3 viz/render_smoke.py RUN_DIR
python3 viz/render_smoke.py RUN_DIR --exe BUILD/smoke_sim --azimuth 95 --out new.gif
"""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def json_write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def read_run(directory):
    root = Path(directory)
    config = json.loads((root / 'config.json').read_text())
    summary = json.loads((root / 'summary.json').read_text())
    if config['schema'] != 1 or summary['status'] not in ('complete', 'budget_exhausted', 'step_limit'):
        raise ValueError('unsupported run schema or unsuccessful simulation')
    for key in ('nx', 'ny', 'nz', 'compact_nx', 'compact_ny', 'compact_nz', 'width', 'height'):
        if not isinstance(config[key], int) or not 1 <= config[key] <= 1920:
            raise ValueError(f'invalid dimension: {key}')
    if (config['ny'] * 5 != config['nx'] * 8 or config['nz'] != config['nx']
            or config['compact_ny'] * 5 != config['compact_nx'] * 8
            or config['compact_nz'] != config['compact_nx'] or config['compact_ny'] > 128):
        raise ValueError('unsupported grid geometry or oversized compact volume')
    for value in summary.values():
        if isinstance(value, (float, int)) and not np.isfinite(value):
            raise ValueError('nonfinite summary value')
    with (root / 'frames.csv').open(newline='') as stream:
        frames = list(csv.DictReader(stream))
    if len(frames) != summary['frames'] or len(frames) < 2:
        raise ValueError('expected at least two indexed frames matching the summary')
    previous = -1.
    for index, row in enumerate(frames):
        time = float(row['time'])
        if int(row['frame']) != index or not np.isfinite(time) or time <= previous or int(row['step']) < 0:
            raise ValueError('frame ordering or time is invalid')
        for key, suffix in (('volume', 'f32'), ('rgb', 'rgb')):
            if row[key] != f'raw/frame_{index:04d}.{suffix}':
                raise ValueError('unexpected frame path')
        previous = time
    if float(frames[0]['time']) != 0 or not np.isclose(previous, summary['simulation_time'], rtol=1e-6, atol=1e-7):
        raise ValueError('frame times do not cover the reported simulation')
    if summary['completed'] != (summary['status'] == 'complete'):
        raise ValueError('inconsistent completion status')
    if summary['completed'] and not np.isclose(previous, config['duration'], rtol=1e-6, atol=1e-7):
        raise ValueError('complete run did not reach requested duration')
    return root, config, summary, frames


def validate_steps(root, summary):
    with (root / 'steps.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != summary['steps'] or not rows:
        raise ValueError('step diagnostics are missing or incomplete')
    previous = 0.
    worst_residual = worst_divergence = 0.
    for step, row in enumerate(rows, 1):
        values = {key: float(value) for key, value in row.items()}
        if not all(np.isfinite(value) for value in values.values()):
            raise ValueError('nonfinite step diagnostics')
        if int(values['step']) != step or values['time'] <= previous or not 0 < values['dt'] <= .01000001:
            raise ValueError('invalid time stepping diagnostics')
        if not np.isclose(values['time'] - previous, values['dt'], rtol=1e-5, atol=1e-8):
            raise ValueError('time increment disagrees with dt')
        previous = values['time']
        if not 0 <= values['iterations'] <= 2000 or not 0 <= values['cg_residual'] <= 2e-6:
            raise ValueError('pressure CG failed its tolerance/iteration limits')
        if not 0 <= values['cfl'] <= 2 or not 0 <= values['max_density'] <= 1.00001 or not 0 <= values['max_temperature'] <= 1.00001:
            raise ValueError('CFL, smoke density or temperature is outside its safety bounds')
        allowance = .001 * values['div_before_rms'] + 32 * np.finfo(np.float32).eps * max(1, values['cfl'] / values['dt'])
        if not 0 <= values['div_after_rms'] <= allowance or values['div_before_rms'] < 0:
            raise ValueError('pressure projection did not satisfy divergence tolerance')
        worst_residual = max(worst_residual, values['cg_residual'])
        worst_divergence = max(worst_divergence, values['div_after_rms'])
    if not np.isclose(previous, summary['simulation_time'], rtol=1e-6, atol=1e-7):
        raise ValueError('step diagnostics do not cover simulation time')
    return dict(passed=True, steps_checked=len(rows), max_cg_relative_residual=worst_residual,
                max_divergence_rms=worst_divergence, status=summary['status'],
                interpretation='Checks numerical projection and saved data; not an engineering turbulence validation.')


def volume(root, config, frame):
    shape = (config['compact_nz'], config['compact_ny'], config['compact_nx'])
    target = root / 'volumes' / f"frame_{int(frame['frame']):04d}.npz"
    source = root / frame['volume']
    if source.exists():
        if source.stat().st_size != int(np.prod(shape)) * 4:
            raise ValueError(f'{source}: wrong volume byte count')
        data = np.fromfile(source, dtype=np.float32).reshape(shape)
    elif target.exists():
        with np.load(target, allow_pickle=False) as saved:
            data = saved['density'].astype(np.float32)
            if not np.isclose(float(saved['time']), float(frame['time'])):
                raise ValueError('compact volume time disagrees with index')
    else:
        raise FileNotFoundError(f'missing density snapshot: {source} or {target}')
    if data.shape != shape or not np.isfinite(data).all() or data.min() < 0 or data.max() > 1.00001:
        raise ValueError('invalid compact density snapshot')
    if target.exists():
        with np.load(target, allow_pickle=False) as saved:
            if not np.array_equal(saved['density'], data.astype(np.float16)):
                raise ValueError('existing compressed snapshot disagrees with raw data')
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(target, density=data.astype(np.float16), time=float(frame['time']))
    return data


def font(size):
    try:
        return ImageFont.truetype('DejaVuSans.ttf', size)
    except OSError:
        return ImageFont.load_default()


def annotate(image, config, summary, time):
    width, height = image.size
    canvas = Image.new('RGB', (width, height + 100), '#0c1522')
    canvas.paste(image, (0, 34))
    draw = ImageDraw.Draw(canvas)
    incomplete = '' if summary['completed'] else ' [INCOMPLETE]'
    draw.text((14, 8), f'Buoyant smoke plume | t = {time:.2f}{incomplete}', fill='#e7edf5', font=font(17))
    y = height + 39
    draw.text((14, y), f"{config['nx']} x {config['ny']} x {config['nz']} | {config['unknowns']:,} pressure unknowns", fill='#d7e2f0', font=font(14))
    draw.text((14, y + 19), f"{config['gpu']} | Original GPU CG: {summary['cg_solve_ms']/1000:.2f} s total", fill='#b9cddd', font=font(13))
    draw.text((14, y + 38), 'Dimensionless smoke simulation | Pressure projected every time step', fill='#92aabd', font=font(12))
    return canvas


def render(directory, out=None, exe=None, azimuth=None, elevation=None, fps=15, hold=1.5):
    if fps < 1 or fps > 100 or not np.isfinite(hold) or hold < 0:
        raise ValueError('fps must be 1..100 and hold must be finite and nonnegative')
    root, config, summary, frames = read_run(directory)
    checks = validate_steps(root, summary)
    out = Path(out) if out else root / 'smoke.gif'
    still, validation = out.with_suffix('.png'), out.with_name(out.stem + '_validation.json')
    if out.suffix.lower() != '.gif' or any(p.exists() for p in (out, still, validation)):
        raise ValueError('choose a new .gif output path; GIF, still and validation must not exist')
    changed_camera = azimuth is not None or elevation is not None
    if changed_camera and exe is None:
        raise ValueError('camera changes require --exe pointing to the GPU smoke_sim executable')
    azimuth = config['azimuth'] if azimuth is None else azimuth
    elevation = config['elevation'] if elevation is None else elevation
    if not np.isfinite(azimuth) or not np.isfinite(elevation) or abs(elevation) > 80:
        raise ValueError('camera angles must be finite; elevation must lie between -80 and 80')
    if exe is not None:
        exe = str(Path(exe).resolve(strict=True))
    images = []
    with tempfile.TemporaryDirectory(prefix='smoke-render-') as scratch:
        for frame in frames:
            density = volume(root, config, frame)
            rgb = root / frame['rgb']
            if changed_camera or not rgb.exists():
                if exe is None:
                    raise ValueError('raw images absent: supply --exe to rerender the compressed volumes on a GPU')
                source, rgb = Path(scratch) / 'density.f32', Path(scratch) / f"{frame['frame']}.rgb"
                density.astype(np.float32).tofile(source)
                subprocess.run([exe, '--render-volume', str(source), '--nx', str(config['compact_nx']),
                                '--width', str(config['width']), '--height', str(config['height']),
                                '--azimuth', str(azimuth), '--elevation', str(elevation), '--image', str(rgb)], check=True)
            expected = config['width'] * config['height'] * 3
            if rgb.stat().st_size != expected:
                raise ValueError(f'{rgb}: wrong RGB byte count')
            pixels = rgb.read_bytes()
            # This renderer always has a lit, nonblack background. Completely
            # black pixels indicate unwritten/invalid GPU output, not smoke.
            if np.any(np.all(np.frombuffer(pixels, dtype=np.uint8).reshape(-1, 3) == 0, axis=1)):
                raise ValueError(f'{rgb}: black pixels indicate incomplete GPU image output')
            image = Image.frombytes('RGB', (config['width'], config['height']), pixels)
            images.append(annotate(image, config, summary, float(frame['time'])))
    out.parent.mkdir(parents=True, exist_ok=True)
    durations = [int(round((i + 1) * 100 / fps) - round(i * 100 / fps)) * 10 for i in range(len(images))]
    durations[-1] += int(round(hold * 100)) * 10
    images[0].save(out, save_all=True, append_images=images[1:], duration=durations, loop=0, optimize=False)
    images[-1].save(still)
    checks.update(frames_checked=len(frames), camera_azimuth=azimuth, camera_elevation=elevation,
                  compact_volume_dtype='float16', compact_grid=[config['compact_nx'], config['compact_ny'], config['compact_nz']])
    json_write(validation, checks)
    print(f'Wrote {out}, {still}, {validation}; compressed volumes in {root / "volumes"}', flush=True)
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory')
    parser.add_argument('--out')
    parser.add_argument('--exe')
    parser.add_argument('--azimuth', type=float)
    parser.add_argument('--elevation', type=float)
    parser.add_argument('--fps', type=int, default=15)
    parser.add_argument('--hold', type=float, default=1.5)
    args = parser.parse_args()
    try:
        render(**vars(args))
    except (ValueError, OSError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(1, f'Smoke rendering failed: {error}\n')


if __name__ == '__main__':
    main()
