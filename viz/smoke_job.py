#!/usr/bin/env python3
"""Run smoke validation, select a timed preset, simulate, render and archive."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time

from render_smoke import json_write, render
from test_smoke import validate_gpu


def execute(command, report):
    print('+ ' + ' '.join(map(str, command)), flush=True)
    with report.open('a') as output:
        output.write('+ ' + ' '.join(map(str, command)) + '\n')
        output.flush()
        process = subprocess.Popen(list(map(str, command)), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in process.stdout:
            print(line, end='', flush=True)
            output.write(line)
        result = process.wait()
    if result:
        raise subprocess.CalledProcessError(result, command)


def pilot_forecast(path, duration):
    summary = json.loads((path / 'summary.json').read_text())
    with (path / 'steps.csv').open() as stream:
        steps = list(csv.DictReader(stream))
    if summary['status'] != 'pilot' or len(steps) < 8:
        raise ValueError('timing pilot did not complete enough validated steps')
    # Later buoyancy may require smaller steps. Double the observed step count,
    # allow 2.5x the slowest recent step, and reserve snapshot/render overhead.
    tail = steps[-12:]
    count = min(4000, math.ceil(2 * duration / min(float(row['dt']) for row in tail)))
    step_seconds = max(float(row['step_wall_ms']) for row in tail) / 1000
    return dict(estimated_steps=count, conservative_seconds=count * step_seconds * 2.5 + 120,
                slowest_recent_step_seconds=step_seconds)


def run(exe, out, preset='auto', duration=6., budget=1500., seed=379, width=640, height=640):
    start = time.monotonic()
    root = Path(out).resolve()
    root.mkdir(parents=True, exist_ok=True)
    if (root / 'simulation').exists() or (root / 'provenance.json').exists():
        raise ValueError('run directory already contains a smoke run')
    if not math.isfinite(duration) or duration <= 0 or not math.isfinite(budget) or budget <= 0:
        raise ValueError('duration and budget must be finite and positive')
    exe = Path(exe).resolve(strict=True)
    report = root / 'job_report.txt'
    source_paths = ['gpu_cg.cu', 'sparse_prep.hpp', 'gpu_cg_logic.hpp', 'Makefile', 'viz_smoke.slurm',
                    'viz/smoke.mk', 'viz/smoke_sim.cu', 'viz/smoke_cg_adapter.cuh', 'viz/smoke_core.cuh',
                    'viz/smoke_render.cuh', 'viz/smoke_job.py', 'viz/render_smoke.py', 'viz/test_smoke.py', 'viz/SMOKE.md']
    hashes = {}
    for name in source_paths:
        source = Path(name)
        hashes[name] = hashlib.sha256(source.read_bytes()).hexdigest()
        target = root / 'sources' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    json_write(root / 'provenance.json', dict(source_sha256=hashes, executable_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),
               requested_preset=preset, requested_duration=duration, simulation_budget_seconds=budget,
               slurm_job_id=os.environ.get('SLURM_JOB_ID'), cg_reuse='Original solve_on_gpu<true>; source included unchanged'))
    validation_dir = root / 'validation'
    validation_dir.mkdir()
    execute([exe, '--self-test', validation_dir / 'gpu'], report)
    checks = validate_gpu(validation_dir / 'gpu')
    json_write(validation_dir / 'gpu_validation.json', checks)
    print('Independent pressure and advection validation passed.', flush=True)
    presets = dict(preview=40, standard=120, large=160)
    forecasts = []
    if preset == 'auto':
        chosen = None
        for label in ('large', 'standard'):
            path = root / 'pilots' / label
            path.parent.mkdir(exist_ok=True)
            try:
                execute([exe, '--nx', presets[label], '--out', path, '--pilot-steps', 24,
                         '--duration', max(duration, .25), '--budget', min(180, budget), '--seed', seed,
                         '--width', width, '--height', height], report)
                estimate = pilot_forecast(path, duration)
                estimate['preset'] = label
                forecasts.append(estimate)
                remaining = budget - (time.monotonic() - start)
                if estimate['conservative_seconds'] < remaining:
                    chosen = label
                    break
            except (ValueError, subprocess.CalledProcessError) as error:
                forecasts.append(dict(preset=label, error=str(error)))
            if time.monotonic() - start > budget:
                break
        json_write(root / 'pilot_forecasts.json', forecasts)
        if chosen is None:
            raise ValueError('neither million-cell preset fit the timing/memory pilot; select SMOKE_PRESET=preview or request more time')
    else:
        chosen = preset
    remaining = budget - (time.monotonic() - start)
    if remaining <= 0:
        raise ValueError('validation/pilot exhausted the simulation budget')
    print(f'Selected {chosen}: {presets[chosen]} x {presets[chosen]*8//5} x {presets[chosen]}; {remaining:.1f}s remaining', flush=True)
    execute([exe, '--nx', presets[chosen], '--duration', duration, '--budget', remaining,
             '--seed', seed, '--width', width, '--height', height, '--out', root / 'simulation'], report)
    render(root / 'simulation')
    summary = json.loads((root / 'simulation' / 'summary.json').read_text())
    # Compact transferable payload. Build products and uncompressed intermediate
    # images/volumes stay on Vista and are deliberately excluded from the archive.
    selected = [path for path in root.rglob('*') if path.is_file()
                and 'build' not in path.relative_to(root).parts and 'raw' not in path.relative_to(root).parts]
    manifest = dict(schema=1, status=summary['status'], completed=summary['completed'],
                    elapsed_job_seconds=time.monotonic() - start,
                    files=[dict(path=str(p.relative_to(root)), bytes=p.stat().st_size,
                                sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(selected)],
                    external_slurm_log=f"fem_smoke.{os.environ.get('SLURM_JOB_ID', 'JOBID')}.txt",
                    excluded='build/ executables and simulation/raw/ intermediates; compact snapshots are in simulation/volumes/')
    json_write(root / 'manifest.json', manifest)
    archive = root.with_name(root.name + '_results.tar.gz')
    if archive.exists():
        raise FileExistsError(f'archive exists: {archive}')
    with tarfile.open(archive, 'w:gz') as bundle:
        for path in sorted(selected) + [root / 'manifest.json']:
            bundle.add(path, arcname=str(Path(root.name) / path.relative_to(root)), recursive=False)
    print(f'GIF: {root / "simulation/smoke.gif"}\nTransfer archive: {archive}\nStatus: {summary["status"]}', flush=True)
    return 0 if summary['completed'] else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exe', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--preset', choices=['auto', 'preview', 'standard', 'large'], default='auto')
    parser.add_argument('--duration', type=float, default=6.)
    parser.add_argument('--budget', type=float, default=1500.)
    parser.add_argument('--seed', type=int, default=379)
    parser.add_argument('--width', type=int, default=640)
    parser.add_argument('--height', type=int, default=640)
    args = parser.parse_args()
    try:
        sys.exit(run(**vars(args)))
    except (ValueError, OSError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(1, f'Smoke job failed: {error}\n')


if __name__ == '__main__':
    main()
