#!/usr/bin/env python3
"""CPU reference/packaging tests, with optional real GPU self-test results.

BUILD/smoke_sim --self-test /tmp/smoke-check
python3 viz/test_smoke.py --gpu-results /tmp/smoke-check
"""
import argparse
import csv
import json
from pathlib import Path
import tempfile
import tarfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from scipy import sparse
from scipy.io import mmread
from scipy.ndimage import map_coordinates
from scipy.sparse.linalg import eigsh, spsolve

from render_smoke import json_write, read_run, render, validate_steps, volume


def operators(nx, ny, nz, h):
    """Independent face-incidence construction: A = D W D^T, G = -W D^T."""
    n = nx * ny * nz
    shapes = [(nz, ny, nx + 1), (nz, ny + 1, nx), (nz + 1, ny, nx)]
    counts = [int(np.prod(shape)) for shape in shapes]
    faces = [np.arange(count).reshape(shape) + sum(counts[:c]) for c, (count, shape) in enumerate(zip(counts, shapes))]
    weights = np.ones(sum(counts))
    weights[faces[0][:, :, 0]] = weights[faces[0][:, :, -1]] = 0
    weights[faces[1][:, 0, :]] = 0
    weights[faces[1][:, -1, :]] = 2  # Half-cell distance to pressure-zero top.
    weights[faces[2][0]] = weights[faces[2][-1]] = 0
    cell = np.arange(n)
    columns = [faces[0][:, :, :-1].ravel(), faces[0][:, :, 1:].ravel(),
               faces[1][:, :-1, :].ravel(), faces[1][:, 1:, :].ravel(),
               faces[2][:-1].ravel(), faces[2][1:].ravel()]
    D = sparse.coo_matrix((np.repeat([-1, 1, -1, 1, -1, 1], n) / h,
                          (np.tile(cell, 6), np.concatenate(columns))), shape=(n, sum(counts))).tocsr()
    G = -sparse.diags(weights) @ D.T
    return D, G.tocsr(), (-D @ G).tocsr(), shapes


def validate_gpu(directory):
    root = Path(directory)
    info = json.loads((root / 'test.json').read_text())
    nx, ny, nz, h, dt = (info[key] for key in ('nx', 'ny', 'nz', 'h', 'dt'))
    D, G, expected, shapes = operators(nx, ny, nz, h)
    actual = mmread(root / 'pressure.mtx').tocsr()
    difference = actual - expected
    if difference.nnz and np.max(np.abs(difference.data)) > 2e-7:
        raise AssertionError('GPU pressure assembly differs from independent incidence operators')
    asymmetry = actual - actual.T
    if asymmetry.nnz and np.max(np.abs(asymmetry.data)) > 1e-12:
        raise AssertionError('pressure matrix is not symmetric')
    smallest = float(eigsh(expected, k=1, which='SA', return_eigenvectors=False)[0])
    if smallest <= 0:
        raise AssertionError('pressure matrix is not positive definite')
    before = np.concatenate([np.fromfile(root / f'velocity_before_{c}.f32', dtype=np.float32) for c in range(3)])
    after = np.concatenate([np.fromfile(root / f'velocity_after_{c}.f32', dtype=np.float32) for c in range(3)])
    b = np.fromfile(root / 'rhs.f64', dtype=np.float64)
    pressure = np.fromfile(root / 'pressure.f64', dtype=np.float64)
    np.testing.assert_allclose(b, -D @ before.astype(float) / dt, rtol=1e-5, atol=2e-5)
    direct = spsolve(actual, b)
    error = float(np.linalg.norm(pressure - direct) / np.linalg.norm(direct))
    residual = float(np.linalg.norm(actual @ pressure - b) / np.linalg.norm(b))
    if error > 2e-5 or residual > 2e-6:
        raise AssertionError(f'pressure error={error}, residual={residual}')
    corrected = before - dt * G @ pressure
    np.testing.assert_allclose(after, corrected, rtol=2e-5, atol=2e-6)
    before_div, after_div = D @ before, D @ after
    reduction = float(np.linalg.norm(after_div) / np.linalg.norm(before_div))
    if reduction > 1e-4:
        raise AssertionError('pressure projection did not reduce divergence sufficiently')
    fields = []
    start = 0
    for shape in shapes:
        count = int(np.prod(shape))
        fields.append(after[start:start + count].reshape(shape))
        start += count
    for wall in (fields[0][:, :, 0], fields[0][:, :, -1], fields[1][:, 0, :], fields[2][0], fields[2][-1]):
        np.testing.assert_array_equal(wall, 0)
    if abs(fields[1][:, -1, :].sum() * h**2) > 2e-5:
        raise AssertionError('net top flux violates incompressibility')
    shape = (nz, ny, nx)
    scalar = np.fromfile(root / 'scalar_before.f32', dtype=np.float32).reshape(shape)
    transported = np.fromfile(root / 'scalar_after.f32', dtype=np.float32).reshape(shape)
    coords = np.indices(shape, dtype=float)
    coords[2] -= .2 * dt / h
    reference = map_coordinates(scalar, coords, order=1, mode='nearest', prefilter=False)
    np.testing.assert_allclose(transported, reference, rtol=2e-5, atol=1e-6)
    np.testing.assert_allclose(np.fromfile(root / 'constant_after.f32', dtype=np.float32), .4, atol=1e-7)
    blank = np.fromfile(root / 'blank.rgb', dtype=np.uint8).reshape(640, 640, 3)
    blob = np.fromfile(root / 'blob.rgb', dtype=np.uint8).reshape(640, 640, 3)
    if blank.min() < 10 or blob.min() < 10 or np.max(np.abs(blob.astype(float) - blank)) < 20:
        raise AssertionError('GPU renderer has unwritten pixels or cannot show a density blob')
    sources = [np.fromfile(root / f'source_{i}.f32', dtype=np.float32) for i in range(3)]
    np.testing.assert_array_equal(sources[0], sources[1])
    if np.array_equal(sources[0], sources[2]) or not np.all(np.isfinite(sources)) or sources[0].max() <= 0:
        raise AssertionError('source is not deterministic for a fixed seed or does not respond to its seed')
    if not info['zero_flow_passed']:
        raise AssertionError('zero-flow test failed')
    return dict(passed=True, pressure_relative_solution_error=error, pressure_relative_residual=residual,
                divergence_reduction_ratio=reduction, smallest_pressure_eigenvalue=smallest,
                advection_max_absolute_error=float(np.max(np.abs(transported - reference))),
                zero_flow_passed=True, wall_conditions_passed=True)


def fixture(root):
    """Synthetic CPU packaging fixture, explicitly labeled as test data."""
    (root / 'raw').mkdir()
    config = dict(schema=1, nx=10, ny=16, nz=10, compact_nx=10, compact_ny=16, compact_nz=10,
                  width=96, height=96, azimuth=35, elevation=12, duration=.02, unknowns=1600,
                  gpu='CPU packaging test fixture')
    summary = dict(status='complete', completed=True, frames=3, steps=2, simulation_time=.02, cg_solve_ms=1.)
    json_write(root / 'config.json', config)
    json_write(root / 'summary.json', summary)
    with (root / 'frames.csv').open('w') as stream:
        stream.write('frame,time,step,volume,rgb\n')
        for i in range(3):
            name = f'frame_{i:04d}'
            data = np.full((10, 16, 10), i * .1, dtype=np.float32)
            data.tofile(root / 'raw' / (name + '.f32'))
            image = np.full((96, 96, 3), 20 + i * 40, dtype=np.uint8)
            image.tofile(root / 'raw' / (name + '.rgb'))
            stream.write(f'{i},{i*.01},{i},raw/{name}.f32,raw/{name}.rgb\n')
    with (root / 'steps.csv').open('w') as stream:
        stream.write('step,time,dt,iterations,cg_residual,div_before_rms,div_after_rms,cfl,max_density,max_temperature,step_wall_ms\n')
        stream.write('1,0.01,0.01,20,1e-7,1,1e-6,0.1,0.1,0.1,1\n2,0.02,0.01,21,1e-7,1,1e-6,0.1,0.2,0.2,2\n')
    return config, summary


class SmokeTests(unittest.TestCase):
    def test_incidence_operator_spd_and_projection(self):
        D, G, A, _ = operators(5, 8, 5, .2)
        np.testing.assert_allclose(A.toarray(), A.toarray().T)
        self.assertGreater(np.linalg.eigvalsh(A.toarray()).min(), 0)
        rng = np.random.default_rng(379)
        # G maps a pressure field to velocities satisfying all solid walls.
        velocity = G @ rng.normal(size=A.shape[0])
        pressure = spsolve(A, -D @ velocity)
        np.testing.assert_allclose(D @ (velocity - G @ pressure), 0, atol=1e-10)

    def test_compression_render_and_overwrite_protection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture(root)
            checks = render(root, fps=10, hold=.2)
            self.assertTrue(checks['passed'])
            with Image.open(root / 'smoke.gif') as gif:
                self.assertEqual(gif.n_frames, 3)
                self.assertEqual(gif.size, (96, 196))
            with np.load(root / 'volumes/frame_0002.npz', allow_pickle=False) as saved:
                self.assertEqual(saved['density'].dtype, np.float16)
                np.testing.assert_allclose(saved['density'], .2, atol=1e-4)
            with self.assertRaises(ValueError):
                render(root)
            config = json.loads((root / 'config.json').read_text())
            frame = read_run(root)[3][2]
            # The archived compact snapshot can be read without raw volumes.
            (root / frame['volume']).unlink()
            np.testing.assert_allclose(volume(root, config, frame), .2, atol=1e-4)

    def test_corruption_and_failed_projection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config, summary = fixture(root)
            frame = read_run(root)[3][1]
            source = root / frame['volume']
            source.write_bytes(b'wrong length')
            with self.assertRaises(ValueError):
                volume(root, config, frame)
            steps = root / 'steps.csv'
            steps.write_text(steps.read_text().replace('1e-6', '1'))
            with self.assertRaisesRegex(ValueError, 'divergence'):
                validate_steps(root, summary)
            index = root / 'frames.csv'
            index.write_text(index.read_text().replace('raw/frame_0000.f32', '../other.f32'))
            with self.assertRaises(ValueError):
                read_run(root)

    def test_incomplete_run_label_and_camera_requirements(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, summary = fixture(root)
            summary.update(status='budget_exhausted', completed=False)
            json_write(root / 'summary.json', summary)
            with self.assertRaisesRegex(ValueError, 'camera changes'):
                render(root, azimuth=80)
            self.assertEqual(render(root)['status'], 'budget_exhausted')

    def test_timing_forecast(self):
        from smoke_job import pilot_forecast
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            json_write(root / 'summary.json', dict(status='pilot'))
            with (root / 'steps.csv').open('w') as stream:
                stream.write('dt,step_wall_ms\n' + '.01,2\n' * 12)
            result = pilot_forecast(root, 6)
            self.assertEqual(result['estimated_steps'], 1200)
            self.assertAlmostEqual(result['conservative_seconds'], 126)

    def test_auto_fallback_and_transfer_archive(self):
        import smoke_job
        commands = []
        def simulated_execute(command, report):
            # Exercise orchestration without presenting synthetic data as a
            # GPU simulation. Actual numerical GPU tests are separate above.
            commands.append(list(map(str, command)))
            report.write_text('CPU orchestration test fixture\n')
            if '--self-test' in command:
                Path(command[-1]).mkdir()
                return
            destination = Path(command[command.index('--out') + 1])
            destination.mkdir(parents=True)
            if '--pilot-steps' in command:
                json_write(destination / 'summary.json', dict(status='pilot'))
                latency = 1000 if destination.name == 'large' else 10
                (destination / 'steps.csv').write_text('dt,step_wall_ms\n' + f'.01,{latency}\n' * 12)
            else:
                fixture(destination)
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp)
            root = parent / 'run'
            with patch.object(smoke_job, 'execute', simulated_execute), patch.object(smoke_job, 'validate_gpu', return_value=dict(passed=True)):
                status = smoke_job.run('/bin/true', root, preset='auto')
            self.assertEqual(status, 0)
            simulation = commands[-1]
            self.assertEqual(simulation[simulation.index('--nx') + 1], '120')
            archive = parent / 'run_results.tar.gz'
            with tarfile.open(archive) as bundle:
                names = bundle.getnames()
                self.assertTrue(any(name.endswith('/simulation/volumes/frame_0002.npz') for name in names))
                self.assertTrue(any(name.endswith('/manifest.json') for name in names))
                self.assertFalse(any('/raw/' in name or '/build/' in name for name in names))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu-results', action='append', default=[])
    args, remaining = parser.parse_known_args()
    for directory in args.gpu_results:
        print(json.dumps(validate_gpu(directory), indent=2))
    unittest.main(argv=['test_smoke.py'] + remaining)


if __name__ == '__main__':
    main()
