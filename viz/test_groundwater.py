#!/usr/bin/env python3
"""Numerical and rendering checks; runs on a CPU without changing existing files.

python3 viz/test_groundwater.py
Reference frames created here are CPU test fixtures, never GPU results.
"""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
from scipy import sparse
from scipy.io import mmread
from scipy.sparse.linalg import cg, factorized

from gen_groundwater import build, generate
from render_groundwater import load_frames, render, validate


def reference_frames(root, n=7, steps=8):
    """Independent direct time stepping in the exact on-disk GPU frame format."""
    case = root / 'groundwater'
    meta = generate(case, n=n, steps=steps, sigma=300)
    mesh = root / 'groundwater_mesh.json'
    K = mmread(str(case) + '.mtx').tocsr()
    b = np.asarray(mmread(str(case) + '_b.mtx')).ravel()
    A = K + sparse.eye(n*n) / meta['dt']
    solve = factorized(A.tocsc())
    field = np.zeros(n*n)
    expected = []
    with (root / 'groundwater_frames.txt').open('w') as index:
        index.write('# step time max_T cg_iterations file\n')
        for step in range(steps + 1):
            if step:
                field = solve(b + expected[-1] / meta['dt'])
            expected.append(field.copy())
            filename = f'groundwater_frame_{step:04d}.bin'
            field.astype(np.float32).tofile(root / filename)
            index.write(f'{step} {step * meta["dt"]:.6g} {field.max():.6g} 0 {filename}\n')
    return mesh, meta, np.asarray(expected), K, b


class GroundwaterTests(unittest.TestCase):
    def test_fem_operator_and_pumping(self):
        n = 7
        K, b, axis, mass = build(n=n, sigma=200)
        # On this particular triangulation the independently derived 5-point
        # operator equals the FEM stiffness after lumped-storage normalization.
        one_d = sparse.diags([-np.ones(n-1), 2*np.ones(n), -np.ones(n-1)], [-1, 0, 1])
        expected = (sparse.kronsum(one_d, one_d) * 200 / (0.001 * axis[1]**2)).toarray()
        np.testing.assert_allclose(K.toarray(), expected, atol=1e-14)
        np.testing.assert_allclose(K.toarray(), K.toarray().T, atol=1e-14)
        self.assertGreater(np.linalg.eigvalsh(K.toarray()).min(), 0)
        self.assertAlmostEqual(float(mass * b.sum()), 500)
        np.testing.assert_allclose(b.reshape(n, n), b.reshape(n, n)[::-1, ::-1])
        self.assertEqual(int(b.argmax()), (n*n)//2)

    def test_incremental_cg_against_direct_time_steps(self):
        with tempfile.TemporaryDirectory() as tmp:
            mesh, meta, expected, K, b = reference_frames(Path(tmp))
            A = K + sparse.eye(K.shape[0]) / meta['dt']
            # Replay the existing GPU routine's increment equation, including
            # a permutation, then restore original numbering for comparison.
            order = np.random.default_rng(41).permutation(len(b))
            reordered = A[order][:, order].tocsr()
            field = np.zeros(len(b))
            for exact in expected[1:]:
                rhs = b[order] + field / meta['dt'] - reordered @ field
                increment, info = cg(reordered, rhs, rtol=1e-11, atol=0)
                self.assertEqual(info, 0)
                field += increment
                restored = np.empty_like(field)
                restored[order] = field
                np.testing.assert_allclose(restored, exact, rtol=1e-9, atol=1e-11)
            saved_meta, saved, _ = load_frames(mesh, tmp)
            np.testing.assert_allclose(saved, expected, rtol=1e-6, atol=1e-8)
            result = validate(mesh, saved_meta, saved)
            self.assertLess(result['max_relative_water_balance_error'], 1e-5)
            self.assertLess(result['max_relative_equation_residual'], 1e-5)
            # A centered well draws water inward from each compass direction.
            padded = np.pad(saved[-1].reshape(meta['n'], meta['n']), 1)
            gy, gx = np.gradient(padded, meta['spacing'])
            middle = (meta['n'] + 1) // 2
            self.assertGreater(gx[middle, 1], 0)
            self.assertLess(gx[middle, -2], 0)
            self.assertGreater(gy[1, middle], 0)
            self.assertLess(gy[-2, middle], 0)
            self.assertTrue(np.all(padded[0] == 0))

    def test_invalid_parameters_and_overwrite(self):
        for kwargs in (dict(n=2), dict(storativity=0), dict(pumping=-1), dict(length=float('nan'))):
            with self.assertRaises(ValueError):
                build(**kwargs)
        with tempfile.TemporaryDirectory() as tmp:
            case = Path(tmp) / 'case'
            with self.assertRaises(ValueError):
                generate(case, steps=0)
            generate(case, n=7, sigma=300)
            original = Path(str(case) + '.mtx').read_bytes()
            with self.assertRaises(FileExistsError):
                generate(case, n=7, sigma=300)
            self.assertEqual(original, Path(str(case) + '.mtx').read_bytes())

    def test_bad_frames_and_failed_solve(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mesh, meta, _, _, _ = reference_frames(root)
            _, frames, _ = load_frames(mesh, root)
            broken = frames.copy()
            broken[3, 0] += 0.1
            with self.assertRaises(ValueError):
                validate(mesh, meta, broken)
            index = root / 'groundwater_frames.txt'
            text = index.read_text()
            index.write_text('\n'.join(text.splitlines()[:-1]) + '\n')
            with self.assertRaisesRegex(ValueError, 'expected 9 frames'):
                load_frames(mesh, root)
            index.write_text(text)
            frame = root / 'groundwater_frame_0001.bin'
            original = frame.read_bytes()
            frame.write_bytes(original[:-4])
            with self.assertRaisesRegex(ValueError, 'float32'):
                load_frames(mesh, root)
            values = np.frombuffer(original, dtype=np.float32).copy()
            values[0] = np.nan
            values.tofile(frame)
            with self.assertRaisesRegex(ValueError, 'nonfinite'):
                load_frames(mesh, root)

    def test_gif_and_still(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mesh, _, _, _, _ = reference_frames(root, n=6, steps=3)
            out = root / 'reference.gif'
            render(mesh, root, out, fps=4, hold=0.5)
            with Image.open(out) as gif:
                self.assertGreaterEqual(gif.n_frames, 4)
                self.assertEqual(gif.size, (1000, 580))
            with Image.open(out.with_suffix('.png')) as still:
                self.assertEqual(still.format, 'PNG')
            checks = json.loads((root / 'reference_validation.json').read_text())
            self.assertEqual(checks['steps'], 3)
            with self.assertRaises(FileExistsError):
                render(mesh, root, out)


if __name__ == '__main__':
    unittest.main()
