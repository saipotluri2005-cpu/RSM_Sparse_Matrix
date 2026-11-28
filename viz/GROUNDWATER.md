# Groundwater drawdown after a pumping well switches on

Submit from the repository root on TACC Vista:

```bash
sbatch viz_groundwater.slurm
```

The job uses the same `gh-dev` partition, `TRA25006` allocation, 72 CPU cores,
45-minute limit, and GCC/CUDA modules as `viz.slurm`. Override Slurm settings
on submission if your allocation differs, for example `sbatch -A YOUR_ACCOUNT
viz_groundwater.slurm`. It does not submit any other jobs.

Each submission creates a fresh directory under `viz_out/groundwater/`, prints
its path, and produces:

- `groundwater.gif`: drawdown contours, groundwater flow directions, and a
  hydraulic-head cross-section through the well, evolving over physical time.
- `groundwater.png`: the final state.
- `groundwater_validation.json`: equation residuals, water balance, storage
  release, total extraction, and peak drawdown.
- `cases/`: the matrix, pumping vector, and JSON mesh/physical metadata.
- `frames/`: the solver's float32 drawdown snapshots and frame index.
- `gpu_report.txt`: the original GPU solver report, also shown in the job log.

Existing source files, results and executables are preserved. If the root GPU
executable is absent or older than its sources, the script copies the required
sources and Makefile into the new run directory and builds there. These copies
and the executable can remain with the run. No Makefile edits are required.

An example generated with the defaults is included in
[`../results/viz/groundwater.gif`](../results/viz/groundwater.gif), with a PNG,
validation JSON, and `groundwater_gpu_report.txt` beside it. This preview was
solved on a local RTX 4060 Laptop GPU using the unchanged solver, compiled for
that GPU. All 120 steps were compared with independent SciPy direct solves;
the worst relative solution difference was `3.03e-8`. The job script was also
exercised locally with a small GPU case and a no-op module command. Vista's
module loading and Slurm scheduling still require verification on Vista.

## Dependencies and controls

Use Python 3 with `numpy`, `scipy`, `matplotlib`, and `pillow`. Pillow writes
the GIF directly; ffmpeg and a graphical display are unnecessary. The script
checks imports before building or solving. It never installs packages on the
compute node. If the Python module lacks packages, create an environment on a
suitable login/development node, install these packages there, and select its
interpreter with `PYTHON=/absolute/path/to/venv/bin/python sbatch
viz_groundwater.slurm`. The environment must match the compute node architecture.

| Environment variable | Default | Meaning |
|---|---:|---|
| `GW_N` | 127 | Interior nodes per side; unknowns = N² |
| `GW_LENGTH` | 2000 | Square domain width, m |
| `GW_TRANSMISSIVITY` | 200 | Aquifer transmissivity, m²/day |
| `GW_STORATIVITY` | 0.001 | Dimensionless storage coefficient |
| `GW_PUMPING` | 500 | Total continuous extraction, m³/day |
| `GW_SIGMA` | 30 | Gaussian pumping patch standard deviation, m |
| `GW_STEPS` | 120 | Implicit time steps; every step is saved |
| `GW_DAYS` | 1 | Simulated time, days |
| `GW_OUT` | `viz_out/groundwater` | Parent for unique run directories |
| `PYTHON` | `python3` | Python interpreter |

For a longer, finer example:

```bash
GW_N=191 GW_STEPS=180 GW_DAYS=2 sbatch viz_groundwater.slurm
```

For a faster preview, also widen the source so it remains resolved:

```bash
GW_N=63 GW_SIGMA=60 GW_STEPS=60 sbatch viz_groundwater.slurm
```

## Physical and numerical interpretation

This is an illustrative homogeneous, isotropic **confined aquifer**, initially
at uniform hydraulic head. The boundary remains at that initial head, supplying
water as pumping continues. Positive drawdown `s` is the reduction in head:
`head change = -s`. The cross-section shows hydraulic head relative to the
initial level; it is not the top of a draining saturated layer or a physical
ground-surface depression. See the [USGS confined/unconfined pumping example](https://pubs.usgs.gov/circ/1999/circ1186/html/boxa.html)
for the distinction between head response and aquifer type.

The governing equation is `S ds/dt - div(T grad(s)) = p`, with zero initial and
boundary drawdown. Each square is split into two linear FEM triangles along
the same diagonal. Lumped storage at each interior node is the same constant
`m = S dx²`. Boundary nodes are removed, and both stiffness and load are divided
by `m`. The resulting symmetric positive definite operator solves
`ds/dt + K s = b`. For this mesh it also equals the familiar five-point
diffusion stencil. The normalized Gaussian pumping load integrates to exactly
the requested extraction; it represents a resolved pumping region rather than
an unresolved borehole. Increase resolution when decreasing its width.

The solver's existing `HEAT_STEPS` and `HEAT_DT` interface implements precisely
this diffusion equation using backward Euler:

```text
(K + I/dt) s_new = s_old/dt + b
```

Only the interpretation of the values differs from the heat example. The
solver log retains its original heat/temperature wording. The new renderer
labels the fields as groundwater drawdown. Flow arrows point along
`T grad(s) = -T grad(head)` and show direction with fixed-length arrows; they
do not represent particle speed. Color limits and plot axes remain fixed.

This is synthetic example data, not a calibrated model of a real aquifer.
Fixed boundary head can influence late-time drawdown; increasing the domain
while maintaining spatial resolution reduces that influence. Time-step and
mesh refinement can assess numerical accuracy. The initial frame has no flow;
the well switches on immediately afterward and remains on.

## Render saved results elsewhere

Copy the entire run directory, preserving `cases/` and `frames/`, and run:

```bash
python3 viz/render_groundwater.py PATH_TO_RUN/cases/groundwater_mesh.json \
  --frames PATH_TO_RUN/frames --report PATH_TO_RUN/gpu_report.txt \
  --out PATH_TO_RUN/groundwater_local.gif
```

`--fps 15` and `--hold 1.5` control playback and the final pause. A new output
name is required when files already exist. The renderer requires all time
steps, checks frame sizes, ordering, times and finiteness, and validates the
actual frame values before writing an animation. Equation residuals must be
below `5e-4` relative to the source norm, and per-step water balance error below
`1e-3` relative to extraction; these allow float32 snapshot rounding. Failed
validation exits nonzero. The boundary-inflow calculation independently checks
that extraction equals storage release plus supply from the exterior.

## CPU validation

```bash
python3 viz/test_groundwater.py
bash -n viz_groundwater.slurm
```

The tests use temporary directories and independent SciPy direct solves. They
check the FEM operator, positive definiteness, source normalization, numbering
and permutation restoration, incremental CG versus direct time stepping, water
balance, inward flow, invalid inputs, overwrite protection, and GIF/PNG output.
CPU fixtures are test data and are never labeled as GPU results. A real GPU
integration run requires a Vista compute node; submit the Slurm job and inspect
its validation report and job log.
