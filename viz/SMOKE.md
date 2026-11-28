# 3D buoyant smoke using the original GPU CG solver

This adds a fluid driver and rendering pipeline. Every existing solver, example,
Makefile and result stays unchanged. `smoke_cg_adapter.cuh` includes the original
`gpu_cg.cu` in the new executable, renaming only its unused CLI entry point. Each
pressure projection calls the original `solve_on_gpu<true>` implementation, with
its Jacobi preconditioner, cuSPARSE SpMV and CUDA-graph machinery. No alternative
CG implementation or external fluid solver is substituted.

## Submit on Vista

From the repository root, using the Python environment created for groundwater:

```bash
PYTHON="$HOME/venvs/groundwater/bin/python" sbatch viz_smoke.slurm
```

Start with a small preview if desired:

```bash
SMOKE_PRESET=preview PYTHON="$HOME/venvs/groundwater/bin/python" sbatch viz_smoke.slurm
```

Python needs NumPy, SciPy and Pillow; no new Python dependencies, GUI, ffmpeg,
or GPU Python packages are required. The script checks imports before compiling.
It uses the same Vista compiler/CUDA modules and allocation as the working
groundwater job, with one GH200 node, 72 CPU cores, and a 45-minute limit.
Override allocation/partition through `sbatch` if necessary. Watch with
`squeue -u "$USER"` and `tail -f fem_smoke.JOBID.txt`.

| Variable | Default | Meaning |
|---|---|---|
| `PYTHON` | `python3` | Interpreter with NumPy, SciPy and Pillow |
| `SMOKE_PRESET` | `auto` | `preview`, `standard`, `large`, or timed automatic selection |
| `SMOKE_DURATION` | `6` | Requested dimensionless simulation time |
| `SMOKE_BUDGET` | `1500` | Seconds allowed for validation, pilots and simulation |
| `SMOKE_SEED` | `379` | Reproducible source-perturbation phase |
| `SMOKE_WIDTH`, `SMOKE_HEIGHT` | `640`, `640` | GPU image dimensions, before captions |
| `SMOKE_OUT` | `$SCRATCH/rsm_smoke` | Parent directory for unique runs |

Without `$SCRATCH`, output defaults to `viz_out/rsm_smoke/` in the repository.
The overall Slurm limit includes compilation, simulation, GIF assembly and
archiving. The 25-minute simulation budget leaves time for the other stages;
it is a target, not a guaranteed runtime. Pilots measure this particular node.
Do not increase `SMOKE_BUDGET` without allowing more time in the Slurm request.

Presets:

| Preset | Grid | Pressure unknowns per step |
|---|---|---:|
| preview | 40 × 64 × 40 | 102,400 |
| standard | 120 × 192 × 120 | 2,764,800 |
| large | 160 × 256 × 160 | 6,553,600 |

`auto` runs 24 validated pilot steps on large, then standard if needed. It
projects later work using twice the observed step count and 2.5 times the
slowest recent step time, plus snapshot overhead. The selected simulation
restarts from zero. If neither million-cell preset fits, it stops with a clear
message; it does not silently substitute the preview. Explicit presets bypass
the timing pilots but still run the numerical self-test. Later flow can require
smaller steps than a pilot predicts, so the driver monitors elapsed time too.
Runtime or step-limit stops produce a clearly marked **INCOMPLETE** GIF, retain
the reached state, and return a nonzero job status after packaging. A numerical
failure stops without presenting an unvalidated simulation as a successful GIF.

## What is simulated

A continuous smoke/heat source near the bottom of a 1 × 1.6 × 1 dimensionless
chamber drives a buoyant plume. Smoke and temperature are transported by the
computed velocity; buoyancy is `2 * temperature - 0.05 * smoke density` in the
upward direction. Temperature cools at rate 0.20, and smoke decays at 0.025.
The Gaussian source adds smoke/heat at maximum rates 10/6 and caps them at one.
It emits continuously, with intensity varying smoothly from 15% to 100% over a
1.6-unit period. Its center wobbles within 0.035 of the central axis. A seeded
horizontal force with amplitude 0.25, localized near the source, breaks symmetry.
These specified source conditions produce rising puffs; they do not prescribe
the downstream plume shape. No vorticity-confinement force is added.

This new fluid example uses finite differences on a staggered MAC grid, rather
than FEM elements. It follows the advection/body-force/pressure-projection
approach described in [Bridson's fluid simulation notes](https://www.cs.ubc.ca/~rbridson/fluidsimulation/).
Velocity and tracers use trilinear semi-Lagrangian advection with midpoint
backtracing. The boundary has no normal flow at the sides and bottom, and zero
pressure at the open top; incoming tracer/temperature there is ambient zero.
Tangential velocity sampling uses clamped extrapolation, so these are free-slip
solid walls, not a resolved viscous no-slip boundary layer.

The pressure matrix is `A = -D G`, with the same divergence `D` and gradient `G`
used to project velocities. The top pressure boundary is half a cell from the
top cell centers; its doubled coefficient makes the operator symmetric positive
definite without an artificial gauge pin. For each step:

```text
A pressure = -divergence(intermediate velocity) / dt
velocity = intermediate velocity - dt * gradient(pressure)
```

The matrix and fluid fields remain in GPU memory. The original CG routine
allocates its workspace and copies its pressure result to pinned host memory
on each call. The new driver copies that pressure back to the GPU for velocity
correction, preserving the original interface. These costs are measured, not
hidden in the fluid or rendering timings. This work is on one GPU; there is
no multi-node domain decomposition. Millions of pressure unknowns and repeated
solves make it substantially larger than the 16,129-unknown groundwater case,
but utilization and speedup must be judged from measured timings.

Velocity/tracers are float32, pressure/CG are float64. CG tolerance is `1e-6`
with a 2,000-iteration limit. Adaptive steps use a CFL target of one, an
acceleration allowance, a maximum dt of 0.01, and a hard 4,000-step limit.
After-step CFL above two, nonfinite values, CG failure, or failed divergence
reduction abort the simulation. The divergence check allows a float32 velocity
roundoff floor, and the renderer rechecks step diagnostics.

The model is an illustrative inviscid Boussinesq smoke simulation, with numerical
dissipation from interpolation. It is not calibrated fire, combustion, or
engineering-grade turbulence CFD. The plume may look smoother at preview
resolution. Fixed seed/configuration gives reproducible forcing; atomic GPU
reductions may cause small floating-point differences between runs.

## Outputs and transfer

The log prints a unique run directory and a sibling `run_JOBID_SUFFIX_results.tar.gz`.
Transfer that archive to preserve the compact outputs and sources. Also save
`fem_smoke.JOBID.txt` from the submission directory for scheduler/module messages.

The run contains:

```text
run_JOBID_SUFFIX/
  compiler.txt, build.log, job_report.txt
  provenance.json, pilot_forecasts.json (auto only), manifest.json
  sources/                      exact source snapshots, including unchanged CG
  validation/                   GPU test fixtures and independent CPU checks
  pilots/                       small timing/diagnostic records (auto only)
  build/smoke_sim                new executable; excluded from transfer archive
  simulation/
    config.json, summary.json   dimensions, device, parameters, status, timings
    steps.csv, frames.csv       numerical diagnostics and snapshot times
    smoke.gif, smoke.png, smoke_validation.json
    volumes/frame_NNNN.npz      float16 compressed density plus physical time
    raw/                       GPU RGB/f32 intermediates; excluded from archive
```

Images are volume ray marches of the computed full-resolution density, with
translucent absorption and simple light attenuation. The standard playback is
15 fps with a final 1.5-second hold. Default sampling is every 0.05 simulation
time units, giving 121 frames for a completed six-unit run. Intermediate RGB
files are about 149 MB at default resolution. Compact density snapshots have
at most 128 cells along their largest axis: up to about 198 MB uncompressed
float16 for all 121 snapshots, usually substantially less after compression.
The archive also contains diagnostics and source snapshots; its actual size is
printed by filesystem tools. It omits executables and uncompressed intermediates.
There is no need to transfer the Python environment. Scratch is temporary;
transfer results promptly under TACC's scratch-retention policy.

`manifest.json` lists archive payload file sizes and SHA-256 hashes. Provenance
records the included original solver's source hashes. `steps.csv` separates CG
solve/setup/call times, pressure copies in each direction, fluid updates,
correction, divergence, CFL, and residuals. `summary.json` adds total iterations,
render/snapshot time, and the actual completion status. Raw snapshots are retained
on Vista for troubleshooting; only compressed density is needed to rerender.

## Render another angle

Unpack the archive, then run on a GPU compute node with a freshly built executable
for that machine:

```bash
make -f viz/smoke.mk smoke SMOKE_BUILD=/absolute/new/build
python3 viz/render_smoke.py /path/to/run/simulation \
  --exe /absolute/new/build/smoke_sim --azimuth 100 --elevation 18 \
  --out /path/to/new_angle.gif
```

This uses the saved compact density fields, not a new fluid simulation. The new
angle is lower-resolution than the original full-grid volume rendering. A GPU
is required for ray marching; assembling the existing raw RGB images into a GIF
does not require one. Use a new output name to preserve existing results. If
rerendering the same camera after transferring only the compact archive, also
provide `--exe`, since raw RGB images were deliberately excluded.

## Validate or build locally

```bash
python3 viz/test_smoke.py
bash -n viz_smoke.slurm
```

GPU validation, on a GPU compute node:

```bash
make -f viz/smoke.mk smoke SMOKE_BUILD=/absolute/new/build
/absolute/new/build/smoke_sim --self-test /absolute/new/test-output
python3 viz/test_smoke.py --gpu-results /absolute/new/test-output
```

The independent CPU construction uses face incidence matrices, checks SPD and
boundary coefficients, compares GPU pressure to a SciPy direct solve, verifies
velocity correction and wall fluxes, and compares advection to an independently
interpolated scalar. CPU-only tests cover archive-volume round trips, malformed
data, incomplete-run labeling, GIF generation, and overwrite protection.

The build imports the existing Makefile's flags without editing it. On an x86
GPU workstation, override its Vista-specific flags and cuSPARSE location, e.g.:

```bash
make -f viz/smoke.mk smoke SMOKE_BUILD=/tmp/smoke-build \
  NVFLAGS='-std=c++17 -O3 -arch=sm_89 -Xcompiler=-fopenmp,-O3,-march=native' \
  CUSPARSE=/lib/x86_64-linux-gnu/libcusparse.so
```

Choose the CUDA architecture for your actual GPU. The new Slurm job builds for
Vista using the unchanged repository's existing `sm_90` configuration.

## Included preview and checks performed

[`../results/viz/smoke_preview.gif`](../results/viz/smoke_preview.gif) is a real
local GPU simulation at an intermediate 80 × 128 × 80 grid, higher than the quick
40 × 64 × 40 preview preset but smaller than the Vista presets. It completed
six time units in 602 steps, with 360,548 original CG iterations and 121 frames.
The preview, PNG, configuration, summary, validation results, and provenance
are saved under `results/viz/smoke_preview*`. The driver now additionally records
model constants in its configuration; the numerical kernels are the same as
those used for the included preview.

Local RTX 4060 checks also included a 24-step, 2,764,800-unknown pilot, independent
GPU pressure/advection tests, six CPU tests, transfer-archive hash verification,
and rerendering a new camera angle using only the archived compact fields.
The complete Slurm script was exercised locally with substituted module commands
and x86 compiler flags. Vista's actual modules, scheduling, and automatic preset
selection timings still require a Vista run. All pre-existing tracked files
were checked for unchanged content.

CUDA-event solve timings are the values returned by the unchanged solver.
Host wall timers are recorded separately and are used for pilot selection;
timers from different clock domains should not be added together or assumed
to agree exactly, especially on a local virtualized GPU environment.
