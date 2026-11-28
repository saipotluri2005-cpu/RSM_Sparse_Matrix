#!/bin/bash
#SBATCH -J fluid
#SBATCH -o fluid.%j.txt
#SBATCH -p gh-dev
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 72
#SBATCH -t 01:00:00
#SBATCH -A TRA25006

# ---------------------------------------------------------------------------
# Navier-Stokes (FLIP) water in a shaken glass tank. The pressure step of every
# time step is a mixed finite-element system (Raviart-Thomas velocity, constant
# pressure per element) assembled COO -> CSR and solved with gpu_cg on the H200.
#
#   sbatch fluid.slurm                       # 160 cells along the tank, 8 s
#   NX=224 SIM_SECONDS=10 sbatch fluid.slurm     # finer (about 3x the work)
#
# Output: fluid_out/ (water_NNNN.bin surface meshes, foam_NNNN.bin whitewater,
# frames.txt, scene.txt) and preview.png. Render it photoreal on a computer with
# Blender: blender -b -P viz/fluid/render_water_blender.py -- fluid_out renders
# Generated with assistance of claude code
# ---------------------------------------------------------------------------
set -u
ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
cd "$ROOT"
NX="${NX:-160}"
SECONDS_SIM="${SIM_SECONDS:-8}"
OUT="${OUT:-fluid_out}"
module unload nvidia/24.7 > /dev/null 2>&1
module load gcc/14.2.0 cuda/13.3
module load python3 > /dev/null 2>&1

make fluid || exit 1
rm -rf "$OUT"
export OMP_NUM_THREADS=72 OMP_PLACES=cores OMP_PROC_BIND=close
./viz/fluid/flip_gpu nx=$NX seconds=$SECONDS_SIM out="$OUT" || exit 1
python3 viz/fluid/preview_water.py "$OUT" --out "$OUT/preview.png" 2> /dev/null || true
du -sh "$OUT"
