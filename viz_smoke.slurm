#!/bin/bash
#SBATCH -J fem_smoke
#SBATCH -o fem_smoke.%j.txt
#SBATCH -p gh-dev
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 72
#SBATCH -t 00:45:00
#SBATCH -A TRA25006

# PYTHON="$HOME/venvs/groundwater/bin/python" sbatch viz_smoke.slurm
# SMOKE_PRESET=preview PYTHON=... sbatch viz_smoke.slurm
# All existing repository files and executables are preserved.
set -euo pipefail
ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
cd "$ROOT"
module unload nvidia/24.7 >/dev/null 2>&1 || true
module load gcc/14.2.0 cuda/13.3
module load python3
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-72}"
export OMP_PROC_BIND=spread
export OPENBLAS_NUM_THREADS=1
# Avoid inheriting slow experimental modes from earlier benchmark sessions.
export GPU_MATRIX=hbm SPMV=cusparse CUDA_GRAPH=1 CHECK_EVERY=16
PYTHON="${PYTHON:-python3}"
"$PYTHON" -c 'import numpy, scipy, PIL' || {
    echo 'Select PYTHON with numpy, scipy and pillow (the groundwater environment works).' >&2
    exit 1
}
BASE="${SMOKE_OUT:-${SCRATCH:-$ROOT/viz_out}/rsm_smoke}"
mkdir -p "$BASE"
RUN=$(mktemp -d "$BASE/run_${SLURM_JOB_ID:-local}_XXXXXX")
RUN=$(cd "$RUN" && pwd)
echo "Smoke run directory: $RUN"
nvcc --version > "$RUN/compiler.txt"
make -f viz/smoke.mk smoke SMOKE_BUILD="$RUN/build" 2>&1 | tee "$RUN/build.log"
"$PYTHON" -u viz/smoke_job.py --exe "$RUN/build/smoke_sim" --out "$RUN" \
    --preset "${SMOKE_PRESET:-auto}" --duration "${SMOKE_DURATION:-6}" \
    --budget "${SMOKE_BUDGET:-1500}" --seed "${SMOKE_SEED:-379}" \
    --width "${SMOKE_WIDTH:-640}" --height "${SMOKE_HEIGHT:-640}"
