#!/bin/bash
#SBATCH -J fem_groundwater
#SBATCH -o fem_groundwater.%j.txt
#SBATCH -p gh-dev
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 72
#SBATCH -t 00:45:00
#SBATCH -A TRA25006

# sbatch viz_groundwater.slurm
# GW_N=191 GW_STEPS=180 GW_DAYS=2 sbatch viz_groundwater.slurm
# See viz/GROUNDWATER.md for units, controls and local rendering.
set -euo pipefail
ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
cd "$ROOT"
module unload nvidia/24.7 > /dev/null 2>&1 || true
module load gcc/14.2.0 cuda/13.3
module load python3
export MPLBACKEND=Agg
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-72}"
export OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/groundwater-mpl-${SLURM_JOB_ID:-$$}"
PYTHON="${PYTHON:-python3}"
"$PYTHON" -c 'import numpy, scipy, matplotlib, PIL' || {
    echo "Missing dependencies. Set PYTHON to an environment with numpy, scipy, matplotlib and pillow." >&2
    exit 1
}
# Build in a new run directory so even an existing gpu_cg executable is untouched.
OUT_BASE="${GW_OUT:-viz_out/groundwater}"
mkdir -p "$OUT_BASE"
RUN=$(mktemp -d "$OUT_BASE/run_${SLURM_JOB_ID:-local}_XXXXXX")
RUN=$(cd "$RUN" && pwd)
CASE="$RUN/cases/groundwater"
mkdir -p "$RUN/frames"
if [[ -x ./gpu_cg && gpu_cg -nt gpu_cg.cu && gpu_cg -nt sparse_prep.hpp && gpu_cg -nt gpu_cg_logic.hpp ]]; then
    SOLVER="$ROOT/gpu_cg"
else
    cp gpu_cg.cu sparse_prep.hpp gpu_cg_logic.hpp Makefile "$RUN/"
    make -C "$RUN" gpu_cg
    SOLVER="$RUN/gpu_cg"
fi
"$PYTHON" viz/gen_groundwater.py --out "$CASE" \
    --n "${GW_N:-127}" --steps "${GW_STEPS:-120}" --days "${GW_DAYS:-1}" \
    --length "${GW_LENGTH:-2000}" --transmissivity "${GW_TRANSMISSIVITY:-200}" \
    --storativity "${GW_STORATIVITY:-0.001}" --pumping "${GW_PUMPING:-500}" --sigma "${GW_SIGMA:-30}"
DT=$("$PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))["dt"])' "${CASE}_mesh.json")
RHS=file HEAT_STEPS="${GW_STEPS:-120}" HEAT_DT="$DT" FRAME_EVERY=1 \
    FRAME_DIR="$RUN/frames" PRECOND=jacobi TOL=1e-8 MAX_ITERS=200000 \
    SAVE_SOLUTION=0 REORDER=rcm \
    "$SOLVER" "$CASE.mtx" 2>&1 | tee "$RUN/gpu_report.txt"
"$PYTHON" viz/render_groundwater.py "${CASE}_mesh.json" --frames "$RUN/frames" \
    --report "$RUN/gpu_report.txt" --out "$RUN/groundwater.gif"
echo "Completed: $RUN/groundwater.gif"
echo "Still:     $RUN/groundwater.png"
echo "Checks:    $RUN/groundwater_validation.json"
