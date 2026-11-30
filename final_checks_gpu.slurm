#!/bin/bash
#SBATCH -J final_gpu
#SBATCH -o final_gpu.%j.txt
#SBATCH -p gh
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 72
#SBATCH -t 01:00:00
#SBATCH -A TRA25006
# Final-report checks on the GPU node: versions, compute-sanitizer,
# time by phase at N = 16.8 M, Nsight Compute.  sbatch final_checks_gpu.slurm
set -u
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=72 OMP_PLACES=cores OMP_PROC_BIND=close
SDK=/home1/apps/nvidia/Linux_aarch64/26.9
WORK=final_gpu_$SLURM_JOB_ID; mkdir -p $WORK

echo "=== 1. versions ==="
date; hostname; git rev-parse HEAD; git describe --tags --always
module list 2>&1
make gpu-info
g++ --version | head -1
nvidia-smi --query-gpu=name,memory.total,clocks.max.sm,driver_version --format=csv
make gpu cpu_sparse_v2 test_gpu_logic || exit 1

echo "=== matrices ==="
( cd $WORK && python3 ../gen_poisson.py --3d 32 64 128 256 )
M32=$WORK/poisson3d_32.mtx; M64=$WORK/poisson3d_64.mtx
M128=$WORK/poisson3d_128.mtx; M256=$WORK/poisson3d_256.mtx

SAN=$(command -v compute-sanitizer || find $SDK -name compute-sanitizer -type f 2>/dev/null | head -1)
NCU=$(command -v ncu || find $SDK -path '*Nsight_Compute*' -name ncu -type f 2>/dev/null | head -1)
echo "compute-sanitizer: $SAN"; echo "ncu: $NCU"

echo "=== 2a. memcheck (every GPU mode, N = 262K) ==="
for cfg in "GPU_MATRIX=hbm SPMV=cusparse" "GPU_MATRIX=hbm SPMV=fused" \
           "GPU_MATRIX=managed SPMV=cusparse" "GPU_MATRIX=host SPMV=fused" \
           "GPU_MATRIX=hbm SPMV=fused PRECOND=jacobi"; do
  echo "--- $cfg"
  env $cfg PIPELINE=0 "$SAN" --tool memcheck --leak-check full --error-exitcode 1 ./gpu_cg $M64 \
    | grep -E "ERROR SUMMARY|Iterations|Relative Residual|LEAK"
  echo "exit code: ${PIPESTATUS[0]}"
done

echo "=== 2b. racecheck + synccheck (N = 32K) ==="
for tool in racecheck synccheck; do
  for spmv in fused cusparse; do
    echo "--- $tool SPMV=$spmv"
    SPMV=$spmv CUDA_GRAPH=0 PIPELINE=0 "$SAN" --tool $tool --error-exitcode 1 ./gpu_cg $M32 \
      | grep -E "ERROR SUMMARY|RACECHECK SUMMARY|hazard|Iterations"
    echo "exit code: ${PIPESTATUS[0]}"
  done
done

echo "=== 3. time by phase, N = 16.8 M, 3 runs ==="
for r in 1 2 3; do
  echo "--- run $r"
  PIPELINE=0 ./gpu_cg $M256 | grep -E "Threads:|Iterations|Read Time|Build Time|Transfer Time|Setup Time|Solve Time|Result Copy|Bandwidth|Relative Residual"
done

echo "=== 4. Nsight Compute, N = 2.1 M ==="
for spmv in cusparse fused; do
  echo "--- SPMV=$spmv"
  SPMV=$spmv CUDA_GRAPH=0 PIPELINE=0 "$NCU" --launch-skip 40 --launch-count 12 \
    --section SpeedOfLight --section MemoryWorkloadAnalysis --section Occupancy --section LaunchStats \
    -o $WORK/ncu_$spmv ./gpu_cg $M128 > /dev/null
  "$NCU" --import $WORK/ncu_$spmv.ncu-rep --print-summary per-kernel \
    --metrics dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__warps_active.avg.pct_of_peak_sustained_active,l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum
done

rm -f $WORK/*.mtx
echo "=== done ==="
