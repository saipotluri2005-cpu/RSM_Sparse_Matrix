#!/bin/bash
#SBATCH -J criterion
#SBATCH -o criterion.%j.txt
#SBATCH -p gh
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 72
#SBATCH -t 02:00:00
#SBATCH -A TRA25006
# Proposal success criterion: (a) reordered GPU vs single-threaded CPU on the same
# unreordered system, end to end, >= 1 M unknowns; (b) RCM cuts GPU memory traffic.
set -u
cd "$SLURM_SUBMIT_DIR"
SDK=/home1/apps/nvidia/Linux_aarch64/26.9
NCU=$(command -v ncu || find $SDK -path '*Nsight_Compute*' -name ncu -type f 2>/dev/null | head -1)
W=criterion_$SLURM_JOB_ID; mkdir -p $W
git rev-parse HEAD
make gpu cpu_sparse_v2 > /dev/null || exit 1

echo "=== matrices ==="
( cd $W && python3 ../gen_poisson.py 1000 && python3 ../gen_poisson.py --3d 128 256 )
for m in poisson2d_1000 poisson3d_128 poisson3d_256; do
  python3 scramble_mtx.py $W/$m.mtx $W/${m}_scrambled.mtx
done

KEYS="Threads:|Iterations|Read Time|Build Time|Bandwidth|Transfer Time|Solve Time|Result Copy|Relative Residual"
run() {
  local label=$1; shift
  for r in 1 2 3; do
    echo "--- $label, run $r"
    local t0=$(date +%s.%N)
    local out=$(env "$@" 2>&1)
    local t1=$(date +%s.%N)
    echo "$out" | grep -E "$KEYS"
    echo "WALL $(echo "$t0 $t1" | awk '{printf "%.2f", $2 - $1}') s"
  done
}

echo "=== (a) end to end: single-threaded CPU, unreordered  vs  GPU with RCM ==="
for m in poisson2d_1000 poisson2d_1000_scrambled poisson3d_128 poisson3d_128_scrambled poisson3d_256; do
  echo "##### $m"
  run "CPU 1 thread, REORDER=none" OMP_NUM_THREADS=1 REORDER=none ./cpu_sparse_v2 $W/$m.mtx
  run "GPU, REORDER=rcm" OMP_NUM_THREADS=72 OMP_PLACES=cores OMP_PROC_BIND=close REORDER=rcm PIPELINE=0 ./gpu_cg $W/$m.mtx
done

echo "=== (b) GPU time, unreordered vs RCM, same scrambled files ==="
for m in poisson3d_128_scrambled poisson3d_256_scrambled; do
  echo "##### $m"
  run "GPU, REORDER=none" OMP_NUM_THREADS=72 REORDER=none PIPELINE=0 ./gpu_cg $W/$m.mtx
  run "GPU, REORDER=rcm"  OMP_NUM_THREADS=72 REORDER=rcm  PIPELINE=0 ./gpu_cg $W/$m.mtx
done

echo "=== (b) GPU memory traffic (Nsight Compute), 16 kernel launches in mid-solve ==="
for m in poisson3d_128_scrambled poisson3d_256_scrambled; do
  for ro in none rcm; do
    echo "##### $m REORDER=$ro"
    OMP_NUM_THREADS=72 REORDER=$ro CUDA_GRAPH=0 PIPELINE=0 MAX_ITERS=40 "$NCU" \
      --launch-skip 60 --launch-count 16 \
      --metrics dram__bytes_read.sum,dram__bytes_write.sum,lts__t_sectors_srcunit_tex_op_read.sum,gpu__time_duration.sum \
      --csv --print-units base ./gpu_cg $W/$m.mtx 2>/dev/null | grep -E "dram__bytes|lts__t_sectors|gpu__time" \
      | awk -F'","' '{gsub(/["]/,"",$NF); gsub(/,/,"",$NF); k=$(NF-2); s[k]+=$NF} END {for (k in s) printf "  %-45s %.0f\n", k, s[k]}'
  done
done

rm -f $W/*.mtx
echo "=== done ==="
