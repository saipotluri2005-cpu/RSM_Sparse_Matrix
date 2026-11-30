#!/bin/bash
#SBATCH -J final_cpu
#SBATCH -o final_cpu.%j.txt
#SBATCH -p gg
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 144
#SBATCH -t 01:00:00
#SBATCH -A TRA25006
# Final-report checks on the CPU node: perf stat old vs fixed program,
# perf record (barrier time), ThreadSanitizer.  sbatch final_checks_cpu.slurm
set -u
cd "$SLURM_SUBMIT_DIR"
WORK=final_cpu_$SLURM_JOB_ID; mkdir -p $WORK
unset OMP_NUM_THREADS OMP_THREAD_LIMIT

echo "=== 1. versions ==="
date; hostname; git rev-parse HEAD; git describe --tags --always
module list 2>&1; g++ --version | head -1; perf --version
make all || exit 1
( cd $WORK && python3 ../gen_poisson.py 120 1000 )
M=$WORK/poisson2d_1000.mtx; SMALL=$WORK/poisson2d_120.mtx

EV=cycles,instructions,stall_backend,ll_cache_miss_rd,context-switches
echo "=== 2. perf stat, N = 1 M ==="
for prog in cpu_sparse cpu_sparse_v2; do
  for t in 1 16 64 144; do
    echo "--- $prog, $t threads"
    OMP_NUM_THREADS=$t OMP_PLACES=cores OMP_PROC_BIND=close \
      perf stat -e $EV ./$prog $M 2>&1 | grep -E "Threads|Solve Time|Iterations|cycles|instructions|stall_backend|ll_cache|context|insn per"
  done
done

echo "=== 3. perf record, 144 threads ==="
for prog in cpu_sparse cpu_sparse_v2; do
  echo "--- $prog"
  OMP_NUM_THREADS=144 OMP_PLACES=cores OMP_PROC_BIND=close \
    perf record -q -o $WORK/$prog.perf.data ./$prog $M > /dev/null 2>&1
  perf report -i $WORK/$prog.perf.data --stdio --sort dso 2>/dev/null | grep -v "^#" | head -8
  perf report -i $WORK/$prog.perf.data --stdio --sort symbol 2>/dev/null | grep -v "^#" | head -12
done

echo "=== 4. ThreadSanitizer ==="
make -s cpu_sparse_v2_tsan
for t in 4 16 72; do
  echo "--- cpu_sparse_v2, $t threads"
  OMP_NUM_THREADS=$t TSAN_OPTIONS="halt_on_error=0 report_signal_unsafe=0" \
    setarch $(uname -m) -R ./cpu_sparse_v2_tsan $SMALL 2>&1 | grep -E "WARNING: ThreadSanitizer|SUMMARY|Iterations|Relative" | sort | uniq -c
done

rm -f $WORK/*.mtx
echo "=== done ==="
