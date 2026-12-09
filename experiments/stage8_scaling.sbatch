#!/bin/bash
# Stage 8 scaling sweeps of the parallel-population scheduler on sequence XOR (random length 5-100 per
# genome). 1 rank coordinates, 16 evaluate. 30 generations, 3 seeds per setting. One sweep per job:
#   sbatch experiments/stage8_scaling.sbatch populations   # P = 1 2 4 8 16   (N=20, G=5)
#   sbatch experiments/stage8_scaling.sbatch size          # N = 10 20 40 80  (P=4, G=5)
#   sbatch experiments/stage8_scaling.sbatch sync          # G = 1 2 5 10 15 30 (P=4, N=20; 30 = never sync)
# Table + plots afterwards: python -m experiments.stage8_scaling_report
#SBATCH --job-name=stage8-scaling
#SBATCH --partition=student
#SBATCH --ntasks=17
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=1G
#SBATCH --time=00:30:00
#SBATCH --output=results/slurm-%x-%j.out
# fail fast; each run is retried with a time limit (import failures hang mpiexec, see run_with_retry.sh)
set -euo pipefail
export PATH=/scratch/lsgehr/.conda_envs/neat-env/bin:$PATH
export OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1
cd "$SLURM_SUBMIT_DIR"
# warm up: import everything once in one process first (the env's import failures hit most when
# 17 ranks start at once); retried like the runs
experiments/run_with_retry.sh 5m 5 python -c "import numpy, torch, matplotlib.pyplot, gymnasium, PIL, mpi4py"
SWEEP=$1
run() {
    populations=$1; size=$2; sync=$3; seed=$4
    experiments/run_with_retry.sh 4m 5 mpiexec -n "$SLURM_NTASKS" python -m experiments.train_parallel --mpi \
        --config experiments/configs/sequence_xor_parallel_timing.json --generations 30 \
        --populations $populations --population $size --sync-every $sync --seed $seed --heldout-episodes 10 \
        --output results/stage8_parallel/scaling/$SWEEP/P${populations}_N${size}_G${sync}_seed${seed} \
        --description "scaling sweep '$SWEEP': P=$populations populations x N=$size genomes, sync every G=$sync, seed $seed"
}
for seed in 0 1 2; do
    case $SWEEP in
        populations) for value in 1 2 4 8 16; do run $value 20 5 $seed; done ;;
        size)        for value in 10 20 40 80; do run 4 $value 5 $seed; done ;;
        sync)        for value in 1 2 5 10 15 30; do run 4 20 $value $seed; done ;;
        *) echo "unknown sweep $SWEEP"; exit 1 ;;
    esac
done
