#!/bin/bash
# Stage 8: CPU utilization of the parallel-population scheduler. Same total work in every run
# (80 genomes per generation in total, 50 generations, random XOR length 5-100 per genome); 1 rank
# coordinates, 16 evaluate. Submit from the repo root:  sbatch experiments/stage8_utilization.sbatch
#SBATCH --job-name=stage8-utilization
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
CONFIG=experiments/configs/sequence_xor_parallel_timing.json
run() {
    name=$1; shift
    experiments/run_with_retry.sh 4m 5 mpiexec -n "$SLURM_NTASKS" python -m experiments.train_parallel --mpi --config $CONFIG --generations 50 \
        --output results/stage8_parallel/utilization_$name "$@"
}
run A_P1_N80        --populations 1 --population 80 --sync-every 1000 --description "BASELINE: 1 population of 80, never synced (classic synchronous generations, but with the dynamic queue)"
run B_P4_N20_G5     --populations 4 --population 20 --sync-every 5    --description "4 populations of 20, global sync every 5 generations"
run C_P4_N20_G1     --populations 4 --population 20 --sync-every 1    --description "4 populations of 20, global sync EVERY generation (no independent generations)"
run D_P8_N10_G5     --populations 8 --population 10 --sync-every 5    --description "8 populations of 10, global sync every 5 generations"
