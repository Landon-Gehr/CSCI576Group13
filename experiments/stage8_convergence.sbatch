#!/bin/bash
# Stage 8: does NEAT still improve / converge under the parallel-population scheme? Not a results run.
# For one simulation: 4 populations x N genomes with a global sync every 5 generations, and a reference
# with ONE population of 4N genomes (classic synchronous NEAT, same queue). The best genome of every
# population in every generation is scored on 20 fixed held-out seeds afterwards (heldout_champion in
# history.csv, middle panel of parallel_curves.png). 1 rank coordinates, 16 evaluate.
#   sbatch experiments/stage8_convergence.sbatch sequence_xor 150
#   sbatch experiments/stage8_convergence.sbatch pole_balancing 40
#   sbatch experiments/stage8_convergence.sbatch maze 200
#SBATCH --job-name=stage8-convergence
#SBATCH --partition=student
#SBATCH --ntasks=17
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=1G
#SBATCH --time=02:00:00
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
SIMULATION=$1
GENERATIONS=$2
case $SIMULATION in
    sequence_xor)   CONFIG=experiments/configs/convergence_xor.json;  SIZE=50 ;;
    pole_balancing) CONFIG=experiments/configs/convergence_pole.json; SIZE=50 ;;
    maze)           CONFIG=experiments/configs/convergence_maze.json; SIZE=40 ;;
    *) echo "unknown simulation $SIMULATION"; exit 1 ;;
esac
run() {
    name=$1; populations=$2; size=$3; sync=$4; description=$5
    experiments/run_with_retry.sh 50m 5 mpiexec -n "$SLURM_NTASKS" python -m experiments.train_parallel --mpi \
        --simulation $SIMULATION --config $CONFIG --generations $GENERATIONS --populations $populations \
        --population $size --sync-every $sync --heldout-episodes 20 \
        --output results/stage8_parallel/convergence/${SIMULATION}_$name --description "$description"
}
run P4_G5 4 $SIZE 5 "convergence check: $SIMULATION, 4 populations x $SIZE genomes, global sync every 5 generations"
run P1_reference 1 $((4 * SIZE)) 100000 "convergence reference: $SIMULATION, ONE population of $((4 * SIZE)) genomes (classic NEAT, never syncs)"
