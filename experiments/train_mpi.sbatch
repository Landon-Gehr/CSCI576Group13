#!/bin/bash
# NEAT training with one MPI rank per genome (rank 0 also runs the NEAT algorithm itself).
# Submit from the repo root; every argument after the script name is passed to experiments/train.py:
#   sbatch experiments/train_mpi.sbatch --config experiments/configs/sequence_xor.json --generations 300 --output results/xor_mpi
# Override Slurm settings on the command line instead of editing, e.g. fewer ranks / debug queue:
#   sbatch --ntasks=8 --partition=debug --time=00:30:00 experiments/train_mpi.sbatch --generations 20 --output results/mpi_debug
#SBATCH --job-name=neat-train
#SBATCH --partition=compute
#SBATCH --ntasks=100
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=1G
#SBATCH --time=04:00:00
#SBATCH --output=results/slurm-%x-%j.out

# Use the project conda env directly (no "conda activate" needed inside batch jobs).
NEAT_ENV=/scratch/lsgehr/.conda_envs/neat-env
export PATH="$NEAT_ENV/bin:$PATH"
# One thread per rank: the networks are tiny, extra threads only slow things down.
export OMP_NUM_THREADS=1
# Show per-generation progress in the Slurm output file as it happens.
export PYTHONUNBUFFERED=1

cd "$SLURM_SUBMIT_DIR"
echo "job $SLURM_JOB_ID on $SLURM_JOB_NODELIST with $SLURM_NTASKS ranks: train.py $*"
mpiexec -n "$SLURM_NTASKS" python -m experiments.train --mpi "$@"
