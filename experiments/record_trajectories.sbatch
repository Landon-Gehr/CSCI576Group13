#!/bin/bash
# Small NEAT run on pole balancing that records every genome's episodes in every generation (data for the
# replay animations). Serial on purpose: trajectories are recorded where genomes are evaluated.
# 30 genomes x 5 episodes x up to 1200 steps (10 s at 120 Hz), continuous push strength, at most 50
# generations. Two early stops: the best genome is perfect 5 generations in a row, or the best fitness
# ever has not improved for 30 generations. Submit from the repo root with the observation mode:
#   sbatch --job-name=record-pb-partial experiments/record_trajectories.sbatch partial
#   sbatch --job-name=record-pb-full    experiments/record_trajectories.sbatch full
# Output: results/pole_balancing_record_<mode>/ (history, curves, trajectories/, launch record).
#SBATCH --job-name=record-pb
#SBATCH --partition=student
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=results/slurm-%x-%j.out

OBSERVATION_MODE=${1:-partial}
NEAT_ENV=/scratch/lsgehr/.conda_envs/neat-env
export PATH="$NEAT_ENV/bin:$PATH"
export OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1

cd "$SLURM_SUBMIT_DIR"
echo "job $SLURM_JOB_ID on $SLURM_JOB_NODELIST: recording run, $OBSERVATION_MODE observation"
python -m experiments.train --simulation pole_balancing \
    --config experiments/configs/pole_balancing_record_${OBSERVATION_MODE}.json \
    --generations 50 --target-fitness 1200 --target-generations 5 --patience 30 --record-trajectories \
    --output results/pole_balancing_record_${OBSERVATION_MODE}
