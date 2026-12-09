#!/bin/bash
# Render one replay video from a recorded run (visualizations/replay.py). One video per job so many
# videos render in parallel (~0.2 s per frame). Every argument goes to visualizations.replay, e.g.:
#   sbatch experiments/render_video.sbatch results/pole_balancing_record_partial best-of-generations
#   sbatch experiments/render_video.sbatch results/pole_balancing_record_partial generation --generation 8
# Output: RUN_DIR/videos/*.mp4; the launch command is appended to RUN_DIR/videos/launch_commands.txt and
# this batch script is copied to RUN_DIR/videos/render_video.sbatch.
#SBATCH --job-name=render-video
#SBATCH --partition=student
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=02:00:00
#SBATCH --output=results/slurm-%x-%j.out

NEAT_ENV=/scratch/lsgehr/.conda_envs/neat-env
export PATH="$NEAT_ENV/bin:$PATH"
export OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1

cd "$SLURM_SUBMIT_DIR"
RUN_DIRECTORY=$1
mkdir -p "$RUN_DIRECTORY/videos"
echo "job $SLURM_JOB_ID ($SLURM_JOB_NAME, $SLURM_JOB_PARTITION): python -m visualizations.replay $*" \
    >> "$RUN_DIRECTORY/videos/launch_commands.txt"
scontrol write batch_script "$SLURM_JOB_ID" "$RUN_DIRECTORY/videos/render_video.sbatch" > /dev/null 2>&1
python -m visualizations.replay "$@"
