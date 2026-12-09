#!/bin/bash
# Session 9 batch of jobs (run from the repo root:  bash experiments/submit_maze6.sh).
# 1) "summary" videos for the existing maze5 runs: best of generations + every agent of the first, last
#    and 3 in-between recorded generations (one render job per run).
# 2) Three new 6x6-cell runs WITHOUT the previous-move input (memory must come from RNN/LSTM cells),
#    illegal-move penalty 0: fixed maze, random mazes from scratch, random mazes seeded from the fixed
#    maze's best genome. The random runs grow the maze by one cell once the generation's best genome
#    has the best possible score 3 generations in a row (up to 9x9 cells). Each run is followed by its
#    summary videos.
set -e
RENDER="experiments/render_video.sbatch"
TRAIN="--partition=student --ntasks=16 --nodes=1 experiments/train_mpi.sbatch --simulation maze"

for run in maze5_fixed_short maze5_seeded_short maze5_random_unseeded maze5_fixed_no_illegal maze5_fixed_previous_move \
           maze5_random_no_illegal maze5_random_no_illegal_seeded maze5_random_previous_move \
           maze5_random_previous_move_seeded; do
    sbatch --job-name=summary-$run $RENDER results/$run summary
done

FIXED=$(sbatch --parsable --job-name=maze6-fixed --time=01:00:00 $TRAIN \
    --config experiments/configs/maze6_fixed.json --generations 150 \
    --record-trajectories --record-generations 0 10 25 50 100 149 --output results/maze6_fixed \
    --description "FIXED 6x6 maze (seed 0), illegal penalty 0, no previous-move input, from scratch. Is the fixed maze still solvable at 6x6 without handing over the previous move?")
RANDOM_RUN=$(sbatch --parsable --job-name=maze6-random --time=01:30:00 $TRAIN \
    --config experiments/configs/maze6_random.json --generations 300 --grow-maze-after 3 --max-maze-cells 9 \
    --record-trajectories --record-generations 0 25 50 100 200 299 --output results/maze6_random \
    --description "RANDOM 6x6 mazes, illegal penalty 0, no previous-move input, FROM SCRATCH, maze grows by 1 cell after 3 perfect generations in a row (max 9x9).")
SEEDED=$(sbatch --parsable --dependency=afterok:$FIXED --job-name=maze6-seeded --time=01:30:00 $TRAIN \
    --config experiments/configs/maze6_random.json --generations 300 --grow-maze-after 3 --max-maze-cells 9 \
    --initial-genome results/maze6_fixed/best_genome.json \
    --record-trajectories --record-generations 0 25 50 100 200 299 --output results/maze6_random_seeded \
    --description "RANDOM 6x6 mazes, illegal penalty 0, no previous-move input, SEEDED from results/maze6_fixed/best_genome.json, maze grows by 1 cell after 3 perfect generations in a row (max 9x9).")

for pair in "$FIXED:maze6_fixed" "$RANDOM_RUN:maze6_random" "$SEEDED:maze6_random_seeded"; do
    sbatch --dependency=afterok:${pair%%:*} --job-name=summary-${pair#*:} $RENDER results/${pair#*:} summary
done
echo "training jobs: fixed $FIXED, random $RANDOM_RUN, seeded $SEEDED"
