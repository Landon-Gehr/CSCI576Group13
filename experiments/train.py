import argparse
import json
import os
import shlex
import subprocess
import sys

import numpy as np

from models.compiler import compile_genome
from neat.genome import Genome, GenomeConfig
from neat.neat import NEAT, NeatConfig, evaluate_serially
from simulations.sequence_xor import SequenceXorSimulation
from simulations.pole_balancing import PoleBalancingSimulation
from simulations.maze import MazeSimulation
from visualizations.topology import plot_genome
from visualizations.training_curve import save_training_curves

# Simulations selectable with --simulation.
SIMULATIONS = {"sequence_xor": SequenceXorSimulation, "pole_balancing": PoleBalancingSimulation,
               "maze": MazeSimulation}


def parse_arguments():
    parser = argparse.ArgumentParser(description="Train NEAT on a simulation (serial, or MPI with --mpi).")
    parser.add_argument("--simulation", default="sequence_xor", choices=sorted(SIMULATIONS))
    parser.add_argument("--config", help='optional JSON: {"genome": {...}, "neat": {...}, "simulation": {...}}')
    parser.add_argument("--population", type=int, help="overrides neat.population_size")
    parser.add_argument("--generations", type=int, default=300)
    parser.add_argument("--episodes", type=int, help="episodes per genome per generation (overrides simulation)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--patience", type=int, help="stop after this many generations without a new best")
    parser.add_argument("--target-fitness", type=float, help="stop once the generation's best fitness reaches this...")
    parser.add_argument("--target-generations", type=int, default=1,
                        help="...in this many generations in a row (early stopping, e.g. 5 perfect generations)")
    parser.add_argument("--record-trajectories", action="store_true",
                        help="save every genome's episodes to OUTPUT/trajectories/ (works with --mpi)")
    parser.add_argument("--record-generations", type=int, nargs="+",
                        help="with --record-trajectories: only these generations (default: every generation)")
    parser.add_argument("--heldout-episodes", type=int, default=300)
    parser.add_argument("--heldout-seed", type=int, default=999)
    parser.add_argument("--output", default="results/train_run")
    parser.add_argument("--mpi", action="store_true", help="spread genome evaluation over MPI ranks")
    parser.add_argument("--initial-genome", help="genome JSON (e.g. an earlier run's best_genome.json) to seed "
                                                 "generation 0 with: 1 exact copy + mutated copies")
    parser.add_argument("--grow-maze-after", type=int,
                        help="maze curriculum: once the generation's best genome scores the best possible fitness "
                             "this many generations in a row, the maze grows by one cell per side (0 = grow every "
                             "generation, only for tests)")
    parser.add_argument("--max-maze-cells", type=int, default=10, help="largest maze size for --grow-maze-after")
    parser.add_argument("--description", default="", help="what this run tests; written to OUTPUT/RUN_INFO.txt")
    return parser.parse_args()


# Combine the optional JSON config with command-line overrides (command line wins).
def build_settings(arguments):
    settings = {"genome": {}, "neat": {}, "simulation": {}}
    if arguments.config:
        with open(arguments.config) as config_file:
            for section, values in json.load(config_file).items():
                settings[section].update(values)
    if arguments.population is not None:
        settings["neat"]["population_size"] = arguments.population
    if arguments.episodes is not None:
        settings["simulation"]["num_episodes"] = arguments.episodes
    return settings


# Keep a record of how the run was launched next to its results: the exact command line and, under
# Slurm, the job's settings and a copy of the submitted batch script (scontrol keeps it for the job).
def save_launch_record(output_directory):
    slurm_job_id = os.environ.get("SLURM_JOB_ID")
    # The module that was really run (train or train_parallel), and under MPI the number of ranks
    # (MPICH tells every rank the total in PMI_SIZE), so the line can be re-run as it is.
    module_name = sys.modules["__main__"].__spec__.name
    mpi_prefix = f"mpiexec -n {os.environ['PMI_SIZE']} " if os.environ.get("PMI_SIZE") else ""
    with open(os.path.join(output_directory, "launch_command.txt"), "w") as launch_file:
        launch_file.write(f"{mpi_prefix}python -m {module_name} " + " ".join(shlex.quote(argument) for argument in sys.argv[1:]) + "\n")
        for name in ["SLURM_JOB_ID", "SLURM_JOB_NAME", "SLURM_JOB_PARTITION", "SLURM_NTASKS",
                     "SLURM_JOB_NUM_NODES", "SLURM_JOB_NODELIST", "SLURM_SUBMIT_DIR"]:
            if os.environ.get(name):
                launch_file.write(f"{name}={os.environ[name]}\n")
    # Interactive Slurm sessions have a job id but no batch script; scontrol then just fails quietly.
    if slurm_job_id is not None:
        subprocess.run(["scontrol", "write", "batch_script", slurm_job_id,
                        os.path.join(output_directory, "submitted_job.sbatch")], check=False, capture_output=True)


# Generation callback for --record-trajectories: one .npz of all genomes' episodes per recorded
# generation plus that generation's best genome (for drawing its topology above the replay).
# record_generations = set of generations to keep (None = all). Recording is switched on only for
# those generations (the callback sets the flag for the NEXT generation), so big runs stay cheap.
def make_trajectory_saver(output_directory, record_generations=None):
    trajectory_directory = os.path.join(output_directory, "trajectories")
    os.makedirs(trajectory_directory, exist_ok=True)

    def save_generation(neat, fitnesses):
        if record_generations is None or neat.generation in record_generations:
            file_stem = os.path.join(trajectory_directory, f"generation_{neat.generation:03d}")
            neat.simulation.save_trajectories(file_stem + ".npz", neat.generation, fitnesses)
            best_index = int(np.argmax(fitnesses))
            neat.population[best_index].save(file_stem + "_best_genome.json")
        neat.simulation.record_trajectories = record_generations is None or neat.generation + 1 in record_generations
    return save_generation


# Generation callback for --grow-maze-after: count generations in a row whose best genome reached the
# best possible fitness (shortest paths on all of that generation's mazes); after grow_after of them
# the maze gets one cell bigger per side (up to max_cells) and the count starts again.
def make_maze_growth_callback(grow_after, max_cells):
    perfect_generations = [0]

    def grow_maze(neat, fitnesses):
        row = neat.history[-1]
        perfect = row["best_fitness"] >= row["best_possible_fitness"] - 1e-9
        perfect_generations[0] = perfect_generations[0] + 1 if perfect else 0
        if perfect_generations[0] >= grow_after and neat.simulation.maze_cells < max_cells:
            neat.simulation.set_maze_cells(neat.simulation.maze_cells + 1)
            # Scores on the bigger maze are lower, so "best ever" (best genome, patience) starts over.
            neat.restart_best_tracking = True
            perfect_generations[0] = 0
            print(f"  maze grows to {neat.simulation.maze_cells}x{neat.simulation.maze_cells} cells "
                  f"from generation {neat.generation + 1}")
    return grow_maze


# A plain-text note in the run directory saying what the run tests, so result folders explain themselves.
def write_run_info(output_directory, arguments, settings):
    lines = ["WHAT THIS RUN TESTS", "  " + (arguments.description or "(no --description given)"), "",
             "COMMAND (exact line with mpiexec: launch_command.txt)",
             "  python -m experiments.train " + " ".join(shlex.quote(argument) for argument in sys.argv[1:]), "",
             "SIMULATION SETTINGS (config file + command line)"]
    lines += [f"  {name} = {value}" for name, value in sorted(settings["simulation"].items())]
    lines += ["", "NEAT / GENOME SETTINGS (only those set in the config file or command line)"]
    lines += [f"  neat.{name} = {value}" for name, value in sorted(settings["neat"].items())]
    lines += [f"  genome.{name} = {value}" for name, value in sorted(settings["genome"].items())]
    lines += ["", "OTHER", f"  generations = {arguments.generations}, patience = {arguments.patience}, "
              f"seed genome = {arguments.initial_genome}, grow maze after = {arguments.grow_maze_after} "
              f"(max {arguments.max_maze_cells} cells)"]
    with open(os.path.join(output_directory, "RUN_INFO.txt"), "w") as info_file:
        info_file.write("\n".join(lines) + "\n")


def main():
    arguments = parse_arguments()
    settings = build_settings(arguments)
    simulation_class = SIMULATIONS[arguments.simulation]
    simulation = simulation_class(**settings["simulation"])
    record_generations = set(arguments.record_generations) if arguments.record_generations else None
    if arguments.record_trajectories:
        if not hasattr(simulation, "save_trajectories"):
            sys.exit(f"--record-trajectories is not implemented for {arguments.simulation} yet")
        simulation.record_trajectories = record_generations is None or 0 in record_generations

    # Under MPI every rank runs this script; only rank 0 runs NEAT, the others just evaluate genomes.
    evaluator = None
    evaluate_function = evaluate_serially
    if arguments.mpi:
        from neat.parallel import MpiEvaluator
        evaluator = MpiEvaluator()
        if evaluator.rank != 0:
            evaluator.run_worker_loop(simulation)
            return
        evaluate_function = evaluator.evaluate
        print(f"MPI: {evaluator.num_ranks} ranks evaluating genomes")

    # Sizes come from the instance: some simulations (pole balancing) change their input count with settings.
    genome_config = GenomeConfig(num_inputs=simulation.num_inputs, num_outputs=simulation.num_outputs,
                                 **settings["genome"])
    neat_config = NeatConfig(**settings["neat"])
    os.makedirs(arguments.output, exist_ok=True)
    save_launch_record(arguments.output)
    with open(os.path.join(arguments.output, "run_config.json"), "w") as config_file:
        json.dump({"arguments": vars(arguments), "genome": genome_config.to_dict(),
                   "neat": neat_config.to_dict(), "simulation": settings["simulation"]}, config_file, indent=1)

    write_run_info(arguments.output, arguments, settings)

    callbacks = []
    if arguments.record_trajectories:
        callbacks.append(make_trajectory_saver(arguments.output, record_generations))
    if arguments.grow_maze_after is not None:
        callbacks.append(make_maze_growth_callback(arguments.grow_maze_after, arguments.max_maze_cells))

    def generation_callback(neat, fitnesses):
        for callback in callbacks:
            callback(neat, fitnesses)

    initial_genome = Genome.load(arguments.initial_genome) if arguments.initial_genome else None
    neat = NEAT(simulation, genome_config, neat_config, output_directory=arguments.output,
                evaluate_function=evaluate_function, generation_callback=generation_callback,
                initial_genome=initial_genome)
    try:
        best_genome = neat.evolve(seed=arguments.seed, max_generations=arguments.generations,
                                  patience=arguments.patience, target_fitness=arguments.target_fitness,
                                  target_generations=arguments.target_generations)
    finally:
        if evaluator is not None:
            evaluator.shutdown()

    # Judge the final genome on many unseen episodes (training fitness is noisy and optimistic).
    # With a maze curriculum, judge at the size the run ended with.
    held_out_settings = {**settings["simulation"], "num_episodes": arguments.heldout_episodes}
    if hasattr(simulation, "maze_cells"):
        held_out_settings["maze_cells"] = simulation.maze_cells
    held_out_simulation = simulation_class(**held_out_settings)
    held_out_fitness = held_out_simulation.run_sim([compile_genome(best_genome)], seed=arguments.heldout_seed)[0]
    summary = {"held_out_fitness": held_out_fitness, "heldout_episodes": arguments.heldout_episodes,
               "heldout_seed": arguments.heldout_seed, "generations_run": len(neat.history),
               "best_training_fitness": neat.history[-1]["best_fitness_ever"],
               "best_hidden_nodes": len(best_genome.hidden_node_ids()),
               "best_hidden_cell_types": sorted(best_genome.nodes[node_id].cell_type
                                                for node_id in best_genome.hidden_node_ids()),
               "elapsed_seconds": neat.history[-1]["elapsed_seconds"]}
    if hasattr(simulation, "maze_cells"):
        summary["final_maze_cells"] = simulation.maze_cells
    with open(os.path.join(arguments.output, "summary.json"), "w") as summary_file:
        json.dump(summary, summary_file, indent=1)

    save_training_curves(neat.history, arguments.output,
                         reference_lines={"held-out fitness of best genome": held_out_fitness},
                         title=f"{arguments.simulation}: {neat_config.population_size} genomes")
    plot_genome(best_genome, path=os.path.join(arguments.output, "best_topology.png"), show_weights=True)
    print(f"held-out fitness {held_out_fitness:.4f} ({arguments.heldout_episodes} episodes); "
          f"results in {arguments.output}")


if __name__ == "__main__":
    main()
