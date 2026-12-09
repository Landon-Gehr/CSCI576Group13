import argparse
import csv
import json
import os
import shlex
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments.train import SIMULATIONS, save_launch_record
from neat.genome import GenomeConfig
from neat.neat import NeatConfig
from neat.parallel_populations import (ParallelConfig, ParallelPopulations, run_serially, run_coordinator, run_worker,
                                       evaluate_on_workers, evaluate_serially, stop_workers)

# Held-out episode seeds: fixed and the same in every run, so final fitness is comparable across runs.
HELDOUT_FIRST_SEED = 100000


def parse_arguments():
    parser = argparse.ArgumentParser(description="NEAT with P parallel populations sharing one job queue (stage 8).")
    parser.add_argument("--simulation", default="sequence_xor", choices=sorted(SIMULATIONS))
    parser.add_argument("--config", help='optional JSON: {"genome": {...}, "neat": {...}, "simulation": {...}}')
    parser.add_argument("--populations", type=int, default=4, help="number of parallel populations P")
    parser.add_argument("--sync-every", type=int, default=5, help="generations between global syncs G")
    parser.add_argument("--population", type=int, help="genomes PER population (overrides neat.population_size)")
    parser.add_argument("--generations", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--shared-seeds", action="store_true",
                        help="all genomes of a generation share one episode seed (default: one seed per genome)")
    parser.add_argument("--mpi", action="store_true", help="rank 0 coordinates, every other rank evaluates")
    parser.add_argument("--output", default="results/parallel_run")
    parser.add_argument("--description", default="", help="what this run tests; written to OUTPUT/RUN_INFO.txt")
    parser.add_argument("--heldout-episodes", type=int, default=10,
                        help="after training, every genome of the final generation is evaluated on this many fixed "
                             "seeds (0: skip); gives a goodness-of-fit that is comparable across runs")
    return parser.parse_args()


# Best fitness per population over generations (dashed lines: global syncs), and when each generation
# finished in wall-clock time (shows populations running out of step between syncs).
def plot_parallel_run(history, sync_every, output_directory, title):
    has_heldout = history[0].get("heldout_champion") is not None
    figure, all_axes = plt.subplots(1, 3 if has_heldout else 2, figsize=(19 if has_heldout else 13, 4.8))
    fitness_axes, time_axes = all_axes[0], all_axes[-1]
    for population_index in sorted({row["population"] for row in history}):
        rows = [row for row in history if row["population"] == population_index]
        generations = [row["generation"] for row in rows]
        line = fitness_axes.plot(generations, [row["best_fitness"] for row in rows], linewidth=1,
                                 label=f"population {population_index} best")[0]
        fitness_axes.plot(generations, [row["mean_fitness"] for row in rows], linewidth=1, linestyle=":",
                          color=line.get_color())
        if has_heldout:
            all_axes[1].plot(generations, [row["heldout_champion"] for row in rows], linewidth=1,
                             label=f"population {population_index}")
        time_axes.plot([row["finished_seconds"] for row in rows], generations, marker=".", label=f"population {population_index}")
    last_generation = max(row["generation"] for row in history)
    for sync_generation in range(sync_every, last_generation + 1, sync_every):
        for axes in all_axes[:-1]:
            axes.axvline(sync_generation - 0.5, color="gray", linestyle="--", linewidth=0.5, alpha=0.6)
        time_axes.axhline(sync_generation - 0.5, color="gray", linestyle="--", linewidth=0.5, alpha=0.6)
    fitness_axes.set_xlabel("generation")
    fitness_axes.set_ylabel("training fitness")
    fitness_axes.set_title("training fitness per population (solid: best, dotted: mean)")
    if has_heldout:
        all_axes[1].set_xlabel("generation")
        all_axes[1].set_ylabel("held-out fitness")
        all_axes[1].set_title("best genome of each generation on fixed held-out seeds")
    time_axes.set_xlabel("wall-clock seconds when the generation finished")
    time_axes.set_ylabel("generation")
    time_axes.set_title("progress of each population")
    for axes in all_axes:
        axes.grid(alpha=0.3)
        axes.legend(fontsize=8)
    figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(os.path.join(output_directory, "parallel_curves.png"), dpi=150)
    plt.close(figure)


def main():
    arguments = parse_arguments()
    settings = {"genome": {}, "neat": {}, "simulation": {}}
    if arguments.config:
        with open(arguments.config) as config_file:
            for section, values in json.load(config_file).items():
                settings[section].update(values)
    if arguments.population is not None:
        settings["neat"]["population_size"] = arguments.population
    simulation = SIMULATIONS[arguments.simulation](**settings["simulation"])

    communicator = None
    if arguments.mpi:
        from mpi4py import MPI
        communicator = MPI.COMM_WORLD
        if communicator.Get_rank() != 0:
            run_worker(simulation, communicator)
            return

    genome_config = GenomeConfig(num_inputs=simulation.num_inputs, num_outputs=simulation.num_outputs,
                                 **settings["genome"])
    neat_config = NeatConfig(**settings["neat"])
    parallel_config = ParallelConfig(num_populations=arguments.populations, sync_every=arguments.sync_every,
                                     max_generations=arguments.generations, seed=arguments.seed,
                                     genome_seeds=not arguments.shared_seeds)
    os.makedirs(arguments.output, exist_ok=True)
    save_launch_record(arguments.output)
    with open(os.path.join(arguments.output, "run_config.json"), "w") as config_file:
        json.dump({"arguments": vars(arguments), "genome": genome_config.to_dict(), "neat": neat_config.to_dict(),
                   "simulation": settings["simulation"], "parallel": vars(parallel_config)}, config_file, indent=1)
    with open(os.path.join(arguments.output, "RUN_INFO.txt"), "w") as info_file:
        info_file.write("WHAT THIS RUN TESTS\n  " + (arguments.description or "(no --description given)") + "\n\n"
                        + "COMMAND (exact line with mpiexec: launch_command.txt)\n  python -m experiments.train_parallel "
                        + " ".join(shlex.quote(argument) for argument in sys.argv[1:]) + "\n\n"
                        + f"P = {arguments.populations} populations x {neat_config.population_size} genomes, "
                        + f"global sync every G = {arguments.sync_every} generations, {arguments.generations} generations, "
                        + ("one episode seed per generation" if arguments.shared_seeds else "one episode seed per genome")
                        + "\nsimulation: " + json.dumps(settings["simulation"]) + "\n")

    parallel_populations = ParallelPopulations(simulation, genome_config, neat_config, parallel_config)
    if communicator is not None:
        # If the coordinator fails, kill every rank: otherwise the workers wait for work forever.
        try:
            timing = run_coordinator(parallel_populations, communicator, stop_workers_at_end=False)
        except Exception:
            import traceback
            traceback.print_exc()
            communicator.Abort(1)
    else:
        timing = run_serially(parallel_populations, simulation)

    # Goodness of fit: training fitness uses a different random seed per genome, so it is not
    # comparable; instead genomes are scored on the same fixed seeds (not counted in timing): every
    # genome of the final generation, and the best genome of every population in every generation
    # (the held-out learning curve).
    final_genomes = [genome for neat in parallel_populations.populations for genome in neat.population]
    champion_genomes = [genome for _, _, genome in parallel_populations.champions]
    heldout_seeds = [HELDOUT_FIRST_SEED + index for index in range(arguments.heldout_episodes)]
    genomes_to_score = final_genomes + champion_genomes
    work_items = [(genome, seed) for genome in genomes_to_score for seed in heldout_seeds]
    if communicator is not None:
        heldout_fitnesses = evaluate_on_workers(work_items, communicator)
        stop_workers(communicator)
    else:
        heldout_fitnesses = evaluate_serially(work_items, simulation)
    heldout_scores = [sum(heldout_fitnesses[index * len(heldout_seeds):(index + 1) * len(heldout_seeds)])
                      / len(heldout_seeds) if heldout_seeds else None for index in range(len(genomes_to_score))]
    heldout_by_genome = heldout_scores[:len(final_genomes)]
    heldout_by_champion = {(population_index, generation): score for (population_index, generation, _), score
                           in zip(parallel_populations.champions, heldout_scores[len(final_genomes):])}
    for row in parallel_populations.history:
        row["heldout_champion"] = heldout_by_champion[(row["population"], row["generation"])]

    history = sorted(parallel_populations.history, key=lambda row: (row["generation"], row["population"]))
    with open(os.path.join(arguments.output, "history.csv"), "w", newline="") as history_file:
        writer = csv.DictWriter(history_file, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    best_genome = parallel_populations.best_genome()
    best_genome.save(os.path.join(arguments.output, "best_genome.json"))
    num_evaluations = len(history) * neat_config.population_size
    summary = {**timing, "num_syncs": parallel_populations.num_syncs, "best_fitness": best_genome.fitness,
               "num_evaluations": num_evaluations,
               "evaluations_per_second": num_evaluations / timing["wall_seconds"],
               "seconds_per_evaluation": timing["busy_seconds"] / num_evaluations,
               "heldout_episodes": arguments.heldout_episodes,
               "heldout_best": max(heldout_by_genome) if heldout_seeds else None,
               "heldout_mean": sum(heldout_by_genome) / len(heldout_by_genome) if heldout_seeds else None,
               "heldout_champion_first_generation": max(row["heldout_champion"] for row in history
                                                        if row["generation"] == 0) if heldout_seeds else None,
               "heldout_champion_last_generation": max(row["heldout_champion"] for row in history
                                                       if row["generation"] == arguments.generations - 1)
               if heldout_seeds else None}
    with open(os.path.join(arguments.output, "summary.json"), "w") as summary_file:
        json.dump(summary, summary_file, indent=1)
    plot_parallel_run(history, arguments.sync_every, arguments.output,
                      f"{arguments.populations} populations x {neat_config.population_size} genomes, sync every "
                      f"{arguments.sync_every}; {timing['num_workers']} workers, CPU utilization {timing['utilization']:.0%}")
    print(f"{timing['num_workers']} workers, {timing['wall_seconds']:.1f} s, utilization {timing['utilization']:.1%}, "
          f"{parallel_populations.num_syncs} syncs, best fitness {best_genome.fitness:.4f}; results in {arguments.output}")


if __name__ == "__main__":
    main()
