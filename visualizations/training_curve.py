import csv
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# Read a history.csv written by NEAT.record_generation into a list of {column: float} rows.
def load_history(history_path):
    with open(history_path) as history_file:
        return [{name: float(value) for name, value in row.items()} for row in csv.DictReader(history_file)]


# Fitness vs generation: population mean with error bars showing the spread within each generation,
# best of each generation, and best ever. error_bars: "std" (+-1 std; can reach above the best when the
# fitnesses are skewed), "minmax" (bars from the worst to the best genome, never above the best),
# or "none". reference_lines = {label: fitness} draws horizontal lines, e.g. the memoryless oracle
# score. history may be NEAT.history rows or a history.csv path.
def plot_training_history(history, path=None, reference_lines=None, title=None, error_bars="std"):
    if isinstance(history, str):
        history = load_history(history)
    generations = [row["generation"] for row in history]

    figure, axes = plt.subplots(figsize=(9, 5))
    mean_fitnesses = [row["mean_fitness"] for row in history]
    bar_style = dict(color="tab:blue", ecolor="tab:blue", alpha=0.6, elinewidth=0.8, capsize=1.5)
    if error_bars == "std" and "std_fitness" in history[0]:
        axes.errorbar(generations, mean_fitnesses, yerr=[row["std_fitness"] for row in history],
                      label="population mean +- std", **bar_style)
    elif error_bars == "minmax" and "min_fitness" in history[0]:
        below_mean = [row["mean_fitness"] - row["min_fitness"] for row in history]
        above_mean = [row["best_fitness"] - row["mean_fitness"] for row in history]
        axes.errorbar(generations, mean_fitnesses, yerr=[below_mean, above_mean],
                      label="population mean (bars: worst to best genome)", **bar_style)
    else:
        axes.plot(generations, mean_fitnesses, color="tab:blue", label="population mean")
    axes.plot(generations, [row["best_fitness"] for row in history], color="tab:orange", linewidth=1,
              label="generation best")
    axes.plot(generations, [row["best_fitness_ever"] for row in history], color="tab:red", linewidth=2,
              label="best ever")
    if "random_agents_mean_fitness" in history[0]:
        axes.plot(generations, [row["random_agents_mean_fitness"] for row in history], color="0.5",
                  linewidth=1, label="random agents (mean, same episodes)")
    if "best_possible_fitness" in history[0]:
        axes.plot(generations, [row["best_possible_fitness"] for row in history], color="black", alpha=0.4,
                  linestyle=":", linewidth=1, label="best possible (shortest paths, same episodes)")
    # Maze curriculum: a faint vertical line (labelled with the new size) wherever the maze grew.
    if "maze_cells" in history[0]:
        for previous_row, row in zip(history, history[1:]):
            if row["maze_cells"] != previous_row["maze_cells"]:
                axes.axvline(row["generation"], color="tab:green", alpha=0.5, linestyle="--", linewidth=1)
                axes.text(row["generation"], 0.97, f" {int(row['maze_cells'])}x{int(row['maze_cells'])} cells",
                          color="tab:green", fontsize=8, va="top", transform=axes.get_xaxis_transform())
    for label, fitness in (reference_lines or {}).items():
        axes.axhline(fitness, color="gray", linestyle="--", linewidth=1)
        axes.text(generations[0], fitness, f" {label}", color="gray", va="bottom", fontsize=8)

    axes.set_xlabel("generation")
    axes.set_ylabel("fitness")
    axes.set_title(title or "Fitness over generations")
    axes.grid(alpha=0.3)
    axes.legend(loc="lower right", fontsize=8)
    figure.tight_layout()
    if path is not None:
        figure.savefig(path, dpi=150)
    plt.close(figure)
    return figure


# Write the three versions of the curve into output_directory: training_curve.png (std bars),
# training_curve_minmax.png (worst..best bars) and training_curve_no_bars.png.
# The minmax version is skipped for old history files that have no min_fitness column.
def save_training_curves(history, output_directory, reference_lines=None, title=None):
    if isinstance(history, str):
        history = load_history(history)
    saved_paths = []
    for error_bars, file_name in [("std", "training_curve.png"), ("minmax", "training_curve_minmax.png"),
                                  ("none", "training_curve_no_bars.png")]:
        if error_bars == "minmax" and "min_fitness" not in history[0]:
            continue
        path = os.path.join(output_directory, file_name)
        plot_training_history(history, path, reference_lines, title, error_bars)
        saved_paths.append(path)
    return saved_paths


# Redraw a train.py run's curves from its directory with the same title and held-out line as
# train.py. Fixed-maze runs from before the best_possible_fitness column get it filled in (the
# same maze every generation, so the optimum is one constant).
def replot_run(run_directory):
    history = load_history(os.path.join(run_directory, "history.csv"))
    with open(os.path.join(run_directory, "run_config.json")) as config_file:
        run_config = json.load(config_file)
    simulation_name = run_config["arguments"]["simulation"]
    simulation_settings = run_config["simulation"]
    if (simulation_name == "maze" and simulation_settings.get("maze_seed") is not None
            and "best_possible_fitness" not in history[0]):
        from simulations.maze import MazeSimulation
        best_possible = MazeSimulation(**simulation_settings).best_possible_fitness()
        for row in history:
            row["best_possible_fitness"] = best_possible
    reference_lines = {}
    summary_path = os.path.join(run_directory, "summary.json")
    if os.path.exists(summary_path):
        with open(summary_path) as summary_file:
            reference_lines["held-out fitness of best genome"] = json.load(summary_file)["held_out_fitness"]
    return save_training_curves(history, run_directory, reference_lines,
                                title=f"{simulation_name}: {run_config['neat']['population_size']} genomes")


# usage: python -m visualizations.training_curve RUN_DIR                  (a train.py output directory)
#        python -m visualizations.training_curve path/to/history.csv [output_directory]
if __name__ == "__main__":
    if os.path.isdir(sys.argv[1]):
        saved_paths = replot_run(sys.argv[1])
    else:
        history_path = sys.argv[1]
        output_directory = sys.argv[2] if len(sys.argv) > 2 else os.path.dirname(history_path)
        saved_paths = save_training_curves(history_path, output_directory)
    for saved_path in saved_paths:
        print(f"saved {saved_path}")
