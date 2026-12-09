import json
import os
import statistics
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCALING_DIRECTORY = os.path.join("results", "stage8_parallel", "scaling")
# Which setting each sweep changes, and how it is written on the x axis.
SWEEPS = {"populations": ("num_populations", "number of parallel populations P  (N=20, G=5)"),
          "size": ("population_size", "genomes per population N  (P=4, G=5)"),
          "sync": ("sync_every", "generations between global syncs G  (P=4, N=20; 30 = never)")}
METRICS = [("utilization", "CPU utilization", 100, "%"),
           ("wall_seconds", "wall time", 1, "s"),
           ("evaluations_per_second", "simulation throughput", 1, "evaluations / s"),
           ("seconds_per_evaluation", "mean evaluation cost", 1000, "ms"),
           ("heldout_best", "held-out best", 1, "fitness"),
           ("heldout_mean", "held-out population mean", 1, "fitness")]
BLUE, ORANGE, TEXT_SECONDARY = "#257de0", "#f47230", "#666666"


# One row per (sweep, P, N, G): mean and standard deviation over the seeds of every metric.
def collect_rows():
    rows = []
    for sweep in SWEEPS:
        sweep_directory = os.path.join(SCALING_DIRECTORY, sweep)
        if not os.path.isdir(sweep_directory):
            continue
        runs_by_setting = {}
        for run_name in sorted(os.listdir(sweep_directory)):
            summary_path = os.path.join(sweep_directory, run_name, "summary.json")
            if not os.path.exists(summary_path):
                continue
            with open(summary_path) as summary_file:
                summary = json.load(summary_file)
            with open(os.path.join(sweep_directory, run_name, "run_config.json")) as config_file:
                config = json.load(config_file)
            setting = (config["parallel"]["num_populations"], config["neat"]["population_size"],
                       config["parallel"]["sync_every"])
            runs_by_setting.setdefault(setting, []).append(summary)
        for (num_populations, population_size, sync_every), summaries in sorted(runs_by_setting.items()):
            row = {"sweep": sweep, "num_populations": num_populations, "population_size": population_size,
                   "sync_every": sync_every, "seeds": len(summaries), "num_syncs": summaries[0]["num_syncs"],
                   "evaluations": summaries[0]["num_evaluations"]}
            for metric, _, scale, _ in METRICS:
                values = [summary[metric] * scale for summary in summaries]
                row[metric] = statistics.mean(values)
                row[metric + "_std"] = statistics.stdev(values) if len(values) > 1 else 0.0
            rows.append(row)
    return rows


def write_tables(rows):
    columns = ["sweep", "num_populations", "population_size", "sync_every", "seeds", "num_syncs", "evaluations"]
    with open(os.path.join(SCALING_DIRECTORY, "scaling_table.csv"), "w") as csv_file:
        names = columns + [name for metric, *_ in METRICS for name in (metric, metric + "_std")]
        csv_file.write(",".join(names) + "\n")
        for row in rows:
            csv_file.write(",".join(f"{row[name]:.4f}" if isinstance(row[name], float) else str(row[name])
                                    for name in names) + "\n")
    header = ["sweep", "P", "N", "G", "syncs", "evaluations"] + [f"{label} ({unit})" for _, label, _, unit in METRICS]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for row in rows:
        cells = [row["sweep"], row["num_populations"], row["population_size"], row["sync_every"], row["num_syncs"],
                 row["evaluations"]]
        cells += [f"{row[metric]:.3g} ± {row[metric + '_std']:.2g}" for metric, *_ in METRICS]
        lines.append("| " + " | ".join(str(cell) for cell in cells) + " |")
    table = "\n".join(lines) + f"\n\nmean ± standard deviation over {rows[0]['seeds']} seeds; 16 worker CPUs; " \
                                "held-out = every final genome on the same 10 fixed seeds\n"
    with open(os.path.join(SCALING_DIRECTORY, "scaling_table.md"), "w") as table_file:
        table_file.write(table)
    return table


def style_axes(axes, title, unit):
    axes.set_title(title, fontsize=10)
    axes.set_ylabel(unit, color=TEXT_SECONDARY)
    axes.grid(axis="y", alpha=0.25)
    axes.set_axisbelow(True)
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)


# One figure per sweep: utilization, wall time, throughput, evaluation cost (bars = mean over seeds,
# whiskers = standard deviation), plus held-out fitness so more parallelism can be checked against
# what it does to the evolution.
def plot_sweep(sweep, rows):
    setting_key, x_label = SWEEPS[sweep]
    rows = [row for row in rows if row["sweep"] == sweep]
    if not rows:
        return
    labels = [str(row[setting_key]) for row in rows]
    positions = range(len(rows))
    figure, all_axes = plt.subplots(1, 5, figsize=(22, 4.2))
    for axes, (metric, label, _, unit) in zip(all_axes, METRICS[:4]):
        values = [row[metric] for row in rows]
        axes.bar(positions, values, yerr=[row[metric + "_std"] for row in rows], color=BLUE, width=0.6,
                 error_kw={"ecolor": TEXT_SECONDARY, "capsize": 3, "linewidth": 1})
        for position, value in zip(positions, values):
            axes.annotate(f"{value:.3g}", (position, value), textcoords="offset points", xytext=(0, 3),
                          ha="center", fontsize=8, color=TEXT_SECONDARY)
        if metric == "utilization":
            axes.set_ylim(0, 105)
        style_axes(axes, label, unit)
    fitness_axes = all_axes[4]
    for offset, metric, color, label in [(-0.2, "heldout_best", BLUE, "best genome"),
                                         (0.2, "heldout_mean", ORANGE, "population mean")]:
        fitness_axes.bar([position + offset for position in positions], [row[metric] for row in rows], width=0.38,
                         yerr=[row[metric + "_std"] for row in rows], color=color, label=label,
                         error_kw={"ecolor": TEXT_SECONDARY, "capsize": 3, "linewidth": 1})
    highest_bar = max(row[metric] + row[metric + "_std"] for row in rows for metric in ("heldout_best", "heldout_mean"))
    fitness_axes.set_ylim(0, highest_bar * 1.3)
    fitness_axes.legend(fontsize=8, frameon=False, ncol=2, loc="upper center")
    style_axes(fitness_axes, "held-out fitness of the final generation", "fitness")
    for axes in all_axes:
        axes.set_xticks(list(positions), labels)
    figure.supxlabel(x_label)
    figure.suptitle(f"scaling sweep: {sweep}  (sequence XOR, random length 5-100 per genome, 30 generations, "
                    f"16 workers, mean ± std over {rows[0]['seeds']} seeds)")
    figure.tight_layout()
    figure.savefig(os.path.join(SCALING_DIRECTORY, f"scaling_{sweep}.png"), dpi=150)
    plt.close(figure)


# usage: python -m experiments.stage8_scaling_report   (after the stage8_scaling.sbatch jobs)
def main():
    rows = collect_rows()
    if not rows:
        sys.exit(f"no finished runs under {SCALING_DIRECTORY}")
    print(write_tables(rows))
    for sweep in SWEEPS:
        plot_sweep(sweep, rows)
    print(f"tables and plots in {SCALING_DIRECTORY}")


if __name__ == "__main__":
    main()
