import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from models.compiler import compute_node_levels

ROLE_COLORS = {"input": "#9be3a1", "hidden": "#a9c8f5", "output": "#f7c08a"}
CELL_TYPE_MARKERS = {"ffnn": "o", "rnn": "s", "lstm": "D"}


# Draw the enabled network: columns = node depth (outputs always in the last column), color = role,
# marker shape = cell type, edge color = weight sign, edge width = weight size. Disabled connections
# are not drawn. Saves to path if given, and returns the matplotlib figure.
def plot_genome(genome, path=None, show_weights=False, show_innovations=False, title=None):
    levels = compute_node_levels(genome)
    output_level = max(levels.values()) + 1
    for node_id, node in genome.nodes.items():
        if node.role == "output":
            levels[node_id] = output_level

    # Spread the nodes of each column evenly in the vertical direction.
    columns = {}
    for node_id in sorted(genome.nodes):
        columns.setdefault(levels[node_id], []).append(node_id)
    positions = {}
    for level, column_node_ids in columns.items():
        for row, node_id in enumerate(column_node_ids):
            positions[node_id] = (level, (len(column_node_ids) - 1) / 2 - row)

    figure, axes = plt.subplots(figsize=(2 + 1.6 * output_level, 1.5 + 0.7 * max(map(len, columns.values()))))

    # Edges first so nodes are drawn on top of them.
    enabled_connections = [connection for connection in genome.connections.values() if connection.enabled]
    largest_weight = max([abs(connection.weights[0]) for connection in enabled_connections] + [1e-9])
    for connection in enabled_connections:
        start = positions[connection.source_id]
        end = positions[connection.target_id]
        weight = connection.weights[0]
        axes.annotate("", xy=end, xytext=start,
                      arrowprops=dict(arrowstyle="-|>", shrinkA=11, shrinkB=11, alpha=0.75,
                                      color="tab:blue" if weight >= 0 else "tab:red",
                                      linewidth=0.5 + 2.5 * abs(weight) / largest_weight))
        labels = []
        if show_weights:
            labels.append(f"{weight:.2f}")
        if show_innovations:
            labels.append(f"#{connection.innovation}")
        if labels:
            axes.text((start[0] + end[0]) / 2, (start[1] + end[1]) / 2, " ".join(labels),
                      fontsize=7, ha="center", va="center", backgroundcolor="white")

    for node_id, node in genome.nodes.items():
        x_position, y_position = positions[node_id]
        marker = ">" if node.role == "input" else CELL_TYPE_MARKERS[node.cell_type]
        axes.scatter(x_position, y_position, s=500, marker=marker, color=ROLE_COLORS[node.role],
                     edgecolors="black", zorder=3)
        axes.text(x_position, y_position, str(node_id), fontsize=8, ha="center", va="center", zorder=4)
        if node.role != "input":
            axes.text(x_position, y_position - 0.32, node.activation if node.cell_type != "lstm" else "",
                      fontsize=6, ha="center", va="center", zorder=4)

    legend_handles = [Line2D([], [], marker=CELL_TYPE_MARKERS[cell_type], linestyle="", color="gray",
                             markersize=9, label=cell_type.upper()) for cell_type in CELL_TYPE_MARKERS]
    legend_handles += [Line2D([], [], color="tab:blue", label="positive weight"),
                       Line2D([], [], color="tab:red", label="negative weight")]
    axes.legend(handles=legend_handles, loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8)
    axes.set_title(title or f"{len(genome.hidden_node_ids())} hidden nodes, "
                            f"{len(enabled_connections)} enabled connections")
    axes.set_axis_off()
    axes.margins(0.15)
    figure.tight_layout()
    if path is not None:
        figure.savefig(path, dpi=150)
    return figure
