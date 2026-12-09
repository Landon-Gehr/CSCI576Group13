import numpy as np

from models.cells import CellGroup, GATES_PER_CELL_TYPE
from models.model import Model


# Depth of every node = length of the longest enabled path from any input (inputs are level 0).
# All of a node's inputs are at a lower level, so evaluating level by level respects dependencies.
def compute_node_levels(genome):
    incoming_sources = {node_id: [] for node_id in genome.nodes}
    for connection in genome.connections.values():
        if connection.enabled:
            incoming_sources[connection.target_id].append(connection.source_id)

    levels = {}

    def level_of(node_id):
        if node_id not in levels:
            if genome.nodes[node_id].role == "input":
                levels[node_id] = 0
            else:
                levels[node_id] = 1 + max((level_of(source_id) for source_id in incoming_sources[node_id]),
                                          default=0)
        return levels[node_id]

    for node_id in genome.nodes:
        level_of(node_id)
    return levels


# Turn a genome (evolution representation) into a Model (execution representation).
def compile_genome(genome, device="cpu"):
    problems = genome.validate()
    if problems:
        raise ValueError(f"invalid genome: {problems}")

    # Give every node a position in the node-value vector: inputs first, then by level.
    levels = compute_node_levels(genome)
    input_ids = sorted(node_id for node_id, node in genome.nodes.items() if node.role == "input")
    output_ids = sorted(node_id for node_id, node in genome.nodes.items() if node.role == "output")
    computed_ids = sorted((node_id for node_id in genome.nodes if node_id not in input_ids),
                          key=lambda node_id: (levels[node_id], node_id))
    node_index = {node_id: index for index, node_id in enumerate(input_ids + computed_ids)}
    num_nodes = len(node_index)

    # Group nodes that can be computed together: same level, cell type and activation.
    groups = {}
    for node_id in computed_ids:
        node = genome.nodes[node_id]
        groups.setdefault((levels[node_id], node.cell_type, node.activation), []).append(node_id)

    # Incoming connections per target node, so each group can fill its weight matrix.
    incoming_connections = {node_id: [] for node_id in genome.nodes}
    for connection in genome.connections.values():
        if connection.enabled:
            incoming_connections[connection.target_id].append(connection)

    # Build dense weight matrices for each group (zeros where no connection exists).
    cell_groups = []
    for (level, cell_type, activation), group_node_ids in sorted(groups.items(), key=lambda item: item[0][0]):
        num_gates = GATES_PER_CELL_TYPE[cell_type]
        incoming_weights = np.zeros((num_gates, len(group_node_ids), num_nodes))
        biases = np.zeros((num_gates, len(group_node_ids)))
        recurrent_weights = np.zeros((num_gates, len(group_node_ids)))
        for position, node_id in enumerate(group_node_ids):
            node = genome.nodes[node_id]
            biases[:, position] = node.biases[:num_gates]
            recurrent_weights[:, position] = node.recurrent_weights[:num_gates]
            for connection in incoming_connections[node_id]:
                incoming_weights[:, position, node_index[connection.source_id]] = connection.weights[:num_gates]
        cell_groups.append(CellGroup(cell_type, activation, [node_index[node_id] for node_id in group_node_ids],
                                     incoming_weights, biases, recurrent_weights, device=device))

    return Model(num_nodes,
                 [node_index[node_id] for node_id in input_ids],
                 [node_index[node_id] for node_id in output_ids],
                 cell_groups, device=device)
