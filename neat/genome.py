import json
from dataclasses import dataclass, field, asdict

import numpy as np

from neat.genes import NodeGene, ConnectionGene, NUM_GATES


# All genome settings with their defaults. Override with keyword arguments or a JSON file.
@dataclass
class GenomeConfig:
    num_inputs: int = 2
    num_outputs: int = 1
    output_activation: str = "sigmoid"
    hidden_activations: list = field(default_factory=lambda: ["tanh", "sigmoid", "relu", "identity"])
    hidden_cell_types: list = field(default_factory=lambda: ["ffnn", "rnn", "lstm"])
    max_hidden_nodes: int = 32
    # Hidden nodes every starting genome already has (wired from every input and to every output), so
    # memory cells exist from generation 0 instead of having to be discovered by add-node mutations.
    initial_hidden_nodes: int = 0
    initial_hidden_cell_type: str = "lstm"
    initial_weight_std: float = 1.0
    # per-genome probability of each mutation being applied once during mutate()
    weight_mutation_rate: float = 0.8
    add_connection_rate: float = 0.3
    add_node_rate: float = 0.1
    toggle_connection_rate: float = 0.05
    change_cell_type_rate: float = 0.05
    change_activation_rate: float = 0.05
    # per-parameter settings used inside a weight mutation: each parameter is perturbed with
    # probability weight_perturb_rate (perturbing ALL of them made almost every child worse than its
    # parent, see notes.log), and replaced with a fresh random value with probability weight_replace_rate
    weight_perturb_rate: float = 0.1
    weight_perturb_std: float = 0.2
    weight_replace_rate: float = 0.02
    weight_limit: float = 8.0
    # compatibility distance coefficients
    disjoint_coefficient: float = 1.0
    weight_coefficient: float = 0.5
    cell_type_coefficient: float = 1.0

    @classmethod
    def from_json(cls, path):
        with open(path) as config_file:
            return cls(**json.load(config_file))

    def to_dict(self):
        return asdict(self)


class Genome:
    # nodes: {node_id: NodeGene}, connections: {innovation: ConnectionGene}
    def __init__(self, config, nodes, connections):
        self.config = config
        self.nodes = nodes
        self.connections = connections
        self.fitness = None

    # Minimal starting network from NEAT: every input wired straight to every output, plus
    # config.initial_hidden_nodes hidden nodes (same ids in every genome) wired input -> hidden -> output.
    @classmethod
    def create_initial(cls, config, innovation_tracker, rng):
        nodes = {}
        for input_id in range(config.num_inputs):
            nodes[input_id] = NodeGene(input_id, "input", "ffnn", "identity",
                                       np.zeros(NUM_GATES), np.zeros(NUM_GATES))
        output_ids = range(config.num_inputs, config.num_inputs + config.num_outputs)
        for output_id in output_ids:
            nodes[output_id] = NodeGene(output_id, "output", "ffnn", config.output_activation,
                                        rng.normal(0, config.initial_weight_std, NUM_GATES),
                                        rng.normal(0, config.initial_weight_std, NUM_GATES))

        first_hidden_id = config.num_inputs + config.num_outputs
        hidden_ids = range(first_hidden_id, first_hidden_id + config.initial_hidden_nodes)
        for hidden_id in hidden_ids:
            nodes[hidden_id] = NodeGene(hidden_id, "hidden", config.initial_hidden_cell_type, "tanh",
                                        np.zeros(NUM_GATES), rng.normal(0, config.initial_weight_std, NUM_GATES))
        # Node ids made by add-node mutations must come after the initial hidden nodes.
        innovation_tracker.next_node_id = max(innovation_tracker.next_node_id, first_hidden_id + len(hidden_ids))

        connections = {}
        node_pairs = ([(input_id, output_id) for input_id in range(config.num_inputs) for output_id in output_ids]
                      + [(input_id, hidden_id) for input_id in range(config.num_inputs) for hidden_id in hidden_ids]
                      + [(hidden_id, output_id) for hidden_id in hidden_ids for output_id in output_ids])
        for source_id, target_id in node_pairs:
            innovation = innovation_tracker.get_connection_innovation(source_id, target_id)
            connections[innovation] = ConnectionGene(
                innovation, source_id, target_id,
                rng.normal(0, config.initial_weight_std, NUM_GATES))
        return cls(config, nodes, connections)

    def copy(self):
        copied_genome = Genome(self.config,
                               {node_id: node.copy() for node_id, node in self.nodes.items()},
                               {innovation: connection.copy()
                                for innovation, connection in self.connections.items()})
        copied_genome.fitness = self.fitness
        return copied_genome

    def hidden_node_ids(self):
        return [node_id for node_id, node in self.nodes.items() if node.role == "hidden"]

    # ---------------- mutation ----------------

    # Each mutation type fires independently with its configured probability. Mutates in place.
    def mutate(self, innovation_tracker, rng):
        config = self.config
        if rng.random() < config.weight_mutation_rate:
            self.mutate_weights(rng)
        if rng.random() < config.add_connection_rate:
            self.mutate_add_connection(innovation_tracker, rng)
        if rng.random() < config.add_node_rate:
            self.mutate_add_node(innovation_tracker, rng)
        if rng.random() < config.toggle_connection_rate:
            self.mutate_toggle_connection(rng)
        if rng.random() < config.change_cell_type_rate:
            self.mutate_cell_type(rng)
        if rng.random() < config.change_activation_rate:
            self.mutate_activation(rng)
        return self

    # Each weight/bias is nudged by Gaussian noise with probability weight_perturb_rate, or (rarely)
    # replaced with a fresh value; the rest are left unchanged so good parents mostly stay good.
    def mutate_weights(self, rng):
        parameter_arrays = [connection.weights for connection in self.connections.values()]
        for node in self.nodes.values():
            if node.role != "input":
                parameter_arrays += [node.biases, node.recurrent_weights]
        for parameters in parameter_arrays:
            random_draws = rng.random(NUM_GATES)
            replace_mask = random_draws < self.config.weight_replace_rate
            perturb_mask = ~replace_mask & (random_draws < self.config.weight_replace_rate + self.config.weight_perturb_rate)
            new_parameters = parameters + perturb_mask * rng.normal(0, self.config.weight_perturb_std, NUM_GATES)
            new_parameters = np.where(replace_mask, rng.normal(0, self.config.initial_weight_std, NUM_GATES),
                                      new_parameters)
            parameters[:] = np.clip(new_parameters, -self.config.weight_limit, self.config.weight_limit)

    # Add a connection between two unconnected nodes, refusing any that would create a cycle.
    def mutate_add_connection(self, innovation_tracker, rng, max_attempts=20):
        source_ids = [node_id for node_id, node in self.nodes.items() if node.role != "output"]
        target_ids = [node_id for node_id, node in self.nodes.items() if node.role != "input"]
        existing_pairs = {(connection.source_id, connection.target_id)
                          for connection in self.connections.values()}
        for _ in range(max_attempts):
            source_id = source_ids[rng.integers(len(source_ids))]
            target_id = target_ids[rng.integers(len(target_ids))]
            if source_id == target_id or (source_id, target_id) in existing_pairs:
                continue
            if self.creates_cycle(source_id, target_id):
                continue
            innovation = innovation_tracker.get_connection_innovation(source_id, target_id)
            self.connections[innovation] = ConnectionGene(
                innovation, source_id, target_id,
                rng.normal(0, self.config.initial_weight_std, NUM_GATES))
            return True
        return False

    # Split an enabled connection A->B into A->new->B and disable the original.
    # A->new gets weight 1 and new->B keeps the old weight, so behaviour changes little at first.
    def mutate_add_node(self, innovation_tracker, rng):
        enabled_connections = [connection for connection in self.connections.values() if connection.enabled]
        if not enabled_connections or len(self.hidden_node_ids()) >= self.config.max_hidden_nodes:
            return False
        split_connection = enabled_connections[rng.integers(len(enabled_connections))]
        split_connection.enabled = False

        new_node_id = innovation_tracker.get_split_node_id(split_connection.innovation, self.nodes.keys())
        cell_type = self.config.hidden_cell_types[rng.integers(len(self.config.hidden_cell_types))]
        activation = self.config.hidden_activations[rng.integers(len(self.config.hidden_activations))]
        self.nodes[new_node_id] = NodeGene(new_node_id, "hidden", cell_type, activation,
                                           np.zeros(NUM_GATES),
                                           rng.normal(0, self.config.initial_weight_std, NUM_GATES))

        incoming_weights = rng.normal(0, self.config.initial_weight_std, NUM_GATES)
        incoming_weights[0] = 1.0
        incoming_innovation = innovation_tracker.get_connection_innovation(split_connection.source_id, new_node_id)
        outgoing_innovation = innovation_tracker.get_connection_innovation(new_node_id, split_connection.target_id)
        self.connections[incoming_innovation] = ConnectionGene(
            incoming_innovation, split_connection.source_id, new_node_id, incoming_weights)
        self.connections[outgoing_innovation] = ConnectionGene(
            outgoing_innovation, new_node_id, split_connection.target_id, split_connection.weights.copy())
        return True

    # Flip one connection between enabled/disabled (this is how connections get "removed").
    def mutate_toggle_connection(self, rng):
        if self.connections:
            connections = list(self.connections.values())
            chosen_connection = connections[rng.integers(len(connections))]
            chosen_connection.enabled = not chosen_connection.enabled

    # Change one hidden node's cell type (ffnn/rnn/lstm); its 4 gate parameters are already present.
    def mutate_cell_type(self, rng):
        hidden_ids = self.hidden_node_ids()
        if hidden_ids:
            chosen_node = self.nodes[hidden_ids[rng.integers(len(hidden_ids))]]
            chosen_node.cell_type = self.config.hidden_cell_types[rng.integers(len(self.config.hidden_cell_types))]

    # Change one hidden node's activation function (ignored by LSTM cells).
    def mutate_activation(self, rng):
        hidden_ids = self.hidden_node_ids()
        if hidden_ids:
            chosen_node = self.nodes[hidden_ids[rng.integers(len(hidden_ids))]]
            chosen_node.activation = self.config.hidden_activations[rng.integers(len(self.config.hidden_activations))]

    # True if adding source->target would close a loop, i.e. target can already reach source.
    # Disabled connections are included so re-enabling one later can never create a cycle.
    def creates_cycle(self, source_id, target_id):
        outgoing = {}
        for connection in self.connections.values():
            outgoing.setdefault(connection.source_id, []).append(connection.target_id)
        nodes_to_visit = [target_id]
        visited = set()
        while nodes_to_visit:
            node_id = nodes_to_visit.pop()
            if node_id == source_id:
                return True
            if node_id not in visited:
                visited.add(node_id)
                nodes_to_visit.extend(outgoing.get(node_id, []))
        return False

    # ---------------- crossover and speciation ----------------

    # Child takes its structure (which genes exist) from the fitter parent; genes both parents share
    # (same innovation) take their values from a random parent. Using one parent's structure keeps
    # the child acyclic. A gene disabled in either parent stays disabled with 75% probability.
    @staticmethod
    def crossover(fitter_parent, other_parent, rng):
        child_nodes = {}
        for node_id, node in fitter_parent.nodes.items():
            matching_node = other_parent.nodes.get(node_id)
            chosen_node = matching_node if matching_node is not None and rng.random() < 0.5 else node
            child_nodes[node_id] = chosen_node.copy()

        child_connections = {}
        for innovation, connection in fitter_parent.connections.items():
            matching_connection = other_parent.connections.get(innovation)
            if matching_connection is None:
                child_connections[innovation] = connection.copy()
                continue
            chosen_connection = (matching_connection if rng.random() < 0.5 else connection).copy()
            if not connection.enabled or not matching_connection.enabled:
                chosen_connection.enabled = rng.random() >= 0.75
            child_connections[innovation] = chosen_connection
        return Genome(fitter_parent.config, child_nodes, child_connections)

    # NEAT distance: disjoint genes (structure) + mean weight difference of shared connections
    # + number of shared hidden nodes whose cell type differs.
    def compatibility_distance(self, other):
        config = self.config
        own_innovations = set(self.connections)
        other_innovations = set(other.connections)
        shared_innovations = own_innovations & other_innovations
        own_hidden = set(self.hidden_node_ids())
        other_hidden = set(other.hidden_node_ids())

        disjoint_count = len(own_innovations ^ other_innovations) + len(own_hidden ^ other_hidden)
        genome_size = max(len(own_innovations), len(other_innovations), 1)

        if shared_innovations:
            mean_weight_difference = np.mean([
                np.abs(self.connections[innovation].weights - other.connections[innovation].weights).mean()
                for innovation in shared_innovations])
        else:
            mean_weight_difference = 0.0

        cell_type_mismatches = sum(self.nodes[node_id].cell_type != other.nodes[node_id].cell_type
                                   for node_id in own_hidden & other_hidden)

        return (config.disjoint_coefficient * disjoint_count / genome_size
                + config.weight_coefficient * mean_weight_difference
                + config.cell_type_coefficient * cell_type_mismatches)

    # ---------------- validation and saving ----------------

    # Returns a list of problems (empty list = valid): bad references, bad roles, or cycles.
    def validate(self):
        problems = []
        for innovation, connection in self.connections.items():
            if connection.source_id not in self.nodes or connection.target_id not in self.nodes:
                problems.append(f"connection {innovation} references a missing node")
                continue
            if self.nodes[connection.source_id].role == "output":
                problems.append(f"connection {innovation} starts at an output node")
            if self.nodes[connection.target_id].role == "input":
                problems.append(f"connection {innovation} ends at an input node")
        # Cycle check by topological sort (Kahn): repeatedly remove nodes with no remaining incoming
        # connections; if some nodes can never be removed, they sit on a cycle.
        if not problems:
            incoming_counts = {node_id: 0 for node_id in self.nodes}
            outgoing = {node_id: [] for node_id in self.nodes}
            for connection in self.connections.values():
                incoming_counts[connection.target_id] += 1
                outgoing[connection.source_id].append(connection.target_id)
            ready_nodes = [node_id for node_id, count in incoming_counts.items() if count == 0]
            removed_count = 0
            while ready_nodes:
                node_id = ready_nodes.pop()
                removed_count += 1
                for target_id in outgoing[node_id]:
                    incoming_counts[target_id] -= 1
                    if incoming_counts[target_id] == 0:
                        ready_nodes.append(target_id)
            if removed_count != len(self.nodes):
                problems.append("connections contain a cycle")
        return problems

    def to_dict(self):
        return {"config": self.config.to_dict(),
                "fitness": self.fitness,
                "nodes": [node.to_dict() for node in self.nodes.values()],
                "connections": [connection.to_dict() for connection in self.connections.values()]}

    @classmethod
    def from_dict(cls, values):
        config = GenomeConfig(**values["config"])
        nodes = {node_values["node_id"]: NodeGene.from_dict(node_values) for node_values in values["nodes"]}
        connections = {connection_values["innovation"]: ConnectionGene.from_dict(connection_values)
                       for connection_values in values["connections"]}
        genome = cls(config, nodes, connections)
        genome.fitness = values["fitness"]
        return genome

    def save(self, path):
        with open(path, "w") as genome_file:
            json.dump(self.to_dict(), genome_file, indent=1)

    @classmethod
    def load(cls, path):
        with open(path) as genome_file:
            return cls.from_dict(json.load(genome_file))
