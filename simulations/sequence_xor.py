import os
import sys
import time

import numpy as np
import torch

from simulations.simulation import Simulation
from models.random_policy import RandomPolicy
from models.model import Model, build_layered_model
from models.cells import CellGroup
from models.compiler import compile_genome
from neat.genome import Genome, GenomeConfig
from neat.innovation import InnovationTracker
from neat.neat import NEAT, NeatConfig, allocate_offspring
from visualizations.topology import plot_genome
from visualizations.training_curve import save_training_curves

RESULTS_DIRECTORY = "results"


class SequenceXorSimulation(Simulation):
    # Each timestep the model sees a bit pair (a, b) and must output the running count of how many
    # pairs so far had a XOR b == 1, scaled by max_length so the target fits a sigmoid output in [0, 1].
    # Solving it requires memory, since the count is never part of the input.
    num_inputs = 2
    num_outputs = 1

    # one_length_per_evaluation: draw ONE sequence length per evaluate() call (from its seed) and use it
    # for all of that call's episodes, so whole simulations differ in cost (stage 8: e.g. 5-100 XORs,
    # with each genome given its own seed). Default: a new length every episode.
    def __init__(self, min_length=3, max_length=5, num_episodes=8, one_length_per_evaluation=False,
                 record_trajectories=False):
        super().__init__(num_episodes=num_episodes, max_steps=max_length,
                         record_trajectories=record_trajectories)
        self.min_length = min_length
        self.max_length = max_length
        self.one_length_per_evaluation = one_length_per_evaluation
        self.evaluation_length = None

    def evaluate(self, model, seed=0):
        if self.one_length_per_evaluation:
            # Separate stream from the episodes' rng, so the bit sequences do not depend on this draw.
            self.evaluation_length = int(np.random.default_rng([seed, 1]).integers(self.min_length, self.max_length + 1))
        return super().evaluate(model, seed)

    # New random sequence of min_length..max_length bit pairs and its running XOR counts.
    def reset(self, rng):
        if self.one_length_per_evaluation:
            self.sequence_length = self.evaluation_length
        else:
            self.sequence_length = int(rng.integers(self.min_length, self.max_length + 1))
        self.input_bits = rng.integers(0, 2, size=(self.sequence_length, 2))
        xor_bits = self.input_bits[:, 0] ^ self.input_bits[:, 1]
        self.running_counts = np.cumsum(xor_bits)
        self.step_index = 0
        self.predicted_count = 0.0
        return self.input_bits[0].astype(np.float32)

    # Reward is 1/(1 + error^2) with the error in counts, averaged over the sequence so a perfect
    # episode scores 1. (Plain squared error on the [0, 1] scale let a constant output score ~0.94.)
    def step(self, model_output):
        self.predicted_count = float(model_output[0]) * self.max_length
        true_count = self.running_counts[self.step_index]
        count_error = self.predicted_count - true_count
        reward = (1.0 / (1.0 + count_error ** 2)) / self.sequence_length

        self.step_index += 1
        done = self.step_index >= self.sequence_length
        if done:
            next_observation = np.zeros(2, dtype=np.float32)
        else:
            next_observation = self.input_bits[self.step_index].astype(np.float32)
        return next_observation, reward, done

    def get_state(self):
        true_count = self.running_counts[self.step_index - 1] if self.step_index > 0 else 0
        return np.array([self.step_index, true_count, self.predicted_count], dtype=np.float32)


# ---- hand-written test models for checking the simulation ----

# Perfect model: keeps the running count in memory. Should score exactly 1.
class RunningCountOracle:
    def __init__(self, max_length):
        self.max_length = max_length

    def reset_state(self):
        self.count = 0

    def forward(self, observation):
        self.count += int(observation[0]) ^ int(observation[1])
        return np.array([self.count / self.max_length])


# Best possible model without memory-ish behaviour: only outputs the current XOR. Shows what memory is worth.
class MemorylessXorOracle:
    def __init__(self, max_length):
        self.max_length = max_length

    def reset_state(self):
        pass

    def forward(self, observation):
        current_xor = int(observation[0]) ^ int(observation[1])
        return np.array([current_xor / self.max_length])


# =====================================================================
# Stage 1: simulation
# =====================================================================

# Goal: the memory oracle scores 1, the memoryless oracle and random policy score lower, and
# repeated runs with the same seed give identical fitness.
def test_simulation():
    simulation = SequenceXorSimulation(record_trajectories=True)
    test_models = {
        "running count oracle": RunningCountOracle(simulation.max_length),
        "memoryless xor oracle": MemorylessXorOracle(simulation.max_length),
        "random policy": RandomPolicy(simulation.num_outputs, seed=0),
    }
    fitnesses = simulation.run_sim(list(test_models.values()), seed=0)
    for model_name, fitness in zip(test_models, fitnesses):
        print(f"  {model_name:<24} fitness = {fitness:.4f}")

    assert abs(fitnesses[0] - 1.0) < 1e-9, "oracle with memory should be perfect"
    assert fitnesses[1] < fitnesses[0] and fitnesses[2] < fitnesses[0]
    assert simulation.run_sim(list(test_models.values())[:1], seed=0) == fitnesses[:1], "not reproducible"
    print("  oracle trajectory, episode 1 [step, true count, predicted count]:")
    print(simulation.trajectories[0][1])


# =====================================================================
# Stage 2: cells and model
# =====================================================================

# Goal: our hand-written LSTM equations give exactly the same outputs as torch.nn.LSTMCell.
# One LSTM node is fed by 2 inputs, with weights copied from a torch LSTMCell of hidden size 1.
def test_lstm_matches_torch():
    torch.manual_seed(0)
    reference_cell = torch.nn.LSTMCell(input_size=2, hidden_size=1)
    incoming_weights = torch.zeros(4, 1, 3)
    incoming_weights[:, 0, :2] = reference_cell.weight_ih.detach()
    biases = (reference_cell.bias_ih + reference_cell.bias_hh).detach().reshape(4, 1)
    recurrent_weights = reference_cell.weight_hh.detach().reshape(4, 1)
    lstm_group = CellGroup("lstm", "tanh", [2], incoming_weights, biases, recurrent_weights)
    model = Model(num_nodes=3, input_indices=[0, 1], output_indices=[2], cell_groups=[lstm_group])

    observations = torch.randn(6, 2)
    reference_hidden = torch.zeros(1, 1)
    reference_cell_state = torch.zeros(1, 1)
    model.reset_state()
    with torch.no_grad():
        for observation in observations:
            reference_hidden, reference_cell_state = reference_cell(
                observation.unsqueeze(0), (reference_hidden, reference_cell_state))
            model_output = model.forward(observation.numpy())
            assert np.allclose(model_output, reference_hidden.numpy().ravel(), atol=1e-6), \
                (model_output, reference_hidden)
    print("  LSTM cell matches torch.nn.LSTMCell over 6 steps")


# Goal: FFNN output depends only on the current input; RNN/LSTM outputs depend on history;
# reset_state() returns a model to its starting behaviour.
def test_memory_and_reset():
    repeated_observation = np.array([1.0, 0.0], dtype=np.float32)
    for cell_type in ("ffnn", "rnn", "lstm"):
        model = build_layered_model(2, [8, 8], 1, hidden_cell_type=cell_type, seed=1)
        model.reset_state()
        first_output = model.forward(repeated_observation)
        second_output = model.forward(repeated_observation)
        model.reset_state()
        output_after_reset = model.forward(repeated_observation)
        has_memory = not np.allclose(first_output, second_output)
        assert has_memory == (cell_type != "ffnn"), f"{cell_type}: unexpected memory behaviour"
        assert np.allclose(first_output, output_after_reset), f"{cell_type}: reset_state failed"
    print("  ffnn has no memory, rnn/lstm do, reset_state clears state")


# Goal: running 3 sequences as one batch gives the same outputs as running each alone
# (needed later to evaluate many episodes at once).
def test_batched_forward():
    model = build_layered_model(2, [8, 8], 1, hidden_cell_type="lstm", seed=2)
    observation_sequence = np.random.default_rng(0).integers(0, 2, size=(4, 3, 2)).astype(np.float32)
    model.reset_state()
    batched_outputs = [model.forward(observation_batch) for observation_batch in observation_sequence]
    for batch_index in range(3):
        model.reset_state()
        for step_index in range(4):
            single_output = model.forward(observation_sequence[step_index, batch_index])
            assert np.allclose(single_output, batched_outputs[step_index][batch_index], atol=1e-6)
    print("  batched forward [batch, inputs] matches one-at-a-time forward")


# Goal: random networks of each cell type run through the simulation and give valid fitness in (0, 1].
def test_models_in_simulation():
    simulation = SequenceXorSimulation()
    for cell_type in ("ffnn", "rnn", "lstm"):
        models = [build_layered_model(simulation.num_inputs, [8, 8], simulation.num_outputs,
                                      hidden_cell_type=cell_type, seed=seed) for seed in range(5)]
        start_time = time.perf_counter()
        fitnesses = simulation.run_sim(models, seed=0)
        elapsed_time = time.perf_counter() - start_time
        assert all(np.isfinite(fitness) and 0.0 < fitness <= 1.0 for fitness in fitnesses)
        print(f"  {cell_type}: 5 random [8, 8] models, fitness = "
              + ", ".join(f"{fitness:.3f}" for fitness in fitnesses)
              + f"  ({elapsed_time * 1000:.1f} ms)")


# Not a test: prints the cost of one forward step, to guide later speed decisions.
def time_forward_pass():
    observation = np.array([1.0, 0.0], dtype=np.float32)
    for cell_type in ("ffnn", "lstm"):
        model = build_layered_model(2, [16, 16], 1, hidden_cell_type=cell_type)
        model.reset_state()
        num_steps = 2000
        start_time = time.perf_counter()
        for _ in range(num_steps):
            model.forward(observation)
        microseconds_per_step = (time.perf_counter() - start_time) / num_steps * 1e6
        print(f"  {cell_type} [16, 16] forward: {microseconds_per_step:.0f} us/step")


# =====================================================================
# Stage 3: genome, compiler, topology
# =====================================================================

NUMPY_ACTIVATIONS = {"tanh": np.tanh, "sigmoid": lambda x: 1 / (1 + np.exp(-x)),
                     "relu": lambda x: np.maximum(x, 0), "identity": lambda x: x}


# Slow node-by-node forward pass written straight from the cell equations, reading the genome
# directly. It shares no code with the compiler, so agreement means the compiler is correct.
def reference_forward(genome, observation_sequence):
    sigmoid = NUMPY_ACTIVATIONS["sigmoid"]
    input_ids = sorted(node_id for node_id, node in genome.nodes.items() if node.role == "input")
    output_ids = sorted(node_id for node_id, node in genome.nodes.items() if node.role == "output")
    previous_values = {node_id: 0.0 for node_id in genome.nodes}
    cell_states = {node_id: 0.0 for node_id in genome.nodes}
    outputs_per_step = []

    for observation in observation_sequence:
        values = {input_id: float(observation[position]) for position, input_id in enumerate(input_ids)}

        # Compute a node by first (recursively) computing all of its enabled sources.
        def value_of(node_id):
            if node_id in values:
                return values[node_id]
            node = genome.nodes[node_id]
            gate_sums = node.biases.copy()
            for connection in genome.connections.values():
                if connection.enabled and connection.target_id == node_id:
                    gate_sums = gate_sums + connection.weights * value_of(connection.source_id)
            previous_hidden = previous_values[node_id]
            if node.cell_type == "ffnn":
                value = NUMPY_ACTIVATIONS[node.activation](gate_sums[0])
            elif node.cell_type == "rnn":
                value = NUMPY_ACTIVATIONS[node.activation](gate_sums[0] + node.recurrent_weights[0] * previous_hidden)
            else:
                gates = gate_sums + node.recurrent_weights * previous_hidden
                cell_states[node_id] = (sigmoid(gates[1]) * cell_states[node_id]
                                        + sigmoid(gates[0]) * np.tanh(gates[2]))
                value = sigmoid(gates[3]) * np.tanh(cell_states[node_id])
            values[node_id] = value
            return value

        for node_id in genome.nodes:
            value_of(node_id)
        previous_values = values
        outputs_per_step.append([values[output_id] for output_id in output_ids])
    return np.array(outputs_per_step)


# A config with high structural mutation rates so tests quickly reach big, mixed-cell-type genomes.
def make_structural_test_config():
    return GenomeConfig(num_inputs=SequenceXorSimulation.num_inputs,
                        num_outputs=SequenceXorSimulation.num_outputs,
                        add_node_rate=0.5, add_connection_rate=0.8, toggle_connection_rate=0.1,
                        change_cell_type_rate=0.3, change_activation_rate=0.3)


def make_mutated_genome(config, innovation_tracker, rng, num_mutations):
    genome = Genome.create_initial(config, innovation_tracker, rng)
    for _ in range(num_mutations):
        genome.mutate(innovation_tracker, rng)
    return genome


# Goal: the starting genome (inputs wired straight to outputs) is valid, and its compiled output
# equals sigmoid(w . x + b) computed by hand.
def test_initial_genome():
    config = GenomeConfig(num_inputs=2, num_outputs=1)
    rng = np.random.default_rng(0)
    genome = Genome.create_initial(config, InnovationTracker(2, 1), rng)
    assert genome.validate() == [] and len(genome.connections) == 2 and not genome.hidden_node_ids()

    observation = np.array([1.0, 0.5], dtype=np.float32)
    output_node = genome.nodes[2]
    expected_output = NUMPY_ACTIVATIONS["sigmoid"](
        genome.connections[0].weights[0] * 1.0 + genome.connections[1].weights[0] * 0.5 + output_node.biases[0])
    model = compile_genome(genome)
    model.reset_state()
    assert np.allclose(model.forward(observation), [expected_output], atol=1e-6)
    print("  initial genome is valid and compiles to sigmoid(w . x + b)")


# Goal: many random mutations never break the genome (no cycles, no dangling references), and
# every mutated genome compiles and runs in the simulation.
def test_mutations_keep_genome_valid():
    config = make_structural_test_config()
    innovation_tracker = InnovationTracker(config.num_inputs, config.num_outputs)
    rng = np.random.default_rng(1)
    simulation = SequenceXorSimulation()
    hidden_counts = []
    for _ in range(20):
        genome = Genome.create_initial(config, innovation_tracker, rng)
        for mutation_index in range(60):
            genome.mutate(innovation_tracker, rng)
            assert genome.validate() == [], genome.validate()
        fitness = simulation.run_sim([compile_genome(genome)], seed=0)[0]
        assert np.isfinite(fitness) and 0.0 < fitness <= 1.0
        hidden_counts.append(len(genome.hidden_node_ids()))
    print(f"  20 genomes x 60 mutations stay valid and run; hidden nodes per genome: "
          f"min {min(hidden_counts)}, max {max(hidden_counts)}")


# Goal: the compiled (grouped matmul) model matches the slow reference on large mutated genomes
# that contain skip connections, disabled connections and all three cell types.
def test_compiler_matches_reference():
    config = make_structural_test_config()
    innovation_tracker = InnovationTracker(config.num_inputs, config.num_outputs)
    rng = np.random.default_rng(2)
    observation_sequence = rng.integers(0, 2, size=(6, config.num_inputs)).astype(np.float32)
    cell_types_seen = set()
    for _ in range(10):
        genome = make_mutated_genome(config, innovation_tracker, rng, num_mutations=40)
        cell_types_seen |= {genome.nodes[node_id].cell_type for node_id in genome.hidden_node_ids()}
        model = compile_genome(genome)
        model.reset_state()
        compiled_outputs = np.array([model.forward(observation) for observation in observation_sequence])
        expected_outputs = reference_forward(genome, observation_sequence)
        assert np.allclose(compiled_outputs, expected_outputs, atol=1e-5), \
            np.abs(compiled_outputs - expected_outputs).max()
    assert cell_types_seen == {"ffnn", "rnn", "lstm"}, cell_types_seen
    print("  compiled models match the node-by-node reference on 10 mutated genomes (all cell types)")


# Goal: the same structural mutation gets the same innovation number / node id in different genomes.
def test_innovation_consistency():
    config = GenomeConfig(num_inputs=2, num_outputs=1)
    innovation_tracker = InnovationTracker(2, 1)
    rng = np.random.default_rng(3)
    first_genome = Genome.create_initial(config, innovation_tracker, rng)
    second_genome = Genome.create_initial(config, innovation_tracker, rng)
    assert set(first_genome.connections) == set(second_genome.connections) == {0, 1}

    # Split connection 0 in both genomes: both must get the same new node and connection numbers.
    for genome in (first_genome, second_genome):
        for connection in genome.connections.values():
            connection.enabled = connection.innovation == 0
        genome.mutate_add_node(innovation_tracker, rng)
    assert set(first_genome.nodes) == set(second_genome.nodes)
    assert set(first_genome.connections) == set(second_genome.connections)
    print("  same mutation in two genomes -> same node id and innovation numbers")


# Goal: distance is 0 to itself and symmetric; a crossover child is valid, compiles, and has
# exactly the fitter parent's structure (same set of genes).
def test_crossover_and_distance():
    config = make_structural_test_config()
    innovation_tracker = InnovationTracker(config.num_inputs, config.num_outputs)
    rng = np.random.default_rng(4)
    first_parent = make_mutated_genome(config, innovation_tracker, rng, num_mutations=20)
    second_parent = make_mutated_genome(config, innovation_tracker, rng, num_mutations=20)

    assert first_parent.compatibility_distance(first_parent) == 0.0
    distance = first_parent.compatibility_distance(second_parent)
    assert distance > 0 and np.isclose(distance, second_parent.compatibility_distance(first_parent))

    for _ in range(20):
        child = Genome.crossover(first_parent, second_parent, rng)
        assert child.validate() == []
        assert set(child.connections) == set(first_parent.connections)
        assert set(child.nodes) == set(first_parent.nodes)
        compile_genome(child)
    print(f"  distance(self) = 0, distance(a, b) = {distance:.3f} symmetric, 20 crossover children valid")


# Goal: saving to JSON and loading back gives a genome whose model produces identical outputs.
def test_save_and_load():
    config = make_structural_test_config()
    innovation_tracker = InnovationTracker(config.num_inputs, config.num_outputs)
    rng = np.random.default_rng(5)
    genome = make_mutated_genome(config, innovation_tracker, rng, num_mutations=30)
    genome.fitness = 0.5
    os.makedirs(RESULTS_DIRECTORY, exist_ok=True)
    path = os.path.join(RESULTS_DIRECTORY, "stage3_genome.json")
    genome.save(path)
    loaded_genome = Genome.load(path)

    observation_sequence = rng.integers(0, 2, size=(5, 2)).astype(np.float32)
    assert np.allclose(reference_forward(genome, observation_sequence),
                       reference_forward(loaded_genome, observation_sequence))
    assert loaded_genome.fitness == 0.5 and loaded_genome.config.to_dict() == config.to_dict()
    print(f"  save/load round trip gives identical outputs ({path})")


# Not a test: saves a topology picture of a mutated genome for visual inspection.
def plot_example_topology():
    config = make_structural_test_config()
    innovation_tracker = InnovationTracker(config.num_inputs, config.num_outputs)
    genome = make_mutated_genome(config, innovation_tracker, np.random.default_rng(6), num_mutations=12)
    os.makedirs(RESULTS_DIRECTORY, exist_ok=True)
    path = os.path.join(RESULTS_DIRECTORY, "stage3_topology.png")
    plot_genome(genome, path=path, show_weights=True)
    print(f"  topology plot saved to {path}")


# =====================================================================
# Stage 4: NEAT evolution
# =====================================================================

# Goal: offspring are split proportionally to species scores and always add up to the population size.
def test_offspring_allocation():
    assert list(allocate_offspring([1.0, 1.0, 2.0], 100)) == [25, 25, 50]
    assert allocate_offspring([0.3, 0.3, 0.3], 100).sum() == 100
    assert allocate_offspring([5.0, 1e-6], 10).tolist() == [10, 0]
    print("  offspring allocation is proportional and sums to the population size")


# Goal: one full generation cycle works: every genome lands in exactly one species, and reproduction
# returns a full-size population of valid, compilable genomes.
def test_one_generation():
    simulation = SequenceXorSimulation()
    neat = NEAT(simulation, GenomeConfig(num_inputs=2, num_outputs=1, add_node_rate=0.5),
                NeatConfig(population_size=50), verbose=False)
    population = neat.initialize_population(seed=0)
    for generation in range(5):
        neat.generation = generation
        neat.evaluate_population(population, seed=generation)
        species_list = neat.speciate(population)
        members = [genome for species in species_list for genome in species.members]
        assert len(members) == len(population) and len({id(genome) for genome in members}) == len(population)
        population = neat.reproduce()
        assert len(population) == 50
        for genome in population:
            assert genome.validate() == []
            compile_genome(genome)
    print(f"  5 generations: every genome in one species, population stays 50, children valid "
          f"({len(species_list)} species at the end)")


# Size of the stage 4 run. 100 x 120 takes ~3 minutes; in the first full run the best fitness only
# clearly climbed after ~90 generations, so smaller runs may not show learning yet.
STAGE4_POPULATION_SIZE = 100
STAGE4_GENERATIONS = 120


# Goal: evolution actually learns. The evolved network is scored on 300 unseen episodes and must
# beat the best memoryless strategy, which can only happen if it uses its recurrent memory.
def test_evolution_beats_memoryless():
    output_directory = os.path.join(RESULTS_DIRECTORY, "stage4_sequence_xor")
    simulation = SequenceXorSimulation(num_episodes=32)
    neat = NEAT(simulation, GenomeConfig(num_inputs=2, num_outputs=1),
                NeatConfig(population_size=STAGE4_POPULATION_SIZE), output_directory=output_directory)
    print(f"  evolving {STAGE4_POPULATION_SIZE} genomes for {STAGE4_GENERATIONS} generations...")
    best_genome = neat.evolve(seed=0, max_generations=STAGE4_GENERATIONS)

    held_out_simulation = SequenceXorSimulation(num_episodes=300)
    best_fitness, memoryless_fitness = held_out_simulation.run_sim(
        [compile_genome(best_genome), MemorylessXorOracle(5)], seed=999)
    print(f"  training best fitness: generation 0 {neat.history[0]['best_fitness']:.3f} -> "
          f"best ever {neat.history[-1]['best_fitness_ever']:.3f}")
    print(f"  held-out fitness (300 unseen episodes): evolved {best_fitness:.3f}, "
          f"memoryless oracle {memoryless_fitness:.3f}")
    best_cell_types = sorted(best_genome.nodes[node_id].cell_type for node_id in best_genome.hidden_node_ids())
    print(f"  best genome hidden cell types: {best_cell_types}")

    plot_genome(best_genome, path=os.path.join(output_directory, "best_topology.png"), show_weights=True)
    # Training curve: is the population improving, and does the best genome pass the memoryless score?
    save_training_curves(neat.history, output_directory,
                         reference_lines={"memoryless oracle (held-out)": memoryless_fitness, "perfect": 1.0},
                         title=f"sequence_xor: {STAGE4_POPULATION_SIZE} genomes")
    print(f"  history.csv, best_genome.json, best_topology.png, training_curve*.png saved in {output_directory}")
    assert best_fitness > memoryless_fitness, "evolved network did not beat the memoryless strategy"


# =====================================================================
# Stage runner
# =====================================================================

def stage_1():
    print("Stage 1: simulation")
    test_simulation()


def stage_2():
    print("Stage 2: cells and model")
    test_lstm_matches_torch()
    test_memory_and_reset()
    test_batched_forward()
    test_models_in_simulation()
    time_forward_pass()


def stage_3():
    print("Stage 3: genome, compiler, topology")
    test_initial_genome()
    test_mutations_keep_genome_valid()
    test_compiler_matches_reference()
    test_innovation_consistency()
    test_crossover_and_distance()
    test_save_and_load()
    plot_example_topology()


def stage_4():
    print("Stage 4: NEAT evolution")
    test_offspring_allocation()
    test_one_generation()
    test_evolution_beats_memoryless()


STAGES = {"1": stage_1, "2": stage_2, "3": stage_3, "4": stage_4}


# usage: python -m simulations.sequence_xor [stage ...]   (no arguments runs every stage)
def main():
    requested_stages = sys.argv[1:] or list(STAGES)
    for stage_name in requested_stages:
        STAGES[stage_name]()
    print("All tests passed.")


if __name__ == "__main__":
    main()
