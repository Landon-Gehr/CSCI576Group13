import csv
import os
import time
from dataclasses import dataclass, asdict

import numpy as np

from models.compiler import compile_genome
from models.random_policy import RandomPolicy
from neat.genome import Genome
from neat.innovation import InnovationTracker
from neat.species import Species


# Population-level settings (genome-level settings live in GenomeConfig).
@dataclass
class NeatConfig:
    population_size: int = 100
    # genomes closer than this distance to a species representative join that species
    compatibility_threshold: float = 3.0
    # the threshold is nudged each generation to keep roughly this many species
    target_species_count: int = 8
    threshold_adjust_step: float = 0.1
    min_compatibility_threshold: float = 0.3
    # best genomes of each species copied unchanged into the next generation
    elitism: int = 1
    # only the top fraction of each species may become parents
    survival_fraction: float = 0.3
    # probability a child comes from crossover (otherwise it is a mutated copy of one parent)
    crossover_rate: float = 0.75
    # species with no improvement for this many generations are removed...
    stagnation_limit: int = 15
    # ...except the best few, so the population never loses its best solutions
    num_protected_species: int = 2
    # reference only (not evolved): this many random agents play the same episodes every generation;
    # their mean fitness goes into history.csv / the curves, so a curve shows how much better than
    # chance the population is on exactly the same (possibly harder or easier) episodes
    num_random_agents: int = 0

    def to_dict(self):
        return asdict(self)


# Default evaluation: compile every genome and run them one after another in this process.
# Swap this function out (e.g. for an MPI version) to evaluate genomes in parallel.
def evaluate_serially(simulation, genomes, seed):
    models = [compile_genome(genome) for genome in genomes]
    return simulation.run_sim(models, seed=seed)


# Split population_size offspring between species proportionally to their scores, rounding so the
# total is exact (largest remainders get the leftover slots).
def allocate_offspring(species_scores, population_size):
    species_scores = np.asarray(species_scores, dtype=np.float64)
    shares = species_scores / species_scores.sum() * population_size
    offspring_counts = np.floor(shares).astype(int)
    leftover_slots = population_size - offspring_counts.sum()
    largest_remainders = np.argsort(-(shares - offspring_counts))
    offspring_counts[largest_remainders[:leftover_slots]] += 1
    return offspring_counts


class NEAT:
    # generation_callback(neat, fitnesses), if given, runs once per generation right after evaluation and
    # recording, while self.population still holds the genomes that were just evaluated (e.g. to save
    # their recorded trajectories).
    # initial_genome, if given (e.g. the best genome of an earlier run), seeds generation 0: one exact
    # copy plus population_size - 1 mutated copies, instead of minimal random genomes.
    def __init__(self, simulation, genome_config, neat_config, output_directory=None,
                 evaluate_function=evaluate_serially, verbose=True, generation_callback=None, initial_genome=None):
        self.simulation = simulation
        self.initial_genome = initial_genome
        self.generation_callback = generation_callback
        self.genome_config = genome_config
        self.neat_config = neat_config
        self.output_directory = output_directory
        self.evaluate_function = evaluate_function
        self.verbose = verbose

    # Fresh run: new tracker, minimal genomes (inputs wired to outputs) with random weights.
    def initialize_population(self, seed):
        self.rng = np.random.default_rng(seed)
        self.innovation_tracker = InnovationTracker(self.genome_config.num_inputs, self.genome_config.num_outputs)
        self.compatibility_threshold = self.neat_config.compatibility_threshold
        self.species_list = []
        self.next_species_id = 0
        self.generation = 0
        self.history = []
        self.best_genome = None
        if self.initial_genome is None:
            self.population = [Genome.create_initial(self.genome_config, self.innovation_tracker, self.rng)
                               for _ in range(self.neat_config.population_size)]
        else:
            self.population = self.seeded_population()
        self.random_agents = [RandomPolicy(self.genome_config.num_outputs, seed=1000 + agent_index)
                              for agent_index in range(self.neat_config.num_random_agents)]
        return self.population

    # Generation 0 from initial_genome. The copies use this run's genome_config (mutation rates etc.);
    # the tracker continues numbering after the seed's genes.
    def seeded_population(self):
        seed_genome = self.initial_genome.copy()
        assert (self.genome_config.num_inputs, self.genome_config.num_outputs) == \
            (seed_genome.config.num_inputs, seed_genome.config.num_outputs), "seed genome has the wrong input/output size"
        seed_genome.config = self.genome_config
        seed_genome.fitness = None
        self.innovation_tracker.register_genome(seed_genome)
        return [seed_genome] + [seed_genome.copy().mutate(self.innovation_tracker, self.rng)
                                for _ in range(self.neat_config.population_size - 1)]

    # Mean fitness of the random reference agents on this generation's episodes (None if there are none).
    # Run BEFORE the population so recording (if on) keeps the population's trajectories, not theirs.
    def evaluate_random_agents(self, seed):
        if not self.random_agents:
            return None
        recording = self.simulation.record_trajectories
        self.simulation.record_trajectories = False
        random_fitnesses = self.simulation.run_sim(self.random_agents, seed=seed)
        self.simulation.record_trajectories = recording
        return float(np.mean(random_fitnesses))

    # Run every genome in the simulation and store the result on genome.fitness.
    def evaluate_population(self, population, seed):
        fitnesses = self.evaluate_function(self.simulation, population, seed)
        for genome, fitness in zip(population, fitnesses):
            genome.fitness = fitness
        return fitnesses

    # Put each genome in the first species whose representative is close enough, else start a new
    # species. Afterwards each species' best member becomes its representative for next generation.
    def speciate(self, population):
        for species in self.species_list:
            species.members = []
        for genome in population:
            for species in self.species_list:
                if genome.compatibility_distance(species.representative) < self.compatibility_threshold:
                    species.add(genome)
                    break
            else:
                new_species = Species(self.next_species_id, genome, self.generation)
                new_species.add(genome)
                self.species_list.append(new_species)
                self.next_species_id += 1

        self.species_list = [species for species in self.species_list if species.members]
        for species in self.species_list:
            species.representative = species.best_member()

        # Too many species -> raise the threshold so they merge; too few -> lower it so they split.
        if len(self.species_list) > self.neat_config.target_species_count:
            self.compatibility_threshold += self.neat_config.threshold_adjust_step
        elif len(self.species_list) < self.neat_config.target_species_count:
            self.compatibility_threshold = max(self.neat_config.min_compatibility_threshold,
                                               self.compatibility_threshold - self.neat_config.threshold_adjust_step)
        return self.species_list

    # Build the next generation from the current (evaluated, speciated) population.
    def reproduce(self):
        config = self.neat_config

        # Remove species that stopped improving, but always keep the best few species.
        for species in self.species_list:
            species.update_stagnation()
        species_by_best = sorted(self.species_list, key=lambda species: species.best_fitness, reverse=True)
        self.species_list = [species for rank, species in enumerate(species_by_best)
                             if rank < config.num_protected_species
                             or species.generations_since_improvement < config.stagnation_limit]

        # Each species gets offspring in proportion to its adjusted fitness (mean shifted fitness).
        lowest_fitness = min(genome.fitness for species in self.species_list for genome in species.members)
        species_scores = [species.adjusted_fitness_sum(lowest_fitness) + 1e-6 for species in self.species_list]
        offspring_counts = allocate_offspring(species_scores, config.population_size)

        new_population = []
        for species, offspring_count in zip(self.species_list, offspring_counts):
            if offspring_count == 0:
                continue
            ranked_members = sorted(species.members, key=lambda genome: genome.fitness, reverse=True)

            # Elites: the species' best genomes pass through unchanged.
            elites = ranked_members[:min(config.elitism, offspring_count)]
            new_population += [elite.copy() for elite in elites]

            # Remaining children: crossover of two top parents (or a copy of one), then mutation.
            parent_pool = ranked_members[:max(1, int(np.ceil(config.survival_fraction * len(ranked_members))))]
            for _ in range(offspring_count - len(elites)):
                first_parent = parent_pool[self.rng.integers(len(parent_pool))]
                if len(parent_pool) > 1 and self.rng.random() < config.crossover_rate:
                    second_parent = parent_pool[self.rng.integers(len(parent_pool))]
                    if first_parent.fitness >= second_parent.fitness:
                        child = Genome.crossover(first_parent, second_parent, self.rng)
                    else:
                        child = Genome.crossover(second_parent, first_parent, self.rng)
                else:
                    child = first_parent.copy()
                child.mutate(self.innovation_tracker, self.rng)
                child.fitness = None
                new_population.append(child)

        self.population = new_population
        return new_population

    # Main loop: evaluate -> speciate -> record -> reproduce, until max_generations, patience generations
    # without a new best, or early stopping: the generation's best genome reached target_fitness in
    # target_generations generations in a row (e.g. a perfect pole balancing score 5 times: more training
    # can't improve it). Each generation uses new episodes (new seed) so genomes can't overfit a fixed set
    # of episodes. Returns the best genome found.
    def evolve(self, seed=0, max_generations=100, patience=None, target_fitness=None, target_generations=1):
        self.initialize_population(seed)
        best_fitness_ever = -np.inf
        generations_without_improvement = 0
        generations_at_target = 0
        start_time = time.perf_counter()

        self.restart_best_tracking = False
        for generation in range(max_generations):
            self.generation = generation
            # Set by a callback when the task changes (e.g. the maze grew): forget the best so far.
            if self.restart_best_tracking:
                best_fitness_ever = -np.inf
                generations_without_improvement = 0
                self.restart_best_tracking = False
            evaluation_seed = int(self.rng.integers(2 ** 31))
            random_agents_fitness = self.evaluate_random_agents(evaluation_seed)
            # Simulations that know their optimum (the maze: shortest paths) report it for the curves.
            best_possible_fitness = (self.simulation.best_possible_fitness(evaluation_seed)
                                     if hasattr(self.simulation, "best_possible_fitness") else None)
            fitnesses = self.evaluate_population(self.population, evaluation_seed)
            self.speciate(self.population)

            generation_best = max(self.population, key=lambda genome: genome.fitness)
            if generation_best.fitness > best_fitness_ever:
                best_fitness_ever = generation_best.fitness
                self.best_genome = generation_best.copy()
                generations_without_improvement = 0
            else:
                generations_without_improvement += 1

            self.record_generation(fitnesses, generation_best, best_fitness_ever,
                                   time.perf_counter() - start_time, random_agents_fitness,
                                   best_possible_fitness, evaluation_seed)
            if self.generation_callback is not None:
                self.generation_callback(self, fitnesses)

            if target_fitness is not None:
                generations_at_target = generations_at_target + 1 if generation_best.fitness >= target_fitness else 0
                if generations_at_target >= target_generations:
                    if self.verbose:
                        print(f"  early stop: best genome reached {target_fitness} in {target_generations} "
                              f"generation(s) in a row")
                    break
            if patience is not None and generations_without_improvement >= patience:
                break
            self.reproduce()

        return self.best_genome

    # Keep one row of statistics per generation; print it and save history + best genome to disk.
    def record_generation(self, fitnesses, generation_best, best_fitness_ever, elapsed_seconds,
                          random_agents_fitness=None, best_possible_fitness=None, evaluation_seed=None):
        row = {
            "generation": self.generation,
            "best_fitness": generation_best.fitness,
            "mean_fitness": float(np.mean(fitnesses)),
            "std_fitness": float(np.std(fitnesses)),
            "min_fitness": float(np.min(fitnesses)),
            "best_fitness_ever": best_fitness_ever,
            "num_species": len(self.species_list),
            "compatibility_threshold": self.compatibility_threshold,
            "best_hidden_nodes": len(generation_best.hidden_node_ids()),
            "best_enabled_connections": sum(connection.enabled for connection in generation_best.connections.values()),
            "elapsed_seconds": elapsed_seconds,
        }
        if random_agents_fitness is not None:
            row["random_agents_mean_fitness"] = random_agents_fitness
        if best_possible_fitness is not None:
            row["best_possible_fitness"] = best_possible_fitness
        if evaluation_seed is not None:
            row["evaluation_seed"] = evaluation_seed
        # Simulation settings worth tracking per generation (e.g. the maze size of a curriculum).
        if hasattr(self.simulation, "history_fields"):
            row.update(self.simulation.history_fields())
        self.history.append(row)

        if self.verbose:
            print(f"  gen {row['generation']:4d}  best {row['best_fitness']:.4f}  mean {row['mean_fitness']:.4f}  "
                  f"species {row['num_species']:3d}  hidden {row['best_hidden_nodes']:3d}  "
                  f"conns {row['best_enabled_connections']:3d}  {row['elapsed_seconds']:7.1f}s"
                  + (f"  random {random_agents_fitness:.1f}" if random_agents_fitness is not None else ""))

        if self.output_directory is not None:
            os.makedirs(self.output_directory, exist_ok=True)
            with open(os.path.join(self.output_directory, "history.csv"), "w", newline="") as history_file:
                writer = csv.DictWriter(history_file, fieldnames=list(row))
                writer.writeheader()
                writer.writerows(self.history)
            self.best_genome.save(os.path.join(self.output_directory, "best_genome.json"))
