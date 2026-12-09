import numpy as np


# A group of structurally similar genomes. New genomes join if they are within the compatibility
# threshold of the representative. Species compete for offspring by their mean fitness, which
# protects new topologies from being wiped out by one large, already-good species.
class Species:
    def __init__(self, species_id, representative, created_generation):
        self.species_id = species_id
        self.representative = representative
        self.created_generation = created_generation
        self.members = []
        self.best_fitness = -np.inf
        self.generations_since_improvement = 0

    def add(self, genome):
        self.members.append(genome)
        return self.members

    def remove(self, genome):
        self.members.remove(genome)
        return self.members

    def best_member(self):
        return max(self.members, key=lambda genome: genome.fitness)

    # NEAT "adjusted fitness": each member's fitness divided by species size, summed = mean fitness.
    # fitness_offset shifts fitness to be non-negative so the shares used for allocation are valid.
    def adjusted_fitness_sum(self, fitness_offset):
        return float(np.mean([genome.fitness - fitness_offset for genome in self.members]))

    # Track how long the species has gone without beating its best fitness (to remove stagnant ones).
    def update_stagnation(self):
        current_best_fitness = self.best_member().fitness
        if current_best_fitness > self.best_fitness:
            self.best_fitness = current_best_fitness
            self.generations_since_improvement = 0
        else:
            self.generations_since_improvement += 1
