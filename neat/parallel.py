from neat.neat import evaluate_serially


# Evaluate a generation's genomes across MPI ranks. Rank 0 runs NEAT and calls evaluate(); every
# other rank sits in run_worker_loop(). Genome i goes to rank i % num_ranks, so with as many ranks
# as genomes every genome runs on its own CPU. Genomes are sent (small, picklable) and compiled on
# the worker. Results are identical to serial evaluation because every genome uses the same seed.
# If rank 0's simulation has record_trajectories on, the workers record too and send their
# trajectories back, so simulation.trajectories ends up exactly as after a serial run_sim.
class MpiEvaluator:
    def __init__(self, communicator=None):
        if communicator is None:
            from mpi4py import MPI
            communicator = MPI.COMM_WORLD
        self.communicator = communicator
        self.rank = communicator.Get_rank()
        self.num_ranks = communicator.Get_size()

    # Rank 0 only. Same signature as evaluate_serially, so it plugs into NEAT(evaluate_function=...).
    def evaluate(self, simulation, genomes, seed):
        record = simulation.record_trajectories
        # Settings rank 0 may change between generations (e.g. the maze size of a curriculum).
        synced = {name: getattr(simulation, name) for name in getattr(simulation, "synced_attributes", [])}
        genome_chunks = [genomes[rank::self.num_ranks] for rank in range(self.num_ranks)]
        own_chunk, own_seed, _, _ = self.communicator.scatter([(chunk, seed, record, synced) for chunk in genome_chunks],
                                                              root=0)
        own_fitnesses = evaluate_serially(simulation, own_chunk, own_seed)
        results_per_rank = self.communicator.gather((own_fitnesses, simulation.trajectories), root=0)

        # Put results back in the original genome order (undo the round-robin split).
        fitnesses = [None] * len(genomes)
        trajectories = [None] * len(genomes)
        for rank, (rank_fitnesses, rank_trajectories) in enumerate(results_per_rank):
            fitnesses[rank::self.num_ranks] = rank_fitnesses
            if record:
                trajectories[rank::self.num_ranks] = rank_trajectories
        if record:
            simulation.trajectories = trajectories
        return fitnesses

    # Worker ranks: wait for a chunk of genomes, evaluate it (recording if asked), send back the
    # fitnesses and trajectories; stop on None.
    def run_worker_loop(self, simulation):
        while True:
            work = self.communicator.scatter(None, root=0)
            if work is None:
                return
            chunk, seed, record, synced = work
            simulation.record_trajectories = record
            for name, value in synced.items():
                setattr(simulation, name, value)
            fitnesses = evaluate_serially(simulation, chunk, seed)
            self.communicator.gather((fitnesses, simulation.trajectories if record else None), root=0)

    # Rank 0 only: release the workers at the end of training.
    def shutdown(self):
        self.communicator.scatter([None] * self.num_ranks, root=0)
