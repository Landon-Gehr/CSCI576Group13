import copy
import json
import os
import sys
import time
from collections import deque
from dataclasses import dataclass

import numpy as np

from models.compiler import compile_genome
from neat.innovation import merge_trackers
from neat.neat import NEAT, NeatConfig


# Settings of the parallel-population scheduler (stage 8).
@dataclass
class ParallelConfig:
    num_populations: int = 4
    # generations each population runs on its own (own innovation tracker) between global syncs
    sync_every: int = 5
    max_generations: int = 20
    seed: int = 0
    # True: every genome gets its own episode seed (with one_length_per_evaluation, its own XOR length),
    # so simulations differ in cost. False: all genomes of a generation share the seed (classic NEAT).
    genome_seeds: bool = True


# P populations that share one FIFO queue of genome evaluations. Pure bookkeeping, no parallelism here:
# a driver repeatedly takes next_job(), evaluates it (anywhere) and hands the fitness to report().
#  - A population is queued as one block (all its genomes appended at once), so the queue is FIFO
#    by population. The coordinator does one thing at a time, which is what makes that block atomic.
#  - When report() completes a population, it reproduces at once (own tracker) and queues the next
#    generation, unless it has run sync_every generations since the last sync: then it waits.
#  - When every population waits, all are merged into one global population (trackers merged by
#    structure), reproduced together, and split back into P populations, each with its own copy of
#    the merged tracker.
# Every population only depends on its own genomes, rng and tracker (and the global step waits for
# everyone), so results do not depend on the order in which evaluations finish: an MPI run with any
# number of workers gives the same history as a serial run.
class ParallelPopulations:
    def __init__(self, simulation, genome_config, neat_config, parallel_config):
        self.simulation = simulation
        self.genome_config = genome_config
        self.neat_config = neat_config
        self.config = parallel_config
        self.global_rng = np.random.default_rng([parallel_config.seed, 999])
        self.populations = []
        for population_index in range(parallel_config.num_populations):
            neat = NEAT(simulation, genome_config, neat_config, verbose=False)
            neat.initialize_population(seed=[parallel_config.seed, population_index])
            neat.generations_since_sync = 0
            self.populations.append(neat)
        self.queue = deque()
        self.fitnesses_so_far = [{} for _ in self.populations]
        self.waiting_for_sync = set()
        self.finished = set()
        self.num_syncs = 0
        self.history = []
        # (population, generation, copy of its best genome): scored on fixed held-out seeds after the run,
        # because training fitness uses a different seed per genome and is not comparable over time.
        self.champions = []
        self.start_time = time.perf_counter()
        for population_index in range(len(self.populations)):
            self.queue_population(population_index)

    # Append one population's whole generation to the queue as a single block.
    def queue_population(self, population_index):
        neat = self.populations[population_index]
        generation_seed = int(neat.rng.integers(2 ** 31))
        self.fitnesses_so_far[population_index] = {}
        for genome_index, genome in enumerate(neat.population):
            seed = generation_seed + genome_index if self.config.genome_seeds else generation_seed
            self.queue.append((population_index, genome_index, genome, seed))

    def next_job(self):
        return self.queue.popleft() if self.queue else None

    def is_done(self):
        return len(self.finished) == len(self.populations)

    # One evaluation came back. If it was the last one of its population's generation, finish that generation.
    def report(self, job, fitness):
        population_index, genome_index, _, _ = job
        self.fitnesses_so_far[population_index][genome_index] = fitness
        if len(self.fitnesses_so_far[population_index]) == len(self.populations[population_index].population):
            self.finish_generation(population_index)

    def finish_generation(self, population_index):
        neat = self.populations[population_index]
        fitnesses = [self.fitnesses_so_far[population_index][index] for index in range(len(neat.population))]
        for genome, fitness in zip(neat.population, fitnesses):
            genome.fitness = fitness
        neat.speciate(neat.population)
        best_genome = max(neat.population, key=lambda genome: genome.fitness)
        self.champions.append((population_index, neat.generation, best_genome.copy()))
        self.history.append({"population": population_index, "generation": neat.generation,
                             "best_fitness": best_genome.fitness, "mean_fitness": float(np.mean(fitnesses)),
                             "num_species": len(neat.species_list), "best_hidden_nodes": len(best_genome.hidden_node_ids()),
                             "num_syncs_before": self.num_syncs,
                             "finished_seconds": time.perf_counter() - self.start_time})
        neat.generations_since_sync += 1
        if neat.generation + 1 >= self.config.max_generations:
            self.finished.add(population_index)
        elif neat.generations_since_sync < self.config.sync_every:
            neat.reproduce()
            neat.generation += 1
            self.queue_population(population_index)
        else:
            self.waiting_for_sync.add(population_index)
            if len(self.waiting_for_sync) == len(self.populations):
                self.global_sync()

    # All populations have finished their sync_every generations: merge, reproduce globally, split.
    def global_sync(self):
        trackers = [neat.innovation_tracker for neat in self.populations]
        merged_tracker = merge_trackers(trackers, [neat.population for neat in self.populations],
                                        self.genome_config.num_inputs, self.genome_config.num_outputs)
        population_size = len(self.populations[0].population)
        global_size = population_size * len(self.populations)
        global_neat = NEAT(self.simulation, self.genome_config,
                           NeatConfig(**{**self.neat_config.to_dict(), "population_size": global_size}), verbose=False)
        global_neat.rng = self.global_rng
        global_neat.innovation_tracker = merged_tracker
        global_neat.compatibility_threshold = self.neat_config.compatibility_threshold
        global_neat.species_list = []
        global_neat.next_species_id = 0
        global_neat.generation = self.populations[0].generation
        global_neat.population = [genome for neat in self.populations for genome in neat.population]
        global_neat.speciate(global_neat.population)
        children = global_neat.reproduce()

        # Deal the new global population back out, shuffled, into P populations of the same size.
        order = self.global_rng.permutation(global_size)
        for population_index, neat in enumerate(self.populations):
            chosen = order[population_index * population_size:(population_index + 1) * population_size]
            neat.population = [children[index] for index in chosen]
            neat.innovation_tracker = copy.deepcopy(merged_tracker)
            neat.species_list = []
            neat.generation += 1
            neat.generations_since_sync = 0
        self.waiting_for_sync = set()
        self.num_syncs += 1
        for population_index in range(len(self.populations)):
            self.queue_population(population_index)

    def best_genome(self):
        return max((genome for neat in self.populations for genome in neat.population),
                   key=lambda genome: genome.fitness)


def evaluate_job(simulation, job):
    _, _, genome, seed = job
    return simulation.run_sim([compile_genome(genome)], seed=seed)[0]


# Driver 1 (tests, 1 CPU): evaluate the queue in FIFO order in this process.
def run_serially(parallel_populations, simulation):
    busy_seconds = 0.0
    while (job := parallel_populations.next_job()) is not None:
        start = time.perf_counter()
        fitness = evaluate_job(simulation, job)
        busy_seconds += time.perf_counter() - start
        parallel_populations.report(job, fitness)
    wall_seconds = time.perf_counter() - parallel_populations.start_time
    return {"num_workers": 1, "wall_seconds": wall_seconds, "busy_seconds": busy_seconds,
            "utilization": busy_seconds / wall_seconds}


# Driver 2, rank 0 of an MPI run: hands jobs out, never evaluates. Workers send a message when they
# finish and then block until rank 0 answers (no busy waiting anywhere: rank 0 blocks in recv too).
# A finished evaluation is reported first (which may queue a whole new population or trigger the
# global sync), then the next jobs are handed to every idle worker.
def run_coordinator(parallel_populations, communicator, stop_workers_at_end=True):
    from mpi4py import MPI
    status = MPI.Status()
    num_workers = communicator.Get_size() - 1
    jobs_by_worker = {}
    busy_seconds = 0.0
    start_handshake(communicator)
    idle_workers = deque(range(1, num_workers + 1))
    while True:
        while idle_workers and (job := parallel_populations.next_job()) is not None:
            next_worker = idle_workers.popleft()
            jobs_by_worker[next_worker] = job
            communicator.send((job[2], job[3]), dest=next_worker)
        if not jobs_by_worker:
            if parallel_populations.is_done():
                break
            raise RuntimeError("nothing queued or running but the run is not finished")
        fitness, evaluation_seconds = communicator.recv(source=MPI.ANY_SOURCE, status=status)
        worker = status.Get_source()
        busy_seconds += evaluation_seconds
        parallel_populations.report(jobs_by_worker.pop(worker), fitness)
        idle_workers.append(worker)
    if stop_workers_at_end:
        stop_workers(communicator)
    wall_seconds = time.perf_counter() - parallel_populations.start_time
    return {"num_workers": num_workers, "wall_seconds": wall_seconds, "busy_seconds": busy_seconds,
            "utilization": busy_seconds / (num_workers * wall_seconds)}


# After run_coordinator(..., stop_workers_at_end=False) every worker waits for work again: evaluate a
# plain list of (genome, seed) on them (e.g. the held-out test) and return the fitnesses in list order.
def evaluate_on_workers(work_items, communicator):
    from mpi4py import MPI
    status = MPI.Status()
    num_workers = communicator.Get_size() - 1
    fitnesses = [None] * len(work_items)
    item_by_worker = {}
    next_item = 0
    for worker in range(1, num_workers + 1):
        if next_item < len(work_items):
            communicator.send(work_items[next_item], dest=worker)
            item_by_worker[worker] = next_item
            next_item += 1
    while item_by_worker:
        fitness, _ = communicator.recv(source=MPI.ANY_SOURCE, status=status)
        worker = status.Get_source()
        fitnesses[item_by_worker.pop(worker)] = fitness
        if next_item < len(work_items):
            communicator.send(work_items[next_item], dest=worker)
            item_by_worker[worker] = next_item
            next_item += 1
    return fitnesses


def evaluate_serially(work_items, simulation):
    return [simulation.run_sim([compile_genome(genome)], seed=seed)[0] for genome, seed in work_items]


def stop_workers(communicator):
    for worker in range(1, communicator.Get_size()):
        communicator.send(None, dest=worker)


# A rank that dies while starting (this cluster's env sometimes fails an import) would leave the others
# blocked in recv forever. So at startup, and only then, everyone waits with a time limit: rank 0 for a
# "ready" from every worker, each worker for rank 0's "start"; if one is missing the whole run aborts
# (and experiments/run_with_retry.sh starts it again). Polling is fine here: it happens once.
STARTUP_TIMEOUT_SECONDS = 240


def wait_for_message(communicator, source, what):
    from mpi4py import MPI
    deadline = time.perf_counter() + STARTUP_TIMEOUT_SECONDS
    while not communicator.Iprobe(source=source):
        if time.perf_counter() > deadline:
            print(f"rank {communicator.Get_rank()}: no {what} after {STARTUP_TIMEOUT_SECONDS} s, aborting the run",
                  file=sys.stderr, flush=True)
            communicator.Abort(1)
        time.sleep(0.05)
    return communicator.recv(source=source)


def start_handshake(communicator):
    from mpi4py import MPI
    for _ in range(communicator.Get_size() - 1):
        wait_for_message(communicator, MPI.ANY_SOURCE, "'ready' from every worker")
    for worker in range(1, communicator.Get_size()):
        communicator.send("start", dest=worker)


# Driver 2, every other rank: say "ready", wait for "start", then evaluate whatever arrives until None.

def run_worker(simulation, communicator):
    communicator.send("ready", dest=0)
    wait_for_message(communicator, 0, "'start' from rank 0")
    while True:
        work = communicator.recv(source=0)
        if work is None:
            return
        genome, seed = work
        start = time.perf_counter()
        fitness = simulation.run_sim([compile_genome(genome)], seed=seed)[0]
        communicator.send((fitness, time.perf_counter() - start), dest=0)


# =====================================================================
# Stage 8 tests: variable-length XOR, tracker merging, parallel populations (serial and MPI)
# =====================================================================

STAGE_8_DIRECTORY = os.path.join("results", "stage8_parallel")


def make_xor_simulation():
    from simulations.sequence_xor import SequenceXorSimulation
    return SequenceXorSimulation(min_length=5, max_length=100, num_episodes=4, one_length_per_evaluation=True)


# Goal: every evaluation uses ONE random length in 5..100 for all its episodes, the length depends
# on the seed (so per-genome seeds give different costs), and the memory oracle still scores 1.
def test_variable_length_xor():
    from simulations.sequence_xor import RunningCountOracle
    simulation = make_xor_simulation()
    lengths = []
    for seed in range(40):
        fitness = simulation.run_sim([RunningCountOracle(100)], seed=seed)[0]
        assert abs(fitness - 1.0) < 1e-9
        lengths.append(simulation.evaluation_length)
    assert min(lengths) >= 5 and max(lengths) <= 100 and len(set(lengths)) > 20
    simulation.record_trajectories = True
    simulation.run_sim([RunningCountOracle(100)], seed=7)
    assert {len(states) - 1 for states in simulation.trajectories[0]} == {simulation.evaluation_length}
    print(f"  40 seeds -> XOR lengths {min(lengths)}..{max(lengths)} ({len(set(lengths))} different), one length "
          f"per evaluation, oracle fitness 1")


# Goal: after two populations evolve with SEPARATE trackers (so their innovation numbers and node ids
# clash), merge_trackers renumbers them into one tracker such that: every genome stays valid and
# computes exactly the same outputs; the same (source, target) connection has the same innovation in
# both populations; the same split of an original connection gives the same node id in both.
def test_merge_trackers():
    from neat.genome import Genome, GenomeConfig
    from neat.innovation import InnovationTracker
    config = GenomeConfig(num_inputs=2, num_outputs=1, add_node_rate=0.6, add_connection_rate=0.6)
    populations, trackers = [], []
    for population_seed in (1, 2):
        rng = np.random.default_rng(population_seed)
        tracker = InnovationTracker(2, 1)
        genomes = [Genome.create_initial(config, tracker, rng) for _ in range(8)]
        for _ in range(15):
            for genome in genomes:
                genome.mutate(tracker, rng)
        populations.append(genomes)
        trackers.append(tracker)
    shared_numbers = set(trackers[0].connection_innovations.values()) & set(trackers[1].connection_innovations.values())
    clashing = [number for number in shared_numbers
                if {pair for pair, value in trackers[0].connection_innovations.items() if value == number}
                != {pair for pair, value in trackers[1].connection_innovations.items() if value == number}]
    assert clashing, "test needs clashing innovation numbers to be meaningful"

    inputs = np.random.default_rng(0).integers(0, 2, size=(12, 2)).astype(np.float32)
    def outputs(genome):
        model = compile_genome(genome)
        model.reset_state()
        return np.array([model.forward(observation) for observation in inputs])
    outputs_before = [[outputs(genome) for genome in genomes] for genomes in populations]

    merged = merge_trackers(trackers, populations, 2, 1)
    innovation_by_pair, node_ids_by_origin = {}, {}
    for population_index, genomes in enumerate(populations):
        for genome_index, genome in enumerate(genomes):
            assert genome.validate() == []
            assert np.allclose(outputs(genome), outputs_before[population_index][genome_index], atol=1e-6)
            for innovation, connection in genome.connections.items():
                pair = (connection.source_id, connection.target_id)
                assert innovation_by_pair.setdefault(pair, innovation) == innovation
                assert merged.connection_innovations[pair] == innovation
    assert len(set(innovation_by_pair.values())) == len(innovation_by_pair), "two connections share an innovation"
    # Splitting an original input -> output connection: same merged node id in both populations.
    original_splits = [merged.split_node_ids[innovation] for pair, innovation in merged.connection_innovations.items()
                       if pair[0] < 2 and pair[1] == 2 and innovation in merged.split_node_ids]
    hidden_in_both = set.intersection(*[{node_id for genome in genomes for node_id in genome.hidden_node_ids()}
                                        for genomes in populations])
    assert original_splits and set(original_splits) & hidden_in_both
    print(f"  {len(clashing)} innovation numbers meant different genes in the two trackers; after merging: all "
          f"genomes valid with identical outputs, one innovation per connection ({len(innovation_by_pair)}), "
          f"{len(hidden_in_both)} hidden node ids shared by both populations")


# Goal: P=3 populations x 12 genomes, sync every 2 generations, 7 generations, serially: every
# population records each generation once, in order; syncs happen after generations 1, 3, 5; sizes
# stay constant; all genomes valid; genomes of different populations share innovation numbers after a sync.
def test_parallel_populations_serial():
    from neat.genome import GenomeConfig
    simulation = make_xor_simulation()
    parallel_populations = ParallelPopulations(simulation, GenomeConfig(num_inputs=2, num_outputs=1),
                                               NeatConfig(population_size=12),
                                               ParallelConfig(num_populations=3, sync_every=2, max_generations=7))
    timing = run_serially(parallel_populations, simulation)
    assert parallel_populations.num_syncs == 3 and parallel_populations.is_done()
    for population_index in range(3):
        rows = [row for row in parallel_populations.history if row["population"] == population_index]
        assert [row["generation"] for row in rows] == list(range(7))
        assert [row["num_syncs_before"] for row in rows] == [0, 0, 1, 1, 2, 2, 3]
    for neat in parallel_populations.populations:
        assert len(neat.population) == 12 and all(genome.validate() == [] for genome in neat.population)
    # Generation 6 (the last) is the one right after the last sync, and the populations stop without
    # reproducing, so all genomes still use the merged numbering: one innovation per connection.
    pairs = {}
    for neat in parallel_populations.populations:
        for genome in neat.population:
            for innovation, connection in genome.connections.items():
                pairs.setdefault((connection.source_id, connection.target_id), set()).add(innovation)
    assert all(len(innovations) == 1 for innovations in pairs.values())
    print(f"  3 populations x 12 genomes, 7 generations, sync every 2: 3 syncs at the right generations, "
          f"{len(parallel_populations.history)} generation records, {timing['wall_seconds']:.1f} s serial")


# Run the same small train_parallel command serially and with 3 MPI workers; return both
# histories (without the timing column) and both summaries.
def run_serial_and_mpi(name, arguments):
    import csv
    import subprocess
    python = sys.executable
    common = ["-m", "experiments.train_parallel"] + arguments + ["--description", "stage 8 test: " + name]
    directories = [os.path.join(STAGE_8_DIRECTORY, name + "_serial"), os.path.join(STAGE_8_DIRECTORY, name + "_mpi")]
    subprocess.run([python] + common + ["--output", directories[0]], check=True, capture_output=True)
    subprocess.run([os.path.join(os.path.dirname(python), "mpiexec"), "-n", "4", python] + common
                   + ["--mpi", "--output", directories[1]], check=True, capture_output=True)
    histories, summaries = [], []
    for directory in directories:
        with open(os.path.join(directory, "history.csv")) as history_file:
            histories.append([{key: value for key, value in row.items() if key != "finished_seconds"}
                              for row in csv.DictReader(history_file)])
        with open(os.path.join(directory, "summary.json")) as summary_file:
            summaries.append(json.load(summary_file))
    return histories, summaries


# Goal: the same run with 3 MPI workers (completion order now depends on timing) gives exactly the
# same history and held-out scores as the serial run, and the timing summary is written.
def test_mpi_matches_serial():
    histories, summaries = run_serial_and_mpi("xor", [
        "--config", "experiments/configs/sequence_xor_parallel.json", "--populations", "3", "--sync-every", "2",
        "--generations", "5", "--population", "10", "--heldout-episodes", "3"])
    assert histories[0] == histories[1], "MPI run differs from the serial run"
    serial, mpi = summaries
    assert mpi["num_workers"] == 3 and mpi["num_syncs"] == 2 and 0 < mpi["utilization"] <= 1
    assert serial["heldout_best"] == mpi["heldout_best"] and serial["heldout_mean"] == mpi["heldout_mean"]
    print(f"  serial == 3-worker MPI history ({len(histories[0])} generation records, 2 syncs) and held-out "
          f"scores; MPI utilization {mpi['utilization']:.0%} on the 1-CPU test node (meaningless here)")


# Goal: pole balancing and the maze also run under the parallel-population scheduler (tiny runs, they
# only have to work): a sync happens, MPI == serial, and the held-out test runs.
def test_other_simulations():
    for name, simulation, config in [("pole", "pole_balancing", "experiments/configs/stage8_check_pole.json"),
                                     ("maze", "maze", "experiments/configs/stage8_check_maze.json")]:
        histories, summaries = run_serial_and_mpi(name, [
            "--simulation", simulation, "--config", config, "--populations", "2", "--sync-every", "2",
            "--generations", "4", "--population", "8", "--heldout-episodes", "2"])
        assert histories[0] == histories[1], f"{name}: MPI run differs from the serial run"
        assert summaries[1]["num_syncs"] == 1 and summaries[0]["heldout_best"] == summaries[1]["heldout_best"]
        print(f"  {simulation}: 2 populations x 8, 4 generations, 1 sync, MPI == serial, best fitness "
              f"{summaries[1]['best_fitness']:.2f}, held-out best {summaries[1]['heldout_best']:.2f}")


def stage_8():
    print("Stage 8: parallel populations with a shared job queue")
    test_variable_length_xor()
    test_merge_trackers()
    test_parallel_populations_serial()
    test_mpi_matches_serial()


def stage_8b():
    print("Stage 8b: pole balancing and maze under the parallel-population scheduler")
    test_other_simulations()


STAGES = {"8": stage_8, "8b": stage_8b}


# usage: python -m neat.parallel_populations [stage ...]
def main():
    for stage_name in sys.argv[1:] or list(STAGES):
        STAGES[stage_name]()
    print("All tests passed.")


if __name__ == "__main__":
    main()
