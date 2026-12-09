import os
import sys

import numpy as np
from gymnasium.envs.classic_control.cartpole import CartPoleEnv

from simulations.simulation import Simulation
from models.random_policy import RandomPolicy
from models.compiler import compile_genome
from neat.genome import Genome, GenomeConfig
from neat.innovation import InnovationTracker
from neat.neat import NEAT, NeatConfig
from visualizations.topology import plot_genome
from visualizations.training_curve import save_training_curves

RESULTS_DIRECTORY = "results"

# 120 physics steps per second (gym's default is 50, tau = 0.02).
TIME_STEP_SECONDS = 1.0 / 120.0

# Raw observations have very different sizes (pole angle fails at 0.21 rad, cart at 2.4 m), so each
# is divided by a typical magnitude to put network inputs roughly in [-1, 1] like the initial weights.
FULL_OBSERVATION_SCALES = np.array([2.4, 2.0, 0.2094, 2.0], dtype=np.float32)
# Partial observation keeps only cart position and pole angle (indices 0 and 2): the network has to
# infer the velocities from how these change over time, i.e. it needs memory.
PARTIAL_OBSERVATION_INDICES = [0, 2]
# Each of the 4 start-state values is drawn uniformly from [-bound, bound]. gym uses 0.05; slightly
# larger so the start is less trivially upright (the pole still starts well inside the 0.21 rad limit).
DEFAULT_INITIAL_STATE_BOUND = 0.1
# gym's push strength in Newtons. Its pole "length" (0.5 m) is HALF the pole, so the full pole is 1 m.
FORCE_MAGNITUDE = 10.0
POLE_LENGTH = 1.0
TRACK_HALF_WIDTH = 2.4
POLE_ANGLE_LIMIT = 12 * 2 * np.pi / 360

# Columns of the recorded trajectory table (one row per agent, episode and timestep). Each row is the
# state at that timestep plus the push the agent CHOSE in that state (0 on an episode's final row,
# where it made no further decision). Angle is in radians, positive = pole leaning right; the tip is
# measured from the pivot on the cart (pole_tip_y = height above the pivot).
TRAJECTORY_COLUMNS = ["generation", "agent", "episode", "timestep", "time_seconds", "cart_x", "cart_velocity",
                      "pole_angle", "pole_angular_velocity", "pole_tip_x", "pole_tip_y", "push_force"]


class PoleBalancingSimulation(Simulation):
    # gym's CartPole physics with a 120 Hz time step and one sigmoid output. action_mode "discrete" (gym):
    # output > 0.5 pushes right with the full 10 N, else left. "continuous": push = 10 N * (2 * output - 1),
    # so the network also chooses how hard to push (0.5 = no push).
    # Reward is 1 per step balanced, so fitness = mean number of steps survived (max_steps = never fell).
    num_outputs = 1

    def __init__(self, num_episodes=5, max_steps=1200, observation_mode="full", action_mode="discrete",
                 initial_state_bound=DEFAULT_INITIAL_STATE_BOUND, record_trajectories=False):
        super().__init__(num_episodes=num_episodes, max_steps=max_steps, record_trajectories=record_trajectories)
        if observation_mode not in ("full", "partial"):
            raise ValueError(f"observation_mode must be 'full' or 'partial', got {observation_mode!r}")
        if action_mode not in ("discrete", "continuous"):
            raise ValueError(f"action_mode must be 'discrete' or 'continuous', got {action_mode!r}")
        self.observation_mode = observation_mode
        self.action_mode = action_mode
        self.initial_state_bound = initial_state_bound
        # Instance attribute because the input count depends on the observation mode.
        self.num_inputs = 4 if observation_mode == "full" else 2
        # Use the env class directly (no gym.make wrappers): our own max_steps replaces gym's 500-step limit.
        self.environment = CartPoleEnv()
        self.environment.tau = TIME_STEP_SECONDS
        self.last_push_force = 0.0

    def make_observation(self, raw_state):
        scaled_state = np.asarray(raw_state, dtype=np.float32) / FULL_OBSERVATION_SCALES
        if self.observation_mode == "partial":
            return scaled_state[PARTIAL_OBSERVATION_INDICES]
        return scaled_state

    # The episode's start state is drawn from rng so every model given the same run_sim seed sees the same episodes.
    def reset(self, rng):
        raw_state, _ = self.environment.reset(seed=int(rng.integers(2 ** 31)), options={
            "low": -self.initial_state_bound, "high": self.initial_state_bound})
        self.last_push_force = 0.0
        return self.make_observation(raw_state)

    def step(self, model_output):
        output = float(model_output[0])
        if self.action_mode == "discrete":
            self.last_push_force = FORCE_MAGNITUDE if output > 0.5 else -FORCE_MAGNITUDE
        else:
            self.last_push_force = FORCE_MAGNITUDE * (2.0 * output - 1.0)
        # gym only takes action 0/1 and pushes with +-force_mag, so set force_mag to the chosen strength.
        self.environment.force_mag = abs(self.last_push_force)
        raw_state, _, terminated, _, _ = self.environment.step(1 if self.last_push_force > 0 else 0)
        return self.make_observation(raw_state), 1.0, terminated

    # Full physical state (unscaled) + the push that led to it, recorded in both observation modes.
    def get_state(self):
        return np.append(np.asarray(self.environment.state, dtype=np.float32), self.last_push_force)

    # Turn self.trajectories (filled by run_sim when record_trajectories is True) into one table with
    # TRAJECTORY_COLUMNS: every agent, every episode, every timestep. get_state stores the push that LED to
    # a state, so the push column is shifted back one row to give the push chosen AT each state.
    def trajectory_table(self, generation=0):
        table_parts = []
        for agent_index, episode_trajectories in enumerate(self.trajectories):
            for episode_index, states in enumerate(episode_trajectories):
                num_rows = len(states)
                timesteps = np.arange(num_rows)
                cart_x, pole_angle = states[:, 0], states[:, 2]
                push_chosen = np.append(states[1:, 4], 0.0)
                table_parts.append(np.column_stack([
                    np.full(num_rows, generation), np.full(num_rows, agent_index), np.full(num_rows, episode_index),
                    timesteps, timesteps * TIME_STEP_SECONDS, cart_x, states[:, 1], pole_angle, states[:, 3],
                    cart_x + POLE_LENGTH * np.sin(pole_angle), POLE_LENGTH * np.cos(pole_angle), push_chosen]))
        return np.concatenate(table_parts).astype(np.float32)

    # Save one generation's recorded trajectories (all agents) to a compressed .npz together with what a
    # replay needs: fitness per agent, which agent was best, and the geometry / timing constants.
    # Every agent in a generation ran the SAME episodes (same seed), so episode k can be shown side by side.
    def save_trajectories(self, path, generation, fitnesses):
        np.savez_compressed(
            path, table=self.trajectory_table(generation), columns=np.array(TRAJECTORY_COLUMNS),
            generation=generation, fitnesses=np.asarray(fitnesses, dtype=np.float32),
            best_agent=int(np.argmax(fitnesses)), num_episodes=self.num_episodes, max_steps=self.max_steps,
            time_step_seconds=TIME_STEP_SECONDS, pole_length=POLE_LENGTH, track_half_width=TRACK_HALF_WIDTH,
            pole_angle_limit=POLE_ANGLE_LIMIT, force_magnitude=FORCE_MAGNITUDE,
            observation_mode=self.observation_mode, action_mode=self.action_mode)


# Load a file written by save_trajectories: returns (table as {column name: array}, everything else as a dict).
def load_trajectories(path):
    with np.load(path) as saved:
        columns = [str(name) for name in saved["columns"]]
        table = {name: saved["table"][:, index] for index, name in enumerate(columns)}
        metadata = {key: saved[key].item() for key in saved.files if key not in ("table", "columns")
                    and saved[key].ndim == 0}
        metadata["fitnesses"] = saved["fitnesses"]
    return table, metadata


# ---- hand-written test models for checking the simulation (they read full, scaled observations) ----

# Linear rule on the raw state: push toward the side the pole is falling, plus small cart position /
# velocity terms that keep the cart from drifting off the track (angle-only rule averaged ~1018 of 1200
# steps with the +-0.1 start states; these gains reach 1200 on 50 test episodes).
class BalancingController:
    gains = np.array([0.1, 0.2, 1.0, 0.5])

    def reset_state(self):
        pass

    def forward(self, observation):
        raw_state = observation * FULL_OBSERVATION_SCALES
        return np.array([1.0 if raw_state @ self.gains > 0 else 0.0])


# Always pushes right: the pole falls over quickly. A lower bound that is not random.
class AlwaysRightController:
    def reset_state(self):
        pass

    def forward(self, observation):
        return np.array([1.0])


# =====================================================================
# Stage 5 tests: pole balancing simulation + NEAT on it
# =====================================================================

# Goal: the simulation is set up as intended (120 Hz, input sizes per mode, start-state bound, fitness
# within [0, max_steps]) and the same seed gives exactly the same episodes.
def test_simulation_basics():
    full_simulation = PoleBalancingSimulation(num_episodes=4, max_steps=600)
    partial_simulation = PoleBalancingSimulation(num_episodes=4, max_steps=600, observation_mode="partial")
    assert full_simulation.environment.tau == TIME_STEP_SECONDS
    assert full_simulation.num_inputs == 4 and partial_simulation.num_inputs == 2

    rng = np.random.default_rng(0)
    full_observation = full_simulation.reset(rng)
    partial_observation = partial_simulation.reset(np.random.default_rng(0))
    assert full_observation.shape == (4,) and partial_observation.shape == (2,)
    assert np.allclose(partial_observation, full_observation[PARTIAL_OBSERVATION_INDICES])
    assert full_simulation.get_state().shape == (5,)
    start_states = np.array([full_simulation.reset(rng) for _ in range(200)]) * FULL_OBSERVATION_SCALES
    assert np.abs(start_states).max() <= DEFAULT_INITIAL_STATE_BOUND + 1e-6
    assert np.abs(start_states).max() > 0.05

    first_fitnesses = full_simulation.run_sim([BalancingController(), AlwaysRightController()], seed=3)
    second_fitnesses = full_simulation.run_sim([BalancingController(), AlwaysRightController()], seed=3)
    assert first_fitnesses == second_fitnesses
    assert all(0 <= fitness <= 600 for fitness in first_fitnesses)
    print(f"  tau = {TIME_STEP_SECONDS:.6f} s (120 Hz), inputs full 4 / partial 2, start state in "
          f"+-{DEFAULT_INITIAL_STATE_BOUND}, same seed -> same fitness")


# Goal: fitness ranks behaviour sensibly: a real balancing rule survives (almost) the whole
# episode, pushing one way or randomly fails fast.
def test_reference_controllers():
    max_steps = 1200
    simulation = PoleBalancingSimulation(num_episodes=10, max_steps=max_steps)
    balancing_fitness, always_right_fitness, random_fitness = simulation.run_sim(
        [BalancingController(), AlwaysRightController(), RandomPolicy(1, seed=0)], seed=0)
    for name, fitness in [("balancing rule", balancing_fitness), ("always right", always_right_fitness),
                          ("random policy", random_fitness)]:
        print(f"  {name:15s} fitness = {fitness:7.1f} of {max_steps} steps ({fitness * TIME_STEP_SECONDS:.2f} s)")
    assert balancing_fitness > 0.9 * max_steps
    assert balancing_fitness > random_fitness and balancing_fitness > always_right_fitness


# Goal: genomes sized from the simulation compile and run in both observation modes.
def test_genomes_run_in_simulation():
    for observation_mode in ("full", "partial"):
        simulation = PoleBalancingSimulation(num_episodes=3, max_steps=300, observation_mode=observation_mode)
        config = GenomeConfig(num_inputs=simulation.num_inputs, num_outputs=simulation.num_outputs)
        tracker = InnovationTracker(config.num_inputs, config.num_outputs)
        rng = np.random.default_rng(0)
        genomes = [Genome.create_initial(config, tracker, rng) for _ in range(5)]
        for genome in genomes:
            for _ in range(10):
                genome.mutate(tracker, rng)
        fitnesses = simulation.run_sim([compile_genome(genome) for genome in genomes], seed=0)
        assert all(0 <= fitness <= 300 for fitness in fitnesses)
        print(f"  {observation_mode:7s} observation: 5 mutated genomes run, fitness (steps) = "
              + ", ".join(f"{fitness:.1f}" for fitness in fitnesses))


# Goal: the whole NEAT loop runs on pole balancing and writes its outputs. Deliberately tiny (it only
# checks that everything is wired up, not that training converges; full runs go through experiments/train.py).
def test_short_neat_run():
    output_directory = os.path.join(RESULTS_DIRECTORY, "stage5_pole_balancing")
    num_generations = 5
    simulation = PoleBalancingSimulation(num_episodes=3, max_steps=240)
    neat = NEAT(simulation, GenomeConfig(num_inputs=simulation.num_inputs, num_outputs=simulation.num_outputs),
                NeatConfig(population_size=20), output_directory=output_directory)
    print(f"  evolving 20 genomes for {num_generations} generations (3 episodes x up to 240 steps)...")
    best_genome = neat.evolve(seed=0, max_generations=num_generations)

    assert len(neat.history) == num_generations
    assert best_genome.validate() == []
    assert all(row["min_fitness"] <= row["mean_fitness"] <= row["best_fitness"] <= 240 for row in neat.history)
    plot_genome(best_genome, path=os.path.join(output_directory, "best_topology.png"), show_weights=True)
    save_training_curves(neat.history, output_directory, reference_lines={"max steps": 240},
                         title="pole_balancing (smoke test): 20 genomes")
    print(f"  best fitness (steps): generation 0 {neat.history[0]['best_fitness']:.1f} -> "
          f"best ever {neat.history[-1]['best_fitness_ever']:.1f}")
    print(f"  history.csv, best_genome.json, best_topology.png, training_curve*.png saved in {output_directory}")


# =====================================================================
# Stage 6 tests: trajectory recording (data for replay animations) + early stopping
# =====================================================================

# Fixed-output model: lets the tests check exactly which push gets recorded.
class ConstantOutputController:
    def __init__(self, output):
        self.output = output

    def reset_state(self):
        pass

    def forward(self, observation):
        return np.array([self.output])


# Goal: the recorded table is complete and correct: one row per timestep (start state included), the
# tip is exactly one pole length from the pivot, the push in each row is what the agent chose in that
# row's state, and recording does not change fitness.
def test_trajectory_recording():
    simulation = PoleBalancingSimulation(num_episodes=2, max_steps=300, record_trajectories=True)
    models = [BalancingController(), AlwaysRightController()]
    fitnesses = simulation.run_sim(models, seed=4)
    assert fitnesses == PoleBalancingSimulation(num_episodes=2, max_steps=300).run_sim(models, seed=4)

    table = dict(zip(TRAJECTORY_COLUMNS, simulation.trajectory_table(generation=7).T))
    assert len(TRAJECTORY_COLUMNS) == len(table) and np.all(table["generation"] == 7)
    for agent_index, fitness in enumerate(fitnesses):
        agent_rows = table["agent"] == agent_index
        # fitness = mean steps over 2 episodes, each episode has steps + 1 rows (start state included)
        assert agent_rows.sum() == 2 * fitness + 2
    assert np.allclose(table["time_seconds"], table["timestep"] * TIME_STEP_SECONDS)
    pole_offset_squared = (table["pole_tip_x"] - table["cart_x"]) ** 2 + table["pole_tip_y"] ** 2
    assert np.allclose(pole_offset_squared, POLE_LENGTH ** 2, atol=1e-5)

    # Balancing rule: in every non-final row the recorded push must match the rule applied to that row's state.
    is_last_row = np.append(table["timestep"][1:] == 0, True)
    rule_rows = (table["agent"] == 0) & ~is_last_row
    raw_states = np.column_stack([table["cart_x"], table["cart_velocity"], table["pole_angle"],
                                  table["pole_angular_velocity"]])[rule_rows]
    expected_push = np.where(raw_states @ BalancingController.gains > 0, FORCE_MAGNITUDE, -FORCE_MAGNITUDE)
    assert np.allclose(table["push_force"][rule_rows], expected_push)
    assert np.all(table["push_force"][(table["agent"] == 1) & ~is_last_row] == FORCE_MAGNITUDE)
    assert np.all(table["push_force"][is_last_row] == 0)
    print(f"  recorded {len(table['agent'])} rows x {len(table)} columns for 2 agents x 2 episodes; rows, tip "
          f"position, chosen push and fitness all consistent")


# Goal: in continuous mode the push strength follows the output (0.75 -> +5 N, 0.5 -> no push), discrete
# mode always pushes with the full 10 N.
def test_continuous_actions():
    for action_mode, output, expected_push in [("continuous", 0.75, 5.0), ("continuous", 0.5, 0.0),
                                               ("continuous", 0.0, -10.0), ("discrete", 0.75, 10.0)]:
        simulation = PoleBalancingSimulation(num_episodes=1, max_steps=5, action_mode=action_mode,
                                             record_trajectories=True)
        simulation.run_sim([ConstantOutputController(output)], seed=0)
        push_column = simulation.trajectory_table()[:, TRAJECTORY_COLUMNS.index("push_force")]
        assert np.allclose(push_column[:-1], expected_push)
    print("  continuous mode: output 0.75 -> +5 N, 0.5 -> 0 N, 0 -> -10 N; discrete 0.75 -> +10 N")


# Goal: a saved generation file loads back with the same table, fitnesses, best agent and constants.
def test_save_and_load_trajectories():
    output_directory = os.path.join(RESULTS_DIRECTORY, "stage6_trajectories")
    os.makedirs(output_directory, exist_ok=True)
    path = os.path.join(output_directory, "test_generation.npz")
    simulation = PoleBalancingSimulation(num_episodes=2, max_steps=200, record_trajectories=True)
    fitnesses = simulation.run_sim([AlwaysRightController(), BalancingController(), RandomPolicy(1)], seed=1)
    simulation.save_trajectories(path, generation=3, fitnesses=fitnesses)

    table, metadata = load_trajectories(path)
    assert list(table) == TRAJECTORY_COLUMNS
    assert np.allclose(np.column_stack(list(table.values())), simulation.trajectory_table(3))
    assert np.allclose(metadata["fitnesses"], fitnesses) and metadata["best_agent"] == 1
    assert metadata["pole_length"] == POLE_LENGTH and metadata["observation_mode"] == "full"
    print(f"  save/load round trip ok ({path}, {os.path.getsize(path) / 1024:.0f} KB for 3 agents x 2 episodes)")


# Goal: early stopping ends training once the generation's best hits the target in N generations in a row.
def test_early_stopping():
    simulation = PoleBalancingSimulation(num_episodes=2, max_steps=120)
    neat = NEAT(simulation, GenomeConfig(num_inputs=simulation.num_inputs, num_outputs=simulation.num_outputs),
                NeatConfig(population_size=20), verbose=False)
    neat.evolve(seed=0, max_generations=40, target_fitness=120, target_generations=3)
    best_per_generation = [row["best_fitness"] for row in neat.history]
    assert len(best_per_generation) < 40
    assert all(fitness >= 120 for fitness in best_per_generation[-3:])
    assert len(best_per_generation) == 3 or best_per_generation[-4] < 120
    print(f"  stopped after {len(best_per_generation)} of 40 generations (best was perfect 3 generations in a row)")


# Goal: the training script's recording callback writes one trajectory file + best genome per generation
# and the files describe the whole population (a tiny version of the real recording run).
def test_recording_during_training():
    from experiments.train import make_trajectory_saver
    output_directory = os.path.join(RESULTS_DIRECTORY, "stage6_trajectories", "tiny_run")
    simulation = PoleBalancingSimulation(num_episodes=2, max_steps=240, observation_mode="partial",
                                         record_trajectories=True)
    neat = NEAT(simulation, GenomeConfig(num_inputs=simulation.num_inputs, num_outputs=simulation.num_outputs),
                NeatConfig(population_size=10), output_directory=output_directory, verbose=False,
                generation_callback=make_trajectory_saver(output_directory))
    neat.evolve(seed=0, max_generations=3)
    for generation in range(3):
        file_stem = os.path.join(output_directory, "trajectories", f"generation_{generation:03d}")
        table, metadata = load_trajectories(file_stem + ".npz")
        assert len(np.unique(table["agent"])) == 10 and len(metadata["fitnesses"]) == 10
        assert np.allclose(metadata["fitnesses"].max(), neat.history[generation]["best_fitness"])
        best_genome = Genome.load(file_stem + "_best_genome.json")
        assert best_genome.validate() == [] and best_genome.config.num_inputs == 2
    print(f"  3 generations x 10 genomes: trajectory .npz + best genome .json per generation in "
          f"{output_directory}/trajectories")


# =====================================================================
# Stage 6b tests: replay videos from recorded trajectories
# =====================================================================

# Goal: both video types render to MP4 from a recorded run, with one frame per shown timestep (every
# frame_step-th row, the final row, then the hold frames). Small and low resolution to stay fast.
def test_replay_videos():
    from visualizations.replay import frame_row_indices, episode_rows
    from visualizations.pole_replay import PoleReplay, compute_frame_step
    run_directory = os.path.join(RESULTS_DIRECTORY, "stage6_trajectories", "tiny_run")
    if not os.path.exists(os.path.join(run_directory, "trajectories", "generation_000.npz")):
        test_recording_during_training()
    video_directory = os.path.join(run_directory, "videos")
    os.makedirs(video_directory, exist_ok=True)
    fps = 30
    frame_step = compute_frame_step(TIME_STEP_SECONDS, fps, speed=1.0)
    assert frame_step == 4

    table, metadata = load_trajectories(os.path.join(run_directory, "trajectories", "generation_000.npz"))
    best_rows = episode_rows(table, metadata["best_agent"], 0)
    expected_frames = len(frame_row_indices(len(best_rows["timestep"]), frame_step, int(0.75 * fps)))
    best_path = os.path.join(video_directory, "test_best_of_generations.mp4")
    replay = PoleReplay(run_directory, fps=fps, dpi=40)
    assert replay.render_best_of_generations(best_path, generations=[0]) == expected_frames

    longest_episode = max(len(episode_rows(table, agent, 0)["timestep"]) for agent in range(len(metadata["fitnesses"])))
    expected_frames = len(frame_row_indices(longest_episode, frame_step, int(1.0 * fps)))
    generation_path = os.path.join(video_directory, "test_generation_000.mp4")
    assert replay.render_whole_generation(0, generation_path) == expected_frames
    assert os.path.getsize(best_path) > 0 and os.path.getsize(generation_path) > 0
    print(f"  best-of-generations and whole-generation MP4s rendered with the expected frame counts "
          f"({video_directory})")


def stage_5():
    print("Stage 5: pole balancing")
    test_simulation_basics()
    test_reference_controllers()
    test_genomes_run_in_simulation()
    test_short_neat_run()


def stage_6():
    print("Stage 6: trajectory recording + early stopping")
    test_trajectory_recording()
    test_continuous_actions()
    test_save_and_load_trajectories()
    test_early_stopping()
    test_recording_during_training()


def stage_6b():
    print("Stage 6b: replay videos")
    test_replay_videos()


STAGES = {"5": stage_5, "6": stage_6, "6b": stage_6b}


# usage: python -m simulations.pole_balancing [stage ...]   (no arguments runs every stage)
def main():
    for stage_name in sys.argv[1:] or list(STAGES):
        STAGES[stage_name]()
    print("All tests passed.")


if __name__ == "__main__":
    main()
