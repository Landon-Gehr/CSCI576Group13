import csv
import json
import os
import subprocess
import sys
from collections import deque

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle, Polygon, Rectangle, Wedge

from simulations.simulation import Simulation
from models.random_policy import RandomPolicy
from models.compiler import compile_genome
from neat.genome import Genome, GenomeConfig
from neat.innovation import InnovationTracker
from neat.neat import NEAT, NeatConfig
from visualizations.topology import plot_genome
from visualizations.training_curve import save_training_curves

RESULTS_DIRECTORY = "results"

# Move directions, in the order of the network's 4 outputs and of the sensor inputs: (row step, column step).
DIRECTION_NAMES = ["right", "left", "up", "down"]
DIRECTION_STEPS = [(0, 1), (0, -1), (-1, 0), (1, 0)]

# Columns of the recorded trajectory table (one row per agent, episode and timestep). Each row is the
# agent's tile at that timestep plus the move it CHOSE there (-1 on the episode's final row), how
# many illegal (wall) attempts were ranked above that move, and whether that move was a penalized reversal.
TRAJECTORY_COLUMNS = ["generation", "agent", "episode", "timestep", "row", "column", "move", "illegal_attempts",
                      "reversed"]


# Random "perfect" maze (exactly one path between any two cells) with a recursive backtracker.
# Cells sit at odd (row, column) tiles of a (2 * cells + 1)^2 tile grid; True = wall tile.
# loop_fraction > 0 then knocks out that fraction of the remaining walls between two neighboring
# cells, adding extra connecting paths (loops), so the maze is less linear.
def generate_maze(cells_per_side, rng, loop_fraction=0.0):
    grid_size = 2 * cells_per_side + 1
    walls = np.ones((grid_size, grid_size), dtype=bool)
    visited = np.zeros((cells_per_side, cells_per_side), dtype=bool)
    stack = [(int(rng.integers(cells_per_side)), int(rng.integers(cells_per_side)))]
    visited[stack[0]] = True
    walls[2 * stack[0][0] + 1, 2 * stack[0][1] + 1] = False
    while stack:
        cell_row, cell_column = stack[-1]
        unvisited_neighbors = [(cell_row + row_step, cell_column + column_step)
                               for row_step, column_step in DIRECTION_STEPS
                               if 0 <= cell_row + row_step < cells_per_side
                               and 0 <= cell_column + column_step < cells_per_side
                               and not visited[cell_row + row_step, cell_column + column_step]]
        if not unvisited_neighbors:
            stack.pop()
            continue
        next_row, next_column = unvisited_neighbors[rng.integers(len(unvisited_neighbors))]
        # Open the next cell and the wall tile between the two cells.
        walls[2 * next_row + 1, 2 * next_column + 1] = False
        walls[cell_row + next_row + 1, cell_column + next_column + 1] = False
        visited[next_row, next_column] = True
        stack.append((next_row, next_column))
    if loop_fraction > 0:
        # Wall tiles between two cells: one coordinate odd, the other even, inside the border.
        inner_walls = [(row, column) for row in range(1, grid_size - 1) for column in range(1, grid_size - 1)
                       if walls[row, column] and row % 2 != column % 2]
        num_openings = int(round(loop_fraction * len(inner_walls)))
        for index in rng.choice(len(inner_walls), size=num_openings, replace=False):
            walls[inner_walls[index]] = False
    return walls


# Shortest number of moves from every open tile to target (-1 for walls); used for the end-of-episode
# distance penalty and by the oracle test controller.
def bfs_distances(walls, target):
    distances = np.full(walls.shape, -1, dtype=int)
    distances[target] = 0
    queue = deque([target])
    while queue:
        row, column = queue.popleft()
        for row_step, column_step in DIRECTION_STEPS:
            next_tile = (row + row_step, column + column_step)
            if not walls[next_tile] and distances[next_tile] < 0:
                distances[next_tile] = distances[row, column] + 1
                queue.append(next_tile)
    return distances


class MazeSimulation(Simulation):
    # The agent walks a random 2D maze from a start tile to the exit tile, one tile per step.
    # Inputs (12, or 8 with count_turns=False), each group in the order right, left, up, down:
    #   4 wall distances: open tiles before the next wall (scaled by the longest possible corridor),
    #   4 turn counts: side openings along that straight corridor (e.g. looking left: how many of
    #     its tiles have up or down open; same scaling), only with count_turns,
    #   4 previous-move flags: one-hot of the move just taken (all 0 at the start), only with
    #     previous_move_input (lets even a memoryless net learn "do not undo the last move"),
    #   4 exit flags: 1 if the exit is visible along that straight corridor, else 0 (always last).
    # Outputs (4): one score per direction. The highest-scoring LEGAL direction is taken; every
    # higher-scoring direction that runs into a wall counts as an illegal move attempt.
    # Reward: -1 per step, -illegal_move_penalty per illegal attempt, -reverse_move_penalty for undoing
    # the previous move when another legal move existed (dead ends are free), +exit_bonus when the exit
    # is reached (ends the episode); at max_steps the BFS distance to the exit is subtracted: the
    # CLOSEST the agent ever got (timeout_distance "closest", a gradual reward for progress) or where
    # it stands at the end ("final", the session 6/7 runs).
    num_inputs = 12
    num_outputs = 4

    # maze_seed: None = a new random maze (and start / exit) every episode; an integer = the SAME maze,
    # start and exit in every episode (a fixed maze to learn first, before random mazes).
    # start_far_from_exit: start on the open tile farthest (BFS) from the exit instead of a random cell,
    # so an agent that does not make progress scores badly.
    def __init__(self, num_episodes=5, maze_cells=8, max_steps=None, illegal_move_penalty=0.5,
                 exit_bonus=10.0, maze_seed=None, reverse_move_penalty=0.5, timeout_distance="closest",
                 start_far_from_exit=True, distance_weight=1.0, count_turns=True, loop_fraction=0.0,
                 previous_move_input=False, revisit_penalty=0.0, record_trajectories=False):
        # Default step cap 4 x cells^2: enough for the right-hand rule to finish (it visits each
        # passage at most twice) while still stopping endless cycles.
        super().__init__(num_episodes=num_episodes, max_steps=max_steps or 4 * maze_cells ** 2,
                         record_trajectories=record_trajectories)
        self.fixed_max_steps = max_steps
        self.maze_cells = maze_cells
        self.grid_size = 2 * maze_cells + 1
        self.illegal_move_penalty = illegal_move_penalty
        self.exit_bonus = exit_bonus
        self.maze_seed = maze_seed
        self.reverse_move_penalty = reverse_move_penalty
        self.timeout_distance = timeout_distance
        self.start_far_from_exit = start_far_from_exit
        # The timeout distance penalty is distance_weight x the distance, so each tile of progress can
        # be made worth more than the step / illegal / reversal penalties paid while exploring.
        self.distance_weight = distance_weight
        self.count_turns = count_turns
        self.loop_fraction = loop_fraction
        self.previous_move_input = previous_move_input
        # Extra cost for stepping onto a tile already visited this episode (ping-pong revisits every
        # other step; avoiding it needs memory of where the agent has been).
        self.revisit_penalty = revisit_penalty
        self.num_inputs = (12 if count_turns else 8) + (4 if previous_move_input else 0)
        self.recorded_mazes = []

    # New random maze, random start and exit cells (all from rng, so every genome given the same
    # run_sim seed sees the same mazes).
    def reset(self, rng):
        if self.maze_seed is not None:
            # Fixed maze: build it from its own seed so it never changes (run_sim's rng is not used).
            rng = np.random.default_rng(self.maze_seed)
        self.walls = generate_maze(self.maze_cells, rng, self.loop_fraction)
        start_cell, exit_cell = rng.choice(self.maze_cells ** 2, size=2, replace=False)
        self.start = (2 * (start_cell // self.maze_cells) + 1, 2 * (start_cell % self.maze_cells) + 1)
        self.exit = (2 * (exit_cell // self.maze_cells) + 1, 2 * (exit_cell % self.maze_cells) + 1)
        self.distance_to_exit = bfs_distances(self.walls, self.exit)
        if self.start_far_from_exit:
            farthest_tile = np.unravel_index(np.argmax(self.distance_to_exit), self.walls.shape)
            self.start = (int(farthest_tile[0]), int(farthest_tile[1]))
        self.position = self.start
        self.visited_tiles = {self.start}
        self.total_revisits = 0
        self.closest_distance = self.distance_to_exit[self.start]
        self.steps_taken = 0
        self.last_move = -1
        self.last_illegal_attempts = 0
        self.last_reversed = 0
        self.total_illegal_attempts = 0
        self.total_reversals = 0
        if self.record_trajectories:
            self.recorded_mazes.append((self.walls, self.start, self.exit))
        return self.observe()

    # Curriculum: grow (or shrink) the maze between generations. The step cap follows the size unless
    # max_steps was given explicitly. synced_attributes are what MPI workers copy from rank 0 each
    # generation, so a size change reaches every rank; history_fields go into history.csv.
    synced_attributes = ["maze_cells", "grid_size", "max_steps"]

    def set_maze_cells(self, maze_cells):
        self.maze_cells = maze_cells
        self.grid_size = 2 * maze_cells + 1
        self.max_steps = self.fixed_max_steps or 4 * maze_cells ** 2

    def history_fields(self):
        return {"maze_cells": self.maze_cells}

    # Same as Simulation.run_sim, but forgets the mazes recorded by an earlier call, so after a run
    # recorded_mazes[:num_episodes] are this run's episode mazes (every model replays the same ones).
    def run_sim(self, models, seed=0):
        self.recorded_mazes = []
        return super().run_sim(models, seed)

    # Best score any agent could get on the episodes run_sim(models, seed) would play: on each episode
    # walk the shortest path (no illegal moves, no reversals), so return = exit_bonus - shortest path
    # length; fitness = the mean over episodes. Replays only the resets (run_sim draws its mazes from
    # one rng per seed, nothing else uses it), with recording off so recorded mazes are untouched.
    def best_possible_fitness(self, seed=0):
        recording, self.record_trajectories = self.record_trajectories, False
        rng = np.random.default_rng(seed)
        episode_returns = []
        for _ in range(self.num_episodes):
            self.reset(rng)
            episode_returns.append(self.exit_bonus - self.distance_to_exit[self.start])
        self.record_trajectories = recording
        return float(np.mean(episode_returns))

    # Look along each direction from the agent: how many open tiles until a wall, and is the exit among them.
    # Turn counts: at every tile of the corridor (not the agent's own tile, its openings are already
    # in its own wall distances), count the perpendicular directions that are open.
    def observe(self):
        wall_distances = np.zeros(4, dtype=np.float32)
        turn_counts = np.zeros(4, dtype=np.float32)
        exit_visible = np.zeros(4, dtype=np.float32)
        for direction, (row_step, column_step) in enumerate(DIRECTION_STEPS):
            row, column = self.position
            while not self.walls[row + row_step, column + column_step]:
                row, column = row + row_step, column + column_step
                wall_distances[direction] += 1
                # Perpendicular steps: (column_step, row_step) and its negative.
                turn_counts[direction] += (not self.walls[row + column_step, column + row_step]) + \
                                          (not self.walls[row - column_step, column - row_step])
                if (row, column) == self.exit:
                    exit_visible[direction] = 1.0
        # The longest possible straight corridor is grid_size - 2 tiles.
        scale = self.grid_size - 2
        inputs = [wall_distances / scale]
        if self.count_turns:
            inputs.append(turn_counts / scale)
        if self.previous_move_input:
            previous_move = np.zeros(4, dtype=np.float32)
            if self.last_move >= 0:
                previous_move[self.last_move] = 1.0
            inputs.append(previous_move)
        inputs.append(exit_visible)
        return np.concatenate(inputs)

    def is_legal(self, direction):
        row_step, column_step = DIRECTION_STEPS[direction]
        return not self.walls[self.position[0] + row_step, self.position[1] + column_step]

    # Highest-scoring legal direction, plus how many higher-scoring directions were walls. A legal move
    # always exists (every maze cell has at least one opening). Ties go to the earlier direction.
    def choose_move(self, model_output):
        ranked_directions = np.argsort(-np.asarray(model_output, dtype=np.float64), kind="stable")
        for illegal_attempts, direction in enumerate(ranked_directions):
            if self.is_legal(direction):
                return int(direction), illegal_attempts
        raise RuntimeError("no legal move: the agent is boxed in, which a generated maze cannot do")

    # Undoing the previous move (directions come in opposite pairs 0/1 and 2/3) while some other move
    # was legal; turning around at a dead end is not counted.
    def is_reversal(self, direction):
        if self.last_move < 0 or direction != self.last_move ^ 1:
            return False
        return any(self.is_legal(other) for other in range(4) if other != direction)

    def step(self, model_output):
        direction, illegal_attempts = self.choose_move(model_output)
        reversed_move = self.is_reversal(direction)
        row_step, column_step = DIRECTION_STEPS[direction]
        self.position = (self.position[0] + row_step, self.position[1] + column_step)
        self.steps_taken += 1
        self.last_move = direction
        self.last_illegal_attempts = illegal_attempts
        self.last_reversed = int(reversed_move)
        self.total_illegal_attempts += illegal_attempts
        self.total_reversals += int(reversed_move)
        self.closest_distance = min(self.closest_distance, self.distance_to_exit[self.position])
        revisit = self.position in self.visited_tiles
        self.visited_tiles.add(self.position)
        self.total_revisits += int(revisit)

        reward = -1.0 - self.illegal_move_penalty * illegal_attempts - self.reverse_move_penalty * reversed_move
        reward -= self.revisit_penalty * revisit
        done = False
        if self.position == self.exit:
            reward += self.exit_bonus
            done = True
        elif self.steps_taken >= self.max_steps:
            if self.timeout_distance == "closest":
                reward -= self.distance_weight * self.closest_distance
            else:
                reward -= self.distance_weight * self.distance_to_exit[self.position]
            done = True
        return self.observe(), reward, done

    # [row, column, move that led here (-1 at the start), illegal attempts on that move, 1 if that move
    # was a penalized reversal]
    def get_state(self):
        return np.array([self.position[0], self.position[1], self.last_move, self.last_illegal_attempts,
                         self.last_reversed], dtype=np.float32)

    # self.trajectories (filled by run_sim when record_trajectories is True) as one table with
    # TRAJECTORY_COLUMNS. get_state stores the move that LED to a tile, so move / illegal attempts are
    # shifted back one row to give the move CHOSEN at each tile (-1 / 0 on the final row).
    def trajectory_table(self, generation=0):
        table_parts = []
        for agent_index, episode_trajectories in enumerate(self.trajectories):
            for episode_index, states in enumerate(episode_trajectories):
                num_rows = len(states)
                table_parts.append(np.column_stack([
                    np.full(num_rows, generation), np.full(num_rows, agent_index), np.full(num_rows, episode_index),
                    np.arange(num_rows), states[:, 0], states[:, 1], np.append(states[1:, 2], -1),
                    np.append(states[1:, 3], 0), np.append(states[1:, 4], 0)]))
        return np.concatenate(table_parts).astype(np.int32)

    # One generation's recorded episodes (all agents) in a compressed .npz, plus each episode's maze
    # (walls, start, exit: the same for every agent of the generation) and the fitness of every agent.
    def save_trajectories(self, path, generation, fitnesses):
        mazes = self.recorded_mazes[:self.num_episodes]
        np.savez_compressed(
            path, table=self.trajectory_table(generation), columns=np.array(TRAJECTORY_COLUMNS),
            walls=np.array([walls for walls, _, _ in mazes]), starts=np.array([start for _, start, _ in mazes]),
            exits=np.array([exit for _, _, exit in mazes]), generation=generation,
            fitnesses=np.asarray(fitnesses, dtype=np.float32), best_agent=int(np.argmax(fitnesses)),
            num_episodes=self.num_episodes, max_steps=self.max_steps, maze_cells=self.maze_cells,
            maze_seed=-1 if self.maze_seed is None else self.maze_seed, reverse_move_penalty=self.reverse_move_penalty,
            illegal_move_penalty=self.illegal_move_penalty, timeout_distance=self.timeout_distance,
            distance_weight=self.distance_weight, count_turns=self.count_turns, loop_fraction=self.loop_fraction,
            previous_move_input=self.previous_move_input, revisit_penalty=self.revisit_penalty)


# Load a file written by MazeSimulation.save_trajectories: ({column: array}, metadata dict with the
# per-episode walls / starts / exits arrays, fitnesses and the scalar settings).
def load_maze_trajectories(path):
    with np.load(path) as saved:
        columns = [str(name) for name in saved["columns"]]
        table = {name: saved["table"][:, index] for index, name in enumerate(columns)}
        metadata = {key: saved[key].item() if saved[key].ndim == 0 else saved[key]
                    for key in saved.files if key not in ("table", "columns")}
    return table, metadata


# Play one episode with recording on and return what plot_maze needs: walls, start, exit, visited
# tiles in order, moves, and the episode's return.
def record_episode(simulation, model, seed):
    num_episodes, record_trajectories = simulation.num_episodes, simulation.record_trajectories
    simulation.num_episodes, simulation.record_trajectories = 1, True
    episode_return = simulation.run_sim([model], seed=seed)[0]
    states = simulation.trajectories[0][0]
    simulation.num_episodes, simulation.record_trajectories = num_episodes, record_trajectories
    return {"walls": simulation.walls, "start": simulation.start, "exit": simulation.exit,
            "positions": [(int(row), int(column)) for row, column in states[:, :2]],
            "moves": states[1:, 2].astype(int), "episode_return": episode_return,
            "reached_exit": (int(states[-1, 0]), int(states[-1, 1])) == simulation.exit}


# ---- arcade-style maze drawing (blue wall outlines on black, pellets, yellow wedge agent, ghost exit) ----

WALL_COLOR = "#2121de"
PELLET_COLOR = "#ffb8ae"
AGENT_COLOR = "#ffff00"
GHOST_COLOR = "#ff4040"
# Screen angle (degrees) of each move direction for the agent's mouth. The y axis is flipped (row 0 at
# the top), so "up" on screen is +90 in screen terms but -90 (270) in data angles.
MOUTH_DATA_ANGLES = {0: 0, 1: 180, 2: 270, 3: 90}


def draw_ghost(axes, row, column, color=GHOST_COLOR):
    center_x, center_y, radius = column + 0.5, row + 0.5, 0.38
    # Round head on top, wavy skirt at the bottom (data y grows downward on screen).
    head = [(center_x + radius * np.cos(angle), center_y - radius * np.sin(angle))
            for angle in np.linspace(0, np.pi, 20)]
    skirt_y = center_y + radius
    skirt = [(center_x - radius, skirt_y)]
    for wave_index in range(3):
        left_x = center_x - radius + wave_index * 2 * radius / 3
        skirt += [(left_x + radius / 3, skirt_y - 0.12), (left_x + 2 * radius / 3, skirt_y)]
    axes.add_patch(Polygon(head + skirt, closed=True, color=color, zorder=4))
    for eye_offset in (-0.14, 0.14):
        axes.add_patch(Circle((center_x + eye_offset, center_y - 0.05), 0.09, color="white", zorder=5))
        axes.add_patch(Circle((center_x + eye_offset + 0.03, center_y - 0.04), 0.045, color="#2121de", zorder=6))


def draw_agent(axes, row, column, move):
    mouth_angle = MOUTH_DATA_ANGLES.get(move, 0)
    axes.add_patch(Wedge((column + 0.5, row + 0.5), 0.4, mouth_angle + 35, mouth_angle - 35 + 360,
                         color=AGENT_COLOR, zorder=7))


# Draw a maze: wall tiles are outlined in blue where they touch a corridor, open tiles carry pellets,
# tiles the agent visited are "eaten" (no pellet, faint yellow trail), the agent is drawn at its last
# position facing its last move, the exit is a ghost, the start a faint yellow square.
def plot_maze(walls, start, exit, positions=None, moves=None, path=None, title=None, axes=None):
    if axes is None:
        figure, axes = plt.subplots(figsize=(7, 7.4))
    else:
        figure = axes.figure
    draw_maze_walls(axes, walls)

    visited = set(positions or [])
    pellet_rows, pellet_columns = [], []
    for row, column in zip(*np.nonzero(~walls)):
        if (row, column) not in visited and (row, column) != tuple(exit):
            pellet_rows.append(row + 0.5)
            pellet_columns.append(column + 0.5)
    axes.scatter(pellet_columns, pellet_rows, s=6, color=PELLET_COLOR, zorder=3)

    axes.add_patch(Rectangle((start[1] + 0.12, start[0] + 0.12), 0.76, 0.76, fill=False,
                             edgecolor=AGENT_COLOR, alpha=0.5, linewidth=1.5, zorder=3))
    draw_ghost(axes, *exit)
    if positions:
        trail = np.array(positions) + 0.5
        axes.plot(trail[:, 1], trail[:, 0], color=AGENT_COLOR, alpha=0.35, linewidth=2, zorder=3)
        last_move = int(moves[-1]) if moves is not None and len(moves) else 0
        draw_agent(axes, *positions[-1], last_move)
    else:
        draw_agent(axes, *start, 0)
    if title:
        axes.set_title(title, color="white", fontsize=11, family="monospace")
    if path is not None:
        figure.savefig(path, dpi=150, facecolor="black", bbox_inches="tight")
    return figure


# Black background, blue outline on every edge between a wall tile and an open tile, plus the outer
# border; row 0 at the top. Shared by plot_maze and the maze videos.
def draw_maze_walls(axes, walls):
    grid_size = walls.shape[0]
    axes.figure.patch.set_facecolor("black")
    axes.set_facecolor("black")
    segments = [[(0, 0), (grid_size, 0)], [(grid_size, 0), (grid_size, grid_size)],
                [(grid_size, grid_size), (0, grid_size)], [(0, grid_size), (0, 0)]]
    for row, column in zip(*np.nonzero(walls)):
        if column + 1 < grid_size and not walls[row, column + 1]:
            segments.append([(column + 1, row), (column + 1, row + 1)])
        if column > 0 and not walls[row, column - 1]:
            segments.append([(column, row), (column, row + 1)])
        if row > 0 and not walls[row - 1, column]:
            segments.append([(column, row), (column + 1, row)])
        if row + 1 < grid_size and not walls[row + 1, column]:
            segments.append([(column, row + 1), (column + 1, row + 1)])
    axes.add_collection(LineCollection(segments, colors=WALL_COLOR, linewidths=2.5, zorder=2))
    axes.set_xlim(-0.2, grid_size + 0.2)
    axes.set_ylim(grid_size + 0.2, -0.2)
    axes.set_aspect("equal")
    axes.set_axis_off()


# ---- hand-written test models (they read the 8 sensor inputs, or cheat with the simulation) ----

# Perfect agent: steps to the neighbor closest to the exit (reads the simulation's BFS map). Best possible score.
class OracleController:
    def __init__(self, simulation):
        self.simulation = simulation

    def reset_state(self):
        pass

    def forward(self, observation):
        row, column = self.simulation.position
        distances = self.simulation.distance_to_exit
        scores = np.full(4, -np.inf)
        for direction, (row_step, column_step) in enumerate(DIRECTION_STEPS):
            if distances[row + row_step, column + column_step] >= 0:
                scores[direction] = -distances[row + row_step, column + column_step]
        return scores


# Right-hand rule using only the sensor inputs: prefer turning right relative to the current heading,
# then straight, then left, then back. Always finds the exit of a perfect maze, but takes detours.
# Only "memory" is the current heading.
class WallFollowerController:
    # direction index -> (right turn, straight, left turn, back) in DIRECTION_STEPS indices
    TURN_ORDER = {0: [3, 0, 2, 1], 1: [2, 1, 3, 0], 2: [0, 2, 1, 3], 3: [1, 3, 0, 2]}

    def reset_state(self):
        self.heading = 0

    def forward(self, observation):
        wall_distances, exit_visible = observation[:4], observation[-4:]
        if exit_visible.max() > 0:
            self.heading = int(np.argmax(exit_visible))
        else:
            self.heading = next(direction for direction in self.TURN_ORDER[self.heading]
                                if wall_distances[direction] > 0)
        scores = np.zeros(4)
        scores[self.heading] = 1.0
        return scores


# =====================================================================
# Stage 7 tests: maze simulation
# =====================================================================

# Goal: generated mazes are valid perfect mazes: right size, closed border, every open tile reachable,
# exactly cells^2 - 1 passages (a tree), and the same seed gives the same maze.
def test_maze_generation():
    for cells_per_side in (2, 5, 10):
        walls = generate_maze(cells_per_side, np.random.default_rng(cells_per_side))
        grid_size = 2 * cells_per_side + 1
        assert walls.shape == (grid_size, grid_size)
        assert walls[0].all() and walls[-1].all() and walls[:, 0].all() and walls[:, -1].all()
        distances = bfs_distances(walls, (1, 1))
        assert np.all((distances >= 0) == ~walls), "some open tile is unreachable"
        num_open_tiles = (~walls).sum()
        assert num_open_tiles == cells_per_side ** 2 + (cells_per_side ** 2 - 1)
        assert np.array_equal(walls, generate_maze(cells_per_side, np.random.default_rng(cells_per_side)))
    # Extra loops: the same tree plus round(fraction x remaining inner walls) extra openings.
    walls = generate_maze(5, np.random.default_rng(0), loop_fraction=0.2)
    remaining_inner_walls = 2 * 5 * 4 - (5 ** 2 - 1)
    assert (~walls).sum() == 5 ** 2 + (5 ** 2 - 1) + round(0.2 * remaining_inner_walls)
    assert np.all((bfs_distances(walls, (1, 1)) >= 0) == ~walls)
    print("  mazes of 2x2, 5x5, 10x10 cells: closed border, all tiles reachable, perfect (tree), reproducible; "
          "loop_fraction 0.2 adds the expected extra openings")


# Goal: sensors, move choice and rewards follow the spec, checked on a hand-made 3x3 tile corridor.
def test_sensors_moves_and_rewards():
    simulation = MazeSimulation(num_episodes=1, maze_cells=2, max_steps=10, illegal_move_penalty=0.5, exit_bonus=10,
                                reverse_move_penalty=0.5)
    simulation.reset(np.random.default_rng(0))
    # Hand-made 5x5 maze: a straight corridor along row 1 from (1, 1) to (1, 3), plus (2, 3), (3, 3).
    simulation.walls = np.ones((5, 5), dtype=bool)
    for tile in [(1, 1), (1, 2), (1, 3), (2, 3), (3, 3)]:
        simulation.walls[tile] = False
    simulation.start, simulation.exit, simulation.position = (1, 1), (1, 3), (1, 1)
    simulation.distance_to_exit = bfs_distances(simulation.walls, simulation.exit)
    simulation.closest_distance = 2
    observation = simulation.observe()
    # Looking right: 2 open tiles; along them one side opening ((1, 3) has "down" open); exit visible.
    assert len(observation) == 12
    assert np.allclose(observation[:4] * 3, [2, 0, 0, 0]) and np.allclose(observation[4:8] * 3, [1, 0, 0, 0])
    assert np.allclose(observation[8:], [1, 0, 0, 0])

    # Preferred "up" is a wall, second "left" is a wall, third "right" is legal -> 2 illegal attempts.
    _, reward, done = simulation.step(np.array([0.5, 0.7, 0.9, 0.1]))
    assert simulation.position == (1, 2) and simulation.last_illegal_attempts == 2
    assert reward == -1.0 - 0.5 * 2 and not done
    # Going back left undoes the last move while "right" was also legal -> reversal penalty 0.5.
    _, reward, done = simulation.step(np.array([0, 1.0, 0, 0]))
    assert simulation.position == (1, 1) and simulation.last_reversed == 1 and reward == -1.0 - 0.5
    # Turning around at the dead end (1, 1) is the only legal move -> not a penalized reversal.
    _, reward, done = simulation.step(np.array([1.0, 0, 0, 0]))
    assert simulation.position == (1, 2) and simulation.last_reversed == 0 and reward == -1.0
    _, reward, done = simulation.step(np.array([1.0, 0, 0, 0]))
    assert simulation.position == (1, 3) and done and reward == -1.0 + 10
    print("  sensors (wall distance + exit visible), ranked fallback past walls, illegal penalty, reversal penalty "
          "(not at dead ends), exit bonus ok")
    # previous_move_input: 4 extra one-hot inputs (before the exit flags) for the move just taken.
    simulation = MazeSimulation(num_episodes=1, maze_cells=3, previous_move_input=True)
    observation = simulation.reset(np.random.default_rng(0))
    assert simulation.num_inputs == 16 and len(observation) == 16 and not observation[8:12].any()
    oracle = OracleController(simulation)
    observation, _, _ = simulation.step(oracle.forward(observation))
    expected = np.zeros(4)
    expected[simulation.last_move] = 1.0
    assert np.array_equal(observation[8:12], expected)
    print("  previous-move inputs: one-hot of the last move (zeros at the start), exit flags stay last")
    # revisit_penalty: stepping back onto a visited tile costs extra (also at a dead end).
    simulation = MazeSimulation(num_episodes=1, maze_cells=2, max_steps=10, illegal_move_penalty=0.0,
                                reverse_move_penalty=0.0, revisit_penalty=2.0)
    simulation.reset(np.random.default_rng(0))
    simulation.walls = np.ones((5, 5), dtype=bool)
    for tile in [(1, 1), (1, 2), (1, 3), (2, 3), (3, 3)]:
        simulation.walls[tile] = False
    simulation.start, simulation.exit, simulation.position = (1, 1), (3, 3), (1, 1)
    simulation.visited_tiles, simulation.last_move = {(1, 1)}, -1
    simulation.distance_to_exit = bfs_distances(simulation.walls, simulation.exit)
    rewards = [simulation.step(np.array(output))[1] for output in ([1.0, 0, 0, 0], [0, 1.0, 0, 0], [1.0, 0, 0, 0])]
    assert rewards == [-1.0, -3.0, -3.0] and simulation.total_revisits == 2
    print("  revisit penalty: charged for every step onto an already visited tile")


# Goal: episodes start on the tile farthest from the exit, and running out of steps subtracts the
# CLOSEST distance to the exit reached during the episode ("final" mode: the distance at the end).
def test_timeout_distance_penalty():
    for timeout_distance in ("closest", "final"):
        simulation = MazeSimulation(num_episodes=1, maze_cells=5, max_steps=12, illegal_move_penalty=0.0,
                                    reverse_move_penalty=0.0, timeout_distance=timeout_distance)
        simulation.reset(np.random.default_rng(3))
        assert simulation.distance_to_exit[simulation.start] == simulation.distance_to_exit.max()
        oracle = OracleController(simulation)
        # 6 steps toward the exit, then 6 steps of always preferring "down" (wandering, maybe away).
        for step_index in range(12):
            output = oracle.forward(None) if step_index < 6 else np.array([0.0, 0.1, 0.2, 1.0])
            observation, reward, done = simulation.step(output)
        assert done and simulation.position != simulation.exit
        visited_closest = simulation.distance_to_exit[simulation.start] - 6
        expected = visited_closest if timeout_distance == "closest" else simulation.distance_to_exit[simulation.position]
        assert simulation.closest_distance == visited_closest and reward == -1.0 - expected
        print(f"  {timeout_distance}: start {simulation.distance_to_exit[simulation.start]} moves from the exit "
              f"(farthest tile); timeout reward = -1 - {expected}")


# Goal: fitness ranks agents sensibly and leaves room between "memoryless but systematic" and perfect:
# oracle (shortest path) > right-hand wall follower > random. Same mazes for all (same seed).
def test_reference_controllers():
    simulation = MazeSimulation(num_episodes=20, maze_cells=10)
    oracle_fitness, wall_follower_fitness, random_fitness = simulation.run_sim(
        [OracleController(simulation), WallFollowerController(), RandomPolicy(4, seed=0)], seed=0)
    print(f"  10x10-cell mazes (21x21 tiles), 20 episodes, max {simulation.max_steps} steps:")
    for name, fitness in [("oracle (shortest path)", oracle_fitness), ("right-hand wall follower", wall_follower_fitness),
                          ("random policy", random_fitness)]:
        print(f"    {name:26s} fitness = {fitness:8.1f}")
    assert oracle_fitness > wall_follower_fitness > random_fitness


# Not a test: pictures of the maze with the oracle, wall-follower and random agents' paths.
def plot_example_mazes():
    output_directory = os.path.join(RESULTS_DIRECTORY, "stage7_maze")
    os.makedirs(output_directory, exist_ok=True)
    simulation = MazeSimulation(maze_cells=10)
    for name, model in [("oracle", OracleController(simulation)), ("wall_follower", WallFollowerController()),
                        ("random", RandomPolicy(4, seed=0))]:
        episode = record_episode(simulation, model, seed=1)
        outcome = "reached exit" if episode["reached_exit"] else "timed out"
        path = os.path.join(output_directory, f"maze_{name}.png")
        plot_maze(episode["walls"], episode["start"], episode["exit"], episode["positions"], episode["moves"],
                  path=path, title=f"{name}: {len(episode['moves'])} steps, {outcome}, "
                                   f"return {episode['episode_return']:.1f}")
        plt.close("all")
    print(f"  maze pictures saved in {output_directory} (maze_oracle.png, maze_wall_follower.png, maze_random.png)")


# Goal: the NEAT loop runs on the maze (8 inputs, 4 outputs) and writes its outputs. Tiny on purpose
# (wiring check only, small 4x4-cell mazes), not a learning test.
def test_short_neat_run():
    output_directory = os.path.join(RESULTS_DIRECTORY, "stage7_maze", "neat_smoke_test")
    simulation = MazeSimulation(num_episodes=3, maze_cells=4)
    neat = NEAT(simulation, GenomeConfig(num_inputs=simulation.num_inputs, num_outputs=simulation.num_outputs),
                NeatConfig(population_size=20), output_directory=output_directory)
    print(f"  evolving 20 genomes for 5 generations on 4x4-cell mazes (max {simulation.max_steps} steps)...")
    best_genome = neat.evolve(seed=0, max_generations=5)
    assert len(neat.history) == 5 and best_genome.validate() == []
    assert all(row["min_fitness"] <= row["mean_fitness"] <= row["best_fitness"] for row in neat.history)
    plot_genome(best_genome, path=os.path.join(output_directory, "best_topology.png"), show_weights=True)
    save_training_curves(neat.history, output_directory, title="maze (smoke test): 20 genomes")
    episode = record_episode(simulation, compile_genome(best_genome), seed=5)
    plot_maze(episode["walls"], episode["start"], episode["exit"], episode["positions"], episode["moves"],
              path=os.path.join(output_directory, "best_genome_maze.png"),
              title=f"best genome: {len(episode['moves'])} steps, return {episode['episode_return']:.1f}")
    plt.close("all")
    print(f"  best fitness: generation 0 {neat.history[0]['best_fitness']:.1f} -> best ever "
          f"{neat.history[-1]['best_fitness_ever']:.1f}; outputs in {output_directory}")


def stage_7():
    print("Stage 7: maze simulation")
    test_maze_generation()
    test_sensors_moves_and_rewards()
    test_timeout_distance_penalty()
    test_reference_controllers()
    plot_example_mazes()
    test_short_neat_run()


# =====================================================================
# Stage 7b tests: maze recording, fixed maze, random-agent baseline, maze videos
# =====================================================================

STAGE_7B_DIRECTORY = os.path.join(RESULTS_DIRECTORY, "stage7b_maze_recording")
PYTHON = sys.executable


# Not a test: plain pictures of mazes (agent sitting at the start, ghost at the exit) with the
# settings of experiments/configs/maze.json (a random maze) and maze_fixed.json (the fixed maze).
def plot_plain_mazes():
    os.makedirs(STAGE_7B_DIRECTORY, exist_ok=True)
    pictures = []
    for config_name, reset_seed in [("maze", 1), ("maze_fixed", 0)]:
        with open(os.path.join("experiments", "configs", f"{config_name}.json")) as config_file:
            settings = json.load(config_file)["simulation"]
        simulation = MazeSimulation(**settings)
        cells = simulation.maze_cells
        pictures.append((f"{config_name}_{cells}x{cells}", simulation, reset_seed))
    for name, simulation, reset_seed in pictures:
        simulation.reset(np.random.default_rng(reset_seed))
        shortest = simulation.distance_to_exit[simulation.start]
        plot_maze(simulation.walls, simulation.start, simulation.exit, path=os.path.join(STAGE_7B_DIRECTORY, f"{name}.png"),
                  title=f"{name}: start (square) to ghost, shortest path {shortest} moves")
        plt.close("all")
    print(f"  plain maze pictures saved in {STAGE_7B_DIRECTORY}: " + ", ".join(f"{name}.png" for name, _, _ in pictures))


# Goal: with maze_seed set, every episode and every run_sim seed gives the same maze, start and exit.
def test_fixed_maze():
    simulation = MazeSimulation(num_episodes=3, maze_cells=6, maze_seed=7, record_trajectories=True)
    first_fitness = simulation.run_sim([WallFollowerController()], seed=0)[0]
    first_mazes = list(simulation.recorded_mazes)
    second_fitness = simulation.run_sim([WallFollowerController()], seed=123)[0]
    assert len(first_mazes) == 3 and first_fitness == second_fitness
    for walls, start, exit in first_mazes + simulation.recorded_mazes:
        assert np.array_equal(walls, first_mazes[0][0]) and start == first_mazes[0][1] and exit == first_mazes[0][2]
    print(f"  fixed maze (seed 7): identical maze / start / exit across episodes and run seeds, fitness {first_fitness:.1f}")


# Goal: the recorded table is consistent: replaying each row's chosen move from the start lands on the
# next row's tile, every episode ends at the exit or at max_steps, and save / load round-trips.
def test_trajectory_recording():
    simulation = MazeSimulation(num_episodes=3, maze_cells=5, record_trajectories=True)
    models = [WallFollowerController(), RandomPolicy(4, seed=1), RandomPolicy(4, seed=2)]
    fitnesses = simulation.run_sim(models, seed=4)
    os.makedirs(STAGE_7B_DIRECTORY, exist_ok=True)
    path = os.path.join(STAGE_7B_DIRECTORY, "recording_test.npz")
    simulation.save_trajectories(path, generation=2, fitnesses=fitnesses)
    table, metadata = load_maze_trajectories(path)
    assert metadata["generation"] == 2 and metadata["best_agent"] == int(np.argmax(fitnesses))
    assert len(metadata["walls"]) == 3 and np.all(table["generation"] == 2)
    for agent in range(len(models)):
        for episode in range(3):
            rows = (table["agent"] == agent) & (table["episode"] == episode)
            tiles = np.column_stack([table["row"][rows], table["column"][rows]])
            moves = table["move"][rows]
            assert tuple(tiles[0]) == tuple(metadata["starts"][episode]) and moves[-1] == -1
            for tile, move, next_tile in zip(tiles[:-1], moves[:-1], tiles[1:]):
                assert np.array_equal(tile + DIRECTION_STEPS[move], next_tile), "recorded move does not lead to next tile"
                assert not metadata["walls"][episode][tuple(next_tile)]
            assert tuple(tiles[-1]) == tuple(metadata["exits"][episode]) or len(tiles) - 1 == metadata["max_steps"]
            # A flagged reversal undoes the move chosen on the row before.
            reversed_rows = np.nonzero(table["reversed"][rows])[0]
            assert np.all(reversed_rows > 0) and np.all(moves[reversed_rows] == moves[reversed_rows - 1] ^ 1)
    print(f"  {len(table['timestep'])} recorded rows: moves replay to the recorded tiles, episodes end at exit or "
          f"max_steps, save/load round-trip ok")


# Goal: a short training run with the random-agent baseline and recording of chosen generations gives
# the same history and trajectory files whether genomes are evaluated serially or over 3 MPI ranks.
def test_serial_and_mpi_recording_match():
    common = ["-m", "experiments.train", "--simulation", "maze", "--config", "experiments/configs/maze_small.json",
              "--population", "9", "--generations", "3", "--episodes", "2", "--heldout-episodes", "5",
              "--record-trajectories", "--record-generations", "0", "2"]
    serial_directory = os.path.join(STAGE_7B_DIRECTORY, "serial_run")
    mpi_directory = os.path.join(STAGE_7B_DIRECTORY, "mpi_run")
    subprocess.run([PYTHON] + common + ["--output", serial_directory], check=True, capture_output=True)
    subprocess.run([os.path.join(os.path.dirname(PYTHON), "mpiexec"), "-n", "3", PYTHON] + common
                   + ["--mpi", "--output", mpi_directory], check=True, capture_output=True)
    for name in ["generation_000.npz", "generation_002.npz"]:
        serial_table, serial_metadata = load_maze_trajectories(os.path.join(serial_directory, "trajectories", name))
        mpi_table, mpi_metadata = load_maze_trajectories(os.path.join(mpi_directory, "trajectories", name))
        assert all(np.array_equal(serial_table[column], mpi_table[column]) for column in TRAJECTORY_COLUMNS)
        assert np.array_equal(serial_metadata["walls"], mpi_metadata["walls"])
        assert np.array_equal(serial_metadata["fitnesses"], mpi_metadata["fitnesses"])
        # maze_small.json adds 10 random reference agents: they must not be in the recording (videos).
        assert len(serial_metadata["fitnesses"]) == 9 and set(serial_table["agent"]) == set(range(9))
    assert not os.path.exists(os.path.join(serial_directory, "trajectories", "generation_001.npz"))
    with open(os.path.join(serial_directory, "history.csv")) as serial_file, \
            open(os.path.join(mpi_directory, "history.csv")) as mpi_file:
        serial_lines, mpi_lines = serial_file.read().splitlines(), mpi_file.read().splitlines()
    assert "random_agents_mean_fitness" in serial_lines[0]
    # Drop the wall-clock column before comparing.
    header = serial_lines[0].split(",")
    keep = [index for index, name in enumerate(header) if name != "elapsed_seconds"]
    strip = lambda line: [line.split(",")[index] for index in keep]
    assert [strip(line) for line in serial_lines] == [strip(line) for line in mpi_lines]
    print("  serial and 3-rank MPI runs: identical history (incl. random-agent column) and recorded generations 0, 2;"
          " generation 1 not recorded")


# Goal: both maze videos render from the serial run, with the expected number of frames
# (one per move plus the hold frames at each episode's end).
def test_maze_videos():
    from visualizations.maze_replay import MazeReplay
    from visualizations.replay import episode_rows, make_replay
    run_directory = os.path.join(STAGE_7B_DIRECTORY, "serial_run")
    video_directory = os.path.join(run_directory, "videos")
    os.makedirs(video_directory, exist_ok=True)
    expected_best, expected_whole = 0, 0
    for generation in (0, 2):
        table, metadata = load_maze_trajectories(os.path.join(run_directory, "trajectories", f"generation_{generation:03d}.npz"))
        expected_best += len(episode_rows(table, metadata["best_agent"], 0)["timestep"]) + 10
        if generation == 2:
            longest = max(len(episode_rows(table, agent, 0)["timestep"]) for agent in range(len(metadata["fitnesses"])))
            expected_whole = longest + 15
    # make_replay reads run_config.json and must pick the maze subclass of Replay
    replay = make_replay(run_directory)
    assert isinstance(replay, MazeReplay) and replay.fps == 10
    num_frames = replay.render_best_of_generations(os.path.join(video_directory, "best.mp4"))
    assert num_frames == expected_best, (num_frames, expected_best)
    num_frames = replay.render_whole_generation(2, os.path.join(video_directory, "generation_002.mp4"))
    assert num_frames == expected_whole, (num_frames, expected_whole)
    print(f"  maze videos rendered with the expected frame counts ({expected_best} and {expected_whole}) in {video_directory}")


def stage_7b():
    print("Stage 7b: maze recording, fixed maze, random-agent baseline, maze videos")
    plot_plain_mazes()
    test_fixed_maze()
    test_trajectory_recording()
    test_serial_and_mpi_recording_match()
    test_maze_videos()


# =====================================================================
# Stage 7c tests: seeding a population from one genome (fixed maze -> random mazes)
# =====================================================================

# Goal: a population seeded from a saved genome starts with an exact copy of it plus mutated copies
# that share its genes, new innovation numbers / node ids never collide with the seed's, and a short
# NEAT run from the seed works (generation 0 is at least as good as the seed itself).
def test_seeded_population():
    seed_path = os.path.join(STAGE_7B_DIRECTORY, "serial_run", "best_genome.json")
    seed_genome = Genome.load(seed_path)
    # Fixed maze, so the seed's own fitness does not depend on which episode seed NEAT draws.
    simulation = MazeSimulation(num_episodes=1, maze_cells=5, maze_seed=3)
    genome_config = GenomeConfig(num_inputs=simulation.num_inputs, num_outputs=4, output_activation="identity",
                                 add_node_rate=0.5,
                                 add_connection_rate=0.5)
    neat = NEAT(simulation, genome_config, NeatConfig(population_size=12, num_random_agents=3),
                output_directory=os.path.join(STAGE_7B_DIRECTORY, "seeded_run"), initial_genome=seed_genome, verbose=False)
    population = neat.initialize_population(seed=0)
    first = population[0]
    assert first.config is genome_config and len(population) == 12
    for innovation, connection in seed_genome.connections.items():
        assert np.array_equal(first.connections[innovation].weights, connection.weights)
    seed_genes = set(seed_genome.connections)
    for genome in population:
        assert genome.validate() == [] and seed_genes <= set(genome.connections)
        for innovation in set(genome.connections) - seed_genes:
            assert innovation >= max(seed_genes) + 1, "new gene reused an innovation number"
        for node_id in set(genome.nodes) - set(seed_genome.nodes):
            assert node_id > max(seed_genome.nodes), "new node reused a node id"
    seed_fitness = simulation.run_sim([compile_genome(seed_genome)], seed=0)[0]
    neat.evolve(seed=0, max_generations=3)
    assert neat.history[0]["best_fitness"] >= seed_fitness
    print(f"  seeded from {seed_path}: exact copy + 11 mutated copies, no innovation / node id clashes; "
          f"seed fitness {seed_fitness:.1f}, generation 0 best {neat.history[0]['best_fitness']:.1f}")


# Goal: best_possible_fitness (computed from the BFS distances at reset) equals what the shortest-path
# oracle actually scores on the same episodes, it leaves recording untouched, and NEAT writes it to
# the history for the curves (dotted line).
def test_best_possible_fitness():
    simulation = MazeSimulation(num_episodes=6, maze_cells=6, record_trajectories=True)
    for seed in (0, 1, 2):
        num_recorded_mazes = len(simulation.recorded_mazes)
        best_possible = simulation.best_possible_fitness(seed)
        assert simulation.record_trajectories and len(simulation.recorded_mazes) == num_recorded_mazes
        oracle_fitness = simulation.run_sim([OracleController(simulation)], seed=seed)[0]
        assert np.isclose(best_possible, oracle_fitness), (best_possible, oracle_fitness)
    output_directory = os.path.join(STAGE_7B_DIRECTORY, "best_possible_run")
    neat = NEAT(MazeSimulation(num_episodes=2, maze_cells=4), GenomeConfig(num_inputs=12, num_outputs=4),
                NeatConfig(population_size=10), output_directory=output_directory, verbose=False)
    neat.evolve(seed=0, max_generations=2)
    assert all(row["best_possible_fitness"] >= row["best_fitness"] for row in neat.history)
    save_training_curves(neat.history, output_directory, title="best possible line check")
    plt.close("all")
    print(f"  best possible fitness = oracle fitness on the same episodes (e.g. {best_possible:.1f}); "
          f"in history.csv and drawn dotted in {output_directory}")


def stage_7c():
    print("Stage 7c: seeding a population from one genome, best possible fitness")
    test_seeded_population()
    test_best_possible_fitness()


# =====================================================================
# Stage 7e tests: maze curriculum (growing maze), run descriptions, summary videos
# =====================================================================

# Goal: with --grow-maze-after 0 (grow every generation, test only) the maze grows 4 -> 5 -> 6 cells
# and stops at --max-maze-cells; serial and 3-rank MPI runs stay identical (so the workers really get
# the new size), the history has a maze_cells column, recordings have the bigger walls, held-out is
# judged at the final size and RUN_INFO.txt describes the run.
def test_maze_growth():
    common = ["-m", "experiments.train", "--simulation", "maze", "--config", "experiments/configs/maze_small.json",
              "--population", "9", "--generations", "4", "--episodes", "2", "--heldout-episodes", "5",
              "--record-trajectories", "--grow-maze-after", "0", "--max-maze-cells", "6",
              "--description", "growth test"]
    serial_directory = os.path.join(STAGE_7B_DIRECTORY, "growth_serial")
    mpi_directory = os.path.join(STAGE_7B_DIRECTORY, "growth_mpi")
    subprocess.run([PYTHON] + common + ["--output", serial_directory], check=True, capture_output=True)
    subprocess.run([os.path.join(os.path.dirname(PYTHON), "mpiexec"), "-n", "3", PYTHON] + common
                   + ["--mpi", "--output", mpi_directory], check=True, capture_output=True)
    histories = []
    for directory in (serial_directory, mpi_directory):
        with open(os.path.join(directory, "history.csv")) as history_file:
            rows = list(csv.DictReader(history_file))
        histories.append([{name: value for name, value in row.items() if name != "elapsed_seconds"} for row in rows])
    assert histories[0] == histories[1], "serial and MPI runs differ"
    assert [int(row["maze_cells"]) for row in histories[0]] == [4, 5, 6, 6]
    _, metadata = load_maze_trajectories(os.path.join(serial_directory, "trajectories", "generation_003.npz"))
    assert metadata["walls"].shape[1:] == (13, 13)
    with open(os.path.join(serial_directory, "summary.json")) as summary_file:
        assert json.load(summary_file)["final_maze_cells"] == 6
    with open(os.path.join(serial_directory, "RUN_INFO.txt")) as info_file:
        assert "growth test" in info_file.read()
    print("  maze grew 4 -> 5 -> 6 cells (capped), serial == 3-rank MPI, maze_cells in history, recordings at "
          "the new size, held-out at the final size, RUN_INFO.txt written")


# Goal: the "summary" videos pick the first and last recorded generation plus 3 evenly spaced ones.
def test_summary_generations():
    from visualizations.replay import summary_generations
    run_directory = os.path.join(STAGE_7B_DIRECTORY, "summary_pick_test")
    os.makedirs(os.path.join(run_directory, "trajectories"), exist_ok=True)
    for generation in [0, 10, 25, 50, 100, 200, 299]:
        open(os.path.join(run_directory, "trajectories", f"generation_{generation:03d}.npz"), "w").close()
    picked = summary_generations(run_directory)
    assert picked[0] == 0 and picked[-1] == 299 and len(picked) == 5, picked
    print(f"  summary videos for recorded generations [0, 10, 25, 50, 100, 200, 299] -> {picked}")


# Goal: genomes can start with hidden memory cells: same node ids / innovations in every genome (so
# crossover lines them up), fully wired input -> hidden -> output, valid, and new mutation node ids
# never collide with them; the networks compile and run in the maze.
def test_initial_hidden_nodes():
    config = GenomeConfig(num_inputs=12, num_outputs=4, output_activation="identity", initial_hidden_nodes=3)
    tracker = InnovationTracker(12, 4)
    rng = np.random.default_rng(0)
    genomes = [Genome.create_initial(config, tracker, rng) for _ in range(5)]
    for genome in genomes:
        assert genome.validate() == [] and genome.hidden_node_ids() == [16, 17, 18]
        assert all(genome.nodes[node_id].cell_type == "lstm" for node_id in genome.hidden_node_ids())
        assert set(genome.connections) == set(genomes[0].connections) and len(genome.connections) == 12 * 4 + 12 * 3 + 3 * 4
    assert tracker.next_node_id == 19
    genomes[0].mutate_add_node(tracker, rng)
    assert max(genomes[0].nodes) == 19
    fitnesses = MazeSimulation(num_episodes=2, maze_cells=4).run_sim([compile_genome(genome) for genome in genomes])
    print(f"  5 genomes start with 3 LSTM nodes (ids 16-18, shared innovations, {len(genomes[1].connections)} "
          f"connections), new nodes get id 19+, maze fitnesses {np.round(fitnesses, 1).tolist()}")


def stage_7e():
    print("Stage 7e: maze curriculum, run descriptions, summary videos, initial hidden nodes")
    test_maze_growth()
    test_summary_generations()
    test_initial_hidden_nodes()


STAGES = {"7": stage_7, "7b": stage_7b, "7c": stage_7c, "7e": stage_7e}


# usage: python -m simulations.maze [stage ...]   (no arguments runs every stage)
def main():
    for stage_name in sys.argv[1:] or list(STAGES):
        STAGES[stage_name]()
    print("All tests passed.")


if __name__ == "__main__":
    main()
