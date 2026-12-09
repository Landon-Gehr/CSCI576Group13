import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Wedge

from simulations.maze import (load_maze_trajectories, draw_maze_walls, draw_ghost, AGENT_COLOR, PELLET_COLOR,
                              MOUTH_DATA_ANGLES)
from visualizations.replay import Replay

OTHER_AGENT_COLOR = "#ffd27f"
TRAIL_COLORS = plt.get_cmap("tab20").colors


# One agent drawn as a yellow wedge facing its move, with a fading trail of the tiles it walked.
class MazeAgentArtist:
    def __init__(self, axes, color, alpha, trail_color, trail_alpha, zorder):
        self.wedge = Wedge((0.5, 0.5), 0.38, 35, 325, color=color, alpha=alpha, zorder=zorder)
        axes.add_patch(self.wedge)
        (self.trail,) = axes.plot([], [], color=trail_color, alpha=trail_alpha, linewidth=2, zorder=zorder - 1)

    def update(self, rows, row_index):
        row, column = rows["row"][row_index], rows["column"][row_index]
        # Face the move that led here (the move chosen on the previous row); right at the start.
        move = rows["move"][row_index - 1] if row_index > 0 else 0
        mouth_angle = MOUTH_DATA_ANGLES.get(int(move), 0)
        self.wedge.set_center((column + 0.5, row + 0.5))
        self.wedge.set_theta1(mouth_angle + 35)
        self.wedge.set_theta2(mouth_angle - 35 + 360)
        self.trail.set_data(rows["column"][:row_index + 1] + 0.5, rows["row"][:row_index + 1] + 0.5)


# Draw one episode's maze (walls, start square, ghost at the exit) and return the pellet scatter,
# whose eaten pellets are removed frame by frame.
def draw_episode_maze(maze_axes, metadata, episode):
    maze_axes.clear()
    walls, start, exit = metadata["walls"][episode], metadata["starts"][episode], metadata["exits"][episode]
    draw_maze_walls(maze_axes, walls)
    maze_axes.add_patch(Rectangle((start[1] + 0.12, start[0] + 0.12), 0.76, 0.76, fill=False,
                                  edgecolor=AGENT_COLOR, alpha=0.5, linewidth=1.5, zorder=3))
    draw_ghost(maze_axes, *exit)
    open_tiles = [(row, column) for row, column in zip(*np.nonzero(~walls)) if (row, column) != tuple(exit)]
    pellets = maze_axes.scatter([column + 0.5 for _, column in open_tiles], [row + 0.5 for row, _ in open_tiles],
                                s=6, color=PELLET_COLOR, zorder=3)
    return pellets, open_tiles


def update_pellets(pellets, open_tiles, eaten_tiles):
    remaining = [(column + 0.5, row + 0.5) for row, column in open_tiles if (row, column) not in eaten_tiles]
    pellets.set_offsets(np.array(remaining) if remaining else np.empty((0, 2)))


def status_line(axes, text):
    axes.set_title(text, color="white", fontsize=11, family="monospace", loc="left")


# Maze replays (arcade style). One frame per move (fps = moves per second). Best of generations: the
# best agent walking one episode's maze. Whole generation: best agent bright yellow with a bold trail,
# the others faint, each with a thin trail of its own color; pellets disappear once any agent has
# walked over them.
class MazeReplay(Replay):
    default_fps = 10
    best_hold_seconds = 1.0
    generation_hold_seconds = 1.5

    def load_generation(self, path):
        return load_maze_trajectories(path)

    # Frame layout: best genome's topology on top, the maze below, status text in between.
    def make_figure(self):
        figure, (topology_axes, maze_axes) = plt.subplots(2, 1, figsize=(9, 12.5), height_ratios=[0.75, 1.25])
        figure.patch.set_facecolor("black")
        figure.subplots_adjust(left=0.03, right=0.97, bottom=0.02, top=0.95, hspace=0.12)
        return figure, topology_axes, maze_axes

    # The figure is black, so the topology panel's title is white.
    def style_topology(self, topology_axes):
        topology_axes.title.set_color("white")

    def best_title(self, metadata):
        return (f"generation {metadata['generation']}: best genome (mean fitness "
                f"{metadata['fitnesses'][metadata['best_agent']]:.1f})")

    def generation_title(self, metadata):
        best_agent = metadata["best_agent"]
        return (f"generation {metadata['generation']}: best genome (agent {best_agent}, mean fitness "
                f"{metadata['fitnesses'][best_agent]:.1f})")

    # Every generation has its own maze for the episode, so the scene is redrawn each time.
    def start_best_episode(self, scene_axes, metadata, rows):
        self.maze_axes = scene_axes
        self.pellets, self.open_tiles = draw_episode_maze(scene_axes, metadata, self.episode)
        self.best_artist = MazeAgentArtist(scene_axes, AGENT_COLOR, 1.0, AGENT_COLOR, 0.4, zorder=6)
        self.reached_exit = (rows["row"][-1], rows["column"][-1]) == tuple(metadata["exits"][self.episode])

    def draw_best_frame(self, metadata, rows, row_index):
        self.best_artist.update(rows, row_index)
        update_pellets(self.pellets, self.open_tiles, set(zip(rows["row"][:row_index + 1], rows["column"][:row_index + 1])))
        ended = row_index == len(rows["timestep"]) - 1
        outcome = ("  REACHED EXIT" if self.reached_exit else "  OUT OF TIME") if ended else ""
        # Recordings from before the reversal penalty have no "reversed" column.
        reversals = f"  reversed {rows['reversed'][:row_index].sum():3d}" if "reversed" in rows else ""
        status_line(self.maze_axes, f"gen {metadata['generation']:3d}  best agent {metadata['best_agent']}  "
                                    f"episode {self.episode}  step {row_index:3d}/{metadata['max_steps']}  illegal "
                                    f"{rows['illegal_attempts'][:row_index].sum():3d}{reversals}{outcome}")

    def start_whole_generation(self, scene_axes, metadata, rows_per_agent):
        self.maze_axes = scene_axes
        self.pellets, self.open_tiles = draw_episode_maze(scene_axes, metadata, self.episode)
        best_agent = metadata["best_agent"]
        self.artists = [MazeAgentArtist(scene_axes, AGENT_COLOR, 1.0, AGENT_COLOR, 0.6, zorder=8) if agent == best_agent
                        else MazeAgentArtist(scene_axes, OTHER_AGENT_COLOR, 0.45, TRAIL_COLORS[agent % len(TRAIL_COLORS)],
                                             0.25, zorder=6)
                        for agent in range(len(rows_per_agent))]
        self.eaten_tiles = set()

    def draw_generation_frame(self, metadata, rows_per_agent, frame_row):
        exit = tuple(metadata["exits"][self.episode])
        num_at_exit = 0
        for agent, artist in enumerate(self.artists):
            row_index = min(frame_row, len(rows_per_agent[agent]["timestep"]) - 1)
            artist.update(rows_per_agent[agent], row_index)
            tile = (rows_per_agent[agent]["row"][row_index], rows_per_agent[agent]["column"][row_index])
            self.eaten_tiles.add(tile)
            num_at_exit += tile == exit
        update_pellets(self.pellets, self.open_tiles, self.eaten_tiles)
        num_agents = len(rows_per_agent)
        status_line(self.maze_axes, f"gen {metadata['generation']:3d}  {num_agents} agents  episode {self.episode}  "
                                    f"step {frame_row:3d}/{metadata['max_steps']}  at exit {num_at_exit:3d}/{num_agents}")
