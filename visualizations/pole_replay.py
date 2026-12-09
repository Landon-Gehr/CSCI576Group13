import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from simulations.pole_balancing import load_trajectories
from visualizations.replay import Replay

# Drawing sizes in metres, same proportions as gym's own CartPole drawing.
CART_WIDTH = 0.4
CART_HEIGHT = 0.24
# A full 10 N push is drawn as a 1 m arrow (balanced agents mostly push gently, ~1 N).
ARROW_METRES_PER_NEWTON = 0.1
BEST_COLOR = "tab:blue"
OTHER_COLOR = "0.45"
FALLEN_COLOR = "tab:red"


# Recorded rows per video frame for the requested playback speed (1.0 = real time).
def compute_frame_step(time_step_seconds, fps, speed):
    return max(1, round(speed / (time_step_seconds * fps)))


# One cart + pole (+ optional push arrow) on the track. The pole starts at the pivot on top of the cart;
# the recorded tip position is relative to that pivot.
class CartPoleArtist:
    def __init__(self, axes, color, alpha, show_push, zorder):
        self.cart = Rectangle((0, 0), CART_WIDTH, CART_HEIGHT, color=color, alpha=alpha, zorder=zorder)
        axes.add_patch(self.cart)
        (self.pole,) = axes.plot([], [], color=color, alpha=alpha, linewidth=5, solid_capstyle="round",
                                 zorder=zorder)
        self.push_arrow = None
        if show_push:
            self.push_arrow = axes.quiver([0], [CART_HEIGHT / 2], [0], [0], angles="xy", scale_units="xy",
                                          scale=1, color="tab:green", width=0.006, zorder=zorder + 1)

    def update(self, rows, row_index):
        cart_x = rows["cart_x"][row_index]
        self.cart.set_xy((cart_x - CART_WIDTH / 2, 0))
        self.pole.set_data([cart_x, rows["pole_tip_x"][row_index]],
                           [CART_HEIGHT, CART_HEIGHT + rows["pole_tip_y"][row_index]])
        if self.push_arrow is not None:
            self.push_arrow.set_offsets([[cart_x, CART_HEIGHT / 2]])
            self.push_arrow.set_UVC([rows["push_force"][row_index] * ARROW_METRES_PER_NEWTON], [0])

    def set_style(self, color, alpha):
        for artist in (self.cart, self.pole):
            artist.set_color(color)
            artist.set_alpha(alpha)


# Cart-pole replays. Best of generations: the best agent in blue with its push arrow. Whole generation:
# best agent blue, the others grey; agents that fell turn red and stay where they failed.
class PoleReplay(Replay):
    default_fps = 60
    best_hold_seconds = 0.75
    generation_hold_seconds = 1.0

    # speed: playback speed (1.0 = real time, 2.0 = twice as fast)
    def __init__(self, run_directory, episode=0, fps=None, dpi=100, speed=1.0):
        super().__init__(run_directory, episode, fps, dpi)
        self.speed = speed

    def load_generation(self, path):
        return load_trajectories(path)

    # Frame layout: best genome's topology on top, the track with the cart(s) below.
    def make_figure(self):
        figure, (topology_axes, track_axes) = plt.subplots(2, 1, figsize=(12, 9), height_ratios=[1.1, 1])
        track_axes.set_xlim(-2.9, 2.9)
        track_axes.set_ylim(-0.35, 1.45)
        track_axes.set_aspect("equal")
        track_axes.axhline(0, color="black", linewidth=1)
        for track_end in (-2.4, 2.4):
            track_axes.axvline(track_end, color="gray", linestyle="--", linewidth=1)
        track_axes.set_xlabel("cart position (m); dashed lines = track ends (episode fails past them)")
        track_axes.set_yticks([])
        self.status_text = track_axes.text(-2.85, 1.42, "", va="top", fontsize=11, family="monospace")
        figure.tight_layout()
        # The topology panel title is set later (per generation), so leave room for it at the top.
        figure.subplots_adjust(top=0.94)
        self.best_artist = None
        return figure, topology_axes, track_axes

    def rows_per_frame(self, metadata):
        return compute_frame_step(metadata["time_step_seconds"], self.fps, self.speed)

    def best_title(self, metadata):
        best_fitness = metadata["fitnesses"][metadata["best_agent"]]
        return (f"generation {metadata['generation']}: best genome (mean fitness {best_fitness:.0f} of "
                f"{metadata['max_steps']} steps)")

    def generation_title(self, metadata):
        best_agent = metadata["best_agent"]
        return (f"generation {metadata['generation']}: best genome (agent {best_agent}, mean fitness "
                f"{metadata['fitnesses'][best_agent]:.0f} of {metadata['max_steps']} steps)")

    # The same cart is reused for every generation's best agent.
    def start_best_episode(self, scene_axes, metadata, rows):
        if self.best_artist is None:
            self.best_artist = CartPoleArtist(scene_axes, BEST_COLOR, 1.0, show_push=True, zorder=3)

    def draw_best_frame(self, metadata, rows, row_index):
        self.best_artist.update(rows, row_index)
        steps_survived = len(rows["timestep"]) - 1
        ended = row_index == steps_survived
        outcome = ("  FELL" if steps_survived < metadata["max_steps"] else "  BALANCED 10 s") if ended else ""
        self.status_text.set_text(f"generation {metadata['generation']:3d}   best agent {metadata['best_agent']}   "
                                  f"episode {self.episode}\n"
                                  f"t = {rows['time_seconds'][row_index]:5.2f} s   "
                                  f"push {rows['push_force'][row_index]:+5.1f} N{outcome}")

    def start_whole_generation(self, scene_axes, metadata, rows_per_agent):
        best_agent = metadata["best_agent"]
        self.artists = [CartPoleArtist(scene_axes, BEST_COLOR if agent == best_agent else OTHER_COLOR,
                                       1.0 if agent == best_agent else 0.35, show_push=agent == best_agent,
                                       zorder=3 if agent == best_agent else 2)
                        for agent in range(len(rows_per_agent))]

    def draw_generation_frame(self, metadata, rows_per_agent, frame_row):
        num_alive = 0
        for agent, artist in enumerate(self.artists):
            last_row = len(rows_per_agent[agent]["timestep"]) - 1
            row_index = min(frame_row, last_row)
            artist.update(rows_per_agent[agent], row_index)
            fell = row_index == last_row and last_row < metadata["max_steps"]
            if fell:
                artist.set_style(FALLEN_COLOR, 0.6 if agent == metadata["best_agent"] else 0.2)
            else:
                num_alive += 1
        num_agents = len(rows_per_agent)
        self.status_text.set_text(f"generation {metadata['generation']:3d}   {num_agents} agents   episode {self.episode}\n"
                                  f"t = {frame_row * metadata['time_step_seconds']:5.2f} s   "
                                  f"still balancing: {num_alive:2d}/{num_agents}")
