import argparse
import glob
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
import imageio_ffmpeg

from neat.genome import Genome
from visualizations.topology import plot_genome

# No system ffmpeg on the cluster: imageio-ffmpeg ships a static binary. matplotlib pipes every frame
# straight into it, so no image files are written to disk.
matplotlib.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()


# ---- helpers shared by every replay (and by experiments/maze_movement_stats.py) ----

# Recorded generation files in generation order (numeric: generation_1000 comes after generation_999).
def generation_files(run_directory):
    paths = glob.glob(os.path.join(run_directory, "trajectories", "generation_*.npz"))
    return sorted(paths, key=lambda path: int(os.path.basename(path)[len("generation_"):-len(".npz")]))


# Generations for the "summary" videos: the first and last recorded generation plus num_between
# evenly spaced recorded generations in between (all recorded ones if there are fewer).
def summary_generations(run_directory, num_between=3):
    generations = [int(os.path.basename(path)[len("generation_"):-len(".npz")])
                   for path in generation_files(run_directory)]
    if len(generations) <= num_between + 2:
        return generations
    picked_indices = np.linspace(0, len(generations) - 1, num_between + 2).round().astype(int)
    return [generations[index] for index in sorted(set(picked_indices))]


# Rows of one agent's episode as {column: array}, in time order.
def episode_rows(table, agent, episode):
    selected = (table["agent"] == agent) & (table["episode"] == episode)
    return {name: values[selected] for name, values in table.items()}


# plot_genome makes a figure whose size depends on the genome, so render it to an RGBA image once
# per generation and show that image in the fixed top panel of the video (its own title is the short
# default "N hidden nodes, M enabled connections"; the generation info goes in the panel title).
def topology_image(genome_path):
    figure = plot_genome(Genome.load(genome_path))
    figure.canvas.draw()
    image = np.asarray(figure.canvas.buffer_rgba()).copy()
    plt.close(figure)
    return image


# Which recorded row to show in each video frame: every frame_step-th row, always the final row, then
# the final row repeated for hold_frames so the viewer can see how the episode ended.
def frame_row_indices(num_rows, frame_step, hold_frames):
    indices = list(range(0, num_rows, frame_step))
    if indices[-1] != num_rows - 1:
        indices.append(num_rows - 1)
    return indices + [num_rows - 1] * hold_frames


# Parent class of every simulation's replay (PoleReplay in pole_replay.py, MazeReplay in maze_replay.py).
# It owns what all replays share: finding the recorded generations, the best genome's topology in the
# top panel, choosing frames, writing the MP4, and the three video kinds. A subclass only says how to
# load its recordings and how to draw and label one frame of its simulation (the hook methods below).
# Replays use the recorded STATES: no simulator or network is re-run.
class Replay:
    default_fps = 30
    best_hold_seconds = 1.0
    generation_hold_seconds = 1.0

    def __init__(self, run_directory, episode=0, fps=None, dpi=100):
        self.run_directory = run_directory
        self.episode = episode
        self.fps = fps or self.default_fps
        self.dpi = dpi

    # ---- hooks: every subclass provides these ----

    # Read one generation_GGG.npz -> (table {column: array}, metadata dict).
    def load_generation(self, path):
        raise NotImplementedError

    # Frame layout -> (figure, topology_axes on top, scene_axes for the simulation below).
    def make_figure(self):
        raise NotImplementedError

    # Panel titles above the topology for the two video kinds.
    def best_title(self, metadata):
        raise NotImplementedError

    def generation_title(self, metadata):
        raise NotImplementedError

    # "Best of generations": draw the scene for this generation's best agent, then one frame at a time.
    def start_best_episode(self, scene_axes, metadata, rows):
        raise NotImplementedError

    def draw_best_frame(self, metadata, rows, row_index):
        raise NotImplementedError

    # "Whole generation": draw every agent of the generation, then one frame at a time.
    def start_whole_generation(self, scene_axes, metadata, rows_per_agent):
        raise NotImplementedError

    def draw_generation_frame(self, metadata, rows_per_agent, frame_row):
        raise NotImplementedError

    # ---- optional hooks ----

    # Recorded rows per video frame (1 = every recorded step gets a frame).
    def rows_per_frame(self, metadata):
        return 1

    # Extra styling of the topology panel (e.g. title color on a dark figure).
    def style_topology(self, topology_axes):
        pass

    # ---- shared rendering ----

    def show_topology(self, topology_axes, generation_path, title):
        topology_axes.clear()
        topology_axes.imshow(topology_image(generation_path.replace(".npz", "_best_genome.json")))
        topology_axes.set_axis_off()
        topology_axes.set_title(title, fontsize=13)
        self.style_topology(topology_axes)

    # Video 1: each recorded generation's best agent replaying one episode, generation after generation,
    # with its topology on top -> shows the improvement over training. Returns the number of frames.
    def render_best_of_generations(self, output_path, generations=None):
        figure, topology_axes, scene_axes = self.make_figure()
        num_frames = 0
        writer = FFMpegWriter(fps=self.fps)
        with writer.saving(figure, output_path, self.dpi):
            for path in generation_files(self.run_directory):
                table, metadata = self.load_generation(path)
                if generations is not None and metadata["generation"] not in generations:
                    continue
                rows = episode_rows(table, metadata["best_agent"], self.episode)
                self.show_topology(topology_axes, path, self.best_title(metadata))
                self.start_best_episode(scene_axes, metadata, rows)
                for row_index in frame_row_indices(len(rows["timestep"]), self.rows_per_frame(metadata),
                                                   int(self.best_hold_seconds * self.fps)):
                    self.draw_best_frame(metadata, rows, row_index)
                    writer.grab_frame()
                    num_frames += 1
        plt.close(figure)
        return num_frames

    # Video 2: every agent of one generation on the SAME episode at once (all agents of a generation
    # play the same episodes), until the longest episode ends. Returns the number of frames.
    def render_whole_generation(self, generation, output_path):
        path = os.path.join(self.run_directory, "trajectories", f"generation_{generation:03d}.npz")
        table, metadata = self.load_generation(path)
        rows_per_agent = [episode_rows(table, agent, self.episode) for agent in range(len(metadata["fitnesses"]))]
        figure, topology_axes, scene_axes = self.make_figure()
        self.show_topology(topology_axes, path, self.generation_title(metadata))
        self.start_whole_generation(scene_axes, metadata, rows_per_agent)
        longest_episode = max(len(rows["timestep"]) for rows in rows_per_agent)
        num_frames = 0
        writer = FFMpegWriter(fps=self.fps)
        with writer.saving(figure, output_path, self.dpi):
            for frame_row in frame_row_indices(longest_episode, self.rows_per_frame(metadata),
                                               int(self.generation_hold_seconds * self.fps)):
                self.draw_generation_frame(metadata, rows_per_agent, frame_row)
                writer.grab_frame()
                num_frames += 1
        plt.close(figure)
        return num_frames

    def best_output_path(self, video_directory):
        return os.path.join(video_directory, f"best_of_generations_episode{self.episode}.mp4")

    def generation_output_path(self, video_directory, generation):
        return os.path.join(video_directory, f"generation_{generation:03d}_episode{self.episode}.mp4")

    # Video 3 ("summary"): best of generations + whole-generation videos of the first, last and 3 evenly
    # spaced recorded generations. Returns [(path, number of frames)].
    def render_summary(self, video_directory):
        saved = [(self.best_output_path(video_directory), None)]
        saved[0] = (saved[0][0], self.render_best_of_generations(saved[0][0]))
        for generation in summary_generations(self.run_directory):
            path = self.generation_output_path(video_directory, generation)
            saved.append((path, self.render_whole_generation(generation, path)))
        return saved


# The right Replay subclass for a run, from the simulation named in RUN_DIR/run_config.json. Runs made
# without train.py (e.g. the stage 6 test run) have no run_config.json: then the recording itself
# tells (maze recordings store their walls, pole recordings their pole length).
def make_replay(run_directory, episode=0, fps=None, dpi=100, speed=1.0):
    config_path = os.path.join(run_directory, "run_config.json")
    if os.path.exists(config_path):
        with open(config_path) as config_file:
            simulation_name = json.load(config_file)["arguments"]["simulation"]
    else:
        recorded_keys = np.load(generation_files(run_directory)[0]).files
        simulation_name = "maze" if "walls" in recorded_keys else "pole_balancing" if "pole_length" in recorded_keys else None
    if simulation_name == "maze":
        from visualizations.maze_replay import MazeReplay
        return MazeReplay(run_directory, episode, fps, dpi)
    if simulation_name == "pole_balancing":
        from visualizations.pole_replay import PoleReplay
        return PoleReplay(run_directory, episode, fps, dpi, speed)
    raise ValueError(f"no replay for simulation {simulation_name!r}")


# usage:
#   python -m visualizations.replay RUN_DIR best-of-generations [--episode 0] [--generations 0 5 10]
#   python -m visualizations.replay RUN_DIR generation --generation 12 [--episode 0]
#   python -m visualizations.replay RUN_DIR summary   (best of generations + whole-generation videos of the
#       first, last and 3 evenly spaced recorded generations, all in one call)
# options: --fps (pole default 60; maze = moves per second, default 10) --speed 1.0 (pole only, 2.0 = twice
# real time) --dpi 100 --output path.mp4. Pole or maze is read from RUN_DIR/run_config.json.
# Default output: RUN_DIR/videos/best_of_generations_episode<E>.mp4 or generation_<G>_episode<E>.mp4
def main():
    parser = argparse.ArgumentParser(description="Render MP4 replays from recorded trajectories (pole balancing, maze).")
    parser.add_argument("run_directory")
    parser.add_argument("video", choices=["best-of-generations", "generation", "summary"])
    parser.add_argument("--generation", type=int, help="which generation for the 'generation' video")
    parser.add_argument("--generations", type=int, nargs="+", help="subset of generations for best-of-generations")
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--fps", type=int)
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--dpi", type=int, default=100)
    parser.add_argument("--output")
    arguments = parser.parse_args()

    video_directory = os.path.join(arguments.run_directory, "videos")
    os.makedirs(video_directory, exist_ok=True)
    replay = make_replay(arguments.run_directory, arguments.episode, arguments.fps, arguments.dpi, arguments.speed)
    if arguments.video == "summary":
        saved = replay.render_summary(video_directory)
    elif arguments.video == "best-of-generations":
        output_path = arguments.output or replay.best_output_path(video_directory)
        saved = [(output_path, replay.render_best_of_generations(output_path, arguments.generations))]
    else:
        if arguments.generation is None:
            parser.error("the 'generation' video needs --generation N")
        output_path = arguments.output or replay.generation_output_path(video_directory, arguments.generation)
        saved = [(output_path, replay.render_whole_generation(arguments.generation, output_path))]
    for output_path, num_frames in saved:
        print(f"saved {output_path} ({num_frames} frames, {num_frames / replay.fps:.1f} s at {replay.fps} fps)")


if __name__ == "__main__":
    main()
