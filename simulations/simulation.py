import numpy as np


# Parent class for every task. A concrete simulation only defines reset/step/get_state;
# this class runs the episodes and turns rewards into one fitness per model.
# Any "model" works as long as it has reset_state() and forward(observation) -> numpy outputs.
class Simulation:
    # Concrete simulations set these so genomes/models can be sized to fit the task.
    num_inputs = None
    num_outputs = None

    def __init__(self, num_episodes=1, max_steps=1000, record_trajectories=False):
        self.num_episodes = num_episodes
        self.max_steps = max_steps
        self.record_trajectories = record_trajectories
        self.trajectories = []

    # ---- methods a concrete simulation must implement ----

    # Start a new episode using rng for any randomness; return the first observation.
    def reset(self, rng):
        raise NotImplementedError

    # Apply the model's raw output; return (next_observation, reward, done).
    def step(self, model_output):
        raise NotImplementedError

    # Return a numpy vector describing the current state (only used when recording trajectories).
    def get_state(self):
        raise NotImplementedError

    # ---- generic episode loop ----

    # Run one episode: reset memory and environment, then observe -> act -> reward until done.
    def run_episode(self, model, rng):
        model.reset_state()
        observation = self.reset(rng)
        episode_return = 0.0
        recorded_states = [self.get_state()] if self.record_trajectories else None

        for _ in range(self.max_steps):
            model_output = model.forward(observation)
            # A diverged network (e.g. a relu/identity RNN loop over a long sequence overflows to inf,
            # then NaN) outputs 0 instead of NaN: it just scores badly, and NaN never reaches the fitness
            # (or a NaN pole state that never counts as fallen). +-inf is kept: the maze oracle uses -inf.
            if np.any(np.isnan(model_output)):
                model_output = np.where(np.isnan(model_output), 0.0, model_output)
            observation, reward, done = self.step(model_output)
            episode_return += reward
            if recorded_states is not None:
                recorded_states.append(self.get_state())
            if done:
                break

        trajectory = np.array(recorded_states) if recorded_states is not None else None
        return episode_return, trajectory

    # Fitness of one model = mean return over num_episodes episodes generated from seed.
    def evaluate(self, model, seed=0):
        rng = np.random.default_rng(seed)
        episode_returns = []
        episode_trajectories = []
        for _ in range(self.num_episodes):
            episode_return, trajectory = self.run_episode(model, rng)
            episode_returns.append(episode_return)
            episode_trajectories.append(trajectory)
        return float(np.mean(episode_returns)), episode_trajectories

    # Evaluate a list of models; every model uses the same seed so all see identical episodes.
    def run_sim(self, models, seed=0):
        fitnesses = []
        self.trajectories = []
        for model in models:
            fitness, episode_trajectories = self.evaluate(model, seed)
            fitnesses.append(fitness)
            if self.record_trajectories:
                self.trajectories.append(episode_trajectories)
        return fitnesses
