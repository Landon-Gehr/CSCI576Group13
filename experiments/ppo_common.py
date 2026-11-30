"""Environment setup and evaluation shared by the PPO experiment commands."""

import random

import gymnasium as gym
import numpy as np
import torch
from torch.distributions import Categorical


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_env(name, max_steps=None):
    options = {} if max_steps is None else {'max_episode_steps': max_steps}
    env = gym.make(name, **options)
    actions = env.action_space
    observations = env.observation_space
    if not isinstance(actions, gym.spaces.Discrete) or actions.start != 0:
        env.close()
        raise ValueError('Baselines require a zero-based discrete action space.')
    if not isinstance(observations, gym.spaces.Box) or len(observations.shape) != 1:
        env.close()
        raise ValueError('Baselines require a one-dimensional Box observation space.')
    return env


def obs_indices(env, requested):
    dimension = env.observation_space.shape[0]
    if requested is None:
        return list(range(dimension))

    try:
        indices = [int(index) for index in requested.split(',')]
    except ValueError as error:
        raise ValueError('Observation indices must be comma-separated integers.') from error
    if len(set(indices)) != len(indices) or any(index < 0 or index >= dimension for index in indices):
        raise ValueError(f'Observation indices must be unique and between 0 and {dimension - 1}.')
    return indices


def tensor_obs(observation, indices):
    selected = np.asarray(observation, dtype=np.float32)[indices]
    return torch.from_numpy(selected).view(1, 1, -1)


@torch.no_grad()
def evaluate(model, env, indices, episodes, seed, stochastic=False):
    """Evaluate a CPU policy on consecutive reset seeds."""
    model.eval()
    if stochastic:
        generator = torch.Generator().manual_seed(seed)

    returns = []
    for offset in range(episodes):
        observation, _ = env.reset(seed=seed + offset)
        state = None
        total_reward = 0.0

        while True:
            logits, _, state = model(tensor_obs(observation, indices), state)
            if stochastic:
                probabilities = Categorical(logits=logits).probs
                action = probabilities.flatten().multinomial(1, generator=generator)
            else:
                action = logits.argmax(dim=-1)
            observation, reward, terminated, truncated, _ = env.step(action.item())
            total_reward += float(reward)
            if terminated or truncated:
                break

        returns.append(total_reward)
    return returns
