"""CPU rollout collection and PPO updates for feedforward and recurrent policies."""

import csv
from copy import deepcopy
from dataclasses import dataclass, field
from math import ceil
from pathlib import Path
from types import SimpleNamespace
import time

import lightning.pytorch as pl
import numpy as np
import torch
from torch.distributions import Categorical
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

from models.model import ActorCritic

from .ppo_common import evaluate, make_env, tensor_obs

VALIDATION_REWARD = 'eval/reward'


@dataclass
class Trajectory:
    observations: torch.Tensor
    actions: torch.Tensor
    log_probs: torch.Tensor
    advantages: torch.Tensor
    targets: torch.Tensor
    reward: float


@dataclass
class EpisodeBuffer:
    observations: list[torch.Tensor] = field(default_factory=list)
    actions: list[int] = field(default_factory=list)
    log_probs: list[float] = field(default_factory=list)
    values: list[float] = field(default_factory=list)
    rewards: list[float] = field(default_factory=list)


def _finish_trajectory(data, next_value, gamma, gae_lambda, reward_scale):
    advantages = []
    advantage = 0.0
    for reward, value in zip(reversed(data.rewards), reversed(data.values)):
        delta = reward_scale * reward + gamma * next_value - value
        advantage = delta + gamma * gae_lambda * advantage
        advantages.append(advantage)
        next_value = value

    advantages = torch.tensor(list(reversed(advantages)), dtype=torch.float32)
    return Trajectory(
        observations=torch.stack(data.observations),
        actions=torch.tensor(data.actions),
        log_probs=torch.tensor(data.log_probs, dtype=torch.float32),
        advantages=advantages,
        targets=advantages + torch.tensor(data.values, dtype=torch.float32),
        reward=sum(data.rewards),
    )


def _batch_states(states):
    """Batch recurrent state tensors, filling newly reset slots with zeros."""
    first_state = next((state for state in states if state is not None), None)
    if first_state is None:
        return None
    if isinstance(first_state, tuple):
        return tuple(
            _batch_states([None if state is None else state[index] for state in states])
            for index in range(len(first_state))
        )
    zero = torch.zeros_like(first_state)
    return torch.cat([zero if state is None else state for state in states], dim=1)


def _slice_state(state, position):
    """Extract one environment's state from a recurrent batch."""
    if isinstance(state, tuple):
        return tuple(_slice_state(part, position) for part in state)
    return state[:, position:position + 1, :].clone()


@torch.no_grad()
def collect_episodes(policy, envs, indices, first_seed, episode_count, gamma, gae_lambda, reward_scale):
    """Collect complete episodes with batched policy inference and reused env slots."""
    if episode_count < 1 or not envs:
        return []

    slot_count = min(len(envs), episode_count)
    if slot_count == 1:
        return [
            collect_episode(policy, envs[0], indices, first_seed + offset, gamma, gae_lambda, reward_scale)
            for offset in range(episode_count)
        ]

    observations = [None] * slot_count
    states = [None] * slot_count
    buffers = [EpisodeBuffer() for _ in range(slot_count)]
    episode_offsets = list(range(slot_count))
    active = set(range(slot_count))
    collected = [None] * episode_count
    started = slot_count

    for slot in range(slot_count):
        observations[slot], _ = envs[slot].reset(seed=first_seed + slot)

    def batch_inputs(slots):
        batch = np.stack([np.asarray(observations[slot], dtype=np.float32)[indices] for slot in slots])
        return torch.from_numpy(batch).unsqueeze(1)

    while active:
        slots = sorted(active)
        inputs = batch_inputs(slots)
        logits, values, next_states = policy(inputs, _batch_states([states[slot] for slot in slots]))
        distribution = Categorical(logits=logits[:, 0, :])
        actions = distribution.sample()
        log_probs = distribution.log_prob(actions)

        action_values = actions.tolist()
        log_prob_values = log_probs.tolist()
        value_values = values[:, 0].tolist()
        finished = []

        for position, slot in enumerate(slots):
            if next_states is not None:
                states[slot] = _slice_state(next_states, position)

            data = buffers[slot]
            data.observations.append(inputs[position, 0])
            data.actions.append(action_values[position])
            data.log_probs.append(log_prob_values[position])
            data.values.append(value_values[position])

            observation, reward, terminated, truncated, _ = envs[slot].step(action_values[position])
            data.rewards.append(float(reward))
            observations[slot] = observation
            if terminated or truncated:
                finished.append((slot, terminated))

        # A time-limit truncation ends a live trajectory, so bootstrap from its final observation.
        truncated_slots = [slot for slot, terminated in finished if not terminated]
        bootstrap_values = {}
        if truncated_slots:
            _, terminal_values, _ = policy(
                batch_inputs(truncated_slots), _batch_states([states[slot] for slot in truncated_slots])
            )
            bootstrap_values = dict(zip(truncated_slots, terminal_values[:, 0].tolist()))

        for slot, terminated in finished:
            next_value = 0.0 if terminated else bootstrap_values[slot]
            collected[episode_offsets[slot]] = _finish_trajectory(
                buffers[slot], next_value, gamma, gae_lambda, reward_scale
            )

            if started < episode_count:
                observations[slot], _ = envs[slot].reset(seed=first_seed + started)
                buffers[slot] = EpisodeBuffer()
                episode_offsets[slot] = started
                states[slot] = None
                started += 1
            else:
                active.remove(slot)
                observations[slot] = None
                states[slot] = None

    return collected


@torch.no_grad()
def collect_episode(policy, env, indices, seed, gamma, gae_lambda, reward_scale):
    """Collect one episode using the original action sampling order."""
    observation, _ = env.reset(seed=seed)
    state = None
    data = EpisodeBuffer()

    while True:
        inputs = tensor_obs(observation, indices)
        logits, value, state = policy(inputs, state)
        distribution = Categorical(logits=logits)
        action = distribution.sample()
        action_index = action.item()
        observation, reward, terminated, truncated, _ = env.step(action_index)

        data.observations.append(inputs.flatten())
        data.actions.append(action_index)
        data.log_probs.append(distribution.log_prob(action).item())
        data.values.append(value.item())
        data.rewards.append(float(reward))
        if terminated or truncated:
            break

    next_value = 0.0 if terminated else policy(tensor_obs(observation, indices), state)[1].item()
    return _finish_trajectory(data, next_value, gamma, gae_lambda, reward_scale)


class PPOModule(pl.LightningModule):
    """One training batch collects complete episodes and runs multiple PPO passes."""

    def __init__(self, config, indices, actions):
        super().__init__()
        self.save_hyperparameters()
        self.options = SimpleNamespace(**config)
        self.indices = indices
        self.model = ActorCritic(len(indices), actions, config['hidden'], config['model'])
        self.automatic_optimization = False

        # Keep the rollout snapshot out of module traversal, device moves, and checkpoints.
        object.__setattr__(self, '_cpu_policy', None)
        self.train_envs = []
        self.validation_env = None
        self.episodes = 0
        self.environment_steps = 0
        self.training_seconds = 0.0
        self._training_csv = None

    def forward(self, x, state=None):
        return self.model(x, state)

    def configure_optimizers(self):
        return torch.optim.Adam(self.model.parameters(), lr=self.options.lr)

    def train_dataloader(self):
        # Reload each epoch so the last validation interval can have fewer batches.
        batches = ceil(self.options.episodes / self.options.batch_episodes)
        interval = self.options.check_every
        remaining = batches - self.current_epoch * interval
        return DataLoader(
            range(min(interval, remaining)), batch_size=1,
            generator=torch.Generator().manual_seed(self.options.seed),
        )

    def val_dataloader(self):
        return DataLoader(
            range(1), batch_size=1, generator=torch.Generator().manual_seed(self.options.eval_seed)
        )

    def setup(self, stage):
        object.__setattr__(self, '_cpu_policy', deepcopy(self.model).cpu().eval())

    def on_train_start(self):
        options = self.options
        env_count = min(getattr(options, 'num_envs', 1), options.batch_episodes, options.episodes)
        for _ in range(env_count):
            self.train_envs.append(make_env(options.env, options.max_steps))
        torch.manual_seed(options.seed + 1)

        self._training_csv = (Path(options.out) / 'training.csv').open('w', newline='')
        self._training_writer = csv.writer(self._training_csv)
        self._training_writer.writerow([
            'episodes', 'environment_steps', 'mean_training_reward', 'loss', 'training_seconds'
        ])
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        self._start = time.perf_counter()

    def _sync_cpu_policy(self):
        self._cpu_policy.load_state_dict(self.model.state_dict())

    def training_step(self, batch, batch_idx):
        options = self.options
        self._sync_cpu_policy()
        episode_count = min(options.batch_episodes, options.episodes - self.episodes)
        trajectories = collect_episodes(
            self._cpu_policy, self.train_envs, self.indices,
            options.seed + self.episodes, episode_count,
            options.gamma, options.gae_lambda, options.reward_scale,
        )
        metrics = self._update_policy(trajectories)

        self.episodes += episode_count
        self.environment_steps += sum(len(trajectory.actions) for trajectory in trajectories)
        reward = sum(trajectory.reward for trajectory in trajectories) / episode_count
        self._training_writer.writerow([
            self.episodes, self.environment_steps, reward, metrics['train/loss'].item(),
            time.perf_counter() - self._start,
        ])
        self._training_csv.flush()

        self.log_dict(metrics, on_step=True, batch_size=1)
        self.log('train/reward', reward, on_step=True, prog_bar=True, batch_size=1)
        self.log('train/episodes', float(self.episodes), on_step=True, prog_bar=True, batch_size=1)
        self.log('train/environment_steps', float(self.environment_steps), on_step=True, batch_size=1)

    def _update_policy(self, trajectories):
        options = self.options

        def padded(field):
            return pad_sequence(
                [getattr(trajectory, field) for trajectory in trajectories], batch_first=True
            ).to(self.device)

        lengths = [len(trajectory.actions) for trajectory in trajectories]
        mask = pad_sequence([torch.ones(length, dtype=torch.bool) for length in lengths],
                            batch_first=True).to(self.device)
        observations = padded('observations')
        actions = padded('actions')[mask]
        old_log_probs = padded('log_probs')[mask]
        targets = padded('targets')[mask]
        advantages = padded('advantages')[mask]
        advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)

        optimizer = self.optimizers()
        for _ in range(options.epochs):
            logits, values, _ = self.model(observations)
            distribution = Categorical(logits=logits[mask])
            ratio = (distribution.log_prob(actions) - old_log_probs).exp()
            clipped_ratio = ratio.clamp(1 - options.clip, 1 + options.clip)
            actor_loss = -torch.minimum(ratio * advantages, clipped_ratio * advantages).mean()
            critic_loss = (values[mask] - targets).square().mean()
            entropy = distribution.entropy().mean()
            loss = actor_loss + 0.5 * critic_loss - options.entropy_coef * entropy

            optimizer.zero_grad()
            self.manual_backward(loss)
            torch.nn.utils.clip_grad_norm_(self.model.policy_params(), 0.5)
            torch.nn.utils.clip_grad_norm_(self.model.value_params(), 0.5)
            optimizer.step()

        return {
            'train/loss': loss.detach(),
            'train/actor_loss': actor_loss.detach(),
            'train/critic_loss': critic_loss.detach(),
            'train/entropy': entropy.detach(),
        }

    def on_validation_start(self):
        if self.validation_env is None:
            self.validation_env = make_env(self.options.env, self.options.max_steps)
        self._sync_cpu_policy()

    def validation_step(self, batch, batch_idx):
        options = self.options
        scores = evaluate(
            self._cpu_policy, self.validation_env, self.indices,
            options.stop_eval_episodes, options.eval_seed + options.eval_episodes,
        )
        reward = torch.tensor(sum(scores) / len(scores), dtype=torch.float64, device=self.device)
        self.log(VALIDATION_REWARD, reward, prog_bar=True, batch_size=1)

    def on_train_end(self):
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        self.training_seconds = time.perf_counter() - self._start

    def teardown(self, stage):
        self.close()

    def close(self):
        for env in self.train_envs:
            env.close()
        self.train_envs = []
        for name in ('validation_env', '_training_csv'):
            resource = getattr(self, name)
            if resource is not None:
                resource.close()
                setattr(self, name, None)
