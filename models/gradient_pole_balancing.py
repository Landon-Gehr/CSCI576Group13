import argparse
import csv
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from simulations.pole_balancing import PoleBalancingSimulation, DEFAULT_INITIAL_STATE_BOUND


# Gradient-trained baseline for pole balancing: LSTM layer (8) -> tanh feedforward layer (8) -> sigmoid
# output = probability of pushing right. There are no "correct actions" to regress on, so it is trained
# with REINFORCE (policy gradient): like NEAT it only learns from the reward (steps survived).
class PolicyNetwork(torch.nn.Module):
    def __init__(self, num_inputs, hidden_size=8):
        super().__init__()
        self.lstm = torch.nn.LSTM(num_inputs, hidden_size, batch_first=True)
        self.hidden_layer = torch.nn.Linear(hidden_size, hidden_size)
        self.output_layer = torch.nn.Linear(hidden_size, 1)
        self.recurrent_state = None

    # [batch, time, inputs] -> push-right probabilities [batch, time, 1]
    def forward_sequence(self, input_sequences, recurrent_state=None):
        lstm_outputs, recurrent_state = self.lstm(input_sequences, recurrent_state)
        hidden = torch.tanh(self.hidden_layer(lstm_outputs))
        return torch.sigmoid(self.output_layer(hidden)), recurrent_state

    # Model protocol (reset_state / forward), so the trained network is scored by the same Simulation
    # as NEAT genomes. The simulation pushes right when the probability is > 0.5 (deterministic policy).
    def reset_state(self):
        self.recurrent_state = None

    def forward(self, observation):
        with torch.no_grad():
            observation = torch.as_tensor(observation, dtype=torch.float32).view(1, 1, -1)
            outputs, self.recurrent_state = self.forward_sequence(observation, self.recurrent_state)
            return outputs.view(-1).numpy()


# Play batch_size episodes at once with SAMPLED actions (exploration). One simulation object per
# episode; the network runs batched one step at a time. Returns observations [batch, time, inputs],
# actions [batch, time] and alive mask [batch, time] (1 while the episode is still running).
def collect_episodes(model, simulations, rng):
    batch_size = len(simulations)
    observations = np.stack([simulation.reset(rng) for simulation in simulations])
    alive = np.ones(batch_size, dtype=bool)
    observation_history, action_history, alive_history = [], [], []
    recurrent_state = None
    for _ in range(simulations[0].max_steps):
        with torch.no_grad():
            probabilities, recurrent_state = model.forward_sequence(
                torch.as_tensor(observations).unsqueeze(1), recurrent_state)
        actions = (rng.random(batch_size) < probabilities.view(-1).numpy()).astype(np.float32)
        observation_history.append(observations.copy())
        action_history.append(actions)
        alive_history.append(alive.astype(np.float32))
        for index in np.flatnonzero(alive):
            observations[index], _, done = simulations[index].step(actions[index:index + 1])
            if done:
                alive[index] = False
        if not alive.any():
            break
    return (np.stack(observation_history, axis=1), np.stack(action_history, axis=1),
            np.stack(alive_history, axis=1))


# Discounted reward-to-go for every step (reward 1 per step alive), computed backwards in time.
def discounted_returns(alive_mask, discount):
    returns = np.zeros_like(alive_mask)
    running_return = np.zeros(alive_mask.shape[0], dtype=np.float32)
    for step in reversed(range(alive_mask.shape[1])):
        running_return = alive_mask[:, step] + discount * running_return * alive_mask[:, step]
        returns[:, step] = running_return
    return returns


def held_out_fitness(model, observation_mode, max_steps, num_episodes=300, seed=999):
    simulation = PoleBalancingSimulation(num_episodes=num_episodes, max_steps=max_steps,
                                         observation_mode=observation_mode)
    return simulation.run_sim([model], seed=seed)[0]


# REINFORCE: raise the log-probability of actions followed by above-average (normalized) returns.
# The network re-runs on the recorded episodes in one batched pass to get gradients; steps after an
# episode ended are masked out (the LSTM is causal, so padding after the end changes nothing before it).
def train_policy_gradient(observation_mode="partial", hidden_size=8, num_updates=500, batch_size=32,
                          learning_rate=3e-3, discount=0.995, max_steps=1200, seed=0, log_every=25,
                          log_episodes=30):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    simulations = [PoleBalancingSimulation(max_steps=max_steps, observation_mode=observation_mode)
                   for _ in range(batch_size)]
    model = PolicyNetwork(simulations[0].num_inputs, hidden_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    start_time = time.perf_counter()

    training_log = []
    for update in range(1, num_updates + 1):
        observations, actions, alive_mask = collect_episodes(model, simulations, rng)
        returns = discounted_returns(alive_mask, discount)
        valid_returns = returns[alive_mask > 0]
        advantages = (returns - valid_returns.mean()) / (valid_returns.std() + 1e-8)

        probabilities, _ = model.forward_sequence(torch.as_tensor(observations))
        probabilities = probabilities.squeeze(-1).clamp(1e-6, 1 - 1e-6)
        actions, advantages, alive_mask_tensor = (torch.as_tensor(actions), torch.as_tensor(advantages),
                                                  torch.as_tensor(alive_mask))
        log_probabilities = actions * torch.log(probabilities) + (1 - actions) * torch.log(1 - probabilities)
        loss = -(log_probabilities * advantages * alive_mask_tensor).sum() / alive_mask_tensor.sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Training episodes use sampled actions; the logged fitness uses the deterministic policy on fixed episodes.
        if update % log_every == 0 or update == 1:
            row = {"update": update, "loss": loss.item(),
                   "mean_training_steps": float(alive_mask.sum(axis=1).mean()),
                   "evaluation_fitness": held_out_fitness(model, observation_mode, max_steps, log_episodes, seed=123),
                   "elapsed_seconds": time.perf_counter() - start_time}
            training_log.append(row)
            print(f"  update {update:5d}  loss {row['loss']:+.4f}  training episode steps {row['mean_training_steps']:7.1f}  "
                  f"evaluation fitness {row['evaluation_fitness']:7.1f}  {row['elapsed_seconds']:6.0f}s", flush=True)
    return model, training_log


# Save the log as CSV and a plot of steps survived (sampled training episodes and deterministic evaluation).
def save_training_results(training_log, summary, output_directory):
    os.makedirs(output_directory, exist_ok=True)
    with open(os.path.join(output_directory, "training_log.csv"), "w", newline="") as log_file:
        writer = csv.DictWriter(log_file, fieldnames=list(training_log[0]))
        writer.writeheader()
        writer.writerows(training_log)
    with open(os.path.join(output_directory, "summary.json"), "w") as summary_file:
        json.dump(summary, summary_file, indent=1)

    updates = [row["update"] for row in training_log]
    figure, axes = plt.subplots(figsize=(9, 5))
    axes.plot(updates, [row["mean_training_steps"] for row in training_log], marker=".",
              label="training episodes (sampled actions), mean steps")
    axes.plot(updates, [row["evaluation_fitness"] for row in training_log], marker="o", color="tab:red",
              label=f"evaluation fitness (deterministic, {summary['log_episodes']} fixed episodes)")
    axes.axhline(summary["held_out_fitness"], color="gray", linestyle="--",
                 label=f"final held-out fitness (300 episodes) {summary['held_out_fitness']:.1f}")
    axes.axhline(summary["max_steps"], color="black", linestyle=":", label="max steps")
    axes.set_xlabel("policy gradient update (batch of 32 episodes)")
    axes.set_ylabel("steps survived")
    axes.set_title(f"Gradient baseline (REINFORCE), {summary['observation_mode']} observation: LSTM "
                   f"{summary['hidden_size']} -> tanh {summary['hidden_size']} -> sigmoid "
                   f"({summary['num_parameters']} parameters)", fontsize=10)
    axes.grid(alpha=0.3)
    axes.legend(loc="lower right", fontsize=8)
    figure.tight_layout()
    figure.savefig(os.path.join(output_directory, "training_curve.png"), dpi=150)
    plt.close(figure)


# usage: python -m models.gradient_pole_balancing [--observation-mode partial|full] [--updates N] [--output DIR]
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--observation-mode", default="partial", choices=["full", "partial"])
    parser.add_argument("--updates", type=int, default=500)
    parser.add_argument("--hidden-size", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=3e-3)
    parser.add_argument("--discount", type=float, default=0.995)
    parser.add_argument("--max-steps", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", help="default results/gradient_pole_balancing_<observation mode>")
    arguments = parser.parse_args()
    output_directory = arguments.output or f"results/gradient_pole_balancing_{arguments.observation_mode}"

    print(f"Training REINFORCE baseline on pole balancing ({arguments.observation_mode} observation): "
          f"LSTM {arguments.hidden_size} -> tanh {arguments.hidden_size} -> sigmoid", flush=True)
    model, training_log = train_policy_gradient(arguments.observation_mode, arguments.hidden_size, arguments.updates,
                                                arguments.batch_size, arguments.learning_rate, arguments.discount,
                                                arguments.max_steps, arguments.seed)
    model_fitness = held_out_fitness(model, arguments.observation_mode, arguments.max_steps)
    num_parameters = sum(parameter.numel() for parameter in model.parameters())
    print(f"held-out fitness (300 episodes, seed 999): {model_fitness:.1f} of {arguments.max_steps} steps "
          f"({num_parameters} parameters)")

    summary = {"held_out_fitness": model_fitness, "max_steps": arguments.max_steps,
               "observation_mode": arguments.observation_mode, "initial_state_bound": DEFAULT_INITIAL_STATE_BOUND,
               "num_parameters": num_parameters, "hidden_size": arguments.hidden_size, "updates": arguments.updates,
               "batch_size": arguments.batch_size, "learning_rate": arguments.learning_rate,
               "discount": arguments.discount, "seed": arguments.seed, "log_episodes": 30,
               "elapsed_seconds": training_log[-1]["elapsed_seconds"]}
    save_training_results(training_log, summary, output_directory)
    torch.save(model.state_dict(), os.path.join(output_directory, "model.pt"))
    print(f"training_log.csv, summary.json, training_curve.png, model.pt saved in {output_directory}")


if __name__ == "__main__":
    main()
