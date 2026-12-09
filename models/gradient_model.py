import argparse
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from simulations.sequence_xor import SequenceXorSimulation, MemorylessXorOracle


# Baseline trained with ordinary backpropagation (no evolution), to check how well a small fixed
# network can do on the same task: LSTM layer (4 units) -> tanh feedforward layer (4) -> sigmoid output.
class GradientBaseline(torch.nn.Module):
    def __init__(self, num_inputs, num_outputs, hidden_size=4):
        super().__init__()
        self.lstm = torch.nn.LSTM(num_inputs, hidden_size, batch_first=True)
        self.hidden_layer = torch.nn.Linear(hidden_size, hidden_size)
        self.output_layer = torch.nn.Linear(hidden_size, num_outputs)
        self.recurrent_state = None

    # Whole sequences at once for training: [batch, time, inputs] -> [batch, time, outputs].
    def forward_sequence(self, input_sequences, recurrent_state=None):
        lstm_outputs, recurrent_state = self.lstm(input_sequences, recurrent_state)
        hidden = torch.tanh(self.hidden_layer(lstm_outputs))
        return torch.sigmoid(self.output_layer(hidden)), recurrent_state

    # reset_state / forward implement the same "model protocol" as the NEAT Model, so the trained
    # network is scored by exactly the same Simulation code (one observation per call).
    def reset_state(self):
        self.recurrent_state = None

    def forward(self, observation):
        with torch.no_grad():
            observation = torch.as_tensor(observation, dtype=torch.float32).view(1, 1, -1)
            outputs, self.recurrent_state = self.forward_sequence(observation, self.recurrent_state)
            return outputs.view(-1).numpy()


# Build a training batch by asking the simulation for random episodes, so the data is exactly the
# task NEAT is scored on. Shorter sequences are zero-padded at the end; mask marks the real steps.
def make_training_batch(simulation, rng, batch_size):
    max_length = simulation.max_length
    inputs = np.zeros((batch_size, max_length, simulation.num_inputs), dtype=np.float32)
    targets = np.zeros((batch_size, max_length, simulation.num_outputs), dtype=np.float32)
    mask = np.zeros((batch_size, max_length), dtype=np.float32)
    for batch_index in range(batch_size):
        simulation.reset(rng)
        sequence_length = simulation.sequence_length
        inputs[batch_index, :sequence_length] = simulation.input_bits
        targets[batch_index, :sequence_length, 0] = simulation.running_counts / max_length
        mask[batch_index, :sequence_length] = 1.0
    return torch.as_tensor(inputs), torch.as_tensor(targets), torch.as_tensor(mask)


# Held-out score with the same settings as the stage 4 NEAT test (seed 999, 300 episodes).
def held_out_fitness(model, num_episodes=300, seed=999):
    return SequenceXorSimulation(num_episodes=num_episodes).run_sim([model], seed=seed)[0]


# Adam on masked mean squared error of the scaled running count, evaluated periodically on held-out episodes.
def train_gradient_baseline(hidden_size=4, num_steps=3000, batch_size=64, learning_rate=0.01, seed=0,
                            log_every=250):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    simulation = SequenceXorSimulation()
    model = GradientBaseline(simulation.num_inputs, simulation.num_outputs, hidden_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    training_log = []
    for step in range(1, num_steps + 1):
        inputs, targets, mask = make_training_batch(simulation, rng, batch_size)
        predictions, _ = model.forward_sequence(inputs)
        squared_errors = ((predictions - targets) ** 2).sum(-1)
        loss = (squared_errors * mask).sum() / mask.sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % log_every == 0 or step == 1:
            training_log.append({"step": step, "loss": loss.item(), "held_out_fitness": held_out_fitness(model)})
            print(f"  step {step:5d}  loss {loss.item():.5f}  held-out fitness {training_log[-1]['held_out_fitness']:.4f}")
    return model, training_log


# Save the training log as CSV and a two-panel plot: loss (log scale) and held-out fitness vs step.
def save_training_results(training_log, summary, output_directory):
    os.makedirs(output_directory, exist_ok=True)
    with open(os.path.join(output_directory, "training_log.csv"), "w", newline="") as log_file:
        writer = csv.DictWriter(log_file, fieldnames=list(training_log[0]))
        writer.writeheader()
        writer.writerows(training_log)
    with open(os.path.join(output_directory, "summary.json"), "w") as summary_file:
        json.dump(summary, summary_file, indent=1)

    steps = [row["step"] for row in training_log]
    figure, (loss_axes, fitness_axes) = plt.subplots(1, 2, figsize=(11, 4))
    loss_axes.semilogy(steps, [row["loss"] for row in training_log], marker="o")
    loss_axes.set_xlabel("training step")
    loss_axes.set_ylabel("masked MSE loss (log scale)")
    loss_axes.grid(alpha=0.3)
    fitness_axes.plot(steps, [row["held_out_fitness"] for row in training_log], marker="o", color="tab:red",
                      label="gradient baseline")
    fitness_axes.axhline(summary["memoryless_oracle_fitness"], color="gray", linestyle="--",
                         label="memoryless oracle")
    fitness_axes.axhline(1.0, color="black", linestyle=":", label="perfect")
    fitness_axes.set_xlabel("training step")
    fitness_axes.set_ylabel("held-out fitness (300 episodes, seed 999)")
    fitness_axes.grid(alpha=0.3)
    fitness_axes.legend(loc="lower right", fontsize=8)
    figure.suptitle(f"Gradient baseline: LSTM {summary['hidden_size']} -> tanh {summary['hidden_size']} -> "
                    f"sigmoid ({summary['num_parameters']} parameters)")
    figure.tight_layout()
    figure.savefig(os.path.join(output_directory, "training_curve.png"), dpi=150)


# usage: python -m models.gradient_model [--steps N] [--hidden-size H] [--seed S] [--output DIR]
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--hidden-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default="results/gradient_baseline")
    arguments = parser.parse_args()

    print(f"Training gradient baseline (LSTM {arguments.hidden_size} -> tanh {arguments.hidden_size} -> sigmoid)")
    model, training_log = train_gradient_baseline(arguments.hidden_size, arguments.steps, learning_rate=arguments.learning_rate,
                                    seed=arguments.seed)
    model_fitness = held_out_fitness(model)
    memoryless_fitness = held_out_fitness(MemorylessXorOracle(5))
    num_parameters = sum(parameter.numel() for parameter in model.parameters())
    print(f"held-out fitness (300 episodes, seed 999): gradient baseline {model_fitness:.4f} "
          f"({num_parameters} parameters), memoryless oracle {memoryless_fitness:.4f}, perfect 1.0")

    summary = {"held_out_fitness": model_fitness, "memoryless_oracle_fitness": memoryless_fitness,
               "num_parameters": num_parameters, "hidden_size": arguments.hidden_size, "steps": arguments.steps,
               "learning_rate": arguments.learning_rate, "seed": arguments.seed}
    save_training_results(training_log, summary, arguments.output)
    torch.save(model.state_dict(), os.path.join(arguments.output, "model.pt"))
    print(f"training_log.csv, summary.json, training_curve.png, model.pt saved in {arguments.output}")


if __name__ == "__main__":
    main()
