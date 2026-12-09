# CSCI576Group13

CSCI 576 Deep Learning Fall 2026 Project

## NEAT: NeuroEvolution of Augmenting Topologies

A custom implementation of **NeuroEvolution of Augmenting Topologies (NEAT)** using PyTorch.

The project evolves neural network architectures and weights with a genetic algorithm. Networks are built from feedforward (FFNN), recurrent (RNN) and long short-term memory (LSTM) cells. The implementation is tested on three simulations: a sequence-XOR memory task, pole balancing (full and partial observation) and random mazes.

## Getting Started

### 1. Install Conda

If you do not already have Conda installed, install [Miniconda](https://docs.conda.io/projects/miniconda/en/latest/) or [Anaconda](https://www.anaconda.com/download).

### 2. Clone the Repository

```bash
git clone https://github.com/Landon-Gehr/CSCI576Group13.git
cd CSCI576Group13
```

### 3. Create the Conda Environment

The project includes an `environment.yaml` file containing
the dependencies required to run the project.

From the project root directory, create the environment with:

```bash
conda env create -f environment.yaml
```

This creates a Conda environment using the dependencies
and environment name specified in `environment.yml`.

### 4. Activate the Environment

After creating the environment,
activate it using the environment name specified by the `name` field in `environment.yml`:

```bash
conda activate neat-env
```

## Updating the Environment

If any new packages are added to the conda environment,
update the environment.yaml file with:

```bash
conda env export --name neat-env --no-builds > environment.yaml
```

to pin the exact package version.

## Code structure: classes and relationships

```
neat/
  NEAT ──has── NeatConfig, GenomeConfig, InnovationTracker, [Genome], [Species]
   │           uses a Simulation + an evaluate function (serial, or MpiEvaluator.evaluate)
  Genome ──has── {NodeGene}, {ConnectionGene}; mutation asks the InnovationTracker for numbers
  Species ──refers to── its member Genomes + a representative Genome
  ParallelPopulations ──has── P × NEAT, ParallelConfig; uses merge_trackers() at every global sync
  MpiEvaluator          one population evaluated over MPI (static split)

models/
  compile_genome(Genome) ──builds──▶ Model ──has── [CellGroup]   (cells.py holds the cell equations)
  RandomPolicy, GradientBaseline, PolicyNetwork      (other "models" with the same reset_state()/forward())

simulations/
  Simulation (abstract: reset / step / get_state; run_episode / evaluate / run_sim)
     ├── SequenceXorSimulation   (memory test task)
     ├── PoleBalancingSimulation
     └── MazeSimulation
  reference controllers (oracles, wall follower, balancing rule): plain model-protocol classes

visualizations/
  Replay (replay.py: finds recordings, topology panel, frame choice, MP4 writing, 3 video kinds)
     ├── PoleReplay (pole_replay.py, draws carts with CartPoleArtist)
     └── MazeReplay (maze_replay.py, draws mazes with MazeAgentArtist)
  topology.py (plot_genome), training_curve.py (learning curves): function modules

experiments/   scripts: train.py (one population), train_parallel.py (parallel populations),
               Slurm batch files, configs/
```

The link between packages is the **model protocol**: anything with `reset_state()` and
`forward(observation)` can be run by any `Simulation`. Compiled genomes, random agents, gradient
baselines and hand-written oracles are therefore all scored the same way.

### UML class diagram

> *Placeholder: the UML class diagram will be added here as `docs/uml.png`.*

<!-- ![UML class diagram](docs/uml.png) -->

### Changes from the original plan (`docs/project_plan.tex`, `docs/architecture.tex`)

- **Same:** `NEAT`, `Genome`/`GenomeConfig`, `Species`, `InnovationTracker`, `NodeGene`/`ConnectionGene`,
  `Simulation` → `MazeSimulation` / `PoleBalancingSimulation`, the compiler, `Replay` as the parent of the replays.
- **Renamed / reshaped:** the planned "compiled controller" is `Model` + `CellGroup`; `mutate_structure()` is
  split into add-connection / add-node / toggle / cell-type / activation mutations; `serialize()` is
  `save`/`load`/`to_dict`; `get_node_innovation()` is `get_split_node_id()`; the simulation's
  `get_observations()`/`is_done()` are folded into `step()` (returns observation, reward, done);
  `set_trajectory_method()` is a recording flag.
- **New:** `SequenceXorSimulation`, `NeatConfig`, `MpiEvaluator`, `ParallelPopulations`/`ParallelConfig`/
  `merge_trackers`, `RandomPolicy`, gradient baselines (supervised LSTM for XOR, REINFORCE for pole
  balancing, instead of the planned PPO files), `PoleReplay`/`MazeReplay`.
- **Not classes:** the plan's `TopologyVisualization` is a function module; `evaluate.py` is empty (held-out
  evaluation happens inside the training scripts).

## How the NEAT algorithm is implemented

**Initial population.** Every genome has the same minimal topology: each input wired directly to each
output, no hidden nodes (standard NEAT; `initial_hidden_nodes = k` adds k fully wired LSTM nodes). The
weights differ per genome: connections and the output nodes' biases / self-recurrent weights are drawn
from N(0, 1). So: same structure, different weights, shared innovation numbers. (`--initial-genome`
instead seeds the population with one exact copy of a saved genome plus mutated copies.)

**Each generation:** evaluate every genome (all genomes see the same episodes; new seed every
generation) → speciate → reproduce.

**Speciation.** A genome joins the first species whose representative is within the compatibility
threshold, otherwise it starts a new species. Distance = 1.0 × (disjoint connections + disjoint hidden
nodes) / genome size + 0.5 × mean |weight difference| of shared connections + 1.0 × number of shared
hidden nodes with different cell types. The threshold starts at 3.0 and moves by ±0.1 each generation to
keep about 8 species (minimum 0.3). Each species' representative for the next generation is its best member.

**Selection and reproduction.**
- A species whose best fitness has not improved for 15 generations is removed, except the 2 best species.
- Offspring per species are proportional to the species' **mean** fitness (shifted so the worst genome
  is 0): NEAT's "adjusted fitness", so a big species cannot take over just by being big.
- Within a species only the **top 30%** (at least 1) may be parents; the other 70% get no children.
- **1 elite** per species (its best genome) is copied unchanged.
- Every other child: **75%** crossover of two parents drawn from the top 30% of the **same species**
  (no crossover between species), **25%** a copy of one parent. **Every non-elite child is then mutated.**

**Mutation** (each type applied independently to a child with this probability):

| mutation | probability | what it does |
|---|---|---|
| weights | 0.8 | each parameter: perturbed by N(0, 0.2) with probability 0.1, replaced by N(0, 1) with probability 0.02, clipped to ±8 |
| add connection | 0.3 | random new connection; refused if it would create a cycle |
| add node | 0.1 | split a connection A→B into A→new→B (A→new weight 1, new→B keeps the old weight, old one disabled); random cell type and activation; at most 32 hidden nodes |
| toggle connection | 0.05 | enable / disable one connection (this is how connections are "removed") |
| change cell type | 0.05 | one hidden node becomes FFNN / RNN / LSTM |
| change activation | 0.05 | one hidden node gets tanh / sigmoid / relu / identity |

**Innovation numbers.** One tracker per population for the whole run: the same (source, target)
connection always gets the same number, and splitting the same connection gives the same new node id,
so identical structural changes in different genomes line up. Crossover uses this: genes with the same
innovation number take their values from a random parent; genes only the fitter parent has are kept,
the other parent's extra genes are dropped (keeps the child acyclic); a gene disabled in either parent
stays disabled with 75% probability. Speciation counts disjoint genes by innovation number too.

**Compiling a genome into a network** (`models/compiler.py`). Validate (no cycles, no bad references) →
give every node a level = longest enabled path from any input → group nodes by (level, cell type,
activation) and build one dense weight matrix per group (disabled connections left out). The forward
pass writes the inputs into one vector of node values, then evaluates the groups in level order, one
matrix multiply each, so a signal crosses the whole network in one timestep.

**Equations** (Σ = over the node's incoming connections, current timestep):
- FFNN: y = f(Σ w·x + b). Output nodes are always FFNN (sigmoid by default, identity for the maze).
- RNN: h_t = f(Σ w·x + u·h_{t−1} + b). The recurrence is **only the node's own previous output**
  (u = self-recurrent weight); there are no recurrent connections between different nodes.
- LSTM: standard gates i, f, g, o, each with its own incoming weights, bias and scalar self-recurrent
  weight on h_{t−1}; c_t = f⊙c_{t−1} + i⊙g, h_t = o⊙tanh(c_t).
- Every gene stores 4 parameter slots (one per LSTM gate); FFNN / RNN use the first. That makes
  cell-type mutation and crossover trivial. Recurrent state is reset to zero at the start of every
  episode. Checked against `torch.nn.LSTMCell` in the stage 2 test.

## Simulations (`simulations/`)

Every task is a `Simulation` subclass that only defines `reset(rng)` (start an episode, return the
first observation), `step(model_output)` (return the next observation, a reward, and whether the episode
is done) and `get_state()` (only for recording). The parent runs the loop: reset the network's recurrent
state → observe → forward pass → step, once per time step, until the episode ends or `max_steps` is
reached. **Fitness = the mean episode return over `num_episodes` episodes.** All genomes evaluated with
the same seed see exactly the same episodes. A NaN network output is replaced by 0, so a diverged
network just scores badly. Pick a task with `--simulation`, and set its options in the `"simulation"`
part of a `--config` JSON (`experiments/configs/`).

### Sequence XOR count (`sequence_xor`, `simulations/sequence_xor.py`)

A memory task: the network sees one pair of random bits per time step and must output how many of the
pairs so far had a XOR b = 1. The count is never in the input, so it has to be kept in memory.

| | |
|---|---|
| Episode | a random sequence of `min_length`..`max_length` bit pairs (default 3–5; the parallel runs use 5–100). With `one_length_per_evaluation` one length is drawn per evaluation, so evaluations differ in cost. |
| Inputs (2) | the current bits a, b ∈ {0, 1} |
| Output (1) | sigmoid output y ∈ [0, 1]; predicted count = y · `max_length` |
| Reward per step | 1 / (1 + error²) / L, with error = predicted count − true running count and L = the sequence length |
| Fitness | mean over episodes, in [0, 1]. 1 = the exact count at every step. Every step is scored, so the network must be right throughout the sequence, not only at the end. |
| Reference models | a running-count oracle scores 1; a memoryless "current XOR only" model shows what no memory gets |

### Pole balancing (`pole_balancing`, `simulations/pole_balancing.py`)

Gymnasium's CartPole physics (cart on a track, 1 m pole on a pivot) with our own episode length and
action handling.

| | |
|---|---|
| Episode | start state: each of the 4 state values uniform in ±0.1 (`initial_state_bound`); 120 physics steps per second; up to `max_steps` = 1200 steps (10 s) |
| Ends early | pole angle beyond ±12° (0.21 rad) or cart beyond ±2.4 m |
| Inputs | `observation_mode` "full" (4): cart position, cart velocity, pole angle, pole angular velocity, each divided by a typical size (2.4, 2.0, 0.21, 2.0) to fall roughly in [−1, 1]. "partial" (2): only cart position and pole angle, so the velocities must be inferred over time (needs memory). |
| Output (1) | sigmoid y ∈ [0, 1]. `action_mode` "discrete": push +10 N if y > 0.5, else −10 N. "continuous": push = 10 N · (2y − 1), so the network also chooses how hard to push (0.5 = no push). |
| Reward per step | 1 for every step the pole stays up |
| Fitness | mean steps survived over the episodes (max 1200 = balanced for the full 10 s) |
| Reference models | a hand-written linear balancing rule, and "always push right" as a lower bound |

### Maze (`maze`, `simulations/maze.py`)

The agent walks a random 2D grid maze from a start tile to the exit tile, one tile per step.

| | |
|---|---|
| Episode | a new random maze of `maze_cells` × `maze_cells` cells for every episode (recursive backtracker; `loop_fraction` knocks out extra walls to add loops). Start and exit are random cells; with `start_far_from_exit` the start is moved to the tile farthest (shortest path) from the exit. Step cap `max_steps` = 4 · cells² by default. `maze_seed` fixes one maze for every episode. `--grow-maze-after` grows the maze during training (curriculum). |
| Inputs (12 by default) | for each direction (right, left, up, down): **wall distance** (open tiles until the next wall, scaled by the longest possible corridor); **turn count** (side openings along that straight corridor, same scaling; `count_turns`); **exit visible** (1 if the exit is in that straight corridor). Optional: 4 **previous-move** flags (one-hot of the last move; `previous_move_input`) → 16 inputs. Without turn counts: 8. |
| Outputs (4) | one score per direction (the configs use an identity output activation). The highest-scoring *legal* direction is taken; every higher-scoring direction that runs into a wall counts as an illegal attempt. |
| Reward per step | −1 per step; −`illegal_move_penalty` per illegal attempt; −`reverse_move_penalty` for undoing the previous move when another move was possible (turning around in a dead end is free); −`revisit_penalty` for stepping on an already visited tile (default 0); +`exit_bonus` (10) on reaching the exit, which ends the episode |
| At the step cap | −`distance_weight` × the shortest-path distance to the exit: the closest the agent ever got (`timeout_distance` "closest", rewards partial progress) or where it ended ("final") |
| Fitness | mean episode return (higher is better; the best possible is `exit_bonus` − the shortest path length, computed by `best_possible_fitness`) |
| Main settings (`experiments/configs/maze.json`) | 5×5 cells, 5 episodes, illegal 0.5, reversal 5, distance weight 5, loops 0.2, turn counts on |
| Reference models | a shortest-path oracle (the upper bound) and a right-hand-rule wall follower |

## Parallel populations (`neat/parallel_populations.py`, `experiments/train_parallel.py`)

**Why.** Evaluations differ a lot in cost (episode lengths, network sizes). With one population every
CPU waits at the end of each generation for the slowest genome before reproduction can start (one
population of 20 on 16 workers: 48% CPU utilization).

**Structure.** `ParallelPopulations` holds P ordinary `NEAT` populations, each with its own random
generator, innovation tracker, species and compatibility threshold. It runs on MPI rank 0, which only
does bookkeeping and reproduction; ranks 1..W are workers that only evaluate.

**The shared job queue.** One FIFO queue of single-genome jobs (population, genome, episode seed). A
population's whole generation is appended as one block, so the queue is first-in-first-out at the
population level. Rank 0 is single-threaded, so appending a block cannot be interleaved with another
population's jobs (this plays the role of a lock). A worker blocks until it receives a job, evaluates
it, and sends back (fitness, seconds); that message is also its request for the next job, so a CPU
that finishes immediately gets the next job, possibly from another population's next generation.
Nothing busy-waits: rank 0 blocks in a receive.

**How it fits into the NEAT algorithm.**
- **Between syncs every population is an ordinary NEAT run.** When all results of a population's
  generation are back, it does exactly the single-population steps: set fitnesses → speciate (its own
  species and threshold) → record. If fewer than G generations have passed since the last sync, it
  reproduces with its own tracker (same rules as above) and queues its next generation at once, while
  other populations may still be on earlier generations. Otherwise it waits.
- **Global sync (all P populations waiting) = one NEAT generation over the union:**
  1. merge the P innovation trackers into one and renumber every genome by structure (a connection
     is its (source, target) pair; a split node is "the k-th node made by splitting connection c");
     every network computes exactly what it did before (tested);
  2. speciate all P·N genomes together (fresh species, threshold from the config) and reproduce them
     with the normal rules (offspring by adjusted fitness, elites, top 30%, crossover, mutation) using
     a global random generator. This is the only place where genomes of different populations are
     crossed;
  3. shuffle the children, deal them out as P new populations of N, and give each its own copy of the
     merged tracker and an empty species list. Then all P generations are queued again.
- **Episode seeds.** By default every genome gets its own episode seed (so simulations differ in cost);
  `--shared-seeds` gives one seed per generation as in classic NEAT. With per-genome seeds the training
  fitness is noisy and not comparable between genomes, so goodness of fit is measured afterwards on
  fixed held-out seeds (the final generation, and the best genome of every population and generation).
- **Determinism.** A population depends only on its own genomes, random generator and tracker, and the
  sync waits for everyone, so results do not depend on which job finishes first: an MPI run gives
  exactly the same history as a serial run (tested).
- **Special cases.** P = 1 with G ≥ the number of generations is classic NEAT with a dynamic job
  queue; G = 1 syncs every generation (as synchronous as one population).
- **Consequences to keep in mind.** Species never live longer than G generations (they restart at
  every sync), so the stagnation rule (15 generations) never fires when G < 15. Between syncs each
  population is only N genomes (fewer species, less selection). In the convergence check
  (`results/stage8_parallel/convergence/`) all three simulations still improved, but one population of
  the same total size learned somewhat faster per generation on XOR and the maze.

**Measured** (`results/stage8_parallel/scaling/scaling_table.md`, 16 workers): CPU utilization 48% with
one population of 20 → 93–97% with P ≥ 4 populations and G ≥ 5; G = 1 gives 75%.

**The other MPI path.** `MpiEvaluator` (`neat/parallel.py`, used by `experiments/train.py --mpi`)
evaluates ONE population: genome i goes to rank i mod ranks (rank 0 evaluates its share too), and the
generation waits for every rank before reproduction (synchronous).

## PPO baselines

Train a feedforward (`ffnn`), recurrent (`rnn`), or LSTM (`lstm`) policy with
PPO. The baseline environments are `CartPole-v1`, `Acrobot-v1`,
`LunarLander-v3`, and `MountainCar-v0`.

### Train and evaluate one model

Run these commands from the repository root. Choose a new or empty
`--out` directory for each run.

```bash
python -m pip install -r requirements.txt
python -m experiments.ppo_train --env CartPole-v1 --model lstm --device auto --episodes 4096 --epochs 8 --target-reward auto --out results/cartpole_lstm
python -m experiments.ppo_evaluate results/cartpole_lstm --episodes 100
tensorboard --logdir results/cartpole_lstm/tensorboard
```

- **Device.** `--device auto` uses CUDA for PPO updates when available and
  falls back to CPU. Rollout collection and evaluation run on CPU.
- **Rollouts.** Each batch collects `--batch-episodes` complete episodes
  and runs `--epochs` PPO updates. The default `--num-envs 1` collects
  episodes sequentially. Increasing it batches policy inference across
  environments and can change the trajectories sampled with the same seed.
- **Validation and stopping.** Training validates every `--check-every`
  rollout batches and after the final batch. Use `--val-episodes` to set how
  many episodes each check runs. Validation uses fixed seeds separate from
  the final evaluation seeds.
  `--target-reward auto` stops when the mean validation reward reaches
  Gymnasium's registered threshold. You can pass a numeric target or use
  `--patience` with `--min-delta` to stop when improvement stalls. The
  episode budget caps the run in all cases.

### Run all models in parallel

In PowerShell 7, this runs all 12 combinations with at most two training
jobs at a time. Set `$maxParallel = 1` when comparing training times.

```powershell
$tag = Get-Date -Format 'yyyyMMdd-HHmmss-fff'
$maxParallel = 2
$repo = (Get-Location).Path

$common = @(
    '--episodes', '4096', '--batch-episodes', '16', '--epochs', '8',
    '--seed', '0', '--num-envs', '1', '--check-every', '16',
    '--val-episodes', '20', '--eval-episodes', '100',
    '--target-reward', 'auto', '--no-progress'
)

$cases = @(
    @{ Env = 'CartPole-v1';    Name = 'cartpole';    Hidden = 9;  LR = '0.003'; Device = 'cpu' }
    @{ Env = 'Acrobot-v1';     Name = 'acrobot';     Hidden = 9;  LR = '0.003'; Device = 'auto' }
    @{ Env = 'LunarLander-v3'; Name = 'lunarlander'; Hidden = 14; LR = '0.003'; Device = 'auto' }
    @{ Env = 'MountainCar-v0'; Name = 'mountaincar'; Hidden = 52; LR = '0.01';  Device = 'auto' }
)

$runs = foreach ($case in $cases) {
    foreach ($model in 'ffnn', 'rnn', 'lstm') {
        @{
            Env = $case.Env
            Model = $model
            Hidden = $case.Hidden
            LR = $case.LR
            Device = $case.Device
            Out = "results/$($case.Name)_${model}_$tag"
        }
    }
}

$runs | ForEach-Object -Parallel {
    Set-Location -LiteralPath $using:repo
    $run = $_
    $trainArgs = $using:common
    Write-Host "Starting $($run.Env) $($run.Model) -> $($run.Out)"
    python -m experiments.ppo_train @trainArgs --env $run.Env --model $run.Model --hidden $run.Hidden --lr $run.LR --device $run.Device --out $run.Out
    if ($LASTEXITCODE -ne 0) {
        Write-Error "$($run.Env) $($run.Model) failed with exit code $LASTEXITCODE"
    }
} -ThrottleLimit $maxParallel
```

### Read the results

- `config.json` records the run settings, including the resolved reward target.
- `training.csv` logs rollout rewards, loss, environment steps, and elapsed
  training time. `evaluation.csv` records final greedy and sampled rewards
  for each evaluation seed.
- `summary.json` reports the best validation reward, final evaluation scores,
  environment steps, training time, and checkpoint paths.
- `model.pt` contains the best validation policy. The evaluation command
  loads it by default. Pass `--checkpoint PATH` to evaluate a Lightning
  checkpoint or `--stochastic` to sample actions during evaluation.

## Tests

The project includes tests. Run from the repository root:

```bash
python -m pytest tests
```

To inspect cases:

```bash
python -m pytest --collect-only tests
```
