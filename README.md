# CSCI576Group13

CSCI 576 Deep Learning Fall 2026 Project

## NEAT: NeuroEvolution of Augmenting Topologies

A custom implementation of **NeuroEvolution of Augmenting Topologies (NEAT)** using PyTorch.

The project aims to evolve neural network architectures and weights using genetic algorithms. Networks will support feedforward (FFNN), recurrent (RNN), and long short-term memory (LSTM) cells. The implementation will initially be tested on maze-solving and pole-balancing simulations.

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
