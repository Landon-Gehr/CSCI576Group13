from argparse import ArgumentParser
from functools import partial
from pathlib import Path

from experiments.evaluation import evaluate_controller, save_results_csv
from models.random_policy import RandomPolicy
from simulations.pole_balancing import PoleBalancingSimulation


def main() -> None:
    parser = ArgumentParser(description="Evaluate the random controller in both CartPole observation modes.")
    parser.add_argument("--output-dir", type=Path, default=Path("experiments/results"))
    args = parser.parse_args()
    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    seeds = range(10_000, 10_020)
    for mode in ("full", "partial"):
        result = evaluate_controller(
            env_factory=partial(PoleBalancingSimulation, observation_mode=mode),
            controller_factory=RandomPolicy,
            seeds=seeds,
            controller_seed=7,
        )
        path = output_dir / f"random_{mode}.csv"
        save_results_csv(result["episodes"], path, controller_id="random", observation_mode=mode)
        print(f"{mode}: mean return {result['mean_return']:.2f} (SD {result['std_return']:.2f}) → {path}")


if __name__ == "__main__":
    main()
