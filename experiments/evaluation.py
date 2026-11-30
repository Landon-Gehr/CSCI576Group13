from collections.abc import Callable, Sequence
from statistics import mean, pstdev
from typing import Protocol, TypedDict


class Controller[ObservationT](Protocol):
    def reset_state(self, *, seed: int) -> None: ...

    def forward(self, observation: ObservationT, /) -> int: ...


class Environment[ObservationT](Protocol):
    def reset(self, *, seed: int) -> tuple[ObservationT, dict[str, object]]: ...

    def step(self, action: int, /) -> tuple[ObservationT, float, bool, bool, dict[str, object]]: ...


Episode = TypedDict(
    "Episode",
    {
        "seed": int,
        "controller_seed": int,
        "return": float,
        "episode_length": int,
        "terminated": bool,
        "truncated": bool,
    },
)


class EvaluationResult(TypedDict):
    episodes: list[Episode]
    mean_return: float
    std_return: float


# run one seeded episode and record how it ended
def run_episode[ObservationT](
    env: Environment[ObservationT],
    controller: Controller[ObservationT],
    *,
    seed: int,
    controller_seed: int,
) -> Episode:
    observation, _ = env.reset(seed=seed)
    controller.reset_state(seed=controller_seed)
    episode_return = 0.0
    episode_length = 0

    while True:
        action = controller.forward(observation)
        observation, reward, terminated, truncated, _ = env.step(action)
        episode_return += reward
        episode_length += 1
        if terminated or truncated:
            break

    return {
        "seed": seed,
        "controller_seed": controller_seed,
        "return": episode_return,
        "episode_length": episode_length,
        "terminated": terminated,
        "truncated": truncated,
    }


# evaluate a controller on the given seeds and summarize its returns
def evaluate_controller[ObservationT](
    *,
    env_factory: Callable[[], Environment[ObservationT]],
    controller_factory: Callable[[], Controller[ObservationT]],
    seeds: Sequence[int],
    controller_seed: int,
) -> EvaluationResult:
    if len(seeds) == 0:
        raise ValueError("At least one evaluation seed is required")

    env = env_factory()
    try:
        controller = controller_factory()
        episodes = [run_episode(env, controller, seed=seed, controller_seed=controller_seed) for seed in seeds]
    finally:
        close = getattr(env, "close", None)
        if callable(close):
            close()

    returns = [episode["return"] for episode in episodes]
    return {"episodes": episodes, "mean_return": mean(returns), "std_return": pstdev(returns)}
