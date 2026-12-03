from typing import Any, cast, overload

import gymnasium as gym
import numpy as np
from gymnasium.envs.classic_control import CartPoleEnv
from numpy.typing import NDArray

from simulations.simulation import Simulation

State = tuple[float, float, float, float]
ResetResult = tuple[NDArray[np.float32], dict[str, Any]]


class PoleBalancingSimulation(gym.Wrapper, Simulation[NDArray[np.float32]]):
    def __init__(self, observation_mode: str = "full", max_steps: int = 500) -> None:
        if observation_mode not in ("full", "partial"):
            raise ValueError(f"Unsupported CartPole observation mode: {observation_mode!r}")
        if max_steps <= 0:
            raise ValueError("CartPole max_steps must be positive")
        super().__init__(gym.make("CartPole-v1", max_episode_steps=max_steps))
        Simulation.__init__(self)
        self._done: bool = False
        self._fitness: float = 0.0
        self._observation_mode = observation_mode

        if observation_mode == "partial":
            full_space = cast(gym.spaces.Box[np.float32], self.observation_space)
            self.observation_space = gym.spaces.Box(
                low=self._observe(full_space.low),
                high=self._observe(full_space.high),
                dtype=full_space.dtype,
            )

    @overload
    def reset(
        self,
        *,
        seed: int | None = None,
        initial_state: State | None = None,
        options: dict[str, Any] | None = None,
    ) -> ResetResult: ...

    @overload
    def reset(
        self,
        seed: int | None,
        /,
        initial_state: State | None = None,
        *,
        options: dict[str, Any] | None = None,
    ) -> ResetResult: ...

    def reset(
        self,
        seed: int | None = None,
        initial_state: State | None = None,
        *,
        options: dict[str, Any] | None = None,
    ) -> ResetResult:
        if initial_state is not None:
            state = np.asarray(initial_state, dtype=np.float64)
            if state.shape != (4,) or not np.isfinite(state).all():
                raise ValueError("CartPole initial state must contain four finite values")

        _, info = super().reset(seed=seed, options=options)
        if initial_state is not None:
            cast(CartPoleEnv, self.unwrapped).state = np.array(initial_state, dtype=np.float64)
        self._done = False
        self._fitness = 0.0
        return self.get_observations(), info

    def get_record(self) -> NDArray[np.float32]:
        state = cast(CartPoleEnv, self.unwrapped).state
        if state is None:
            raise RuntimeError("Reset CartPole before reading its state")
        return np.array(state, dtype=np.float32)

    def get_observations(self) -> NDArray[np.float32]:
        return self._observe(self.get_record())

    def is_done(self) -> bool:
        return self._done

    def evaluate(self) -> float:
        return self._fitness

    def step(self, action: float) -> tuple[NDArray[np.float32], float, bool, bool, dict[str, Any]]:
        if action not in (0, 1):
            raise ValueError(f"CartPole action must be 0 or 1, got {action!r}")
        observation, reward, terminated, truncated, info = super().step(int(action))
        self._done = terminated or truncated
        self._fitness += float(reward)
        return self._observe(observation), float(reward), terminated, truncated, info

    def _observe(self, state: NDArray[np.float32]) -> NDArray[np.float32]:
        if self._observation_mode == "partial":
            return state[[0, 2]]  # Cart position and pole angle.
        return state
