from typing import Any, cast, overload

import gymnasium as gym
import numpy as np
from gymnasium.envs.classic_control import CartPoleEnv
from numpy.typing import NDArray

State = tuple[float, float, float, float]
ResetResult = tuple[NDArray[np.float32], dict[str, Any]]


class PoleBalancingSimulation(gym.Wrapper):
    def __init__(self, observation_mode: str = "full", max_steps: int = 500) -> None:
        if observation_mode not in ("full", "partial"):
            raise ValueError(f"Unsupported CartPole observation mode: {observation_mode!r}")
        if max_steps <= 0:
            raise ValueError("CartPole max_steps must be positive")
        super().__init__(gym.make("CartPole-v1", max_episode_steps=max_steps))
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
        if initial_state is None:
            observation, info = super().reset(seed=seed, options=options)
            return self._observe(observation), info

        state = np.asarray(initial_state, dtype=np.float64)
        if state.shape != (4,) or not np.isfinite(state).all():
            raise ValueError("CartPole initial state must contain four finite values")

        # Reset Gymnasium's RNG and episode bookkeeping before setting an exact state.
        _, info = super().reset(seed=seed, options=options)
        cartpole = cast(CartPoleEnv, self.unwrapped)
        cartpole.state = state.copy()
        return self._observe(state.astype(np.float32)), info

    def step(self, action: float) -> tuple[NDArray[np.float32], float, bool, bool, dict[str, Any]]:
        if action not in (0, 1):
            raise ValueError(f"CartPole action must be 0 or 1, got {action!r}")
        observation, reward, terminated, truncated, info = super().step(int(action))
        return self._observe(observation), float(reward), terminated, truncated, info

    def _observe(self, state: NDArray[np.float32]) -> NDArray[np.float32]:
        if self._observation_mode == "partial":
            return state[[0, 2]]  # Cart position and pole angle.
        return state
