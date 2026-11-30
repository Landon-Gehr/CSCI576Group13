from typing import Any, cast, overload

import gymnasium as gym
import numpy as np
from gymnasium.envs.classic_control import CartPoleEnv
from numpy.typing import NDArray

State = tuple[float, float, float, float]
ResetResult = tuple[NDArray[np.float32], dict[str, Any]]


class PoleBalancingSimulation(gym.Wrapper):
    def __init__(self, observation_mode: str = "full", max_steps: int = 500) -> None:
        if observation_mode != "full":
            raise ValueError(f"Unsupported CartPole observation mode: {observation_mode!r}")
        if max_steps <= 0:
            raise ValueError("CartPole max_steps must be positive")
        super().__init__(gym.make("CartPole-v1", max_episode_steps=max_steps))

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
            return super().reset(seed=seed, options=options)

        state = np.asarray(initial_state, dtype=np.float64)
        if state.shape != (4,) or not np.isfinite(state).all():
            raise ValueError("CartPole initial state must contain four finite values")

        # Reset Gymnasium's RNG and episode bookkeeping before setting an exact state.
        _, info = super().reset(seed=seed, options=options)
        cartpole = cast(CartPoleEnv, self.unwrapped)
        cartpole.state = state.copy()
        return state.astype(np.float32), info

    def step(self, action: float) -> tuple[NDArray[np.float32], float, bool, bool, dict[str, Any]]:
        if action not in (0, 1):
            raise ValueError(f"CartPole action must be 0 or 1, got {action!r}")
        observation, reward, terminated, truncated, info = super().step(int(action))
        return observation, float(reward), terminated, truncated, info
