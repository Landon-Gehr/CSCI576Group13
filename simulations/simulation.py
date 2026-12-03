from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from copy import deepcopy
from typing import Literal, Protocol


class Controller[ObservationT](Protocol):
    def reset_state(self, *, seed: int) -> None: ...

    def forward(self, observation: ObservationT, /) -> int: ...


class Environment[ObservationT](Protocol):
    def reset(self, *, seed: int) -> tuple[ObservationT, dict[str, object]]: ...

    def step(self, action: int, /) -> tuple[ObservationT, float, bool, bool, dict[str, object]]: ...


type RecordingPolicy = Literal["last", "all", "interval", "step"] | Callable[[int], bool]


class Simulation[ObservationT](ABC):
    def __init__(self) -> None:
        self._recording_policy: RecordingPolicy = "last"
        self._interval: int = 1
        self._trajectories: list[list[ObservationT]] = []

    @abstractmethod
    def reset(self, *, seed: int) -> tuple[ObservationT, dict[str, object]]: ...

    @abstractmethod
    def get_observations(self) -> ObservationT: ...

    @abstractmethod
    def step(self, action: int, /) -> tuple[ObservationT, float, bool, bool, dict[str, object]]: ...

    @abstractmethod
    def is_done(self) -> bool: ...

    @abstractmethod
    def evaluate(self) -> float: ...

    def get_record(self) -> ObservationT:
        return self.get_observations()

    # select records by timestep couting initial state as step zero
    def set_trajectory_method(self, method: RecordingPolicy, *, interval: int = 1) -> None:
        if not callable(method) and method not in ("last", "all", "interval", "step"):
            raise ValueError(f"Unsupported trajectory method: {method!r}")
        if interval < 1:
            raise ValueError("Recording interval must be positive")
        self._recording_policy = method
        self._interval = interval

    # return records for the controller at this index in the latest run
    def get_trajectory(self, model_id: int) -> list[ObservationT]:
        if not 0 <= model_id < len(self._trajectories):
            raise IndexError(model_id)
        return deepcopy(self._trajectories[model_id])

    # run each contrller from same seed and return fitness in input order
    def run_sim(self, models: Sequence[Controller[ObservationT]], *, seed: int = 0, controller_seed: int = 0) -> list[float]:
        self._trajectories = []
        scores: list[float] = []
        for model in models:
            self.reset(seed=seed)
            model.reset_state(seed=controller_seed)
            records: list[ObservationT] = []
            timestep = 0
            while True:
                done = self.is_done()
                policy = self._recording_policy
                if callable(policy):
                    record = policy(timestep)
                elif policy == "last":
                    record = done
                else:
                    record = policy == "all" or timestep % self._interval == 0
                if record:
                    records.append(deepcopy(self.get_record()))
                if done:
                    break
                self.step(model.forward(self.get_observations()))
                timestep += 1
            scores.append(self.evaluate())
            self._trajectories.append(records)
        return scores
