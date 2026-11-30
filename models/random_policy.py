from random import Random


class RandomPolicy:
    def __init__(self) -> None:
        self._rng = Random()

    def reset_state(self, seed: int | None = None) -> None:
        self._rng.seed(seed)

    def forward(self, observation: object) -> int:
        return self._rng.randrange(2)
