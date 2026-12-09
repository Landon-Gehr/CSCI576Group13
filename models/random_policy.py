import numpy as np


class RandomPolicy:
    def __init__(self, num_outputs, seed=0):
        self.num_outputs = num_outputs
        self.rng = np.random.default_rng(seed)

    def reset_state(self):
        pass

    def forward(self, observation):
        return self.rng.random(self.num_outputs)
