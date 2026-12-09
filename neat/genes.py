import numpy as np

# Every gene stores 4 parameter slots (one per LSTM gate: input, forget, candidate, output).
# FFNN and RNN cells only use slot 0. Keeping all 4 means a cell-type mutation just changes the
# label, and crossover/serialization never deal with differently sized parameters.
NUM_GATES = 4


# One node of the network. role is "input", "hidden" or "output"; input nodes only hold values.
class NodeGene:
    def __init__(self, node_id, role, cell_type, activation, biases, recurrent_weights):
        self.node_id = node_id
        self.role = role
        self.cell_type = cell_type
        self.activation = activation
        self.biases = np.asarray(biases, dtype=np.float64)
        self.recurrent_weights = np.asarray(recurrent_weights, dtype=np.float64)

    def copy(self):
        return NodeGene(self.node_id, self.role, self.cell_type, self.activation,
                        self.biases.copy(), self.recurrent_weights.copy())

    def to_dict(self):
        return {"node_id": self.node_id, "role": self.role, "cell_type": self.cell_type,
                "activation": self.activation, "biases": self.biases.tolist(),
                "recurrent_weights": self.recurrent_weights.tolist()}

    @classmethod
    def from_dict(cls, values):
        return cls(**values)


# One directed connection. The innovation number doubles as the connection's identifier.
class ConnectionGene:
    def __init__(self, innovation, source_id, target_id, weights, enabled=True):
        self.innovation = innovation
        self.source_id = source_id
        self.target_id = target_id
        self.weights = np.asarray(weights, dtype=np.float64)
        self.enabled = enabled

    def copy(self):
        return ConnectionGene(self.innovation, self.source_id, self.target_id,
                              self.weights.copy(), self.enabled)

    def to_dict(self):
        return {"innovation": self.innovation, "source_id": self.source_id,
                "target_id": self.target_id, "weights": self.weights.tolist(),
                "enabled": self.enabled}

    @classmethod
    def from_dict(cls, values):
        return cls(**values)
