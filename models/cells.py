import torch

# Why not torch.nn.LSTMCell / nn.RNNCell?
# Those assume a dense *layer*: every hidden unit sees every input and every other unit's previous
# hidden state through full matrices. In NEAT each node is its own cell with sparse, arbitrary
# incoming connections (including skip connections), only self-recurrence, and nodes of different
# cell types can sit side by side at the same depth. Forcing that into nn.LSTMCell would mean
# masking full matrices per node, so instead we write the same equations directly (a few lines)
# and verify them against nn.LSTMCell in the stage 2 test.


ACTIVATIONS = {
    "tanh": torch.tanh,
    "sigmoid": torch.sigmoid,
    "relu": torch.relu,
    "identity": lambda values: values,
}

CELL_TYPES = ("ffnn", "rnn", "lstm")
GATES_PER_CELL_TYPE = {"ffnn": 1, "rnn": 1, "lstm": 4}


# y = f(sum_k w_k * y_k + b)
def ffnn_step(pre_activation, activation_name):
    return ACTIVATIONS[activation_name](pre_activation)


# h_t = f(sum_k w_k * y_k + u * h_{t-1} + b), where u is the node's self-recurrent weight
def rnn_step(pre_activation, recurrent_weights, previous_hidden, activation_name):
    return ACTIVATIONS[activation_name](pre_activation + recurrent_weights * previous_hidden)


# Standard LSTM equations, one independent LSTM per node, each gate has its own self-recurrent weight.
# Gate axis (-2) order is input, forget, candidate, output (same order as torch.nn.LSTMCell).
def lstm_step(gate_pre_activations, recurrent_weights, previous_hidden, previous_cell):
    gate_pre_activations = gate_pre_activations + recurrent_weights * previous_hidden.unsqueeze(-2)
    input_gate = torch.sigmoid(gate_pre_activations[..., 0, :])
    forget_gate = torch.sigmoid(gate_pre_activations[..., 1, :])
    candidate = torch.tanh(gate_pre_activations[..., 2, :])
    output_gate = torch.sigmoid(gate_pre_activations[..., 3, :])
    cell = forget_gate * previous_cell + input_gate * candidate
    hidden = output_gate * torch.tanh(cell)
    return hidden, cell


class CellGroup:
    # A set of nodes with the same cell type and activation whose inputs were all computed earlier,
    # so the whole group is evaluated with one matrix multiply.
    # incoming_weights: [num_gates, group_size, num_nodes] (zero where there is no connection)
    # biases, recurrent_weights: [num_gates, group_size]
    def __init__(self, cell_type, activation, node_indices, incoming_weights, biases,
                 recurrent_weights, device="cpu"):
        self.cell_type = cell_type
        self.activation = activation
        self.num_gates = GATES_PER_CELL_TYPE[cell_type]
        self.group_size = len(node_indices)
        self.node_indices = torch.as_tensor(node_indices, dtype=torch.long, device=device)

        # Flatten the gates into one matrix so all gates of all nodes come from a single matmul.
        incoming_weights = torch.as_tensor(incoming_weights, dtype=torch.float32, device=device)
        self.flat_incoming_weights_transposed = incoming_weights.reshape(
            self.num_gates * self.group_size, -1).T.contiguous()
        self.biases = torch.as_tensor(biases, dtype=torch.float32, device=device)
        self.recurrent_weights = torch.as_tensor(recurrent_weights, dtype=torch.float32, device=device)

    def compute(self, node_values, previous_node_values, cell_states):
        # Weighted sum of every node's current value, then split back into [gates, group] and add bias.
        pre_activation = node_values @ self.flat_incoming_weights_transposed
        pre_activation = pre_activation.unflatten(-1, (self.num_gates, self.group_size)) + self.biases

        # A node's previous output is its hidden state h_{t-1}; LSTMs also read/write their cell state.
        if self.cell_type == "ffnn":
            outputs = ffnn_step(pre_activation[..., 0, :], self.activation)
        elif self.cell_type == "rnn":
            previous_hidden = previous_node_values[..., self.node_indices]
            outputs = rnn_step(pre_activation[..., 0, :], self.recurrent_weights[0],
                               previous_hidden, self.activation)
        else:
            previous_hidden = previous_node_values[..., self.node_indices]
            previous_cell = cell_states[..., self.node_indices]
            outputs, new_cell = lstm_step(pre_activation, self.recurrent_weights,
                                          previous_hidden, previous_cell)
            cell_states[..., self.node_indices] = new_cell

        # Write results in place so later groups can read these nodes as inputs.
        node_values[..., self.node_indices] = outputs
