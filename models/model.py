import torch

from models.cells import CellGroup, GATES_PER_CELL_TYPE


class Model:
    # Executable network. All node values live in one vector [..., num_nodes]: inputs are written in,
    # cell groups are evaluated in dependency order, outputs are read out.
    # The leading "..." lets the same code run a batch of observations at once.
    def __init__(self, num_nodes, input_indices, output_indices, cell_groups, device="cpu"):
        self.num_nodes = num_nodes
        self.device = device
        self.input_indices = torch.as_tensor(input_indices, dtype=torch.long, device=device)
        self.output_indices = torch.as_tensor(output_indices, dtype=torch.long, device=device)
        self.cell_groups = cell_groups
        self.reset_state()

    # Clear recurrent memory at the start of each episode (state is rebuilt as zeros on next forward).
    def reset_state(self):
        self.previous_node_values = None
        self.cell_states = None

    def forward(self, observation):
        with torch.inference_mode():
            observation = torch.as_tensor(observation, dtype=torch.float32, device=self.device)

            # Create zeroed recurrent state lazily so its batch shape matches the observation.
            state_shape = observation.shape[:-1] + (self.num_nodes,)
            if self.previous_node_values is None:
                self.previous_node_values = torch.zeros(state_shape, device=self.device)
                self.cell_states = torch.zeros(state_shape, device=self.device)

            # Compute this timestep's node values; previous values act as RNN/LSTM hidden states.
            node_values = torch.zeros(state_shape, device=self.device)
            node_values[..., self.input_indices] = observation
            for cell_group in self.cell_groups:
                cell_group.compute(node_values, self.previous_node_values, self.cell_states)

            self.previous_node_values = node_values
            return node_values[..., self.output_indices].cpu().numpy()


# Fully connected layered network with random weights, used to test models without genomes.
def build_layered_model(num_inputs, hidden_layer_sizes, num_outputs, hidden_cell_type="ffnn",
                        hidden_activation="tanh", output_activation="sigmoid", weight_scale=1.0,
                        seed=0, device="cpu"):
    generator = torch.Generator().manual_seed(seed)
    layer_sizes = [num_inputs] + list(hidden_layer_sizes) + [num_outputs]
    num_nodes = sum(layer_sizes)
    layer_starts = [sum(layer_sizes[:layer_index]) for layer_index in range(len(layer_sizes))]

    # One cell group per layer, each connected only to the previous layer's node columns.
    cell_groups = []
    for layer_index in range(1, len(layer_sizes)):
        is_output_layer = layer_index == len(layer_sizes) - 1
        cell_type = "ffnn" if is_output_layer else hidden_cell_type
        activation = output_activation if is_output_layer else hidden_activation
        num_gates = GATES_PER_CELL_TYPE[cell_type]
        group_size = layer_sizes[layer_index]
        previous_start = layer_starts[layer_index - 1]
        previous_end = previous_start + layer_sizes[layer_index - 1]

        incoming_weights = torch.zeros(num_gates, group_size, num_nodes)
        incoming_weights[:, :, previous_start:previous_end] = weight_scale * torch.randn(
            num_gates, group_size, previous_end - previous_start, generator=generator)
        biases = weight_scale * torch.randn(num_gates, group_size, generator=generator)
        recurrent_weights = weight_scale * torch.randn(num_gates, group_size, generator=generator)
        node_indices = list(range(layer_starts[layer_index], layer_starts[layer_index] + group_size))
        cell_groups.append(CellGroup(cell_type, activation, node_indices, incoming_weights,
                                     biases, recurrent_weights, device=device))

    input_indices = list(range(num_inputs))
    output_indices = list(range(layer_starts[-1], num_nodes))
    return Model(num_nodes, input_indices, output_indices, cell_groups, device=device)
