"""Tensor operations for neural network cells."""

from torch import Tensor, nn
from torch.nn.functional import linear


def make_core(input_size: int, hidden_size: int, kind: str) -> nn.Module:
    """Build the feature core used by a PPO actor or critic."""
    if kind == 'ffnn':
        return nn.Sequential(nn.Linear(input_size, hidden_size), nn.Tanh())
    if kind == 'rnn':
        return nn.RNN(input_size, hidden_size, batch_first=True)
    if kind == 'lstm':
        return nn.LSTM(input_size, hidden_size, batch_first=True)
    raise ValueError(f'Unknown model: {kind}')


def run_actor_critic_cores(kind, actor_core, critic_core, inputs, state=None):
    """Compute actor and critic features with shared or separate cores."""
    if kind in ('rnn', 'lstm'):
        if critic_core is None:
            actor_features, state = actor_core(inputs, state)
            value_features = actor_features
        else:
            actor_state, critic_state = (None, None) if state is None else state
            actor_features, actor_state = actor_core(inputs, actor_state)
            value_features, critic_state = critic_core(inputs, critic_state)
            state = (actor_state, critic_state)
    else:
        actor_features = actor_core(inputs)
        value_features = actor_features if critic_core is None else critic_core(inputs)
    return actor_features, value_features, state


def lstm_step(
    inputs: Tensor,
    state: tuple[Tensor, Tensor] | None,
    weight_ih: Tensor,
    weight_hh: Tensor,
    bias_ih: Tensor | None = None,
    bias_hh: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Advance one LSTM step and return the new hidden and cell tensors.

    The final input axis contains features. The weight rows and biases are
    grouped in input, forget, candidate, and output gate order, as in
    PyTorch's LSTMCell. Pass None for state to start from zeros.
    """
    if state is None:
        hidden = inputs.new_zeros((*inputs.shape[:-1], weight_hh.shape[-1]))
        cell = hidden
    else:
        hidden, cell = state

    gates = linear(inputs, weight_ih, bias_ih) + linear(hidden, weight_hh, bias_hh)
    input_gate, forget_gate, candidate, output_gate = gates.chunk(4, dim=-1)
    next_cell = forget_gate.sigmoid() * cell + input_gate.sigmoid() * candidate.tanh()
    next_hidden = output_gate.sigmoid() * next_cell.tanh()
    return next_hidden, next_cell
