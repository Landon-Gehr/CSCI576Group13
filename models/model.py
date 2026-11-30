"""Actor-critic networks with optional recurrent state."""

from torch import nn

from .cells import make_core, run_actor_critic_cores


class ActorCritic(nn.Module):
    """Process observations shaped [batch, time, features]."""

    def __init__(self, obs_dim, actions, hidden=16, kind='ffnn', separate_critic=True):
        super().__init__()
        self.kind = kind
        self.separate_critic = separate_critic

        self.core = make_core(obs_dim, hidden, kind)
        self.actor = nn.Linear(hidden, actions)
        self.critic_core = make_core(obs_dim, hidden, kind) if separate_critic else None
        self.critic = nn.Linear(hidden, 1)
        if separate_critic:
            self._initialize_weights()

    def _initialize_weights(self):
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.orthogonal_(layer.weight)
                nn.init.zeros_(layer.bias)
            elif isinstance(layer, (nn.RNN, nn.LSTM)):
                nn.init.orthogonal_(layer.weight_ih_l0)
                nn.init.orthogonal_(layer.weight_hh_l0)
                nn.init.zeros_(layer.bias_ih_l0)
                nn.init.zeros_(layer.bias_hh_l0)
        nn.init.orthogonal_(self.actor.weight, gain=0.01)

    def forward(self, x, state=None):
        actor_features, value_features, state = run_actor_critic_cores(
            self.kind, self.core, self.critic_core, x, state
        )
        logits = self.actor(actor_features)
        values = self.critic(value_features).squeeze(-1)
        return logits, values, state

    def policy_parameters(self):
        return sum(parameter.numel() for parameter in self.policy_params())

    def policy_params(self):
        return list(self.core.parameters()) + list(self.actor.parameters())

    def value_params(self):
        parameters = list(self.critic.parameters())
        if self.critic_core is not None:
            parameters = list(self.critic_core.parameters()) + parameters
        return parameters
