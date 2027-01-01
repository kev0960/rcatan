"""Graph value network for PPO (`critic_network = "graph"`).

GraphCritic has its own GraphEncoder and weights. By default PPO appends
33 private opponent features to the critic's observation during training.
The critic pools its node embeddings and globals, then predicts one value
for the acting player. The actor never sees those private features.
"""

import torch
from torch import nn

from train.shared.road_graph_encoder import HIDDEN_SIZE, GraphEncoder, _pool, pooled_dim
from train.shared.state_action_layout import STATE_LEN


class GraphCritic(nn.Module):
    """State value from the current player's perspective. Has its own encoder,
    separate from the actor's."""

    def __init__(
        self,
        road_endpoints: torch.Tensor,
        state_len: int = STATE_LEN,
        hidden_size: int = HIDDEN_SIZE,
    ):
        super().__init__()
        self.encoder = GraphEncoder(
            road_endpoints,
            state_len=state_len,
            hidden_size=hidden_size,
        )
        self.value_head = nn.Sequential(
            nn.Linear(pooled_dim(state_len, hidden_size), hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        h, _, globals_ = self.encoder(state)
        return self.value_head(_pool(h, globals_))
