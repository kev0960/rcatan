"""Board encoder: graph attention over the 54 intersections, along the 72 roads.

The global features are appended to every node, projected to the hidden size,
then passed along roads for `num_layers` convolutions. `_pool` summarizes the
resulting node embeddings as one vector per board. Every network that uses
the encoder builds its own copy, so actors and critics never share weights.
"""

import torch
from torch import nn

from train.shared.road_graph_conv import DenseTransformerConv
from train.shared.state_action_layout import (
    CITIES,
    GLOBALS_HEAD,
    GLOBALS_TAIL_START,
    NODE_DIM,
    NODE_FEATURES,
    NUM_NODES,
    NUM_ROADS,
    ROAD_DIM,
    ROADS,
    SETTLEMENTS,
    STATE_LEN,
    global_dim,
)

HIDDEN_SIZE = 128
NUM_LAYERS = 3
NUM_HEADS = 4
# Default width of the `multi_graph` networks: the entity graph actor, and the
# road graph encoder inside the multi_graph critic.
MULTI_GRAPH_HIDDEN_SIZE = 128


def split_state(state: torch.Tensor):
    """Split a (B, STATE_LEN) state into node (B, 54, 30), road (B, 72, 4) and
    global (B, GLOBAL_DIM) features. A legacy (B, 2016) state gives 108
    globals."""
    b = state.shape[0]
    roads = state[:, ROADS].view(b, NUM_ROADS, ROAD_DIM)
    nodes = torch.cat(
        [
            state[:, SETTLEMENTS].view(b, NUM_NODES, 4),
            state[:, CITIES].view(b, NUM_NODES, 4),
            state[:, NODE_FEATURES].view(b, NUM_NODES, 22),
        ],
        dim=-1,
    )
    globals_ = torch.cat(
        [state[:, GLOBALS_HEAD], state[:, GLOBALS_TAIL_START:]], dim=-1
    )
    return nodes, roads, globals_


class GraphEncoder(nn.Module):
    """Embeds every node of every board in the batch.

    Every board has the same graph, so each layer looks up neighbors in a
    fixed (54, 3) table and the batch stays a plain (B, 54, H) tensor.
    """

    def __init__(
        self,
        road_endpoints: torch.Tensor,
        num_layers: int = NUM_LAYERS,
        state_len: int = STATE_LEN,
        hidden_size: int = HIDDEN_SIZE,
    ):
        super().__init__()
        if hidden_size <= 0 or hidden_size % NUM_HEADS:
            raise ValueError(f"hidden_size must be a positive multiple of {NUM_HEADS}")
        # The encoder reads only the first `state_len` floats, so a network
        # built for the legacy state still runs on the current one.
        self.state_len = state_len
        self.global_dim = global_dim(state_len)

        endpoints = torch.as_tensor(road_endpoints, dtype=torch.long)
        assert endpoints.shape == (NUM_ROADS, 2)
        # Not persistent: it is board data, not a learned weight.
        self.register_buffer("road_endpoints", endpoints, persistent=False)

        # Each node also sees the global features, so the player's hand,
        # score and phase shape the attention at every layer.
        self.input = nn.Linear(NODE_DIM + self.global_dim, hidden_size)
        self.convs = nn.ModuleList(
            DenseTransformerConv(
                hidden_size,
                hidden_size // NUM_HEADS,
                heads=NUM_HEADS,
                edge_dim=ROAD_DIM,
                road_endpoints=endpoints,
            )
            for _ in range(num_layers)
        )
        self.norms = nn.ModuleList(nn.LayerNorm(hidden_size) for _ in range(num_layers))
        self.out_norm = nn.LayerNorm(hidden_size)

    def forward(self, state: torch.Tensor):
        """Returns node embeddings (B, 54, H), road features (B, 72, 4) and
        global features (B, global_dim)."""
        nodes, roads, globals_ = split_state(state[:, : self.state_len])
        b = state.shape[0]

        x = torch.cat(
            [nodes, globals_[:, None, :].expand(b, NUM_NODES, self.global_dim)],
            dim=-1,
        )
        h = self.input(x)

        # Pre-norm residual blocks: each layer passes messages one road further.
        for conv, norm in zip(self.convs, self.norms):
            h = h + torch.relu(conv(norm(h), roads))

        return self.out_norm(h), roads, globals_


def _pool(h: torch.Tensor, globals_: torch.Tensor) -> torch.Tensor:
    """Summarize the board as mean + max over nodes, plus the globals."""
    return torch.cat([h.mean(dim=1), h.amax(dim=1), globals_], dim=-1)


def pooled_dim(state_len: int = STATE_LEN, hidden_size: int = HIDDEN_SIZE) -> int:
    return 2 * hidden_size + global_dim(state_len)
