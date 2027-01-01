"""Picks the critic network: the options a run can choose and `build_critic`."""

import torch
from catan_engine import Engine
from torch import nn

from train.critic.player_hl_gauss_critic import (
    PLAYER_CRITIC_HIDDEN_SIZE,
    PlayerHLGaussCritic,
)
from train.critic.road_graph_critic import GraphCritic
from train.critic.road_graph_player_critic import MultiGraphCritic
from train.shared.flat_mlp import FeedForwardNN
from train.shared.road_graph_encoder import HIDDEN_SIZE, MULTI_GRAPH_HIDDEN_SIZE
from train.shared.state_action_layout import STATE_LEN

# Critic architectures: actor networks plus the standalone player-centric
# HL-Gauss critic ("player_hl", see `train/critic/player_hl_gauss_critic.py`).
CRITIC_NETWORKS = ("graph", "multi_graph", "player_hl", "ff")


def critic_input_size(privileged: bool, state_len: int = STATE_LEN) -> int:
    return state_len + (Engine.PRIVILEGED_LEN if privileged else 0)


def build_critic(
    network: str,
    privileged: bool = False,
    state_len: int = STATE_LEN,
    hidden_size: int | None = None,
) -> nn.Module:
    """A critic over the state, plus the privileged features if
    `privileged` (see CRITIC_PRIVILEGED in train/ppo.py)."""
    input_size = critic_input_size(privileged, state_len)
    if network == "multi_graph":
        if state_len != STATE_LEN:
            raise ValueError(
                f"multi_graph requires full state_len={STATE_LEN}, got {state_len}"
            )
        return MultiGraphCritic(
            torch.from_numpy(Engine.road_endpoints()),
            hidden_size=MULTI_GRAPH_HIDDEN_SIZE if hidden_size is None else hidden_size,
            privileged=privileged,
        )
    if network == "player_hl":
        if state_len != STATE_LEN:
            raise ValueError(
                f"player_hl requires full state_len={STATE_LEN}, got {state_len}"
            )
        return PlayerHLGaussCritic(
            torch.from_numpy(Engine.road_endpoints()),
            hidden_size=(
                PLAYER_CRITIC_HIDDEN_SIZE if hidden_size is None else hidden_size
            ),
            privileged=privileged,
        )
    if network == "graph":
        return GraphCritic(
            torch.from_numpy(Engine.road_endpoints()),
            state_len=input_size,
            hidden_size=HIDDEN_SIZE if hidden_size is None else hidden_size,
        )
    if network == "ff":
        if hidden_size is not None:
            raise ValueError(
                "critic_hidden_size only applies to graph, multi_graph, or player_hl critics"
            )
        return FeedForwardNN(input_size=input_size, output_size=1)
    raise ValueError(
        f"unknown critic_network: {network!r} (expected {CRITIC_NETWORKS})"
    )
