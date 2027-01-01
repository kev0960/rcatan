"""Picks the actor network: the options a run can choose and `build_actor`."""

import torch
from catan_engine import Engine
from torch import nn

from train.actor.action_token_transformer_actor import TransformerActor
from train.actor.entity_graph_actor import MultiGraphActor
from train.actor.road_graph_actor import GraphActor
from train.shared.flat_mlp import FeedForwardNN
from train.shared.road_graph_encoder import MULTI_GRAPH_HIDDEN_SIZE, NUM_LAYERS
from train.shared.state_action_layout import NUM_ACTIONS, STATE_LEN

# Actor architectures: "graph", "multi_graph", or "ff".
NETWORKS = ("graph", "multi_graph", "ff")
DEFAULT_NETWORK = "graph"
MULTI_GRAPH_HEAD_DIM = 32

# How the graph actor turns the encoder's output into the 628 logits:
# - "entity-trade-shared": proposals and responses share a trade evaluator
#   fed by the pooled hidden layer.
# - "entity-trade-split": a separate projection and readouts for all trades
#   so the rest of the actor can be frozen.
# - "entity-trade": entity-robber with a separate proposal-only scorer.
# - "entity-robber" (GraphActor with tile_nodes): per-road, per-node and
#   per-tile (robber) heads, plus a pooled head for the rest. Added 2026-11-06.
# - "entity" (GraphActor): the same, but the robber moves come from the
#   pooled head. Every graph run up to 2026-11-06 (230211, 115058, ...).
# - "transformer" (TransformerActor: learned action tokens attend over the
#   board).
# - "transformer-wired" (TransformerActor with tile_nodes): the same, but each
#   action token starts from the board tokens it acts on. Added 2026-11-07.
ACTOR_HEADS = (
    "entity-trade-shared",
    "entity-trade-split",
    "entity-trade",
    "entity-robber",
    "entity",
    "transformer",
    "transformer-wired",
)
DEFAULT_ACTOR_HEAD = "entity-trade-shared"
# The head of a checkpoint that doesn't record one: they all predate the
# actor_head setting, so they are "entity". Feed-forward runs record it too,
# though their single head ignores it.
LEGACY_ACTOR_HEAD = "entity"


def _multi_graph_heads(hidden_size: int) -> int:
    if hidden_size <= 0 or hidden_size % MULTI_GRAPH_HEAD_DIM:
        raise ValueError(
            "multi_graph hidden_size must be a positive multiple of "
            f"{MULTI_GRAPH_HEAD_DIM}, got {hidden_size}"
        )
    return hidden_size // MULTI_GRAPH_HEAD_DIM


def build_actor(
    network: str,
    num_layers: int = NUM_LAYERS,
    actor_head: str = DEFAULT_ACTOR_HEAD,
    state_len: int = STATE_LEN,
    num_actions: int = NUM_ACTIONS,
    hidden_size: int | None = None,
) -> nn.Module:
    """Build the actor; layer count applies to graph/multi_graph, actor_head
    applies to graph, and hidden_size applies to multi_graph. `state_len` is
    the state the actor was trained on; it always runs on the current state.
    `num_actions` is the action space it outputs logits for. The older sizes
    are LOADABLE_STATE_LENS and LOADABLE_NUM_ACTIONS in train/ppo.py."""
    if network == "multi_graph":
        if state_len != STATE_LEN:
            raise ValueError(
                f"multi_graph requires full state_len={STATE_LEN}, got {state_len}"
            )
        if num_actions != NUM_ACTIONS:
            raise ValueError(
                f"multi_graph requires num_actions={NUM_ACTIONS}, got {num_actions}"
            )
        dim = MULTI_GRAPH_HIDDEN_SIZE if hidden_size is None else hidden_size
        return MultiGraphActor(
            torch.from_numpy(Engine.road_endpoints()),
            torch.from_numpy(Engine.tile_nodes()),
            torch.from_numpy(Engine.trade_offers()),
            num_layers=num_layers,
            dim=dim,
            heads=_multi_graph_heads(dim),
        )
    if hidden_size is not None:
        raise ValueError("hidden_size only applies to multi_graph networks")
    if network == "graph":
        if actor_head not in ACTOR_HEADS:
            raise ValueError(
                f"unknown actor head: {actor_head!r} (expected {ACTOR_HEADS})"
            )
        road_endpoints = torch.from_numpy(Engine.road_endpoints())
        uses_trade_head = actor_head.startswith("entity-trade")
        tile_nodes = (
            torch.from_numpy(Engine.tile_nodes())
            if uses_trade_head or actor_head in ("entity-robber", "transformer-wired")
            else None
        )
        if actor_head.startswith("transformer"):
            return TransformerActor(
                road_endpoints, num_layers, state_len, tile_nodes, num_actions
            )
        return GraphActor(
            road_endpoints,
            num_layers,
            tile_nodes,
            state_len,
            num_actions,
            trade_offers=(
                torch.from_numpy(Engine.trade_offers()) if uses_trade_head else None
            ),
            proposal_only=actor_head == "entity-trade",
            split_trade=actor_head == "entity-trade-split",
        )
    if network == "ff":
        return FeedForwardNN(input_size=state_len, output_size=num_actions)
    raise ValueError(
        f"unknown network: {network!r} (expected {NETWORKS})"
    )
