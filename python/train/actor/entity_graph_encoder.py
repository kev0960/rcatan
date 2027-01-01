"""Entity graph encoder: nodes, roads, tiles, players and resources exchange messages.

The encoder half of the `multi_graph` actor. `MultiGraphBackbone` turns the
flat state into one embedding per entity, and the action heads in
`entity_graph_actor.py` read them.

Why "multi-graph"?
------------------
In `road_graph_encoder.py`, Catan is modeled as a SINGLE homogeneous graph:
  - 54 intersection nodes connected by 72 static 4-dim road edges.
  - Everything else (tiles, players, resources, bank, dev cards, phase,
    trade state) is flattened into a 199-float global vector and stamped
    identically onto all 54 nodes at layer 0 (`Linear(30 + 199, 128)`).

This encoder uses the following entity types:
  - Nodes (54):     intersections (local buildings, pips, dice, ports)
  - Roads (72):     evolving edge embeddings on an opponent-blocked
                    LINE GRAPH (road <-> adjacent road, for Longest Road)
  - Tiles (19):     hex tiles (robber + 6-corner bipartite graph)
  - Players (4):    rotated seats 0..3 (unified schema + owned-board graph)
  - Resources (5):  Brick, Lumber, Ore, Grain, Wool (scarcity, ports,
                    production, opponent holdings, trade valuation)
  - Global (1):     truly game-global state (phase, dev deck, offers left)

Architecture (per game; seat 0 is always the acting player):
------------------------------------------------------------

    2107 public inputs
      -> split_multi_graph_state (Part 2):
           N (54, 30), E (72, 4), T (19, 27), P (4, 22), R (5, 23), G (29)
      -> Separate input projections (PPO default D=128, road width De=64)
      -> L x MultiGraphBlock (Parts 3-6, runs in bf16 autocast on CUDA):
           1a. Local Node <-> Road conv (QK-Norm, evolving E, signed residual)
           1b. Opponent-blocked Line-Graph road update (72 x 4 adjacent roads)
           2.  Bottom-up pooling:
                 Nodes -> Tiles (19 x 6)
                 Owned Buildings & Roads -> Players (4)
                 Pip-weighted Nodes -> Resources (5)
           3.  Global Entity Self-Attention over ONLY 29 tokens:
                 [19 Tiles + 4 Players + 5 Resources + 1 Global]
                 with hex-distance, entity-type, ownership & pip biases
           4.  Top-down broadcast:
                 Updated Tiles + Owning Player -> Nodes (54)
                 + AdaLN-Zero SwiGLU FFN on Nodes
      -> RMSNorm per entity: N (54, D), E (72, De), T (19, D), P (4, D),
         R (5, D), G (D)

See `state_to_vec` in `crates/engine/src/encoding.rs` and `privileged_to_vec`
in `crates/engine_py/src/lib.rs` for exact layouts.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn

from train.shared.player_features import (
    PLAYER_PRIV_RAW_DIM,
    PLAYER_RAW_DIM,
    extract_player_features,
)
from train.shared.rms_norm import make_rms_norm
from train.shared.road_graph_conv import build_neighbor_table
from train.shared.state_action_layout import (
    AWAITING_ROLL,
    BANK,
    BEFORE_ROLL_PHASE,
    CITIES,
    DEV_DECK_LEFT,
    MY_BOUGHT_DEVS,
    MY_GENERIC_PORT,
    MY_PLAYABLE_DEVS,
    MY_RESOURCE_PORTS,
    MY_ROLL_PRODUCTION,
    NODE_DIM,
    NODE_FEATURES,
    NUM_NODES,
    NUM_PLAYERS,
    NUM_RESOURCES,
    NUM_ROADS,
    NUM_TILES,
    OFFER_GIVES,
    OFFER_WANTS,
    OFFERS_LEFT_SLICE,
    PENDING_DEV,
    PHASE,
    ROAD_DIM,
    ROADS,
    ROBBER_TILE,
    SETTLEMENTS,
    TO_DISCARD,
    TRADE_PHASE,
    USED_DEV_THIS_TURN,
)

# ---------------------------------------------------------------------------
# Model Hyperparameters (defaults tuned for RTX 4090 + bf16 autocast)
# ---------------------------------------------------------------------------
# MultiGraphActor constructor defaults. PPO supplies its configured width
# and uses 32 features per attention head.
HIDDEN_SIZE = 192
ROAD_HIDDEN_SIZE = 64
NUM_HEADS = 6
NUM_LAYERS = 4
FFN_MULT = 2  # SwiGLU hidden width = FFN_MULT * HIDDEN_SIZE
AUTOCAST_DTYPE = torch.bfloat16

# ---------------------------------------------------------------------------
# Entity Counts & Board Constants
# ---------------------------------------------------------------------------
MAX_TILES_PER_NODE = 3
MAX_ADJ_ROADS = 4
NUM_GLOBAL_TOKENS = 1
NUM_ENTITY_TOKENS = NUM_TILES + NUM_PLAYERS + NUM_RESOURCES + NUM_GLOBAL_TOKENS  # 29
MAX_TILE_HEX_DIST = 4  # Longest shortest-path between any two hexes on a 19-tile board

# Raw feature widths produced by `split_multi_graph_state` (Part 2).
# Tiles use `tile_decoder` (exact pseudoinverse of `tile_node_inc`) to recover
# exact per-tile resource pips (5), resource one-hot (5), and dice one-hot (10)
# with zero neighbor bleed, plus exact robber flag (1) and corner ports (6).
TILE_RAW_DIM = 5 + 5 + 10 + 1 + 6  # 27
RESOURCE_RAW_DIM = 23  # per-resource features (actor)
RESOURCE_PRIV_RAW_DIM = RESOURCE_RAW_DIM + 3  # +3 true counts in the privileged view
GLOBAL_RAW_DIM = 29  # truly game-global scalars


class MultiGraphFeatures(NamedTuple):
    """Typed entity views extracted from a flat (B, 2107[+33]) state vector.

    Unlike `split_state` in `road_graph_encoder.py` — which returns only
    `(nodes, roads, globals_)` and forces 199 heterogeneous floats into one
    flat vector — every tensor here is aligned to its natural entity axis.
    """

    nodes: torch.Tensor  # (B, 54, 30)
    roads: torch.Tensor  # (B, 72, 4)  owner one-hot (seat 0..3)
    tiles: torch.Tensor  # (B, 19, 27) exact tile prod/dice/robber + corner ports
    players: torch.Tensor  # (B, 4, 22) or (B, 4, 33) when privileged=True
    resources: torch.Tensor  # (B, 5, 23) or (B, 5, 26) when privileged=True
    global_: torch.Tensor  # (B, 29)
    # Auxiliary structural masks kept for message passing and action heads:
    settle_owner: torch.Tensor  # (B, 54, 4) one-hot settlement owner
    city_owner: torch.Tensor  # (B, 54, 4) one-hot city owner
    node_res_pips: torch.Tensor  # (B, 54, 5) pips per resource per node
    tile_res_pips: torch.Tensor  # (B, 19, 5) exact decoded pips/5 per tile & resource


# ===========================================================================
# PART 1: Static Board Tables
# ===========================================================================
# Difference from `road_graph_actor.py`:
#   `road_graph_actor.py` only stores `road_endpoints (72, 2)` inside the encoder
#   and `tile_nodes (19, 6)` inside `robber_head` (so tiles never participate
#   in message passing, and roads never talk to adjacent roads).
#   Here we precompute all fixed Catan incidence tables once at __init__ so
#   every layer runs pure dense tensor gathers (no PyG scatter needed).


def build_tile_tables(
    tile_nodes: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build inverse node->tile lookup, incidence matrix, hex distances, and
    the exact per-tile production decoder.

    Args:
        tile_nodes: (19, 6) long, from `Engine.tile_nodes()`.

    Returns:
        node_tiles: (54, 3) long. Adjacent tile ids for each node (padded with 0).
        node_tile_valid: (54, 3) bool. True for real adjacent tiles, False for pad.
            (Every node on a Catan board touches 1, 2, or 3 tiles.)
        tile_node_inc: (19, 54) float32. Binary incidence matrix: 1.0 if node n
            is one of tile t's 6 corners, else 0.0. Useful for computing dynamic
            Player <-> Tile ownership masks via a single matmul.
        tile_hex_dist: (19, 19) long in {0, 1, 2, 3, 4}. Shortest-path distance
            on the 19-tile hex grid.
        tile_decoder: (19, 54) float32. Left pseudoinverse `(A @ A.T)^-1 @ A` of
            `A.T` (`tile_node_inc.T`). Because `node_feats[..., :15]` is an exact
            unclipped sum `A.T @ tile_prod`, multiplying by `tile_decoder`
            recovers exact per-tile `(resource_pips, dice)` to ~1e-7 with zero
            bleed from adjacent tiles and no Rust encoding changes.
    """

    node_to_tiles = dict[int, list[int]]()
    for tile_id, nodes in enumerate(tile_nodes.tolist()):
        for node_id in nodes:
            node_to_tiles.setdefault(node_id, []).append(tile_id)

    node_tiles = torch.zeros((54, 3), dtype=torch.long, device=tile_nodes.device)
    node_tile_valid = torch.zeros((54, 3), dtype=torch.bool, device=tile_nodes.device)

    for node_id in range(54):
        tiles = node_to_tiles.get(node_id, [])
        node_tiles[node_id, : len(tiles)] = torch.tensor(
            tiles, dtype=torch.long, device=tile_nodes.device
        )
        node_tile_valid[node_id, : len(tiles)] = True

    tile_node_inc = torch.zeros((19, 54), dtype=torch.float32, device=tile_nodes.device)
    for tile_id in range(19):
        nodes = tile_nodes[tile_id]
        tile_node_inc[tile_id, nodes] = 1.0

    tile_hex_dist = torch.zeros((19, 19), dtype=torch.long, device=tile_nodes.device)

    gram = tile_node_inc @ tile_node_inc.T  # (19, 19): 6 on diag, 2 on adj hexes
    tile_adj = gram == 2
    # Why `tile_decoder` exists:
    #   `state_to_vec` in `crates/engine/src/encoding.rs` (node features loop,
    #   `get_tiles_near_node_id`) does NOT emit per-tile resource/dice vectors;
    #   instead, for each of the 54 intersections it SUMS (`+=`, unclipped) the
    #   pips/15 [0:5] and 0.5 dice indicator [5:15] of its 1..3 touching tiles:
    #       node_feats[..., :15] = A^T @ true_tile_feats     (A = tile_node_inc)
    #   Naively averaging a tile's 6 corners smears neighboring tiles into it
    #   (e.g., a 2-Ore next to 6-Brick looks more like Brick than Ore).
    #   Because A has full row rank 19 over the 54 corners (cond(A @ A^T) ≈ 15),
    #   the left pseudoinverse `(A @ A^T)^-1 @ A` satisfies `tile_decoder @ A^T = I_19`,
    #   putting positive weights (summing to 1) on tile t's own 6 corners and
    #   negative cancellation weights on surrounding nodes so every other tile
    #   sums to 0 — recovering exact per-tile (resource, dice) to ~1e-7 with
    #   no changes to `encoding.rs` or old-checkpoint compatibility.
    tile_decoder = torch.linalg.solve(gram, tile_node_inc)  # (19, 54)

    for tile_id in range(19):
        queue = [(tile_id, 0)]
        visited = {tile_id}

        while queue:
            current_tile, dist = queue.pop(0)
            tile_hex_dist[tile_id, current_tile] = dist

            neighbors = (
                tile_adj[current_tile].nonzero(as_tuple=False).flatten().tolist()
            )
            for neighbor in neighbors:
                if neighbor not in visited:
                    queue.append((neighbor, dist + 1))
                    visited.add(neighbor)

    return node_tiles, node_tile_valid, tile_node_inc, tile_hex_dist, tile_decoder


def build_line_graph_tables(
    road_endpoints: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build the Line Graph of the 72 roads: road -> adjacent roads & shared node.

    Why this matters for Catan (and how it differs from `road_graph_encoder.py`):
        In Catan, Longest Road is an EDGE-PATH property, AND an opponent's
        settlement/city at a shared intersection BREAKS road connectivity!
        In `road_graph_encoder.py`, roads never exchange messages directly and stay
        static 4-dim one-hots. With this table, `LineGraphRoadUpdate` (Part 4b)
        passes messages from road r' to road r while explicitly checking whether
        an opponent's building sits on `road_adj_shared_node[r, k]`.

    Args:
        road_endpoints: (72, 2) long, from `Engine.road_endpoints()`.

    Returns:
        road_adj_roads: (72, 4) long. Up to 4 roads sharing an endpoint with r
            (padded with 0).
        road_adj_shared_node: (72, 4) long. The shared node id w between road r
            and `road_adj_roads[r, k]` (padded with 0).
        road_adj_valid: (72, 4) bool. False for padding slots (coastal roads have
            2 or 3 adjacent roads; interior roads have 4).
    """

    road_adj_roads = torch.zeros(
        (72, 4), dtype=torch.long, device=road_endpoints.device
    )
    road_adj_shared_node = torch.zeros(
        (72, 4), dtype=torch.long, device=road_endpoints.device
    )
    road_adj_valid = torch.zeros(
        (72, 4), dtype=torch.bool, device=road_endpoints.device
    )

    node_to_roads = dict[int, list[int]]()
    for road_id, (u, v) in enumerate(road_endpoints.tolist()):
        node_to_roads.setdefault(u, []).append(road_id)
        node_to_roads.setdefault(v, []).append(road_id)

    for road_id, (u, v) in enumerate(road_endpoints.tolist()):
        shared_roads_u = [id for id in node_to_roads.get(u, []) if id != road_id]
        shared_roads_v = [id for id in node_to_roads.get(v, []) if id != road_id]

        for i, id in enumerate(shared_roads_u):
            road_adj_roads[road_id, i] = id
            road_adj_shared_node[road_id, i] = u
            road_adj_valid[road_id, i] = True

        for i, id in enumerate(shared_roads_v):
            road_adj_roads[road_id, i + len(shared_roads_u)] = id
            road_adj_shared_node[road_id, i + len(shared_roads_u)] = v
            road_adj_valid[road_id, i + len(shared_roads_u)] = True

    return road_adj_roads, road_adj_shared_node, road_adj_valid


# ===========================================================================
# PART 2: Lossless Entity State Splitter
# ===========================================================================


def split_multi_graph_state(
    state: torch.Tensor,
    tile_nodes: torch.Tensor,
    tile_decoder: torch.Tensor,
    *,
    privileged: bool = False,
) -> MultiGraphFeatures:
    """Decompose flat (B, STATE_LEN[+PRIVILEGED_LEN]) state into typed entities.

    Difference from `split_state` in `road_graph_encoder.py`:
        - `road_graph_encoder.py` concatenates 199 raw globals onto every node,
          diluting the 30 local node floats (87% of every node's input is
          identical across all 54 nodes!) and scattering each opponent's stats
          across ~10 unrelated slices.
        - Here EVERY float goes cleanly to its natural entity, and all 4 players
          share the EXACT SAME per-seat feature schema (so seats share weights).
        - Per-tile production/dice features are recovered EXACTLY via
          `tile_decoder @ node_feats[..., :15]` (in float32) with zero bleed
          from neighboring hexes.
        - In the privileged view (`privileged=True`), the 33 hidden floats
          align directly into `players[:, 1:4]` (+11 per seat, with seat 0's own
          exact hand/devs/VP filling `players[:, 0]`) and `resources` (+3 true
          opponent resource counts).

    Args:
        state: (B, 2107) for actor, or (B, 2140) when `privileged=True`.
        tile_nodes: (19, 6) long corner table.
        tile_decoder: (19, 54) float32 pseudoinverse from `build_tile_tables`.
        privileged: If True, also parse `state[:, PRIVILEGED_SLICE]` (33 floats).

    Returns:
        MultiGraphFeatures with exact shapes documented on the NamedTuple.
    """

    b = state.shape[0]
    roads = state[:, ROADS].view(b, NUM_ROADS, ROAD_DIM)
    settle_owner = state[:, SETTLEMENTS].view(b, NUM_NODES, NUM_PLAYERS)
    city_owner = state[:, CITIES].view(b, NUM_NODES, NUM_PLAYERS)
    node_feats = state[:, NODE_FEATURES].view(b, NUM_NODES, 22)

    # (B, 54, 30)
    nodes = torch.cat([settle_owner, city_owner, node_feats], dim=-1)
    node_res_pips = node_feats[..., :NUM_RESOURCES]

    # Invert the node-level tile sum from `state_to_vec` in
    # `crates/engine/src/encoding.rs` (`get_tiles_near_node_id`, where each node
    # sums `+= pips/15` into [0:5] and `+= 0.5` into [5:15] across touching tiles).
    # Multiplying by `tile_decoder` (in float32 for clean cancellation) recovers
    # each tile's exact un-mixed production with zero bleed from neighbor hexes:
    #   tile_prod[..., :5]   -> pips/15 on tile's single resource (* 3.0 -> pips/5 in [0, 1])
    #   tile_prod[..., 5:15] -> 0.5 on tile's single dice slot    (* 2.0 -> {0, 1} one-hot)
    # Desert tiles decode to all zeros on all 15 slots. (Robber [15] is NOT
    # additive so we read exact `ROBBER_TILE`; ports [16:22] live on corners.)
    tile_prod = torch.einsum(
        "tn,bnf->btf",
        tile_decoder.to(device=state.device, dtype=torch.float32),
        node_feats[..., :15].float(),
    ).to(dtype=node_feats.dtype)
    tile_res_pips = (tile_prod[..., :NUM_RESOURCES] * 3.0).clamp(min=0.0)  # (B, 19, 5)
    tile_res_onehot = (tile_res_pips > 1e-3).to(dtype=node_feats.dtype)  # (B, 19, 5)
    tile_dice = (tile_prod[..., NUM_RESOURCES:15] * 2.0).clamp(min=0.0)  # (B, 19, 10)
    tile_ports = node_feats[..., 16:22][:, tile_nodes].mean(dim=2)  # (B, 19, 6)

    # (B, 19, 27): exact pips/5 (5) + res one-hot (5) + dice one-hot (10) + robber (1) + ports (6).
    tiles = torch.cat(
        [
            tile_res_pips,
            tile_res_onehot,
            tile_dice,
            state[:, ROBBER_TILE].unsqueeze(-1),
            tile_ports,
        ],
        dim=-1,
    )

    players = extract_player_features(state, privileged=privileged)
    # Reuse the player rows for the resource view. Columns 0:5 hold the
    # visible hand or estimates, 5 the total, and 6:11 expected production.
    hands = players[..., :NUM_RESOURCES]
    production = players[..., 6:11]
    my_roll_prod = state[:, MY_ROLL_PRODUCTION].view(b, NUM_RESOURCES, 10)

    # Resources: (B, 5, 23) [or (B, 5, 26) when privileged].
    resource_parts = [
        hands[:, 0].unsqueeze(-1),  # 1
        my_roll_prod,  # 10
        production[:, 0].unsqueeze(-1),  # 1
        state[:, MY_RESOURCE_PORTS].unsqueeze(-1),  # 1
        state[:, MY_GENERIC_PORT].unsqueeze(-1).expand(b, NUM_RESOURCES, 1),  # 1
        state[:, BANK].unsqueeze(-1),  # 1
        hands[:, 1:].transpose(1, 2),  # 3
        production[:, 1:].transpose(1, 2),  # 3
        state[:, OFFER_GIVES].unsqueeze(-1),  # 1
        state[:, OFFER_WANTS].unsqueeze(-1),  # 1
    ]
    if privileged:
        true_hands = players[:, 1:, PLAYER_RAW_DIM : PLAYER_RAW_DIM + NUM_RESOURCES]
        resource_parts.append(true_hands.transpose(1, 2))  # +3
    resources = torch.cat(resource_parts, dim=-1)

    # Global: (B, 29) truly game-global scalars.
    global_ = torch.cat(
        [
            state[:, PHASE],  # 6
            state[:, BEFORE_ROLL_PHASE],  # 1
            state[:, TRADE_PHASE],  # 3
            state[:, AWAITING_ROLL],  # 1
            state[:, PENDING_DEV],  # 3
            state[:, TO_DISCARD],  # 1
            state[:, MY_PLAYABLE_DEVS],  # 5
            state[:, MY_BOUGHT_DEVS],  # 5
            state[:, USED_DEV_THIS_TURN],  # 1
            state[:, DEV_DECK_LEFT],  # 1
            state[:, MY_GENERIC_PORT],  # 1
            state[:, OFFERS_LEFT_SLICE],  # 1
        ],
        dim=-1,
    )

    return MultiGraphFeatures(
        nodes=nodes,
        roads=roads,
        tiles=tiles,
        players=players,
        resources=resources,
        global_=global_,
        settle_owner=settle_owner,
        city_owner=city_owner,
        node_res_pips=node_res_pips,
        tile_res_pips=tile_res_pips,
    )


# ===========================================================================
# PART 3: Modern Stabilized Building Blocks
# ===========================================================================
# Difference from `road_graph_encoder.py`:
#   In `road_graph_encoder.py`, `GraphEncoder` uses plain LayerNorm, no per-node FFN,
#   and `h = h + torch.relu(conv(norm(h), roads))` (strictly non-negative updates).
#   In `NETWORK.md`, LayerNorm's scale invariance also caused gradient norms to
#   creep up under weight decay (25% of steps clipped in `20261221-202008`).
#   Here we use RMSNorm, SwiGLU FFNs and AdaLN-Zero global conditioning.


class SwiGLU(nn.Module):
    """Pre-norm feed-forward block: `W_down(SiLU(W_gate(x)) * W_up(x))`.

    Difference from `road_graph_encoder.py`:
        `GraphEncoder` has NO per-node FFN at all — only graph attention + ReLU.
        A SwiGLU FFN lets every node/entity compute local nonlinear checks
        (distance rule, port synergy, build readiness) with signed residual output.
    """

    def __init__(self, dim: int, hidden_dim: int | None = None):
        super().__init__()
        hidden_dim = hidden_dim or (FFN_MULT * dim)

        # It is faster to fuse two linear layers into one.
        self.gate_up = nn.Linear(dim, 2 * hidden_dim, bias=False)

        self.gate_down = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(..., dim) -> (..., dim)."""
        gate, up = self.gate_up(x).chunk(2, dim=-1)

        return self.gate_down(F.silu(gate) * up)


class AdaLNZero(nn.Module):
    """Adaptive Layer/RMS Normalization with zero-initialized residual gates.

    Given a global conditioning vector `cond` (B, D) and a normalized tensor `x`
    (B, ..., D), computes:
        shift, scale, gate = proj(SiLU(cond)).chunk(3, dim=-1)
        modulated = norm(x) * (1 + scale) + shift
    and returns `(modulated, gate)` so the caller applies:
        x = x + gate * sublayer(modulated)

    Why zero-initialized?
        Initializing `proj` weights and biases to 0 makes every block start as
        the identity (`scale=0, shift=0, gate=0`), so 4-6 layers train stably
        from step 1 without the gradient spikes seen in deeper `GraphEncoder`
        runs (`20261101-215109`). It also lets the global state `G` (phase,
        hand, pending dev card) multiplicatively gate local node/entity features
        WITHOUT concatenating 199 raw globals onto every node!
    """

    def __init__(
        self,
        dim: int,
        cond_dim: int | None = None,
        *,
        norm_cond: bool = False,
    ):
        super().__init__()

        self.norm = make_rms_norm(dim)
        self.norm_cond = norm_cond
        self.proj = nn.Linear(cond_dim or dim, 3 * dim)

        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(
        self, x: torch.Tensor, cond: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (B, N, D) entity tokens.
            cond: (B, D) global context vector.

        Returns:
            modulated: (B, N, D) = norm(x) * (1 + scale) + shift
            gate: (B, 1, D) residual gate to multiply the sublayer output by.
        """
        if self.norm_cond:
            c = cond.float()
            cond = (
                c * torch.rsqrt(c.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            ).to(cond.dtype)

        # (B, 3 * D) -> (B, 1, 3 * D) -> (B, 1, D) * 3
        shift, scale, gate = self.proj(F.silu(cond)).unsqueeze(1).chunk(3, dim=-1)

        modulated = self.norm(x) * (1 + scale) + shift

        return modulated, gate


# ===========================================================================
# PART 4: Local Road Attention + Opponent-Blocked Line-Graph Road Track
# ===========================================================================


class DenseRoadConv(nn.Module):
    """Upgraded `DenseTransformerConv` with QK-Norm and evolving road features.

    Differences from `train/shared/road_graph_conv.py::DenseTransformerConv`:
        1. `edge_dim` is now `ROAD_HIDDEN_SIZE` (64) — consuming the rich,
           evolving road embeddings `E` from the Line-Graph track instead of
           static 4-dim road owner one-hots.
        2. QK-Norm normalizes each query and the combined neighbor + road
           key along the head dimension before the dot product.
        3. Caller adds a **signed residual** (`N = N + gate * conv(N_mod, E)`),
           NOT `h + torch.relu(...)`.
    """

    def __init__(
        self,
        dim: int,
        heads: int,
        edge_dim: int,
        road_endpoints: torch.Tensor,
    ):
        super().__init__()
        if dim % heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by heads ({heads})")
        self.heads = heads
        self.head_dim = dim // heads

        self.query = nn.Linear(dim, dim, bias=False)
        self.key = nn.Linear(dim, dim, bias=False)
        self.value = nn.Linear(dim, dim, bias=False)
        self.edge = nn.Linear(edge_dim, dim, bias=False)

        self.q_norm = make_rms_norm(self.head_dim)
        self.k_norm = make_rms_norm(self.head_dim)

        neighbors, road_of, valid = build_neighbor_table(road_endpoints)

        self.register_buffer("neighbors", neighbors, persistent=False)
        self.register_buffer("road_of", road_of, persistent=False)
        self.register_buffer("valid", valid, persistent=False)

    def forward(self, nodes: torch.Tensor, roads: torch.Tensor) -> torch.Tensor:
        """
        Args:
            nodes: (B, 54, D) normalized/modulated node vectors.
            roads: (B, 72, De) current road edge embeddings.

        Returns:
            (B, 54, D) neighbor message (caller adds the gated residual).
        """
        query = self.q_norm(
            self.query(nodes).unflatten(dim=-1, sizes=(self.heads, self.head_dim))
        )
        key = self.key(nodes).unflatten(dim=-1, sizes=(self.heads, self.head_dim))
        value = self.value(nodes).unflatten(dim=-1, sizes=(self.heads, self.head_dim))
        edge = self.edge(roads).unflatten(dim=-1, sizes=(self.heads, self.head_dim))

        road_edges = edge[:, self.road_of]
        neighbor_keys = self.k_norm(key[:, self.neighbors] + road_edges)
        neighbor_values = value[:, self.neighbors]

        score = (query.unsqueeze(2) * neighbor_keys).sum(dim=-1) / self.head_dim**0.5
        masked_score = score.masked_fill(
            ~self.valid.unsqueeze(0).unsqueeze(-1), float("-inf")
        )
        alpha = masked_score.softmax(dim=2).unsqueeze(-1)
        message = (alpha * (neighbor_values + road_edges)).sum(dim=2)
        return message.flatten(start_dim=2)


class LineGraphRoadUpdate(nn.Module):
    """Updates the 72 road embeddings from endpoints AND adjacent roads.

    Why this exists (completely absent from `road_graph_encoder.py`):
        Two roads owned by a player meeting at node `w` extend that player's
        road chain ONLY IF no opponent has a settlement or city at `w` — and an
        empty road `r` is buildable by seat `p` if `p` has either an unblocked
        adjacent road `r'` or a building directly at `w`!
        Here, each road `r = (u, v)` receives:
          1. Symmetric endpoint node features `[N_u + N_v, |N_u - N_v|]`
          2. Messages from its up-to-4 adjacent roads `r'` along the Line Graph,
             explicitly tagged with 13 exact per-seat Catan connectivity flags
             at shared node `w`:
               - `open_for` (4):    `adj_r_own * (1 - has_bldg + w_own)`
                 (seat `p` owns `r'` AND `w` is not occupied by an opponent)
               - `blocked_for` (4): `adj_r_own * (has_bldg - w_own)`
                 (seat `p` owns `r'` AND an opponent's building at `w` cuts it)
               - `w_own` (4):       building owner at `w` (allows building road `r`
                 from a settlement even with no adjacent road yet)
               - `chain_link` (1):  `(my_r_own * open_for).sum(-1, keepdim=True)`
                 (both `r` and `r'` owned by same seat AND unblocked at `w`!)
        This gives the network exact Longest Road, road-cutting, and legal
        road-expansion representations for both owned and empty candidate roads.
    """

    def __init__(
        self,
        node_dim: int,
        road_dim: int,
        road_endpoints: torch.Tensor,
    ):
        super().__init__()

        self.register_buffer(
            "road_endpoints",
            torch.as_tensor(road_endpoints, dtype=torch.long),
            persistent=False,
        )
        adj_roads, adj_shared_node, adj_valid = build_line_graph_tables(
            self.road_endpoints
        )

        self.register_buffer("adj_roads", adj_roads, persistent=False)
        self.register_buffer("adj_shared_node", adj_shared_node, persistent=False)
        self.register_buffer("adj_valid", adj_valid, persistent=False)

        self.road_norm = make_rms_norm(road_dim)
        self.node_norm = make_rms_norm(node_dim)
        self.endpoint_proj = nn.Linear(2 * node_dim, road_dim)

        # 13 - for the neighbor connectivity flags.
        # `adj_gate` MUST be nonlinear (GATv2-style) so softmax over the 4
        # neighbor slots does not cancel out the current road's contribution!
        self.adj_msg = nn.Linear(road_dim + 13, road_dim)
        self.adj_gate = nn.Sequential(
            nn.Linear(2 * road_dim + 13, road_dim),
            nn.SiLU(),
            nn.Linear(road_dim, 1, bias=False),
        )
        self.out_mlp = nn.Sequential(
            nn.Linear(3 * road_dim, 2 * road_dim),
            nn.SiLU(),
            nn.Linear(2 * road_dim, road_dim),
        )
        self.res_gate = nn.Parameter(torch.zeros(road_dim))

    def forward(
        self,
        roads: torch.Tensor,
        nodes: torch.Tensor,
        road_owner: torch.Tensor,
        building_owner: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            roads: (B, 72, De) current road embeddings.
            nodes: (B, 54, D) current node embeddings.
            road_owner: (B, 72, 4) one-hot road ownership from state.
            building_owner: (B, 54, 4) one-hot building ownership (`settle + city`).

        Returns:
            (B, 72, De) updated road embeddings (with residual connection).
        """

        r_norm = self.road_norm(roads)
        n_norm = self.node_norm(nodes)

        # Node embeddings at the ends of each road.
        n_u, n_v = (
            n_norm[:, self.road_endpoints[:, 0]],
            n_norm[:, self.road_endpoints[:, 1]],
        )

        endpoint_msg = self.endpoint_proj(
            torch.cat([n_u + n_v, (n_u - n_v).abs()], dim=-1)
        )

        # Note: adj_roads is (72, 4), so we can gather the road embeddings for each adjacent road.
        adj_e = r_norm[:, self.adj_roads]  # (B, 72, 4, De)
        adj_r_own = road_owner[:, self.adj_roads]  # (B, 72, 4, 4)
        w_own = building_owner[:, self.adj_shared_node]  # (B, 72, 4, 4)

        # Compute 13 per-seat connectivity flags:
        my_r_own = road_owner.unsqueeze(2)  # (B, 72, 1, 4)
        has_bldg = w_own.sum(dim=-1, keepdim=True)  # (B, 72, 4, 1)
        open_for = adj_r_own * (1.0 - has_bldg + w_own)  # (B, 72, 4, 4)
        blocked_for = adj_r_own * (has_bldg - w_own)  # (B, 72, 4, 4)
        chain_link = (my_r_own * open_for).sum(dim=-1, keepdim=True)  # (B, 72, 4, 1)

        adj_in = torch.cat([adj_e, open_for, blocked_for, w_own, chain_link], dim=-1)
        adj_score = self.adj_gate(
            torch.cat([r_norm[:, :, None].expand_as(adj_e), adj_in], dim=-1)
        )
        masked_adj_score = adj_score.masked_fill(
            ~self.adj_valid.unsqueeze(0).unsqueeze(-1), float("-inf")
        )
        adj_alpha = masked_adj_score.softmax(dim=2)  # (B, 72, 4, 1)
        adj_pooled = (adj_alpha * self.adj_msg(adj_in)).sum(dim=2)  # (B, 72, De)

        delta = self.out_mlp(torch.cat([r_norm, endpoint_msg, adj_pooled], dim=-1))
        return roads + self.res_gate * delta


# ===========================================================================
# PART 5: 29-Token Global Entity Self-Attention (Tiles + Players + Resources + Global)
# ===========================================================================


class EntityGlobalAttention(nn.Module):
    """Multi-head self-attention with structural biases over the 29 global entities.

    Tokens (dim=1, length 29):
        [0..19)   19 Hex Tiles (`T`)
        [19..23)   4 Players (`P`, rotated: seat 0 = current player)
        [23..28)   5 Resources (`R`: Brick, Lumber, Ore, Grain, Wool)
        [28]       1 Global token (`G`)

    Difference from `road_graph_encoder.py` AND `action_token_transformer_actor.py`:
        - `road_graph_encoder.py` has NO global interaction between distant tiles,
          players, or resources until final `_pool`.
        - `action_token_transformer_actor.py` runs attention over 127 board tokens AND
          628 action tokens (2.5x slower) with NO structural bias.
        - Here, attention is ONLY 29 x 29 = 841 pairs (tiny on RTX 4090!), yet
          carries explicit Catan structural biases:
            1. Static Tile <-> Tile hex distance bias (`d_hex in 0..4`)
            2. Static Entity-Type pair bias (`4 x 4` over Tile/Player/Res/Global)
            3. Dynamic Player <-> Tile ownership bias (player p occupies tile t)
            4. Dynamic Resource <-> Tile pip bias (tile t produces resource r)
    """

    def __init__(
        self,
        dim: int,
        heads: int,
        tile_hex_dist: torch.Tensor,
        tile_node_inc: torch.Tensor,
    ):
        super().__init__()
        if dim % heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by heads ({heads})")

        self.heads = heads
        self.head_dim = dim // heads

        self.register_buffer("tile_hex_dist", tile_hex_dist, persistent=False)
        self.register_buffer("tile_node_inc", tile_node_inc, persistent=False)
        self.register_buffer(
            "entity_types",
            torch.tensor([0] * 19 + [1] * 4 + [2] * 5 + [3], dtype=torch.long),
            persistent=False,
        )

        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)

        self.q_norm = make_rms_norm(self.head_dim)
        self.k_norm = make_rms_norm(self.head_dim)

        self.hex_dist_bias = nn.Embedding(MAX_TILE_HEX_DIST + 1, heads)
        nn.init.zeros_(self.hex_dist_bias.weight)
        self.type_pair_bias = nn.Parameter(torch.zeros(heads, 4, 4))
        self.player_tile_own_bias = nn.Parameter(torch.zeros(heads, 2))
        self.res_tile_pip_bias = nn.Parameter(torch.zeros(heads))

    def forward(
        self,
        z: torch.Tensor,
        settle_owner: torch.Tensor,
        city_owner: torch.Tensor,
        tile_res_pips: torch.Tensor,
    ) -> torch.Tensor:
        """Run 29-token self-attention with Catan structural attention biases.

        In standard scaled dot-product attention, token `i` attends to token `j`
        with raw score `q_i · k_j / sqrt(C)`. Here we add a per-head bias
        `bias[b, h, i, j]` BEFORE softmax so attention knows Catan's geometry
        and current ownership directly:

            score[b, h, i, j] = (q_i · k_j) / sqrt(C) + bias[b, h, i, j]

        The 29 tokens along `dim=1` are laid out in four contiguous slices:
            tiles     = [ 0, 19)  -> 19 hex tiles
            players   = [19, 23)  ->  4 players (seat 0 = acting player)
            resources = [23, 28)  ->  5 resources (Brick, Lumber, Ore, Grain, Wool)
            global    = [28, 29)  ->  1 global token

        So the (29, 29) bias matrix is a 4x4 grid of blocks (query=row, key=col):

                         tiles      players     resources   global
            tiles     [ +hex_dist  +own_bias   +pip_bias    type_bias ]
            players   [ +own_biasᵀ  type_bias   type_bias   type_bias ]
            resources [ +pip_biasᵀ  type_bias   type_bias   type_bias ]
            global    [  type_bias  type_bias   type_bias   type_bias ]

        Args:
            z: (B, 29, D) normalized entity tokens `[T(19), P(4), R(5), G(1)]`.
            settle_owner: (B, 54, 4) settlement ownership one-hot.
            city_owner: (B, 54, 4) city ownership one-hot.
            tile_res_pips: (B, 19, 5) exact decoded pips/5 per tile & resource
                (from `MultiGraphFeatures.tile_res_pips`, zero neighbor bleed!).

        Returns:
            (B, 29, D) attention output (caller adds gated residual).
        """
        b = z.shape[0]
        tiles = slice(0, NUM_TILES)
        players = slice(NUM_TILES, NUM_TILES + NUM_PLAYERS)
        resources = slice(
            NUM_TILES + NUM_PLAYERS, NUM_TILES + NUM_PLAYERS + NUM_RESOURCES
        )

        # ------------------------------------------------------------------
        # 1. Project z -> Q, K, V in (B, H, 29, C) layout for PyTorch SDPA
        # ------------------------------------------------------------------
        # self.qkv(z):                  (B, 29, 3 * D) where D = H * C
        # .unflatten(-1, (3 * H, C)):   (B, 29, 3 * H, C)
        # .transpose(1, 2):             (B, 3 * H, 29, C)  (SDPA wants H at dim=1)
        # .chunk(3, dim=1):             three tensors of shape (B, H, 29, C)
        q, k, v = (
            self.qkv(z)
            .unflatten(dim=-1, sizes=(3 * self.heads, self.head_dim))
            .transpose(1, 2)
            .chunk(3, dim=1)
        )
        # QK-Norm stabilizes dot products along head dim C so attention logits
        # never explode over thousands of PPO iterations.
        q = self.q_norm(q)
        k = self.k_norm(k)

        # ------------------------------------------------------------------
        # 2. Base bias: static entity-type pair bias for every (i, j) pair
        # ------------------------------------------------------------------
        # `entity_types` is (29,) with values in {0=Tile, 1=Player, 2=Res, 3=Global}.
        # `unsqueeze(1)` -> (29, 1) and `unsqueeze(0)` -> (1, 29) broadcast to
        # every (29, 29) pair: `static_bias[h, i, j] = type_pair_bias[h, type(i), type(j)]`.
        # Example: lets head 0 specialize in Player -> Tile and head 1 in Res -> Tile.
        static_bias = self.type_pair_bias[
            :, self.entity_types.unsqueeze(1), self.entity_types.unsqueeze(0)
        ]  # (H, 29, 29)
        # Copy across the batch into a fresh writable buffer before adding the
        # per-game dynamic biases below (`.expand` alone shares memory across B!).
        bias = static_bias.unsqueeze(0).expand(b, -1, -1, -1).clone()  # (B, H, 29, 29)

        # ------------------------------------------------------------------
        # 3. Tile <-> Tile block: static hex-grid distance bias
        # ------------------------------------------------------------------
        # `tile_hex_dist[t1, t2]` is in {0, 1, 2, 3, 4} (same hex .. opposite edge).
        # Lookup gives (19, 19, H) -> permute to (H, 19, 19) to match `bias`.
        hex_bias = self.hex_dist_bias(self.tile_hex_dist).permute(2, 0, 1)
        bias[:, :, tiles, tiles] = bias[:, :, tiles, tiles] + hex_bias

        # ------------------------------------------------------------------
        # 4. Tile <-> Player blocks: dynamic ownership bias
        # ------------------------------------------------------------------
        # `tile_node_inc[t, n]` is 1.0 if node n is one of tile t's 6 corners.
        # Multiplying by `settle_owner[b, n, p]` sums over the 6 corners of tile t,
        # counting how many settlements (or cities) player p owns on tile t!
        inc = self.tile_node_inc.to(dtype=settle_owner.dtype)  # (19, 54)
        t_settle = torch.einsum("tn,bnp->btp", inc, settle_owner)  # (B, 19, 4)
        t_city = torch.einsum("tn,bnp->btp", inc, city_owner)  # (B, 19, 4)

        # Each head learns two scalars: how strongly to bias attention per
        # settlement (`[:, 0]`) and per city (`[:, 1]`) on that tile.
        # Reshaping to (1, H, 1, 1) broadcasts cleanly against (B, 1, 19, 4).
        w_settle = self.player_tile_own_bias[:, 0].view(1, -1, 1, 1)
        w_city = self.player_tile_own_bias[:, 1].view(1, -1, 1, 1)
        own_bias = (
            w_settle * t_settle.unsqueeze(1) + w_city * t_city.unsqueeze(1)
        )  # (B, H, 19, 4)

        # Add symmetrically:
        #   - Tile -> Player: tile t attends strongly to players built on it.
        #   - Player -> Tile: player p attends strongly to tiles they occupy.
        bias[:, :, tiles, players] = bias[:, :, tiles, players] + own_bias
        bias[:, :, players, tiles] = (
            bias[:, :, players, tiles] + own_bias.transpose(-1, -2)
        )

        # ------------------------------------------------------------------
        # 5. Tile <-> Resource blocks: exact dynamic production/pip bias
        # ------------------------------------------------------------------
        # `tile_res_pips` (B, 19, 5) is exact pips/5 on each tile's single true
        # resource (decoded once via `tile_decoder` in `split_multi_graph_state`),
        # so e.g. an Ore hex biases attention ONLY to the Ore token with zero bleed!
        w_pip = self.res_tile_pip_bias.view(1, -1, 1, 1)
        pip_bias = w_pip * tile_res_pips.unsqueeze(1)  # (B, H, 19, 5)

        # Add symmetrically for Tile -> Resource and Resource -> Tile.
        bias[:, :, tiles, resources] = bias[:, :, tiles, resources] + pip_bias
        bias[:, :, resources, tiles] = (
            bias[:, :, resources, tiles] + pip_bias.transpose(-1, -2)
        )

        # ------------------------------------------------------------------
        # 6. Attention scores + float32 softmax + recombine heads to (B, 29, D)
        # ------------------------------------------------------------------
        # Explicit matmul attention is both faster for a tiny 29x29 matrix AND
        # avoids a PyTorch CUDA efficient-attention backward crash under
        # `torch.compile` (which requires `attn_bias.stride(1)` to be a multiple
        # of 4, whereas 29 * 29 = 841 is not).
        scores = torch.matmul(q, k.transpose(-2, -1)) * (self.head_dim**-0.5)
        weights = (scores.float() + bias.float()).softmax(dim=-1).to(dtype=v.dtype)
        attn = torch.matmul(weights, v)  # (B, H, 29, C)
        # Swap back to (B, 29, H, C), flatten H*C -> D, and mix heads with `out`.
        return self.out(attn.transpose(1, 2).flatten(2))


# ===========================================================================
# PART 6: MultiGraphBlock & MultiGraphBackbone
# ===========================================================================


class MultiGraphBlock(nn.Module):
    """One full bottom-up -> global-attention -> top-down multi-graph layer.

    Dataflow inside a single layer:
        1a. Local Node <-> Road message passing (`DenseRoadConv`, gated by AdaLNZero(G))
        1b. Road <-> Road opponent-blocked Line-Graph update (`LineGraphRoadUpdate`)
        2a. Bottom-up Nodes -> Tiles (mean + max over 6 corners -> T)
        2b. Bottom-up Board -> Players (owned settlements, cities, roads -> P)
        2c. Bottom-up Board -> Resources (pip-weighted nodes -> R)
        3.  29-token Global Entity Self-Attention + SwiGLU FFN on `[T, P, R, G]`
        4.  Top-down broadcast Tiles + Owning Player -> Nodes + Node SwiGLU FFN

    Why this beats `GraphEncoder`'s block:
        In ONE layer, every node exchanges exact 1-hop road messages AND sends
        info up to tiles/players/resources, gets full-board comparison via 29x29
        entity attention, and receives updated global + owner context back down!
    """

    def __init__(
        self,
        dim: int,
        road_dim: int,
        heads: int,
        road_endpoints: torch.Tensor,
        tile_nodes: torch.Tensor,
        node_tiles: torch.Tensor,
        node_tile_valid: torch.Tensor,
        tile_node_inc: torch.Tensor,
        tile_hex_dist: torch.Tensor,
        norm_cond: bool = False,
    ):
        super().__init__()
        self.register_buffer(
            "tile_nodes", torch.as_tensor(tile_nodes, dtype=torch.long), persistent=False
        )
        self.register_buffer(
            "node_tiles", torch.as_tensor(node_tiles, dtype=torch.long), persistent=False
        )
        valid = torch.as_tensor(node_tile_valid, dtype=torch.bool)
        self.register_buffer("node_tile_valid", valid, persistent=False)
        self.register_buffer(
            "node_tile_count",
            valid.sum(dim=1, dtype=torch.float32).clamp_min(1.0),
            persistent=False,
        )

        # Step 1: local Node <-> Road conv + opponent-blocked Line-Graph road update.
        self.node_conv_adaln = AdaLNZero(dim, norm_cond=norm_cond)
        self.node_conv = DenseRoadConv(dim, heads, road_dim, road_endpoints)
        self.road_update = LineGraphRoadUpdate(dim, road_dim, road_endpoints)

        # Step 2: bottom-up board -> {Tiles, Players, Resources}.
        # Project only the incoming pooled messages (the residual preserves the
        # target token itself), keeping parameter count lean.
        self.bu_node_norm = make_rms_norm(dim)
        self.bu_road_norm = make_rms_norm(road_dim)
        self.n2t = nn.Linear(2 * dim, dim)
        self.n2t_gate = nn.Parameter(torch.zeros(dim))
        self.b2p = nn.Linear(2 * dim + road_dim, dim)
        self.b2p_gate = nn.Parameter(torch.zeros(dim))
        self.b2r = nn.Linear(dim, dim)
        self.b2r_gate = nn.Parameter(torch.zeros(dim))

        # Step 3: 29-token Global Entity Self-Attention + SwiGLU over [T, P, R, G].
        self.z_attn_norm = make_rms_norm(dim)
        self.entity_attn = EntityGlobalAttention(
            dim, heads, tile_hex_dist, tile_node_inc
        )
        self.z_attn_gate = nn.Parameter(torch.zeros(dim))
        self.z_ffn_norm = make_rms_norm(dim)
        self.z_ffn = SwiGLU(dim)
        self.z_ffn_gate = nn.Parameter(torch.zeros(dim))

        # Step 4: top-down {Tiles, Owning Player} -> Nodes + Node SwiGLU FFN.
        self.td_tile_norm = make_rms_norm(dim)
        self.td_player_norm = make_rms_norm(dim)
        self.t2n = nn.Linear(3 * dim, dim)
        self.t2n_gate = nn.Parameter(torch.zeros(dim))
        self.node_ffn_adaln = AdaLNZero(dim, norm_cond=norm_cond)
        self.node_ffn = SwiGLU(dim)

    def forward(
        self,
        nodes: torch.Tensor,
        roads: torch.Tensor,
        tiles: torch.Tensor,
        players: torch.Tensor,
        resources: torch.Tensor,
        global_: torch.Tensor,
        *,
        road_owner: torch.Tensor,
        settle_owner: torch.Tensor,
        city_owner: torch.Tensor,
        node_res_pips: torch.Tensor,
        tile_res_pips: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Run one multi-graph block and return updated `(N, E, T, P, R, G)`."""
        g_vec = global_.squeeze(1)  # (B, D)
        building_owner = settle_owner + city_owner  # (B, 54, 4)

        # ------------------------------------------------------------------
        # Step 1: Local Node <-> Road conv + Line-Graph road update
        # ------------------------------------------------------------------
        n_mod, gate_conv = self.node_conv_adaln(nodes, g_vec)
        nodes = nodes + gate_conv * self.node_conv(n_mod, roads)
        roads = self.road_update(roads, nodes, road_owner, building_owner)

        # ------------------------------------------------------------------
        # Step 2: Bottom-up pooling (Nodes/Roads -> Tiles, Players, Resources)
        # ------------------------------------------------------------------
        n_bu = self.bu_node_norm(nodes)
        r_bu = self.bu_road_norm(roads)

        # 2a. Nodes -> Tiles (mean + max over each tile's 6 corners).
        corners = n_bu[:, self.tile_nodes]  # (B, 19, 6, D)
        tiles = tiles + self.n2t_gate * self.n2t(
            torch.cat([corners.mean(dim=2), corners.amax(dim=2)], dim=-1)
        )

        # 2b. Board -> Players (owned settlements, cities, and roads, scaled by piece caps).
        s_own = settle_owner.to(dtype=n_bu.dtype)
        c_own = city_owner.to(dtype=n_bu.dtype)
        r_own = road_owner.to(dtype=r_bu.dtype)
        p_settle = torch.einsum("bnp,bnd->bpd", s_own, n_bu) / 5.0
        p_city = torch.einsum("bnp,bnd->bpd", c_own, n_bu) / 4.0
        p_road = torch.einsum("brp,bre->bpe", r_own, r_bu) / 15.0
        players = players + self.b2p_gate * self.b2p(
            torch.cat([p_settle, p_city, p_road], dim=-1)
        )

        # 2c. Board -> Resources (pip-weighted node embeddings per resource).
        pips_w = node_res_pips.to(dtype=n_bu.dtype)
        r_board = torch.einsum("bnr,bnd->brd", pips_w, n_bu) / 10.0
        resources = resources + self.b2r_gate * self.b2r(r_board)

        # ------------------------------------------------------------------
        # Step 3: 29-token Global Entity Self-Attention + SwiGLU
        # ------------------------------------------------------------------
        z = torch.cat([tiles, players, resources, global_], dim=1)  # (B, 29, D)
        z = z + self.z_attn_gate * self.entity_attn(
            self.z_attn_norm(z), settle_owner, city_owner, tile_res_pips
        )
        z = z + self.z_ffn_gate * self.z_ffn(self.z_ffn_norm(z))
        tiles, players, resources, global_ = z.split(
            [NUM_TILES, NUM_PLAYERS, NUM_RESOURCES, NUM_GLOBAL_TOKENS], dim=1
        )

        # ------------------------------------------------------------------
        # Step 4: Top-down broadcast (Tiles + Owning Player -> Nodes) + Node FFN
        # ------------------------------------------------------------------
        t_td = self.td_tile_norm(tiles)
        p_td = self.td_player_norm(players)

        # Coastal nodes only touch 1 or 2 tiles; mask invalid padding slots!
        adj_t = t_td[:, self.node_tiles]  # (B, 54, 3, D)
        valid_mask = self.node_tile_valid.view(1, NUM_NODES, MAX_TILES_PER_NODE, 1)
        count = self.node_tile_count.to(dtype=adj_t.dtype).view(1, NUM_NODES, 1)
        adj_t_mean = (adj_t * valid_mask).sum(dim=2) / count
        adj_t_max = adj_t.masked_fill(~valid_mask, -1e4).amax(dim=2)

        # Owning player token (zero vector on unoccupied nodes).
        b_own = building_owner.to(dtype=p_td.dtype)
        p_owner = torch.einsum("bnp,bpd->bnd", b_own, p_td)

        nodes = nodes + self.t2n_gate * self.t2n(
            torch.cat([adj_t_mean, adj_t_max, p_owner], dim=-1)
        )

        # Node SwiGLU FFN modulated by the freshly updated Global token.
        n_mod, gate_ffn = self.node_ffn_adaln(nodes, global_.squeeze(1))
        nodes = nodes + gate_ffn * self.node_ffn(n_mod)

        return nodes, roads, tiles, players, resources, global_


class MultiGraphBackbone(nn.Module):
    """Encodes a flat Catan state into evolved entity embeddings `(N, E, T, P, R, G)`.

    MultiGraphActor uses the public view. MultiGraphCritic uses GraphEncoder
    and calls extract_player_features directly.
    """

    def __init__(
        self,
        road_endpoints: torch.Tensor,
        tile_nodes: torch.Tensor,
        *,
        num_layers: int = NUM_LAYERS,
        dim: int = HIDDEN_SIZE,
        road_dim: int = ROAD_HIDDEN_SIZE,
        heads: int = NUM_HEADS,
        privileged: bool = False,
        norm_cond: bool = False,
    ):
        super().__init__()
        self.privileged = privileged
        self.dim = dim
        self.road_dim = road_dim

        endpoints = torch.as_tensor(road_endpoints, dtype=torch.long)
        corners = torch.as_tensor(tile_nodes, dtype=torch.long)
        assert endpoints.shape == (NUM_ROADS, 2)
        assert corners.shape == (NUM_TILES, 6)
        self.register_buffer("road_endpoints", endpoints, persistent=False)
        self.register_buffer("tile_nodes", corners, persistent=False)

        node_tiles, node_tile_valid, tile_node_inc, tile_hex_dist, tile_decoder = (
            build_tile_tables(corners)
        )
        self.register_buffer("tile_decoder", tile_decoder, persistent=False)

        # Separate per-entity input projections (no 54x global broadcast!).
        self.node_in = nn.Linear(NODE_DIM, dim)
        self.road_in = nn.Linear(ROAD_DIM, road_dim)
        self.tile_in = nn.Linear(TILE_RAW_DIM, dim)
        self.player_in = nn.Linear(
            PLAYER_PRIV_RAW_DIM if privileged else PLAYER_RAW_DIM, dim
        )
        self.resource_in = nn.Linear(
            RESOURCE_PRIV_RAW_DIM if privileged else RESOURCE_RAW_DIM, dim
        )
        self.global_in = nn.Linear(GLOBAL_RAW_DIM, dim)

        # Learned seat-order and resource-type identity embeddings.
        self.seat_emb = nn.Parameter(torch.randn(1, NUM_PLAYERS, dim) * 0.02)
        self.res_emb = nn.Parameter(torch.randn(1, NUM_RESOURCES, dim) * 0.02)

        self.blocks = nn.ModuleList(
            MultiGraphBlock(
                dim=dim,
                road_dim=road_dim,
                heads=heads,
                road_endpoints=endpoints,
                tile_nodes=corners,
                node_tiles=node_tiles,
                node_tile_valid=node_tile_valid,
                tile_node_inc=tile_node_inc,
                tile_hex_dist=tile_hex_dist,
                norm_cond=norm_cond,
            )
            for _ in range(num_layers)
        )

        # Final output RMSNorms before the heads.
        self.node_out_norm = make_rms_norm(dim)
        self.road_out_norm = make_rms_norm(road_dim)
        self.tile_out_norm = make_rms_norm(dim)
        self.player_out_norm = make_rms_norm(dim)
        self.resource_out_norm = make_rms_norm(dim)
        self.global_out_norm = make_rms_norm(dim)

    def forward(
        self, state: torch.Tensor
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        MultiGraphFeatures,
    ]:
        """
        Args:
            state: (B, 2107) for the actor, or (B, 2140) for the privileged view.

        Returns:
            `(N, E, T, P, R, G, raw_feats)` all in float32, where:
              N: (B, 54, D), E: (B, 72, De), T: (B, 19, D),
              P: (B, 4, D),  R: (B, 5, D),   G: (B, D) (squeezed from (B, 1, D)).
        """
        # Split & decode exact tiles in float32 before entering bf16 autocast.
        feats = split_multi_graph_state(
            state, self.tile_nodes, self.tile_decoder, privileged=self.privileged
        )

        on_gpu = state.device.type == "cuda"
        with torch.autocast(
            device_type=state.device.type, dtype=AUTOCAST_DTYPE, enabled=on_gpu
        ):
            nodes = self.node_in(feats.nodes)
            roads = self.road_in(feats.roads)
            tiles = self.tile_in(feats.tiles)
            players = self.player_in(feats.players) + self.seat_emb
            resources = self.resource_in(feats.resources) + self.res_emb
            global_ = self.global_in(feats.global_).unsqueeze(1)  # (B, 1, D)

            for block in self.blocks:
                nodes, roads, tiles, players, resources, global_ = block(
                    nodes,
                    roads,
                    tiles,
                    players,
                    resources,
                    global_,
                    road_owner=feats.roads,
                    settle_owner=feats.settle_owner,
                    city_owner=feats.city_owner,
                    node_res_pips=feats.node_res_pips,
                    tile_res_pips=feats.tile_res_pips,
                )

            nodes = self.node_out_norm(nodes)
            roads = self.road_out_norm(roads)
            tiles = self.tile_out_norm(tiles)
            players = self.player_out_norm(players)
            resources = self.resource_out_norm(resources)
            global_ = self.global_out_norm(global_).squeeze(1)

        return (
            nodes.float(),
            roads.float(),
            tiles.float(),
            players.float(),
            resources.float(),
            global_.float(),
            feats,
        )


# ===========================================================================
# Suggested Verification Checklist (for `test_entity_graph_encoder.py`)
# ===========================================================================
# Write unit tests as you complete each part — catching shape/mask bugs early
# saves hours of wasted GPU runs!
#
#   1. Topology tables (Part 1):
#      - `tile_node_inc` has row sums == 6 and col sums in {1, 2, 3}.
#      - `node_tiles` / `node_tile_valid` is the exact inverse of `tile_nodes`.
#      - `tile_hex_dist` is symmetric, 0 on diagonal, max == 4, and has exact
#        distance-1 pairs equal to tiles sharing 2 corner nodes.
#      - `road_adj_roads` is symmetric, never self-adjacent, valid counts in
#        {2, 3, 4}, and `road_adj_shared_node[r, k]` is genuinely in both
#        `road_endpoints[r]` and `road_endpoints[adj_r]`.
#
#   2. State splitter (Part 2):
#      - On real `Engine(batch_size=8).state_with_privileged()` trajectories,
#        verify Seat 0's derived `expected_production`, `total_cards`, and
#        `dev_total` match the exact scale of seats 1..3 (rotate a player to
#        seat 0 vs seat 1 on the same game state and compare!).
#      - Verify all tensors are finite and have exact expected shapes.
#
#   3. Modules & Padding Invariance (Parts 3-6):
#      - Changing indices in padding slots (`~valid` in `DenseRoadConv`,
#        `~adj_valid` in `LineGraphRoadUpdate`, `~node_tile_valid` in
#        `MultiGraphBlock`) must change outputs by 0.0!
#      - At initialization, `AdaLNZero` gates are 0 so `MultiGraphBlock` starts
#        close to identity (no exploding activations at depth 4-6).
#      - Road permutation / endpoint flip symmetry: swapping `(u, v)` of a road
#        gives the exact same road score.
