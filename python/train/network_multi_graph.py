"""Multi-graph actor and graph critic with board-grounded player embeddings for PPO.

The actor and critic share the player feature layout and learn separate weights.
The actor runs a heterogeneous graph. The critic uses the board encoder from
`network_graph.py` and a small network shared across the four seats.

Why "multi-graph"?
------------------
In `network_graph.py`, Catan is modeled as a SINGLE homogeneous graph:
  - 54 intersection nodes connected by 72 static 4-dim road edges.
  - Everything else (tiles, players, resources, bank, dev cards, phase,
    trade state) is flattened into a 199-float global vector and stamped
    identically onto all 54 nodes at layer 0 (`Linear(30 + 199, 128)`).

The multi-graph actor uses the following entity types:
  - Nodes (54):     intersections (local buildings, pips, dice, ports)
  - Roads (72):     evolving edge embeddings on an opponent-blocked
                    LINE GRAPH (road <-> adjacent road, for Longest Road)
  - Tiles (19):     hex tiles (robber + 6-corner bipartite graph)
  - Players (4):    rotated seats 0..3 (unified schema + owned-board graph)
  - Resources (5):  Brick, Lumber, Ore, Grain, Wool (scarcity, ports,
                    production, opponent holdings, trade valuation)
  - Global (1):     truly game-global state (phase, dev deck, offers left)

Architecture at a glance (per game; seat 0 is always the acting player):
------------------------------------------------------------------------

    MultiGraphActor (2107 public inputs)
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
      -> Typed Entity Action Heads (Parts 7-8, orthogonal init gain=0.01):
           |-- road_head:      [E_r, N_u + N_v, |N_u - N_v|, G] -> 72
           |-- node_head:      [N_n, G, P_0]                    -> 54 settle + 54 city
           |-- robber_head:    [T_k, G]                         -> 19
           |-- steal_head:     shared over P[0..3]              -> 4 (seat 0 masked)
           |-- resource_head:  shared over R[0..4]              -> 5 discard + 5 YoP + 5 mono
           |-- exchange_head:  contextual (give @ R, recv @ R) + build unlocks
           |                     |-- maritime trades            -> 75
           |                     |-- domestic proposals (120/320) -> 320
           |                     +-- bilateral Accept/Reject    -> 2 (sees P_offerer!)
           |-- partner_head:   shared over P[1..3] + None       -> 4
           +-- scalar_head:    [G, P_0, mean/max P_1..3, N]     -> 9 remaining actions
      -> Training-only Actor Aux Head:
           +-- belief_head:    P[1..3] -> (3, 11) true opponent hands/devs/VP

    MultiGraphCritic (Part 9, shown at graph width 128)
      State (2107 public inputs + optional 33 hidden opponent features)
        |-- GraphEncoder (3 layers, 4 heads) -> 54 intersection embeddings h
        |     -> node mean + node max + globals (199 public or 232 privileged)
        |     -> board vector (455 or 488)
        +-- per-seat [p_settle (128), p_city (128), player_features (22 or 33), seat_onehot (4)]
              -> shared 2-layer SiLU MLP (282|293 -> 32 -> 32)
              -> residual 4-seat self-attention (QK-Norm, 2 heads) + SiLU FFN + LayerNorm -> P (4, 32)
              |-- training-only winner_head: shared Linear(32, 1) -> (4,) win logits (4-way CE)
              +-- pool [P0, mean(P1..3), max(P1..3)] (96)
      Concatenate board and pooled players (551 or 584)
        -> Linear(551 or 584, 128) -> SiLU -> Linear(128, 1)
        -> acting player's scalar value, trained with PPO's mean squared error

See `state_to_vec` and `action_to_index` in `crates/engine/src/encoding.rs`
and `privileged_to_vec` in `crates/engine_py/src/lib.rs` for exact layouts.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn

from train.dense_conv import build_neighbor_table
from train.network_graph import HIDDEN_SIZE as GRAPH_HIDDEN_SIZE
from train.network_graph import (
    ACCEPT_TRADE,
    CITIES,
    END_TURN,
    HAND,
    INITIATE_TRADE,
    NORMAL_TURN_PHASE,
    NODE_DIM,
    NODE_FEATURES,
    NUM_ACTIONS,
    NUM_DISCARD_ACTIONS,
    NUM_NODES,
    NUM_ROADS,
    NUM_TILES,
    NUM_TRADE_OFFERS,
    OFFERS_LEFT,
    OFFER_GIVES,
    OFFER_WANTS,
    PROPOSE_TRADE_PHASE,
    REJECT_TRADE,
    ROAD_DIM,
    ROADS,
    ROLL_DICE,
    SELECT_NO_TRADE_PARTNER,
    SETTLEMENTS,
    STATE_LEN,
    TRADE_OFFERS,
    GraphEncoder,
    _pool,
    pooled_dim,
)

# ---------------------------------------------------------------------------
# Model Hyperparameters (defaults tuned for RTX 4090 + bf16 autocast)
# ---------------------------------------------------------------------------
# MultiGraphActor constructor defaults. PPO supplies its configured width
# and uses 32 features per attention head. The critic uses GraphEncoder.
HIDDEN_SIZE = 192
ROAD_HIDDEN_SIZE = 64
PLAYER_HIDDEN_SIZE = 32
PLAYER_ATTN_HEADS = 2
MULTI_GRAPH_CRITIC_VERSION = 2
NUM_HEADS = 6
NUM_LAYERS = 4
FFN_MULT = 2  # SwiGLU hidden width = FFN_MULT * HIDDEN_SIZE
AUTOCAST_DTYPE = torch.bfloat16

# ---------------------------------------------------------------------------
# Entity Counts & Board Constants
# ---------------------------------------------------------------------------
NUM_PLAYERS = 4
NUM_RESOURCES = 5
MAX_TILES_PER_NODE = 3
MAX_ADJ_ROADS = 4
NUM_GLOBAL_TOKENS = 1
NUM_ENTITY_TOKENS = NUM_TILES + NUM_PLAYERS + NUM_RESOURCES + NUM_GLOBAL_TOKENS  # 29
MAX_TILE_HEX_DIST = 4  # Longest shortest-path between any two hexes on a 19-tile board

# Maritime trades: [208, 283) -> 5 give_r * 3 ratios (2,3,4) * 5 want_r = 75.
MARITIME_START = 208
NUM_MARITIME_ACTIONS = 75
NUM_ACTIVE_TRADE_OFFERS = 120  # Enabled 1:1 (20), 1:2 (50), 2:1 (50) out of 320
NUM_DEV_TYPES = 5
PRIVILEGED_PER_OPP = 11  # true hand (5) + true dev breakdown (5) + true VP (1)
PRIVILEGED_LEN = 3 * PRIVILEGED_PER_OPP  # 33

# Exact state slices from `crates/engine/src/encoding.rs` (2,107 public floats).
# Keeping all offsets here lets you focus on architecture rather than indexing.
OPP_TOTAL_CARDS = slice(725, 728)  # 3: seats 1..3 total cards / 20, clipped
LONGEST_ROAD_HOLDER = slice(728, 732)  # 4: rotated one-hot
MY_ROLL_PRODUCTION = slice(
    1920, 1970
)  # 5 * 10: (resource, dice_slot) cards / 4, clipped
MY_RESOURCE_PORTS = slice(1970, 1975)  # 5: 2:1 ports owned by seat 0
MY_GENERIC_PORT = slice(1975, 1976)  # 1: 3:1 port owned by seat 0
PHASE = slice(1976, 1982)  # 6: initial settle/road, discard, robber, steal, main
PENDING_DEV = slice(1982, 1985)  # 3: road building, year of plenty, monopoly
TO_DISCARD = slice(1985, 1986)  # 1: cards seat 0 still must discard / 10
MY_PLAYABLE_DEVS = slice(1986, 1991)  # 5: playable dev cards / 5, clipped
MY_BOUGHT_DEVS = slice(1991, 1996)  # 5: bought this turn / 2, clipped
USED_DEV_THIS_TURN = slice(1996, 1997)  # 1: binary flag
VPS = slice(1997, 2001)  # 4: VP / 10 (seat 0 full, seats 1..3 public)
KNIGHTS_PLAYED = slice(2001, 2005)  # 4: knights / 7, clipped
LARGEST_ARMY_HOLDER = slice(2005, 2009)  # 4: rotated one-hot
ROAD_LENGTHS = slice(2009, 2013)  # 4: longest road length / 15
OPP_DEV_COUNTS = slice(2013, 2016)  # 3: seats 1..3 (held + bought) / 5, clipped
OPP_CARD_ESTIMATES = slice(2016, 2031)  # 3 * 5: Bayesian estimates / 10, clipped
BEFORE_ROLL_PHASE = slice(2031, 2032)  # 1: BeforeRoll phase flag
AWAITING_ROLL = slice(2032, 2033)  # 1: dice not yet rolled this turn
OPP_EXPECTED_PROD = slice(2033, 2048)  # 3 * 5: sum(cards * pips) / 36
BANK = slice(2048, 2053)  # 5: bank cards / 19
DEV_DECK_LEFT = slice(2053, 2054)  # 1: dev cards left / 25
PIECES_LEFT = slice(2054, 2066)  # 4 * 3: [roads/15, settlements/5, cities/4]
ROBBER_TILE = slice(2066, 2085)  # 19: one-hot tile id
TRADE_PHASE = slice(2085, 2088)  # 3: propose, respond, select_partner
OFFERER = slice(2098, 2102)  # 4: rotated one-hot
ACCEPTED = slice(2102, 2106)  # 4: rotated multi-hot
OFFERS_LEFT_SLICE = slice(2106, 2107)  # 1: remaining offers / 3
PRIVILEGED_SLICE = slice(STATE_LEN, STATE_LEN + PRIVILEGED_LEN)

# Raw feature widths produced by `split_multi_graph_state` (Part 2).
# Tiles use `tile_decoder` (exact pseudoinverse of `tile_node_inc`) to recover
# exact per-tile resource pips (5), resource one-hot (5), and dice one-hot (10)
# with zero neighbor bleed, plus exact robber flag (1) and corner ports (6).
TILE_RAW_DIM = 5 + 5 + 10 + 1 + 6  # 27
PLAYER_RAW_DIM = 22  # aligned public features per seat (all 4 seats)
PLAYER_PRIV_RAW_DIM = PLAYER_RAW_DIM + PRIVILEGED_PER_OPP  # 33 for critic
RESOURCE_RAW_DIM = 23  # per-resource features (actor)
RESOURCE_PRIV_RAW_DIM = RESOURCE_RAW_DIM + 3  # +3 true counts in the privileged view
GLOBAL_RAW_DIM = 29  # truly game-global scalars

# Dice pips in `encoding.rs` dice_slot order: [2, 3, 4, 5, 6, 8, 9, 10, 11, 12].
PIPS_10 = (1.0, 2.0, 3.0, 4.0, 5.0, 5.0, 4.0, 3.0, 2.0, 1.0)

# Build recipes in `Resource::ALL` order: [Brick, Lumber, Ore, Grain, Wool].
# Rows: [Road, Settlement, City, DevCard].
BUILD_COSTS = (
    (1.0, 1.0, 0.0, 0.0, 0.0),  # Road
    (1.0, 1.0, 0.0, 1.0, 1.0),  # Settlement
    (0.0, 0.0, 3.0, 2.0, 0.0),  # City
    (0.0, 0.0, 1.0, 1.0, 1.0),  # Dev Card
)

# Proposed HL-Gauss experiment, unused by the scalar critic.
# Why [-1.3, +2.1]? With VP reward shaping (+0.1/VP up to ~8 VP) plus terminal
# win/loss (+1 / -1) and possible Longest Road loss (-0.2), discounted returns
# span roughly [-1.2, +1.8]. Leaving margin on both ends prevents boundary bias.
HL_GAUSS_NUM_BINS = 51
HL_GAUSS_V_MIN = -1.3
HL_GAUSS_V_MAX = 2.1
HL_GAUSS_SIGMA_RATIO = 0.75  # sigma = 0.75 * bin_width (Farebrother et al., ICML 2024)


class MultiGraphFeatures(NamedTuple):
    """Typed entity views extracted from a flat (B, 2107[+33]) state vector.

    Unlike `split_state` in `network_graph.py` — which returns only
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
# PART 1: Static Board & Exchange Tables
# ===========================================================================
# Difference from `network_graph.py`:
#   `network_graph.py` only stores `road_endpoints (72, 2)` inside the encoder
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

    Why this matters for Catan (and how it differs from `network_graph.py`):
        In Catan, Longest Road is an EDGE-PATH property, AND an opponent's
        settlement/city at a shared intersection BREAKS road connectivity!
        In `network_graph.py`, roads never exchange messages directly and stay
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


def build_maritime_offers() -> torch.Tensor:
    """Build the fixed (75, 2, 5) exchange catalog for MaritimeTrade [208, 283).

    Difference from `network_graph.py`:
        `network_graph.py` dumps all 75 maritime trades into 75 independent,
        unshared output rows of `pooled_head`. By representing them as explicit
        `(give_counts, want_counts)` tensors — matching `encoding.rs` L69-L73:
            offset = give_r * 15 + amt_idx * 5 + want_r
            give_amt = amt_idx + 2   (2, 3, or 4)
        — `BilateralExchangeHead` can score maritime trades with shared weights,
        contextual resource tokens `R[0..4]`, and exact build-unlock features.

    Returns:
        terms: (75, 2, 5) float32 tensor where terms[i, 0] is the cards given to
            the bank (e.g., [0, 3, 0, 0, 0]) and terms[i, 1] is the 1 card
            received (e.g., [0, 0, 1, 0, 0]).
            Note: slots where `give_r == want_r` are never legal in the engine,
            so leaving them with both slots set (or zero) is harmless; the action
            mask always excludes them.
    """

    terms = torch.zeros((75, 2, 5), dtype=torch.float32)

    for i in range(75):
        give_r = i // 15
        amt_idx = (i % 15) // 5
        want_r = (i % 15) - amt_idx * 5

        terms[i, 0, give_r] = amt_idx + 2
        terms[i, 1, want_r] = 1

    return terms


def build_active_trade_offers(
    offers: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract the 120 enabled domestic trade offers from the 320-offer catalog.

    Difference from `network_graph.py`:
        `TradeHead` in `network_graph.py` evaluates all 320 offers on every
        forward pass even though 200 of them (1:3 and 3:1 ratios) are permanently
        disabled in `crates/engine/src/trade_offer.rs`. Filtering to the 120
        active offers (`give.sum() <= 2` and `want.sum() <= 2`) cuts ExchangeHead
        compute by 2.67x, letting us afford a deeper bilateral ResMLP.

    Args:
        offers: (320, 2, 5) int/float tensor from `Engine.trade_offers()`.

    Returns:
        active_indices: (120,) long indices into [0, 320).
        active_offers: (120, 2, 5) float32 integer card counts (0, 1, or 2).

    """
    offers = torch.as_tensor(offers, dtype=torch.float32)

    active_indices = torch.where((offers.sum(dim=-1) <= 2).all(dim=1))[0]
    active_offers = offers[active_indices, :, :]
    assert active_offers.shape[0] == NUM_ACTIVE_TRADE_OFFERS

    return active_indices, active_offers


# ===========================================================================
# PART 2: Lossless Entity State Splitter
# ===========================================================================


def extract_player_features(
    state: torch.Tensor, *, privileged: bool = False
) -> torch.Tensor:
    """Group the flat state by relative seat, starting with the acting player.

    The public rows (B, 4, 22) include estimated opponent hands and visible
    victory points. Privileged rows (B, 4, 33) append each seat's
    hand, development card breakdown and full VP. Seat 0 uses its own visible
    information, while seats 1..3 use the engine's extra 33 inputs.
    """
    b = state.shape[0]
    required = STATE_LEN + (PRIVILEGED_LEN if privileged else 0)
    if state.shape[-1] < required:
        raise ValueError(
            f"Expected at least {required} state features, got {state.shape[-1]}"
        )

    # Derived Seat-0 features aligned to the exact same units as Seats 1..3.
    my_hand = state[:, HAND]  # (B, 5), /10 clipped
    my_total_cards = (my_hand.sum(dim=-1, keepdim=True) * 0.5).clamp(max=1.0)

    # For each resource (5), 10 producing dice slots (2..12 except 7).
    my_roll_prod = state[:, MY_ROLL_PRODUCTION].view(b, NUM_RESOURCES, 10)
    pips_scale = state.new_tensor(PIPS_10) / 9.0  # (cards/4) * (pips/9) = cards*pips/36
    my_expected_prod = (my_roll_prod * pips_scale).sum(dim=-1)  # (B, 5)

    my_dev_total = (
        state[:, MY_PLAYABLE_DEVS].sum(dim=-1, keepdim=True)
        + 0.4 * state[:, MY_BOUGHT_DEVS].sum(dim=-1, keepdim=True)
    ).clamp(max=1.0)

    # Opponent slices (seats 1..3).
    opp_est = state[:, OPP_CARD_ESTIMATES].view(b, 3, NUM_RESOURCES)
    opp_totals = state[:, OPP_TOTAL_CARDS]  # (B, 3)
    opp_prod = state[:, OPP_EXPECTED_PROD].view(b, 3, NUM_RESOURCES)
    opp_dev_counts = state[:, OPP_DEV_COUNTS]  # (B, 3)

    # Players: (B, 4, 22) aligned across all 4 seats.
    player_parts = [
        torch.cat([my_hand.unsqueeze(1), opp_est], dim=1),  # 5
        torch.cat([my_total_cards, opp_totals], dim=1).unsqueeze(-1),  # 1
        torch.cat([my_expected_prod.unsqueeze(1), opp_prod], dim=1),  # 5
        state[:, VPS].unsqueeze(-1),  # 1
        state[:, KNIGHTS_PLAYED].unsqueeze(-1),  # 1
        state[:, LARGEST_ARMY_HOLDER].unsqueeze(-1),  # 1
        state[:, ROAD_LENGTHS].unsqueeze(-1),  # 1
        state[:, LONGEST_ROAD_HOLDER].unsqueeze(-1),  # 1
        state[:, PIECES_LEFT].view(b, NUM_PLAYERS, 3),  # 3
        torch.cat([my_dev_total, opp_dev_counts], dim=1).unsqueeze(-1),  # 1
        state[:, OFFERER].unsqueeze(-1),  # 1
        state[:, ACCEPTED].unsqueeze(-1),  # 1
    ]

    if privileged:
        priv = state[:, PRIVILEGED_SLICE].view(b, 3, PRIVILEGED_PER_OPP)
        my_dev_breakdown = (
            state[:, MY_PLAYABLE_DEVS] + 0.4 * state[:, MY_BOUGHT_DEVS]
        ).clamp(max=1.0)
        seat0_priv = torch.cat(
            [my_hand, my_dev_breakdown, state[:, VPS.start : VPS.start + 1]],
            dim=-1,
        )
        player_parts.append(torch.cat([seat0_priv.unsqueeze(1), priv], dim=1))  # +11
    return torch.cat(player_parts, dim=-1)


def split_multi_graph_state(
    state: torch.Tensor,
    tile_nodes: torch.Tensor,
    tile_decoder: torch.Tensor,
    *,
    privileged: bool = False,
) -> MultiGraphFeatures:
    """Decompose flat (B, STATE_LEN[+PRIVILEGED_LEN]) state into typed entities.

    Difference from `split_state` in `network_graph.py`:
        - `network_graph.py` concatenates 199 raw globals onto every node,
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
# Difference from `network_graph.py`:
#   In `network_graph.py`, `GraphEncoder` uses plain LayerNorm, no per-node FFN,
#   and `h = h + torch.relu(conv(norm(h), roads))` (strictly non-negative updates).
#   In `NETWORK.md`, LayerNorm's scale invariance also caused gradient norms to
#   creep up under weight decay (25% of steps clipped in `20261221-202008`).
#   Here we use RMSNorm, SwiGLU FFNs, AdaLN-Zero global conditioning, and
#   small-gain orthogonal init on policy readouts.


class RMSNorm(nn.Module):
    """RMSNorm implemented with basic ops in float32 under bf16 autocast.

    Avoids both PyTorch 2.9's unfused bf16/float32 `F.rms_norm` warning and
    ONNX opset-17 export failure (since `aten::rms_norm` isn't supported).
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x = x.float()
        return (
            x
            * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            * self.weight
        ).to(orig_dtype)


def make_rms_norm(dim: int, eps: float = 1e-6) -> nn.Module:
    """Return an RMSNorm layer over the last dimension."""
    return RMSNorm(dim, eps=eps)


def init_policy_readout(linear: nn.Linear, gain: float = 0.01) -> nn.Linear:
    """CleanRL-style small orthogonal init for policy logit heads.

    Difference from `network_graph.py`:
        `GraphActor` leaves all heads at default PyTorch init even though
        `node_head` (1-layer) and `road_head`/`robber_head`/`TradeHead`
        (2-layer MLPs) have different output variances, biasing early exploration.
        Initializing every final policy readout to small orthogonal weights +
        zero bias starts all 628 actions near uniform entropy with matched scale.
    """
    nn.init.orthogonal_(linear.weight, gain=gain)

    if linear.bias is not None:
        nn.init.zeros_(linear.bias)

    return linear


class SwiGLU(nn.Module):
    """Pre-norm feed-forward block: `W_down(SiLU(W_gate(x)) * W_up(x))`.

    Difference from `network_graph.py`:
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

    Differences from `train/dense_conv.py::DenseTransformerConv`:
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

    Why this exists (completely absent from `network_graph.py`):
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

    Difference from `network_graph.py` AND `network_transformer.py`:
        - `network_graph.py` has NO global interaction between distant tiles,
          players, or resources until final `_pool`.
        - `network_transformer.py` runs attention over 127 board tokens AND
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
# PART 7: Build-Unlock Features & Bilateral Compositional ExchangeHead
# ===========================================================================


def compute_build_features(
    hand_counts: torch.Tensor,
    after_counts: torch.Tensor,
    costs: torch.Tensor,
) -> torch.Tensor:
    """Compute exact Catan build-affordability & robber-7 features for exchanges.

    Args:
        hand_counts: (B, 5) current hand in card counts (i.e. `state[:, HAND] * 10.0`).
        after_counts: (B, K, 5) post-exchange hand in card counts, clamped >= 0.
        costs: (4, 5) float32 BUILD_COSTS buffer `[Road, Settlement, City, Dev]`.

    Returns:
        (B, K, 17) float32 tensor concatenating:
          - `prog_delta` (4): change in fractional completion toward each recipe.
          - `can_build_after` (4): 1.0 if `after_counts >= cost - 1e-4` for all 5 resources.
          - `newly_unlocked` (4): `can_build_after * (1.0 - can_build_before)`.
          - `lost_build` (4): `can_build_before * (1.0 - can_build_after)`.
          - `over_7_after` (1): 1.0 if `after_counts.sum(-1) > 7.5` (robber discard risk!).
    """
    hand_f = hand_counts.float()
    after_f = after_counts.float()
    costs_f = costs.to(device=hand_f.device, dtype=torch.float32)  # (4, 5)
    cost_totals = costs_f.sum(dim=-1)  # (4,) = [2, 4, 5, 3]

    # Completion fraction in [0, 1] toward each of the 4 build recipes.
    prog_before = (
        torch.minimum(hand_f.unsqueeze(1), costs_f.unsqueeze(0)).sum(dim=-1)
        / cost_totals
    )  # (B, 4)
    prog_after = (
        torch.minimum(after_f.unsqueeze(2), costs_f.view(1, 1, 4, 5)).sum(dim=-1)
        / cost_totals
    )  # (B, K, 4)
    prog_delta = prog_after - prog_before.unsqueeze(1)  # (B, K, 4)

    # Exact affordability thresholds with 1e-4 tolerance for `0.3 * 10.0` float noise.
    can_before = (
        (hand_f.unsqueeze(1) >= costs_f.unsqueeze(0) - 1e-4).all(dim=-1).float()
    )  # (B, 4)
    can_after = (
        (after_f.unsqueeze(2) >= costs_f.view(1, 1, 4, 5) - 1e-4).all(dim=-1).float()
    )  # (B, K, 4)
    can_before_k = can_before.unsqueeze(1)
    newly_unlocked = can_after * (1.0 - can_before_k)
    lost_build = can_before_k * (1.0 - can_after)

    # Holding >7 cards risks discarding half on a 7.
    over_7_after = (after_f.sum(dim=-1, keepdim=True) > 7.5).float()  # (B, K, 1)

    return torch.cat(
        [prog_delta, can_after, newly_unlocked, lost_build, over_7_after], dim=-1
    )


class BilateralExchangeHead(nn.Module):
    """Unified compositional head for Domestic Trades (320 + 2) & Maritime (75)."""

    def __init__(self, dim: int, trade_offers: torch.Tensor):
        super().__init__()
        active_indices, active_offers = build_active_trade_offers(trade_offers)
        self.register_buffer("active_indices", active_indices, persistent=False)
        self.register_buffer("active_offers", active_offers, persistent=False)
        self.register_buffer(
            "maritime_offers", build_maritime_offers(), persistent=False
        )
        self.register_buffer(
            "build_costs", torch.tensor(BUILD_COSTS, dtype=torch.float32), persistent=False
        )

        # Factorized inputs into width `dim`:
        self.ctx_proj = nn.Linear(2 * dim + NUM_RESOURCES, dim)  # [G, P_0, hand/10]
        self.feat_proj = nn.Linear(15 + 17, dim, bias=False)  # give, recv, after, build
        self.sem_proj = nn.Linear(2 * dim, dim, bias=False)  # [give_sem, recv_sem]
        # Counterparty context: [P_opp (D), opp_can_build (4), opp_unlocked (4),
        # cover_max (1), cover_sum (1)].
        self.opp_proj = nn.Linear(dim + 10, dim, bias=False)
        # Bank remaining fraction of the requested resource (maritime trades).
        self.bank_proj = nn.Linear(1, dim, bias=False)

        # Shared 2-layer pre-RMSNorm residual MLP over exchanges.
        self.res_norm = make_rms_norm(dim)
        self.res_mlp = SwiGLU(dim)

        # Balanced small-gain readouts.
        self.proposal_readout = init_policy_readout(nn.Linear(dim, 1))
        self.response_readout = init_policy_readout(nn.Linear(dim, 2))
        self.maritime_readout = init_policy_readout(nn.Linear(dim, 1))

    def forward(
        self,
        state: torch.Tensor,
        global_: torch.Tensor,
        players: torch.Tensor,
        resources: torch.Tensor,
        offer_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            state: (B, 2107) raw state (exact hand, estimates, bank, incoming offer).
            global_: (B, D) evolved Global token.
            players: (B, 4, D) evolved Player tokens.
            resources: (B, 5, D) evolved Resource tokens.
            offer_mask: (B, 320) legal proposals from the direct-offer mask,
                including during the main phase of two-step play.

        Returns:
            maritime_logits: (B, 75) logits for [208, 283)
            proposal_logits: (B, 320) logits for [302, 622) (disabled 200 slots = 0.0)
            response_logits: (B, 2) logits for [622, 624) ([Accept, Reject])
            offer_summary: (B, 2 * D) `[mean, max]` over legal proposal
                embeddings (zeros when no offer is legal), fed into
                `scalar_head` so `InitiateTrade` and `EndTurn` see offer quality.
        """
        b = state.shape[0]
        hand_norm = state[:, HAND]  # (B, 5) in [0, 1] (/10)
        hand = hand_norm * 10.0  # (B, 5) exact card counts
        opp_est = state[:, OPP_CARD_ESTIMATES].view(b, 3, NUM_RESOURCES) * 10.0

        # Shared per-game context projected once and broadcast across exchanges.
        ctx = self.ctx_proj(
            torch.cat([global_, players[:, 0], hand_norm], dim=-1)
        ).unsqueeze(1)  # (B, 1, D)

        # ------------------------------------------------------------------
        # 1. Domestic path: K = 120 active proposals + 1 incoming response
        # ------------------------------------------------------------------
        give_prop = self.active_offers[:, 0].unsqueeze(0).expand(b, -1, -1)  # (B, 120, 5)
        recv_prop = self.active_offers[:, 1].unsqueeze(0).expand(b, -1, -1)  # (B, 120, 5)
        # Responder pays what the offerer wants and receives what the offerer gives.
        inc_give = (state[:, OFFER_WANTS] * 3.0).unsqueeze(1)  # (B, 1, 5)
        inc_recv = (state[:, OFFER_GIVES] * 3.0).unsqueeze(1)  # (B, 1, 5)

        give_dom = torch.cat([give_prop, inc_give], dim=1)  # (B, 121, 5)
        recv_dom = torch.cat([recv_prop, inc_recv], dim=1)  # (B, 121, 5)
        with torch.no_grad():
            after_dom = (hand.unsqueeze(1) + recv_dom - give_dom).clamp(min=0.0)
            build_dom = compute_build_features(hand, after_dom, self.build_costs)  # (B, 121, 17)

        # Same /4.0 card scale as maritime trades so `feat_proj` sees consistent units.
        ex_feats_dom = torch.cat(
            [give_dom / 4.0, recv_dom / 4.0, (after_dom / 10.0).clamp(max=1.0), build_dom],
            dim=-1,
        )  # (B, 121, 32)

        # Contextual valuation through evolved Resource Tokens R[0..4].
        give_sem_dom = torch.einsum("bkr,brd->bkd", give_dom, resources)
        recv_sem_dom = torch.einsum("bkr,brd->bkd", recv_dom, resources)
        sem_dom = torch.cat([give_sem_dom, recv_sem_dom], dim=-1)  # (B, 121, 2*D)

        # Bilateral counterparty context:
        # (a) Proposals (0..119): smooth cover likelihood + cover-weighted
        #     partner embedding and opponent build-unlock gain!
        with torch.no_grad():
            req = self.active_offers[:, 1].view(
                1, NUM_ACTIVE_TRADE_OFFERS, 1, NUM_RESOURCES
            )
            req_pos = req > 0
            safe_req = torch.where(req_pos, req, torch.ones_like(req))
            ratio = (opp_est.unsqueeze(1) / safe_req).clamp(0.0, 1.0)
            cover = torch.where(req_pos, ratio, torch.ones_like(ratio)).prod(
                dim=-1
            )  # (B, 120, 3)
            cover_denom = cover.sum(dim=-1, keepdim=True).clamp_min(1.0)  # (B, 120, 1)
            cover_max = cover.amax(dim=-1, keepdim=True)  # (B, 120, 1)
            cover_sum = cover.sum(dim=-1, keepdim=True) / 3.0  # (B, 120, 1)

            # If opponent j accepts proposal k, j receives `give_prop` and pays `recv_prop`.
            opp_after_prop = (
                opp_est.unsqueeze(2)
                + self.active_offers[:, 0].view(
                    1, 1, NUM_ACTIVE_TRADE_OFFERS, NUM_RESOURCES
                )
                - self.active_offers[:, 1].view(
                    1, 1, NUM_ACTIVE_TRADE_OFFERS, NUM_RESOURCES
                )
            ).clamp(min=0.0)  # (B, 3, 120, 5)
            opp_build_all = compute_build_features(
                opp_est.reshape(b * 3, NUM_RESOURCES),
                opp_after_prop.reshape(b * 3, NUM_ACTIVE_TRADE_OFFERS, NUM_RESOURCES),
                self.build_costs,
            ).view(b, 3, NUM_ACTIVE_TRADE_OFFERS, 17)[..., 4:12]  # (B, 3, 120, 8)
            opp_build_prop = (
                torch.einsum("bkj,bjkf->bkf", cover, opp_build_all) / cover_denom
            )  # (B, 120, 8)

        p_partner = (
            torch.einsum("bkj,bjd->bkd", cover, players[:, 1:4]) / cover_denom
        )  # (B, 120, D)
        opp_ctx_prop = torch.cat(
            [p_partner, opp_build_prop, cover_max, cover_sum], dim=-1
        )  # (B, 120, D + 10)

        # (b) Incoming offer (row 120): explicit P_offerer + offerer build unlocks!
        offerer = state[:, OFFERER]  # (B, 4)
        p_offerer = torch.einsum("bp,bpd->bd", offerer, players).unsqueeze(1)  # (B, 1, D)
        with torch.no_grad():
            est_offerer = torch.einsum("bj,bjr->br", offerer[:, 1:], opp_est)  # (B, 5)
            # If responder accepts, offerer gains `inc_give` and pays `inc_recv`.
            est_offerer_after = (est_offerer.unsqueeze(1) + inc_give - inc_recv).clamp(
                min=0.0
            )
            offerer_build = compute_build_features(
                est_offerer, est_offerer_after, self.build_costs
            )  # (B, 1, 17): [prog(4), can_after(4), newly_unlocked(4), lost(4), over7(1)]
            opp_build_8 = offerer_build[..., 4:12]  # (B, 1, 8): can_after + newly_unlocked
        ones_cover = p_offerer.new_ones(b, 1, 2)
        opp_ctx_inc = torch.cat([p_offerer, opp_build_8, ones_cover], dim=-1)  # (B, 1, D + 10)

        opp_ctx = torch.cat([opp_ctx_prop, opp_ctx_inc], dim=1)  # (B, 121, D + 10)

        h_dom = F.silu(
            ctx
            + self.feat_proj(ex_feats_dom)
            + self.sem_proj(sem_dom)
            + self.opp_proj(opp_ctx)
        )
        h_dom = h_dom + self.res_mlp(self.res_norm(h_dom))

        h_prop = h_dom[:, :NUM_ACTIVE_TRADE_OFFERS]  # (B, 120, D)
        active_scores = self.proposal_readout(h_prop).squeeze(-1)  # (B, 120)
        idx = self.active_indices.unsqueeze(0).expand(b, -1)
        proposal_logits = active_scores.new_zeros(b, NUM_TRADE_OFFERS).scatter(
            1, idx, active_scores
        )
        response_logits = self.response_readout(h_dom[:, NUM_ACTIVE_TRADE_OFFERS])  # (B, 2)

        # Only the engine knows which proposals have failed. State-only callers
        # can still exclude unavailable phases and exhausted turns. The last
        # offer may have already consumed the allowance in ProposeTrade.
        if offer_mask is None:
            can_offer = (state[:, PROPOSE_TRADE_PHASE] > 0) | (
                (state[:, NORMAL_TURN_PHASE] > 0) & (state[:, OFFERS_LEFT] > 0)
            )
            affordable = (hand.unsqueeze(1) >= give_prop - 1e-4).all(dim=-1)
            legal = can_offer[:, None] & affordable
        else:
            legal = offer_mask.index_select(1, self.active_indices)
        valid = legal.unsqueeze(-1)
        count = valid.sum(dim=1)
        offer_mean = h_prop.masked_fill(~valid, 0.0).sum(dim=1) / count.clamp_min(1)
        offer_max = h_prop.masked_fill(~valid, -torch.inf).amax(dim=1)
        offer_max = offer_max.masked_fill(count == 0, 0.0)
        offer_summary = torch.cat([offer_mean, offer_max], dim=-1)  # (B, 2 * D)

        # ------------------------------------------------------------------
        # 2. Maritime path: K = 75 bank exchanges (2:1, 3:1, 4:1)
        # ------------------------------------------------------------------
        give_m = self.maritime_offers[:, 0].unsqueeze(0).expand(b, -1, -1)  # (B, 75, 5)
        recv_m = self.maritime_offers[:, 1].unsqueeze(0).expand(b, -1, -1)  # (B, 75, 5)
        with torch.no_grad():
            after_m = (hand.unsqueeze(1) + recv_m - give_m).clamp(min=0.0)
            build_m = compute_build_features(hand, after_m, self.build_costs)  # (B, 75, 17)

        # Unified /4.0 scale matching domestic trades above!
        ex_feats_m = torch.cat(
            [give_m / 4.0, recv_m / 4.0, (after_m / 10.0).clamp(max=1.0), build_m],
            dim=-1,
        )  # (B, 75, 32)
        give_sem_m = torch.einsum("bkr,brd->bkd", give_m, resources)
        recv_sem_m = torch.einsum("bkr,brd->bkd", recv_m, resources)
        sem_m = torch.cat([give_sem_m, recv_sem_m], dim=-1)  # (B, 75, 2*D)
        bank_avail = torch.einsum(
            "kr,br->bk", self.maritime_offers[:, 1], state[:, BANK]
        ).unsqueeze(-1)  # (B, 75, 1)

        h_m = F.silu(
            ctx
            + self.feat_proj(ex_feats_m)
            + self.sem_proj(sem_m)
            + self.bank_proj(bank_avail)
        )
        h_m = h_m + self.res_mlp(self.res_norm(h_m))
        maritime_logits = self.maritime_readout(h_m).squeeze(-1)  # (B, 75)

        return maritime_logits, proposal_logits, response_logits, offer_summary


# ===========================================================================
# PART 8: MultiGraphActor (Full 628-Action Policy + Training-Only Belief Head)
# ===========================================================================


class MultiGraphActor(nn.Module):
    """Entity-grounded policy over all 628 actions, with training-only Belief Head.

    Action assembly in exact engine order (`crates/engine/src/encoding.rs`):
      - [  0,  72) Roads           <- road_head(E, N_u, N_v, G)
      - [ 72, 126) Settlements     <- node_head(N, G, P_0)[..., 0]
      - [126, 180) Cities          <- node_head(N, G, P_0)[..., 1]
      - [180, 185) Discard         <- resource_head(R, G, P_0)[..., 0]
      - [185, 204) MoveRobber      <- robber_head(T, G)
      - [204, 208) StealCard       <- steal_head(P, G)
      - [208, 283) MaritimeTrade   <- exchange_head (bank mode)
      - [283, 290) EndTurn, BuyDev, UseDev(5) <- scalar_head[:7]
      - [290, 295) YearOfPlenty    <- resource_head(R, G, P_0)[..., 1]
      - [295, 300) Monopoly        <- resource_head(R, G, P_0)[..., 2]
      -  300       RollDice        <- scalar_head[7]
      -  301       InitiateTrade   <- scalar_head[8]
      - [302, 622) Proposals (320) <- exchange_head (domestic proposals)
      - [622, 624) Accept/Reject   <- exchange_head (bilateral response)
      - [624, 628) SelectPartner   <- partner_head (None + P[1..3] w/ partner gain)
    """

    def __init__(
        self,
        road_endpoints: torch.Tensor,
        tile_nodes: torch.Tensor,
        trade_offers: torch.Tensor,
        *,
        num_layers: int = NUM_LAYERS,
        dim: int = HIDDEN_SIZE,
        road_dim: int = ROAD_HIDDEN_SIZE,
        heads: int = NUM_HEADS,
    ):
        super().__init__()
        self.backbone = MultiGraphBackbone(
            road_endpoints,
            tile_nodes,
            num_layers=num_layers,
            dim=dim,
            road_dim=road_dim,
            heads=heads,
            privileged=False,
        )
        self.register_buffer(
            "build_costs", torch.tensor(BUILD_COSTS, dtype=torch.float32), persistent=False
        )

        # Board entity heads (factored global projections + small-gain readouts).
        self.road_proj = nn.Linear(road_dim + 2 * dim, dim)
        self.road_ctx = nn.Linear(dim, dim, bias=False)
        self.road_readout = init_policy_readout(nn.Linear(dim, 1))

        self.node_proj = nn.Linear(dim, dim)
        self.node_ctx = nn.Linear(2 * dim, dim, bias=False)
        self.node_readout = init_policy_readout(nn.Linear(dim, 2))

        self.robber_proj = nn.Linear(dim, dim)
        self.robber_ctx = nn.Linear(dim, dim, bias=False)
        self.robber_readout = init_policy_readout(nn.Linear(dim, 1))

        # Player & Resource entity heads.
        self.steal_proj = nn.Linear(dim, dim)
        self.steal_ctx = nn.Linear(dim, dim, bias=False)
        self.steal_readout = init_policy_readout(nn.Linear(dim, 1))

        self.resource_proj = nn.Linear(dim, dim)
        self.resource_ctx = nn.Linear(2 * dim, dim, bias=False)
        self.resource_readout = init_policy_readout(nn.Linear(dim, 3))

        # SelectTradePartner: in this phase seat 0 is the offerer, so partner `p`
        # receives `OFFER_GIVES` and pays `OFFER_WANTS`! Score each candidate
        # partner `p in {1..3}` with `P[p]`, partner's build-unlocks, and offer context.
        self.partner_opp_proj = nn.Linear(dim + 8, dim)
        self.partner_opp_ctx = nn.Linear(3 * dim, dim, bias=False)  # [G, give_sem, want_sem]
        self.partner_opp_readout = init_policy_readout(nn.Linear(dim, 1))

        self.partner_none_head = nn.Sequential(
            nn.Linear(5 * dim, dim),  # [G, P_0, accepted_pool, give_sem, want_sem]
            nn.SiLU(),
            init_policy_readout(nn.Linear(dim, 1)),
        )

        # Domestic (320 + 2) & Maritime (75) bilateral exchange head.
        self.exchange_head = BilateralExchangeHead(dim, trade_offers)

        # Remaining 9 scalar actions:
        # [EndTurn, BuyDevCard, UseDevCard*5, RollDice, InitiateTrade].
        # Includes `offer_summary` ([mean, max] over legal proposals) so
        # InitiateTrade & EndTurn can directly see whether good offers exist.
        self.scalar_head = nn.Sequential(
            nn.Linear(8 * dim, dim),
            nn.SiLU(),
            init_policy_readout(nn.Linear(dim, 9)),
        )

        # Training-only Auxiliary Belief Head: predicts opponents' 11 privileged
        # floats (true hand 5, true devs 5, true VP 1) from actor's P[:, 1:4].
        self.belief_head = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, PRIVILEGED_PER_OPP),
        )

    def _compute_logits(
        self,
        state: torch.Tensor,
        nodes: torch.Tensor,
        roads: torch.Tensor,
        tiles: torch.Tensor,
        players: torch.Tensor,
        resources: torch.Tensor,
        global_: torch.Tensor,
        offer_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        b = state.shape[0]
        p0 = players[:, 0]
        p_opp = players[:, 1:4]  # (B, 3, D)
        g_p0 = torch.cat([global_, p0], dim=-1)  # (B, 2*D)

        # [0, 72) Roads (symmetric in endpoints u, v).
        ep = self.backbone.road_endpoints
        n_u, n_v = nodes[:, ep[:, 0]], nodes[:, ep[:, 1]]
        road_h = F.silu(
            self.road_proj(torch.cat([roads, n_u + n_v, (n_u - n_v).abs()], dim=-1))
            + self.road_ctx(global_).unsqueeze(1)
        )
        road_logits = self.road_readout(road_h).squeeze(-1)  # (B, 72)

        # [72, 126) Settlements, [126, 180) Cities.
        node_h = F.silu(self.node_proj(nodes) + self.node_ctx(g_p0).unsqueeze(1))
        node_logits = self.node_readout(node_h)  # (B, 54, 2)

        # [185, 204) MoveRobber.
        robber_h = F.silu(
            self.robber_proj(tiles) + self.robber_ctx(global_).unsqueeze(1)
        )
        robber_logits = self.robber_readout(robber_h).squeeze(-1)  # (B, 19)

        # [204, 208) StealCard (seat 0 masked by engine).
        steal_h = F.silu(
            self.steal_proj(players) + self.steal_ctx(global_).unsqueeze(1)
        )
        steal_logits = self.steal_readout(steal_h).squeeze(-1)  # (B, 4)

        # [180, 185) Discard, [290, 295) YearOfPlenty, [295, 300) Monopoly.
        res_h = F.silu(
            self.resource_proj(resources) + self.resource_ctx(g_p0).unsqueeze(1)
        )
        res_logits = self.resource_readout(res_h)  # (B, 5, 3)

        # [208, 283) Maritime, [302, 622) Proposals, [622, 624) Accept/Reject,
        # plus legal-offer summary (B, 2*D) for scalar_head / InitiateTrade.
        # In bf16 like the backbone, as it scores 196 trades per state. This
        # adds a little rounding noise to the logits. The other heads are
        # cheap, so they stay in float32.
        with torch.autocast(
            device_type=state.device.type,
            dtype=AUTOCAST_DTYPE,
            enabled=state.device.type == "cuda",
        ):
            exchange = self.exchange_head(state, global_, players, resources, offer_mask)
        maritime_logits, proposal_logits, response_logits, offer_summary = (
            x.float() for x in exchange
        )

        # [624, 628) SelectTradePartner: seat 0 is offerer -> partner p gets
        # OFFER_GIVES and pays OFFER_WANTS.
        offer_gives = state[:, OFFER_GIVES] * 3.0  # (B, 5)
        offer_wants = state[:, OFFER_WANTS] * 3.0  # (B, 5)
        give_sem = torch.einsum("br,brd->bd", offer_gives, resources)  # (B, D)
        want_sem = torch.einsum("br,brd->bd", offer_wants, resources)  # (B, D)

        opp_est = state[:, OPP_CARD_ESTIMATES].view(b, 3, NUM_RESOURCES) * 10.0
        opp_after = (
            opp_est + offer_gives.unsqueeze(1) - offer_wants.unsqueeze(1)
        ).clamp(min=0.0)
        # Evaluate each opponent's post-trade build unlocks (flattened over B*3).
        opp_build = compute_build_features(
            opp_est.reshape(b * 3, NUM_RESOURCES),
            opp_after.reshape(b * 3, 1, NUM_RESOURCES),
            self.build_costs,
        ).view(b, 3, 17)[..., 4:12]  # (B, 3, 8): can_after + newly_unlocked

        partner_ctx = self.partner_opp_ctx(
            torch.cat([global_, give_sem, want_sem], dim=-1)
        ).unsqueeze(1)
        partner_opp_h = F.silu(
            self.partner_opp_proj(torch.cat([p_opp, opp_build], dim=-1)) + partner_ctx
        )
        partner_opp_logits = self.partner_opp_readout(partner_opp_h).squeeze(-1)  # (B, 3)

        acc_mask = state[:, ACCEPTED][:, 1:4]  # (B, 3)
        acc_count = acc_mask.sum(dim=-1, keepdim=True).clamp_min(1.0)
        accepted_pool = torch.einsum("bj,bjd->bd", acc_mask, p_opp) / acc_count
        partner_none_logit = self.partner_none_head(
            torch.cat([global_, p0, accepted_pool, give_sem, want_sem], dim=-1)
        )  # (B, 1)

        # Remaining 9 scalar actions:
        # [EndTurn(283), BuyDev(284), UseDev(285..289), RollDice(300), InitiateTrade(301)].
        scalar_in = torch.cat(
            [
                global_,
                p0,
                p_opp.mean(dim=1),
                p_opp.amax(dim=1),
                nodes.mean(dim=1),
                nodes.amax(dim=1),
                offer_summary,
            ],
            dim=-1,
        )
        scalar_logits = self.scalar_head(scalar_in)  # (B, 9)

        # Assemble all 628 logits in exact engine action-index order:
        return torch.cat(
            [
                road_logits,  # [  0,  72)
                node_logits[..., 0],  # [ 72, 126) settlements
                node_logits[..., 1],  # [126, 180) cities
                res_logits[..., 0],  # [180, 185) discard
                robber_logits,  # [185, 204) move robber
                steal_logits,  # [204, 208) steal
                maritime_logits,  # [208, 283) maritime trades
                scalar_logits[:, :7],  # [283, 290) EndTurn, BuyDev, UseDev(5)
                res_logits[..., 1],  # [290, 295) year of plenty
                res_logits[..., 2],  # [295, 300) monopoly
                scalar_logits[:, 7:9],  # [300, 302) RollDice, InitiateTrade
                proposal_logits,  # [302, 622) domestic proposals (320)
                response_logits,  # [622, 624) accept, reject
                partner_none_logit,  # [624, 625) select no partner
                partner_opp_logits,  # [625, 628) select partner 1..3
            ],
            dim=-1,
        )

    def forward_with_belief(
        self, state: torch.Tensor, offer_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(logits (B, 628), pred_privileged (B, 33))` for PPO training."""
        nodes, roads, tiles, players, resources, global_, _ = self.backbone(state)
        logits = self._compute_logits(
            state, nodes, roads, tiles, players, resources, global_, offer_mask
        )
        pred_priv = self.belief_head(players[:, 1:4]).reshape(
            state.shape[0], PRIVILEGED_LEN
        )
        return logits, pred_priv

    def forward(
        self, state: torch.Tensor, offer_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Return (B, 628) logits. Pass the (B, 320) direct-offer mask for
        exact availability. The state alone omits previously failed offers."""
        nodes, roads, tiles, players, resources, global_, _ = self.backbone(state)
        return self._compute_logits(
            state, nodes, roads, tiles, players, resources, global_, offer_mask
        )


# ===========================================================================
# PART 9: MultiGraphCritic
# ===========================================================================


class MultiGraphCritic(nn.Module):
    """GraphCritic board summary plus a shared board-grounded player encoder,
    4-seat self-attention, and a training-only 4-player winner auxiliary head.

    Each seat combines its owned settlement/city node embeddings from
    `GraphEncoder`, its aligned player features, and a relative seat-offset
    one-hot through a shared 2-layer SiLU encoder. A residual 4-seat
    self-attention + FFN block lets each seat compare directly against the
    rest of the table before:
      - `winner_head` scores all four seats with shared weights (4-way CE
        against the eventual game winner during training), and
      - `value_head` (SiLU) compares `P0` against `mean(P1..3)` and
        `max(P1..3)` alongside the pooled board vector.
    """

    def __init__(
        self,
        road_endpoints: torch.Tensor,
        *,
        hidden_size: int = GRAPH_HIDDEN_SIZE,
        privileged: bool = True,
    ):
        super().__init__()
        if PLAYER_HIDDEN_SIZE % PLAYER_ATTN_HEADS:
            raise ValueError(
                f"PLAYER_HIDDEN_SIZE ({PLAYER_HIDDEN_SIZE}) must be divisible "
                f"by PLAYER_ATTN_HEADS ({PLAYER_ATTN_HEADS})"
            )
        self.privileged = privileged
        self.seat_heads = PLAYER_ATTN_HEADS
        self.seat_head_dim = PLAYER_HIDDEN_SIZE // PLAYER_ATTN_HEADS
        state_len = STATE_LEN + (PRIVILEGED_LEN if privileged else 0)
        self.graph_encoder = GraphEncoder(
            road_endpoints, state_len=state_len, hidden_size=hidden_size
        )
        self.register_buffer(
            "seat_onehot",
            torch.eye(NUM_PLAYERS, dtype=torch.float32).unsqueeze(0),
            persistent=False,
        )
        player_raw_dim = PLAYER_PRIV_RAW_DIM if privileged else PLAYER_RAW_DIM
        player_input_dim = 2 * hidden_size + player_raw_dim + NUM_PLAYERS
        self.player_encoder = nn.Sequential(
            nn.Linear(player_input_dim, PLAYER_HIDDEN_SIZE),
            nn.SiLU(),
            nn.Linear(PLAYER_HIDDEN_SIZE, PLAYER_HIDDEN_SIZE),
            nn.SiLU(),
        )

        # Residual 4-seat self-attention + FFN so seats directly compare
        # against the threatening leader before pooling or winner scoring.
        self.seat_attn_norm = nn.LayerNorm(PLAYER_HIDDEN_SIZE)
        self.seat_qkv = nn.Linear(
            PLAYER_HIDDEN_SIZE, 3 * PLAYER_HIDDEN_SIZE, bias=False
        )
        self.seat_q_norm = make_rms_norm(self.seat_head_dim)
        self.seat_k_norm = make_rms_norm(self.seat_head_dim)
        self.seat_out = nn.Linear(PLAYER_HIDDEN_SIZE, PLAYER_HIDDEN_SIZE)
        self.seat_ffn_norm = nn.LayerNorm(PLAYER_HIDDEN_SIZE)
        self.seat_ffn = nn.Sequential(
            nn.Linear(PLAYER_HIDDEN_SIZE, 2 * PLAYER_HIDDEN_SIZE),
            nn.SiLU(),
            nn.Linear(2 * PLAYER_HIDDEN_SIZE, PLAYER_HIDDEN_SIZE),
        )
        self.seat_out_norm = nn.LayerNorm(PLAYER_HIDDEN_SIZE)

        # Training-only shared per-seat win logit head: (B, 4, 32) -> (B, 4).
        # No bias: a shared scalar offset cancels identically in 4-way softmax.
        self.winner_head = nn.Linear(PLAYER_HIDDEN_SIZE, 1, bias=False)

        # Pooled player summary: [P0, mean(P1..3), max(P1..3)].
        value_input_dim = (
            pooled_dim(state_len, hidden_size) + 3 * PLAYER_HIDDEN_SIZE
        )
        self.value_head = nn.Sequential(
            nn.Linear(value_input_dim, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, 1),
        )

    def _seat_attention(self, players: torch.Tensor) -> torch.Tensor:
        b = players.shape[0]
        x = self.seat_attn_norm(players)
        q, k, v = (
            self.seat_qkv(x)
            .unflatten(dim=-1, sizes=(3 * self.seat_heads, self.seat_head_dim))
            .transpose(1, 2)
            .chunk(3, dim=1)
        )
        q = self.seat_q_norm(q)
        k = self.seat_k_norm(k)
        attn = F.scaled_dot_product_attention(q, k, v)
        out = attn.transpose(1, 2).reshape(b, NUM_PLAYERS, PLAYER_HIDDEN_SIZE)
        return self.seat_out(out)

    def _encode(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b = state.shape[0]
        h, _, globals_ = self.graph_encoder(state)
        settle_owner = (
            state[:, SETTLEMENTS].view(b, NUM_NODES, NUM_PLAYERS).to(dtype=h.dtype)
        )
        city_owner = (
            state[:, CITIES].view(b, NUM_NODES, NUM_PLAYERS).to(dtype=h.dtype)
        )
        # Gather each player's board presence by summing the 54 intersection
        # embeddings `h` (B, 54, H) over the nodes where that player owns a
        # settlement or city.
        #
        # `settle_owner` / `city_owner` have shape (B, 54, 4) with 1.0 at
        # `[b, n, p]` if relative seat `p` owns that building on node `n`, else
        # 0.0. Contracting over `n` (`"bnp,bnh->bph"`) computes, for every game
        # `b` and seat `p`:
        #
        #     p_settle[b, p] = sum_{n where seat p has a settlement} h[b, n] / 5.0
        #     p_city[b, p]   = sum_{n where seat p has a city}       h[b, n] / 4.0
        #
        # We divide by Catan's per-player piece caps (5 settlements, 4 cities)
        # instead of dividing by the player's current building count (a mean):
        #   - Keeps the magnitude bounded (~unit scale, since `h` is LayerNormed)
        #     and cleanly yields a zero vector when a seat has 0 cities.
        #   - Preserves *how many* buildings a seat owns (under a plain mean,
        #     1 strong settlement would look identical to 4 strong settlements).
        p_settle = torch.einsum("bnp,bnh->bph", settle_owner, h) / 5.0
        p_city = torch.einsum("bnp,bnh->bph", city_owner, h) / 4.0

        raw_players = extract_player_features(state, privileged=self.privileged).to(
            dtype=h.dtype
        )
        seat_onehot = self.seat_onehot.to(dtype=h.dtype).expand(b, -1, -1)
        player_in = torch.cat([p_settle, p_city, raw_players, seat_onehot], dim=-1)
        players = self.player_encoder(player_in)  # (B, 4, 32)
        players = players + 0.1 * self._seat_attention(players)
        players = players + self.seat_ffn(self.seat_ffn_norm(players))
        players = self.seat_out_norm(players)

        board = _pool(h, globals_)
        p0 = players[:, 0]
        p_opp = players[:, 1:]
        combined = torch.cat(
            [board, p0, p_opp.mean(dim=1), p_opp.amax(dim=1)], dim=-1
        )
        return combined, players

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """Return (B, 1) state values from the acting player's perspective."""
        combined, _ = self._encode(state)
        return self.value_head(combined)

    def forward_with_winner(
        self, state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(value (B, 1), winner_logits (B, 4))` for PPO training."""
        combined, players = self._encode(state)
        return self.value_head(combined), self.winner_head(players).squeeze(-1)


def hl_gauss_targets(
    returns: torch.Tensor,
    bin_edges: torch.Tensor,
    sigma: float,
) -> torch.Tensor:
    """Project scalar returns onto HL-Gauss categorical bin probabilities.

    Math (Farebrother et al., ICML 2024, "Stop Regressing"):
        Given `K` bins defined by `K + 1` monotonically increasing `bin_edges`
        `[e_0, e_1, ..., e_K]`, clamp `y = returns.clamp(e_0, e_K)`.
        The probability mass in bin `k` is the Gaussian CDF integral:
            cdf(e) = 0.5 * (1 + erf((e - y) / (sqrt(2) * sigma)))
            p_k    = cdf(e_{k+1}) - cdf(e_k)
        Then renormalize `p = p / p.sum(dim=-1, keepdim=True)` so truncated
        tails at `e_0` and `e_K` still sum to exactly 1.

    Args:
        returns: (B,) float32 scalar GAE returns.
        bin_edges: (K + 1,) float32 bin boundaries spanning [v_min, v_max].
        sigma: float Gaussian standard deviation (`HL_GAUSS_SIGMA_RATIO * bin_width`).

    Returns:
        probs: (B, K) float32 soft target distribution summing to 1 along dim=-1.
    """
    edges = bin_edges.to(device=returns.device, dtype=torch.float32)
    y = returns.to(dtype=torch.float32).clamp(edges[0], edges[-1]).unsqueeze(-1)
    cdf = 0.5 * (1.0 + torch.erf((edges.unsqueeze(0) - y) / (math.sqrt(2.0) * sigma)))
    probs = (cdf[:, 1:] - cdf[:, :-1]).clamp_min(0.0)
    return probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)


def hl_gauss_loss(
    value_logits: torch.Tensor,
    returns: torch.Tensor,
    bin_edges: torch.Tensor,
    sigma: float,
) -> torch.Tensor:
    """Cross-entropy loss between predicted bin logits and HL-Gauss targets.

    Args:
        value_logits: (B, K) raw logits from a distributional value head.
        returns: (B,) scalar GAE return targets.
        bin_edges: (K + 1,) bin boundaries.
        sigma: Gaussian smoothing std.

    Returns:
        Scalar mean cross-entropy loss: `-(targets * log_softmax(logits)).sum(-1).mean()`.
    """
    with torch.no_grad():
        targets = hl_gauss_targets(returns, bin_edges, sigma)
    log_probs = F.log_softmax(value_logits.float(), dim=-1)
    return -(targets * log_probs).sum(dim=-1).mean()


# ===========================================================================
# PART 10: Suggested Verification Checklist (for `test_network_multi_graph.py`)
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
#      - `build_active_trade_offers` returns exactly 120 offers matching
#        `TradeOffer::all_possible_offers([3, 3, 3, 3, 3])`.
#      - `build_maritime_offers` round-trips against `action_to_index` in Rust.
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
#
#   4. Exchange & Build-Unlock Math (Part 7):
#      - Test `compute_build_features` on exact boundary hands (e.g., `[0,0,2,2,0]`
#        + 1 Ore -> `newly_unlocked[City] == 1.0`; `[1,1,0,1,1]` - 1 Brick ->
#        `lost_build[Settlement] == 1.0`; 7 -> 8 cards -> `over_7_after == 1.0`),
#        including `float32` scaling `0.3 * 10.0`.
#      - Verify `Accept/Reject` logits ACTUALLY CHANGE when `OFFERER` changes
#        from a 3-VP player to a 9-VP player (confirming bilateral sensitivity!).
#
#   5. End-to-End Actor, Critic, & PPO Compatibility (Parts 8-9):
#      - `MultiGraphActor(states)` outputs `(B, 628)` finite logits; works with
#        `fold_offers` and `DirectOfferActor`.
#      - MultiGraphCritic returns (B, 1) for both public and privileged
#        states, pools owned node embeddings per seat, and feeds
#        `[P0, mean(P1..3), max(P1..3)]` alongside the board summary.
#      - Full forward + backward pass under CUDA `bfloat16` autocast AND
#        `torch.compile(..., dynamic=True)` produces finite, non-zero gradients
#        for EVERY parameter (zero dead/unused parameters!).
