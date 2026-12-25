"""Graph policy and value networks for PPO.

Default actor (`entity-trade-shared` in train/ppo.py). Shapes below are
per game. The engine rotates players so seat 0 is the player acting now.

    Observation (2107)
      -> split_state: 54 nodes x 30, 72 roads x 4, 199 global features
      -> GraphEncoder: append globals to each node, project to 128,
         then pass messages along roads (3 layers, 4 attention heads each)
      -> Node embeddings (54 x 128)
         |-- road_head: both endpoints + road features -> 72 road logits
         |-- node_head: each node -> 54 settlement + 54 city logits
         |-- robber_head: six corners per tile + globals -> 19 robber logits
         +-- _pool: node mean (128) + node max (128) + globals (199) = 455
             -> Linear + ReLU -> shared hidden vector (128)
                |-- General readout -> 107 logits, including trade
                |   initiation and partner selection
                +-- TradeHead: shared hidden (128) + 4 resource vectors
                    (5 each) -> Linear + ReLU -> 128 per exchange
                    |-- score: one logit per proposal      [302, 622)
                    +-- response: accept or reject         [622, 624)

TradeHead evaluates the current hand, cards given, cards received and
projected hand from the acting player's perspective. It reverses the
proposer's terms for the responder. Both roles train the same evaluator
and pooled hidden layer. Only the final readouts differ.

GraphActor assembles all 628 logits in engine action order. PPO applies
the legal action mask before sampling. Of the 320 proposal slots, 120
encode enabled ratios (1:1, 1:2, 2:1). The mask also excludes unaffordable
terms and failed offers until a trade succeeds or a non-trade action occurs.

GraphCritic has its own GraphEncoder and weights. By default PPO appends
33 private opponent features to the critic's observation during training.
The critic pools its node embeddings and globals, then predicts one value
for the acting player. The actor never sees those private features.

See `state_to_vec` and `action_to_index` in crates/engine/src/encoding.rs
for the input and output layouts.
"""

import torch
import torch.nn.functional as F
from torch import nn

from train.dense_conv import DenseTransformerConv

NUM_NODES = 54
NUM_ROADS = 72
STATE_LEN = 2107
# The last public float is the turn owner's remaining offer allowance.
PRE_TRADE_ALLOWANCE_STATE_LEN = 2106
# The state before trades between players were appended (2026-12-15): the
# trade phase, the offer, the offerer and who accepted. Checkpoints trained on
# it still load and read only the first 2085 floats; they never trade (see
# `train.ppo.NoTradeActor`).
PRE_TRADE_STATE_LEN = 2085
# The state before the opponents' income, bank, dev deck, pieces left and
# robber tile were appended. Checkpoints trained on it (215919,
# 222940, ...) still load: their networks read only the first 2033 floats.
BEFORE_ROLL_STATE_LEN = 2033
# The state before the before-roll phase and flag were appended (2026-12-04).
# Checkpoints trained on it (155220, 091805, ...) still load: their networks
# read only the first 2031 floats.
CARD_ESTIMATE_STATE_LEN = 2031
# The state before the card estimates were appended (2026-11-07). Checkpoints
# trained on it (230211, 115058, 221927, ...) still load: their networks read
# only the first 2016 floats.
LEGACY_STATE_LEN = 2016

ROADS = slice(0, 288)  # 72 * owner one-hot[4]
SETTLEMENTS = slice(288, 504)  # 54 * owner one-hot[4]
CITIES = slice(504, 720)  # 54 * owner one-hot[4]
HAND = slice(720, 725)  # current player's resources / 10, clipped at 1
OFFER_GIVES = slice(2088, 2093)  # proposer gives / 3
OFFER_WANTS = slice(2093, 2098)  # proposer wants / 3
NODE_FEATURES = slice(732, 1920)  # 54 * [22]: production, robber, port
# Per-game values: 12, then everything from 1920 to the end of the state
# (96, plus 15 card estimates, 2 before-roll features, 15 expected production
# values for opponents, 37 for the bank, dev deck, pieces and robber, and 21
# for the trade in progress, plus the remaining offer allowance).
GLOBALS_HEAD = slice(720, 732)
GLOBALS_TAIL_START = 1920

# What tells a ProposeTrade state from the main-phase state before it (see
# `state_to_vec` and `train.ppo.DirectOfferActor`): the phase flags and the
# offer InitiateTrade already used up.
NORMAL_TURN_PHASE = 1981  # phase one-hot [1976, 1982), slot 5
PROPOSE_TRADE_PHASE = 2085  # trade phase one-hot [2085, 2088), slot 0
OFFERS_LEFT = 2106  # remaining offers this turn / MAX_TRADE_OFFERS_PER_TURN
MAX_TRADE_OFFERS_PER_TURN = 3

ROAD_DIM = 4
NODE_DIM = 4 + 4 + 22


def global_dim(state_len: int = STATE_LEN) -> int:
    """199 global features per game, including the remaining trade allowance."""
    return GLOBALS_HEAD.stop - GLOBALS_HEAD.start + state_len - GLOBALS_TAIL_START


GLOBAL_DIM = global_dim()
# Train on the full state, including the remaining trade allowance.
TRAINING_STATE_LENS = {global_dim(STATE_LEN): STATE_LEN}

# Action space layout (see `action_to_index` in crates/engine/src/encoding.rs).
NUM_ACTIONS = 628
END_TURN = 283
# The action space before trades between players (2026-12-15): [301, 628)
# are InitiateTrade, the 320 offers, AcceptTrade, RejectTrade and the 4
# SelectTradePartner choices. Actors trained on it still load; see
# `train.ppo.NoTradeActor`.
PRE_TRADE_NUM_ACTIONS = 301
INITIATE_TRADE = 301
TRADE_OFFERS = slice(302, 622)  # BroadcastTradeOffer, in Engine.trade_offers() order
NUM_TRADE_OFFERS = TRADE_OFFERS.stop - TRADE_OFFERS.start
ACCEPT_TRADE = 622
REJECT_TRADE = 623
SELECT_NO_TRADE_PARTNER = 624
# The action space before RollDice (300) was added on 2026-12-04. Actors
# trained on it still load; see `train.ppo.RollFirstActor`.
LEGACY_NUM_ACTIONS = 300
# Roads, then settlements and cities: everything else starts here.
OTHER_ACTIONS_START = 180
NUM_OTHER_ACTIONS = NUM_ACTIONS - OTHER_ACTIONS_START  # [180, 628)
# Inside those: [180, 185) discard, then [185, 204) move the robber to tile
# 0-18, then [204, 628) the rest (steal, maritime trades, end turn, dev
# cards, roll, trades between players).
ROLL_DICE = 300
NUM_TILES = 19
NUM_DISCARD_ACTIONS = 5

HIDDEN_SIZE = 128
NUM_LAYERS = 3
NUM_HEADS = 4

# How GraphEncoder injects the 199 (or 232 privileged) global features into the
# 54 board nodes:
# - "concat": legacy behavior — concatenate globals onto every node at layer 0
#   (`Linear(30 + global_dim, H)`). Kept so all existing checkpoints still load.
# - "adaln": project pure 30-dim node features cleanly, encode globals once per
#   game, and modulate each conv layer with AdaLN-Zero (FiLM + zero-init gate).
GLOBAL_CONDITIONINGS = ("concat", "adaln")
DEFAULT_GLOBAL_CONDITIONING = "concat"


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


class _SwiGLU(nn.Module):
    """Per-node SwiGLU feed-forward block: `W_down(SiLU(W_gate(x)) * W_up(x))`."""

    def __init__(self, dim: int, hidden_dim: int | None = None):
        super().__init__()
        hidden_dim = hidden_dim or (2 * dim)
        self.gate_up = nn.Linear(dim, 2 * hidden_dim, bias=False)
        self.down = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.gate_up(x).chunk(2, dim=-1)
        return self.down(F.silu(gate) * up)


class AdaLNZero(nn.Module):
    """Adaptive LayerNorm with zero-initialized FiLM modulation and open residual gate.

    Why this fixes global dilution in `GraphEncoder`:
        Concatenating 199 (or 232 privileged) global floats onto 30 local node
        floats makes >87% of every node's input identical across all 54 nodes,
        so the global term dominates LayerNorm and attention early in training.

        Here, node embeddings stay 100% local at input, and the global context
        vector `cond` (B, H) modulates each layer via:
            shift, scale, gate_delta = proj(silu(cond)).unsqueeze(1).chunk(3, dim=-1)
            modulated = norm(x) * (1 + scale) + shift
            gate      = 1 + gate_delta

        Because `proj` is zero-initialized, `shift = scale = gate_delta = 0` at
        step 0: `modulated == norm(x)` (zero global dilution at init) while
        `gate == 1` keeps every residual branch open from step 0 so `convs`,
        `ffns`, `shift` and `scale` get full gradients immediately and weight
        decay pulls `gate` toward 1 instead of shutting off message passing.
    """

    def __init__(self, dim: int):
        super().__init__()

        self.norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.proj = nn.Linear(dim, 3 * dim)

        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(
        self, x: torch.Tensor, cond: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Modulate node embeddings `x` (B, N, H) using global `cond` (B, H).

        Returns:
            modulated: (B, N, H) = norm(x) * (1 + scale) + shift
            gate:      (B, 1, H) = 1 + gate_delta for `x = x + gate * sublayer(modulated)`
        """

        # (B, 3 * H) -> (B, 1, 3 * H) -> (B, 1, H) * 3
        shift, scale, gate_delta = self.proj(F.silu(cond)).unsqueeze(1).chunk(3, dim=-1)
        modulated = self.norm(x) * (1.0 + scale) + shift
        return modulated, 1.0 + gate_delta


class AdaLNGraphEncoder(nn.Module):
    """Drop-in replacement for `GraphEncoder` without global-concat dilution.

    Compare directly with `GraphEncoder` above:
      - `GraphEncoder`:      cat([nodes (30), globals (199)]) -> Linear(229, H)
                             -> h = h + relu(conv(norm(h), roads))
      - `AdaLNGraphEncoder`: nodes (30)   -> node_in   -> (B, 54, H)
                             globals (199)-> global_in -> (B, H)  [once per game!]
                             -> h_mod, gate = adaln(h, g_emb)
                             -> h = h + gate * conv(h_mod, roads)
                             -> h_mod, gate = ffn_adaln(h, g_emb)
                             -> h = h + gate * ffn(h_mod)  [per-node SwiGLU]
                             -> final AdaLN FiLM after out_norm so node_head &
                                road_head can shift/scale logits with globals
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
        self.state_len = state_len
        self.global_dim = global_dim(state_len)

        endpoints = torch.as_tensor(road_endpoints, dtype=torch.long)
        assert endpoints.shape == (NUM_ROADS, 2)
        self.register_buffer("road_endpoints", endpoints, persistent=False)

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
        self.ffns = nn.ModuleList(_SwiGLU(hidden_size) for _ in range(num_layers))

        self.node_in = nn.Linear(NODE_DIM, hidden_size)
        self.global_in = nn.Sequential(
            nn.Linear(self.global_dim, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.adalns = nn.ModuleList(AdaLNZero(hidden_size) for _ in range(num_layers))
        self.ffn_adalns = nn.ModuleList(
            AdaLNZero(hidden_size) for _ in range(num_layers)
        )
        # Final FiLM modulation after out_norm (zero-initialized, so step 0 is
        # pure LayerNorm(h)) lets node_head and road_head shift/scale logits
        # with global state without out_norm stripping that shift away.
        self.out_norm = nn.LayerNorm(hidden_size, elementwise_affine=False)
        self.out_proj = nn.Linear(hidden_size, 2 * hidden_size)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, state: torch.Tensor):
        """Returns node embeddings (B, 54, H), road features (B, 72, 4) and
        global features (B, global_dim) — exact same contract as `GraphEncoder`."""

        nodes, roads, globals_ = split_state(state[:, : self.state_len])

        # Embed nodes and globals
        h = self.node_in(nodes)  # (B, 54, H)
        g_emb = self.global_in(globals_)  # (B, H)

        for conv, adaln, ffn, ffn_adaln in zip(
            self.convs, self.adalns, self.ffns, self.ffn_adalns
        ):
            h_mod, gate = adaln(h, g_emb)
            h = h + gate * conv(h_mod, roads)
            h_mod, gate = ffn_adaln(h, g_emb)
            h = h + gate * ffn(h_mod)

        shift, scale = self.out_proj(F.silu(g_emb)).unsqueeze(1).chunk(2, dim=-1)
        h = self.out_norm(h) * (1.0 + scale) + shift
        return h, roads, globals_


def _build_encoder(
    road_endpoints: torch.Tensor,
    num_layers: int = NUM_LAYERS,
    state_len: int = STATE_LEN,
    hidden_size: int = HIDDEN_SIZE,
    global_conditioning: str = DEFAULT_GLOBAL_CONDITIONING,
) -> GraphEncoder | AdaLNGraphEncoder:
    if global_conditioning == "concat":
        return GraphEncoder(road_endpoints, num_layers, state_len, hidden_size)
    if global_conditioning == "adaln":
        return AdaLNGraphEncoder(road_endpoints, num_layers, state_len, hidden_size)
    raise ValueError(
        f"unknown global_conditioning: {global_conditioning!r} "
        f"(expected {GLOBAL_CONDITIONINGS})"
    )


def _pool(h: torch.Tensor, globals_: torch.Tensor) -> torch.Tensor:
    """Summarize the board as mean + max over nodes, plus the globals."""
    return torch.cat([h.mean(dim=1), h.amax(dim=1), globals_], dim=-1)


def pooled_dim(state_len: int = STATE_LEN, hidden_size: int = HIDDEN_SIZE) -> int:
    return 2 * hidden_size + global_dim(state_len)


class TradeHead(nn.Module):
    """Evaluate exchanges from the acting player's perspective. A shared
    embedding feeds separate proposal and accept/reject readouts."""

    def __init__(self, offers: torch.Tensor, *, proposal_only_dim: int | None = None):
        super().__init__()
        offers = torch.as_tensor(offers, dtype=torch.float32)
        if offers.shape != (NUM_TRADE_OFFERS, 2, 5):
            raise ValueError(f"expected ({NUM_TRADE_OFFERS}, 2, 5) trade offers")
        # Match the scale of the offer in the state. The engine supplies
        # the catalog in action order, including currently masked ratios.
        self.register_buffer("terms", offers.flatten(1) / 3, persistent=False)

        # Split the 148 -> 128 layer so the shared hidden vector and current
        # hand are projected once per game. Only the last 15 inputs vary
        # across offers. Older proposal-only heads read the raw board pool.
        context_dim = (
            HIDDEN_SIZE + 5 if proposal_only_dim is None else proposal_only_dim
        )
        self.context = nn.Linear(context_dim, HIDDEN_SIZE)
        self.cards = nn.Linear(15, HIDDEN_SIZE, bias=False)
        self.score = nn.Linear(HIDDEN_SIZE, 1)
        self.response = nn.Linear(HIDDEN_SIZE, 2) if proposal_only_dim is None else None

    def forward(self, context: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        hand = state[:, HAND]
        terms = self.terms.expand(hand.shape[0], -1, -1)
        if self.response is not None:
            context = torch.cat([context, hand], dim=-1)
            # Append the incoming offer as one more exchange. Responders
            # pay what the proposer wants and receive what the proposer gives.
            incoming = torch.cat([state[:, OFFER_WANTS], state[:, OFFER_GIVES]], dim=-1)
            terms = torch.cat([terms, incoming[:, None, :]], dim=1)

        give, receive = terms.split(5, dim=-1)
        # The hand is scaled by 1/10 and the offer by 1/3.
        after = (hand[:, None, :] + (receive - give) * 3 / 10).clamp(0, 1)
        cards = self.cards(torch.cat([terms, after], dim=-1))
        hidden = torch.relu(self.context(context)[:, None, :] + cards)
        proposals = self.score(hidden[:, :NUM_TRADE_OFFERS]).squeeze(-1)
        if self.response is None:
            return proposals
        responses = self.response(hidden[:, NUM_TRADE_OFFERS])
        return torch.cat([proposals, responses], dim=-1)


class TradeBranch(nn.Module):
    """All player-trade actions, in engine order. A separate projection lets
    new global features influence trading even when the encoder and the
    original pooled head are frozen."""

    def __init__(self, state_len: int, offers: torch.Tensor):
        super().__init__()
        self.project = nn.Linear(pooled_dim(state_len), HIDDEN_SIZE)
        self.readout = nn.Linear(HIDDEN_SIZE, 1 + NUM_ACTIONS - SELECT_NO_TRADE_PARTNER)
        self.evaluator = TradeHead(offers)

    def forward(self, pooled: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        hidden = torch.relu(self.project(pooled))
        choices = self.readout(hidden)
        return torch.cat(
            [choices[:, :1], self.evaluator(hidden, state), choices[:, 1:]], dim=-1
        )


class GraphActor(nn.Module):
    """Policy over the 628 actions. Each action is scored by the part of the
    board it acts on: a road by its two end nodes, a settlement or city by its
    node, and everything else by a pooled summary of the whole board.

    With `tile_nodes` (the "entity-robber" head), the 19 robber moves are also
    scored by the part of the board they act on: each tile from its six corner
    nodes. Without it (the "entity" head, every run up to 2026-11-06), they
    come from the pooled summary like the other global actions. That summary is
    the same for every tile, so the pooled head had to learn, separately for
    each of the 19 outputs, which spot on the board its tile is; and what it
    learned about blocking one tile did not carry over to any other.

    With `trade_offers`, the trade evaluator shares the pooled hidden
    layer and scores proposals and responses. Initiation and partner
    selection use the general readout. The earlier "entity-trade" actor
    has a separate proposal-only head. With `split_trade`, the entire
    trading policy has its own hidden layer and readouts.
    """

    def __init__(
        self,
        road_endpoints: torch.Tensor,
        num_layers: int = NUM_LAYERS,
        tile_nodes: torch.Tensor | None = None,
        state_len: int = STATE_LEN,
        num_actions: int = NUM_ACTIONS,
        trade_offers: torch.Tensor | None = None,
        proposal_only: bool = False,
        split_trade: bool = False,
        global_conditioning: str = DEFAULT_GLOBAL_CONDITIONING,
    ):
        super().__init__()
        self.encoder = _build_encoder(
            road_endpoints,
            num_layers,
            state_len,
            global_conditioning=global_conditioning,
        )
        g = self.encoder.global_dim

        # Symmetric in the two end nodes, so a road scores the same from either
        # end: [h_u + h_v, h_u * h_v, road features].
        self.road_head = nn.Sequential(
            nn.Linear(2 * HIDDEN_SIZE + ROAD_DIM, HIDDEN_SIZE),
            nn.ReLU(),
            nn.Linear(HIDDEN_SIZE, 1),
        )
        # Per node: [settlement, city].
        self.node_head = nn.Linear(HIDDEN_SIZE, 2)

        num_pooled = num_actions - OTHER_ACTIONS_START
        self.robber_head = None
        if tile_nodes is not None:
            corners = torch.as_tensor(tile_nodes, dtype=torch.long)
            assert corners.shape == (NUM_TILES, 6)
            # Not persistent: board data, like road_endpoints.
            self.register_buffer("tile_nodes", corners, persistent=False)
            # One function shared by all 19 tiles, like node_head for the 54
            # nodes. Its input is [mean, max] over the tile's six corners:
            # order-free, since a tile's corners have no natural order. The
            # mean says how much is built around the tile, the max catches a
            # single standout corner (e.g. the leader's city). The globals add
            # the scores and hands, i.e. who is worth blocking. Corners already
            # see the dice numbers and the robber's current tile in their
            # node features.
            self.robber_head = nn.Sequential(
                nn.Linear(2 * HIDDEN_SIZE + g, HIDDEN_SIZE),
                nn.ReLU(),
                nn.Linear(HIDDEN_SIZE, 1),
            )
            num_pooled -= NUM_TILES

        self.trade_head = None
        self.trade_branch = None
        self.board_frozen = False
        if split_trade and (trade_offers is None or proposal_only):
            raise ValueError("split trading requires the full trade evaluator")
        if trade_offers is not None:
            if num_actions != NUM_ACTIONS:
                raise ValueError("the trade head requires the full action space")
            if not proposal_only and state_len < OFFER_WANTS.stop:
                raise ValueError("the shared trade head requires offer features")
            if split_trade:
                self.trade_branch = TradeBranch(state_len, trade_offers)
                num_pooled -= NUM_ACTIONS - PRE_TRADE_NUM_ACTIONS
            else:
                self.trade_head = TradeHead(
                    trade_offers,
                    proposal_only_dim=pooled_dim(state_len) if proposal_only else None,
                )
                num_pooled -= NUM_TRADE_OFFERS
                if not proposal_only:
                    num_pooled -= 2  # AcceptTrade and RejectTrade

        self.pooled_head = nn.Sequential(
            nn.Linear(pooled_dim(state_len), HIDDEN_SIZE),
            nn.ReLU(),
            nn.Linear(HIDDEN_SIZE, num_pooled),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        h, roads, globals_ = self.encoder(state)

        endpoints = self.encoder.road_endpoints
        h_u, h_v = h[:, endpoints[:, 0]], h[:, endpoints[:, 1]]
        road_logits = self.road_head(
            torch.cat([h_u + h_v, h_u * h_v, roads], dim=-1)
        ).squeeze(-1)

        node_logits = self.node_head(h)
        pooled = _pool(h, globals_)
        # Keep the existing sequential layer names for saved actors.
        project, activate, readout = self.pooled_head
        shared_hidden = activate(project(pooled))
        other_logits = readout(shared_hidden)

        if self.robber_head is not None:
            # (B, 19, 6, H): the six corner embeddings of each tile.
            corners = h[:, self.tile_nodes]
            b = state.shape[0]
            tile_input = torch.cat(
                [
                    corners.mean(dim=2),
                    corners.amax(dim=2),
                    globals_[:, None, :].expand(b, NUM_TILES, globals_.shape[-1]),
                ],
                dim=-1,
            )
            robber_logits = self.robber_head(tile_input).squeeze(-1)
            # Put the robber moves back in their place, after the discards.
            other_logits = torch.cat(
                [
                    other_logits[:, :NUM_DISCARD_ACTIONS],
                    robber_logits,
                    other_logits[:, NUM_DISCARD_ACTIONS:],
                ],
                dim=-1,
            )

        if self.trade_branch is not None:
            # Make the freeze explicit in the forward graph. torch.compile
            # can reuse a backward graph without board gradients if only
            # the parameters' requires_grad flags change at unfreezing.
            trade_input = pooled.detach() if self.board_frozen else pooled
            other_logits = torch.cat(
                [other_logits, self.trade_branch(trade_input, state)], dim=-1
            )
        elif self.trade_head is not None:
            # Insert proposals and, for the shared evaluator, the two
            # responses immediately after InitiateTrade.
            start = TRADE_OFFERS.start - OTHER_ACTIONS_START
            context = shared_hidden if self.trade_head.response is not None else pooled
            trade_logits = self.trade_head(context, state)
            other_logits = torch.cat(
                [other_logits[:, :start], trade_logits, other_logits[:, start:]],
                dim=-1,
            )

        # Concatenated in action-index order:
        #   [0, 72) roads, [72, 126) settlements, [126, 180) cities,
        #   [180, num_actions).
        return torch.cat(
            [road_logits, node_logits[..., 0], node_logits[..., 1], other_logits],
            dim=-1,
        )


class GraphCritic(nn.Module):
    """State value from the current player's perspective. Has its own encoder,
    separate from the actor's."""

    def __init__(
        self,
        road_endpoints: torch.Tensor,
        state_len: int = STATE_LEN,
        hidden_size: int = HIDDEN_SIZE,
        global_conditioning: str = DEFAULT_GLOBAL_CONDITIONING,
    ):
        super().__init__()
        self.encoder = _build_encoder(
            road_endpoints,
            state_len=state_len,
            hidden_size=hidden_size,
            global_conditioning=global_conditioning,
        )
        self.value_head = nn.Sequential(
            nn.Linear(pooled_dim(state_len, hidden_size), hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        h, _, globals_ = self.encoder(state)
        return self.value_head(_pool(h, globals_))
