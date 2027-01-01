"""Graph policy network for PPO (`network = "graph"`).

Default actor (`entity-trade-shared` in train/actor/build.py). Shapes below are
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

See `state_to_vec` and `action_to_index` in crates/engine/src/encoding.rs
for the input and output layouts.
"""

import torch
from torch import nn

from train.shared.road_graph_encoder import (
    HIDDEN_SIZE,
    NUM_LAYERS,
    GraphEncoder,
    _pool,
    pooled_dim,
)
from train.shared.state_action_layout import (
    HAND,
    NUM_ACTIONS,
    NUM_DISCARD_ACTIONS,
    NUM_TILES,
    NUM_TRADE_OFFERS,
    OFFER_GIVES,
    OFFER_WANTS,
    OTHER_ACTIONS_START,
    PRE_TRADE_NUM_ACTIONS,
    ROAD_DIM,
    SELECT_NO_TRADE_PARTNER,
    STATE_LEN,
    TRADE_OFFERS,
)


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
    ):
        super().__init__()
        self.encoder = GraphEncoder(road_endpoints, num_layers, state_len)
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
