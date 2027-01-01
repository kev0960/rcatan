"""Multi-graph actor over nodes, roads, tiles, players and resources (`network = "multi_graph"`).

The encoder is `MultiGraphBackbone` in `entity_graph_encoder.py`, whose
docstring says why the board is modeled this way. This file turns its
embeddings into the 628 action logits (per game; seat 0 is always the acting
player):

    MultiGraphActor (2107 public inputs)
      -> MultiGraphBackbone: N (54, D), E (72, De), T (19, D), P (4, D),
         R (5, D), G (D)
      -> Typed Entity Action Heads (orthogonal init gain=0.01):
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

See `action_to_index` in `crates/engine/src/encoding.rs` for the action order
and `privileged_to_vec` in `crates/engine_py/src/lib.rs` for the belief targets.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from train.actor.entity_graph_encoder import (
    AUTOCAST_DTYPE,
    HIDDEN_SIZE,
    NUM_HEADS,
    NUM_LAYERS,
    ROAD_HIDDEN_SIZE,
    MultiGraphBackbone,
    SwiGLU,
)
from train.shared.rms_norm import make_rms_norm
from train.shared.state_action_layout import (
    ACCEPTED,
    BANK,
    HAND,
    NORMAL_TURN_PHASE,
    NUM_RESOURCES,
    NUM_TRADE_OFFERS,
    OFFER_GIVES,
    OFFER_WANTS,
    OFFERER,
    OFFERS_LEFT,
    OPP_CARD_ESTIMATES,
    PRIVILEGED_LEN,
    PRIVILEGED_PER_OPP,
    PROPOSE_TRADE_PHASE,
)

NUM_ACTIVE_TRADE_OFFERS = 120  # Enabled 1:1 (20), 1:2 (50), 2:1 (50) out of 320

# Build recipes in `Resource::ALL` order: [Brick, Lumber, Ore, Grain, Wool].
# Rows: [Road, Settlement, City, DevCard].
BUILD_COSTS = (
    (1.0, 1.0, 0.0, 0.0, 0.0),  # Road
    (1.0, 1.0, 0.0, 1.0, 1.0),  # Settlement
    (0.0, 0.0, 3.0, 2.0, 0.0),  # City
    (0.0, 0.0, 1.0, 1.0, 1.0),  # Dev Card
)


# ===========================================================================
# PART 1: Exchange Tables & Readout Init
# ===========================================================================


def build_maritime_offers() -> torch.Tensor:
    """Build the fixed (75, 2, 5) exchange catalog for MaritimeTrade [208, 283).

    Difference from `road_graph_actor.py`:
        `road_graph_actor.py` dumps all 75 maritime trades into 75 independent,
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

    Difference from `road_graph_actor.py`:
        `TradeHead` in `road_graph_actor.py` evaluates all 320 offers on every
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


def init_policy_readout(linear: nn.Linear, gain: float = 0.01) -> nn.Linear:
    """CleanRL-style small orthogonal init for policy logit heads.

    Difference from `road_graph_actor.py`:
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


# ===========================================================================
# PART 2: Build-Unlock Features & Bilateral Compositional ExchangeHead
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
# PART 3: MultiGraphActor (Full 628-Action Policy + Training-Only Belief Head)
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
# Suggested Verification Checklist (for `test_entity_graph_actor.py`)
# ===========================================================================
# Write unit tests as you complete each part — catching shape/mask bugs early
# saves hours of wasted GPU runs!
#
#   1. Exchange & Build-Unlock Math (Parts 1-2):
#      - `build_active_trade_offers` returns exactly 120 offers matching
#        `TradeOffer::all_possible_offers([3, 3, 3, 3, 3])`.
#      - `build_maritime_offers` round-trips against `action_to_index` in Rust.
#      - Test `compute_build_features` on exact boundary hands (e.g., `[0,0,2,2,0]`
#        + 1 Ore -> `newly_unlocked[City] == 1.0`; `[1,1,0,1,1]` - 1 Brick ->
#        `lost_build[Settlement] == 1.0`; 7 -> 8 cards -> `over_7_after == 1.0`),
#        including `float32` scaling `0.3 * 10.0`.
#      - Verify `Accept/Reject` logits ACTUALLY CHANGE when `OFFERER` changes
#        from a 3-VP player to a 9-VP player (confirming bilateral sensitivity!).
#
#   2. End-to-End Actor & PPO Compatibility (Part 3):
#      - `MultiGraphActor(states)` outputs `(B, 628)` finite logits; works with
#        `fold_offers` and `DirectOfferActor`.
#      - Full forward + backward pass under CUDA `bfloat16` autocast AND
#        `torch.compile(..., dynamic=True)` produces finite, non-zero gradients
#        for EVERY parameter (zero dead/unused parameters!).
