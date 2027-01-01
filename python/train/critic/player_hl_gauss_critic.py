"""Player-centric HL-Gauss critic with player-grounded board summaries and
per-seat threat attention (`critic_network = "player_hl"`).

Why this architecture exists (see `python/CRITIC.md` for full 10k-game results)
------------------------------------------------------------------------------
In PPO (`128 x 3000 = 384,000` transitions per rollout), every rollout contains
only ~800 unique Catan games, so each static 19-tile board layout and eventual
game outcome repeats ~470 times across 375 critic Adam updates. High-capacity
54-node graph critics (`GraphCritic`, `MultiGraphCritic`) exploit the ~10^32
static tile layouts as a board fingerprint ("board ID -> winner"), causing
held-out explained variance (`ev_mc`) to collapse on unseen boards.

`PlayerHLGaussCritic` solves this with four design choices validated across
27 candidates in `CRITIC.md` (`+0.1950` held-out `ev_mc` at `vp=0`, `+0.2027`
at `vp=1`, `tr/vaMSE = 0.995`, ~70K parameters, ~7x faster than `GraphCritic`):

1. **No 54-node GNN (zero static-board UUID):**
   Instead of pooling all 54 intersections (including empty tiles nobody owns
   or can reach), fixed matrix ops extract only the 21 board facts grounded in
   each player's actual buildings and road frontiers (ports, robber-blocked
   pips, dice coverage, city-upgrade potential, and exact 0/1-road legal open
   settlement spots) alongside 34 dynamic table-wide scalars (phase, bank, dev
   deck, trade offer, open board fraction). Empty-tile layout IDs never enter
   the network.

2. **Compact 4-seat representation (~70K params at default `hidden_size=64`):**
   All four seats share a 2-layer SiLU encoder (`58 -> 64 -> 64`) followed by
   a single pre-norm 4-seat self-attention block (`SeatAttentionBlock`: 4 heads,
   QK-Norm, `0.1x` attention residual scaling so seat identities stay sharp at
   init, plus a `64 -> 128 -> 64` SiLU FFN). Offline capacity ablations showed
   ~70K params is the generalization sweet spot; wider (`128`) or deeper (2
   layers) critics monotonically re-introduce rollout memorization.

3. **Learned per-seat threat attention (fixes the "Frankenstein opponent"):**
   Elementwise `max` over opponents can merge incompatible strengths from
   different seats (e.g., Opp 1's 9 VP + Opp 2's city hand + Opp 3's Longest
   Road into one imaginary super-opponent). A 64-parameter learned linear gate
   computes one softmax weight per opponent (`w1, w2, w3`) and takes the
   weighted sum over *whole, intact* opponent vectors (both learned and raw
   skip features), cleanly focusing on whichever real opponent is most
   dangerous while keeping parameter count low.

4. **51-bin HL-Gauss distributional value head (Farebrother et al., ICML 2024):**
   Catan terminal returns are strongly bimodal (you either win ~`+0.9` or lose
   ~`-0.9`). Under scalar MSE, predicting an accurate mid-game expectation still
   incurs large squared error on every sample, pressuring the network to
   memorize game quirks. Predicting 51 categorical bins spanning `[-1.3, +2.1]`
   (covering both pure win/loss and full `+0.1/VP` shaping) trained with
   Gaussian-smoothed cross-entropy models the bimodal distribution naturally,
   producing calm bounded gradients (`tr/vaMSE = 0.995`) and a `+0.028` EV jump
   over MSE on the exact same architecture. At inference (`forward`), expected
   value `sum_k p_k * center_k` returns a standard `(B, 1)` scalar for GAE.

Architecture & exact tensor dimensions (default `hidden_size=64, privileged=True`)
----------------------------------------------------------------------------------

    Flat state `state`: (B, 2140)  [2107 public + 33 privileged opponent stats]
      |
      |-- 1. Per-seat feature assembly: (B, 4, 54)  [43 if privileged=False]
      |     a) `extract_player_features` (B, 4, 33) [22 if public]:
      |          [0:5]   hand (exact for seat 0, Bayesian est for 1..3) / 10
      |          [5]     total cards / 20
      |          [6:11]  expected production per roll (5 resources, robber-aware)
      |          [11]    visible VP / 10 (seat 0 full)
      |          [12]    knights played / 7
      |          [13]    Largest Army holder (0/1)
      |          [14]    road length / 15
      |          [15]    Longest Road holder (0/1)
      |          [16:19] pieces left [roads/15, settlements/5, cities/4]
      |          [19]    dev cards held + bought / 5
      |          [20]    active trade offerer (0/1)
      |          [21]    accepted current trade offer (0/1)
      |          --- privileged (+11, when privileged=True) ---
      |          [22:27] exact hand per resource / 10
      |          [27:32] exact dev card breakdown / 5
      |          [32]    exact total VP (including hidden VP cards) / 10
      |
      |     b) `extract_player_board_summary` (B, 4, 21):
      |          [0:6]   owned ports (5 x 2:1 resource ports + 3:1 port, binary)
      |          [6:11]  robber-blocked pips per resource (settlement + 2*city)
      |          [11]    robber-blocked building weight / 4
      |          [12]    dice number coverage fraction across 2..12 (excl. 7)
      |          [13]    total unmasked raw pip sum across owned buildings
      |          [14]    best settlement-to-city upgrade node's total pips / 15
      |          [15:18] 0-road open frontier (on own roads, distance-rule legal):
      |                    count / 5 (clamped), best spot pips / 15, any port (0/1)
      |          [18:21] 1-road open frontier (1 legal empty road away, respecting
      |                    opponent settlement blocks, disjoint from 0-road):
      |                    count / 8 (clamped), best spot pips / 15, any port (0/1)
      |
      |     c) Relative seat one-hot (B, 4, 4): [Me, Opp1, Opp2, Opp3]
      |        -> concat: (B, 4, 58)
      |
      |-- 2. Shared seat encoder (`seat_in`):
      |        Linear(58 -> 64) -> SiLU -> Linear(64 -> 64) -> SiLU   => (B, 4, 64)
      |
      |-- 3. Table comparison (`seat_block`, 1x SeatAttentionBlock):
      |        Pre-LN -> 4-head QK-Norm self-attention across all 4 seats
      |        -> residual `p = p + 0.1 * attn_out(...)`
      |        -> Pre-LN -> SiLU FFN (64 -> 128 -> 64) -> residual
      |        -> `out_norm` (LayerNorm(64))                           => (B, 4, 64)
      |        All 4 seats [P0', P1', P2', P3'] are now context-aware.
      |
      |-- 4. Per-seat threat pooling + raw skip + dynamic table globals:
      |        w = softmax(threat_gate(P1'..P3'), dim=1)               => (B, 3, 1)
      |        Learned pool:  [P0', mean(P1'..P3'), sum(w * P1'..P3')] => (B, 192)
      |        Raw skip:      [r0,  mean(r1..r3),   sum(w * r1..r3)]   => (B, 162)
      |        Table globals: [phase(6), before_roll(1), trade_phase(3),
      |                        awaiting_roll(1), pending_dev(3), to_discard(1),
      |                        used_dev(1), bank(5), dev_deck(1),
      |                        offer_gives(5), offer_wants(5), offers_left(1),
      |                        open_board_frac(1)]                     => (B, 34)
      |        -> concat: (B, 388)
      |
      +-- 5. Distributional HL-Gauss readout (`value_head`):
               Linear(388 -> 64) -> SiLU -> Linear(64 -> 51)           => (B, 51) logits
                 - Training (`logits()`):  HL-Gauss cross-entropy vs Gaussian-smoothed
                   targets over 51 bins in [-1.3, +2.1] (sigma = 0.75 * bin_width).
                 - Inference (`forward()`): expected value `sum(softmax(logits) * centers)`
                   => (B, 1) float32 scalar state value for GAE.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from train.critic.hl_gauss import (
    HL_GAUSS_NUM_BINS,
    HL_GAUSS_SIGMA_RATIO,
    HL_GAUSS_V_MAX,
    HL_GAUSS_V_MIN,
)
from train.shared.player_features import (
    PLAYER_PRIV_RAW_DIM,
    PLAYER_RAW_DIM,
    extract_player_features,
)
from train.shared.rms_norm import make_rms_norm
from train.shared.state_action_layout import (
    AWAITING_ROLL,
    BANK,
    BEFORE_ROLL_PHASE,
    CITIES,
    DEV_DECK_LEFT,
    NODE_FEATURES,
    NUM_NODES,
    NUM_PLAYERS,
    NUM_ROADS,
    OFFERS_LEFT_SLICE,
    OFFER_GIVES,
    OFFER_WANTS,
    PENDING_DEV,
    PHASE,
    PRIVILEGED_LEN,
    ROADS,
    SETTLEMENTS,
    STATE_LEN,
    TO_DISCARD,
    TRADE_PHASE,
    USED_DEV_THIS_TURN,
)

# Default hyperparameters validated in `python/CRITIC.md`.
PLAYER_CRITIC_HIDDEN_SIZE = 64
PLAYER_CRITIC_HEADS = 4
PLAYER_CRITIC_WEIGHT_DECAY = 0.01
PLAYER_CRITIC_VERSION = 1

PLAYER_BOARD_SUMMARY_DIM = 21
CRITIC_GLOBAL_DIM = 34


def build_board_topology(
    road_endpoints: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build static `(node_adj [54, 54], road_inc [72, 54])` float32 matrices
    from `Engine.road_endpoints()` (`(72, 2)` node index pairs)."""
    ep = torch.as_tensor(road_endpoints, dtype=torch.long)
    if ep.shape != (NUM_ROADS, 2):
        raise ValueError(f"expected road_endpoints shape ({NUM_ROADS}, 2), got {tuple(ep.shape)}")
    node_adj = torch.zeros((NUM_NODES, NUM_NODES), dtype=torch.float32)
    road_inc = torch.zeros((NUM_ROADS, NUM_NODES), dtype=torch.float32)
    r_idx = torch.arange(NUM_ROADS)
    u, v = ep[:, 0], ep[:, 1]
    node_adj[u, v] = 1.0
    node_adj[v, u] = 1.0
    road_inc[r_idx, u] = 1.0
    road_inc[r_idx, v] = 1.0
    return node_adj, road_inc


def extract_player_board_summary(
    state: torch.Tensor,
    node_adj: torch.Tensor,
    road_inc: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract compact player-grounded board features `(B, 4, 21)` and dynamic
    table-wide scalars `(B, 34)` directly from the flat state vector.

    None of these features expose raw tile IDs or unowned empty intersections,
    so the critic receives ports, robber pain, dice spread, city-upgrade value,
    and exact 0/1-road expansion frontiers without receiving a static-board ID.
    """
    b = state.shape[0]
    dtype = state.dtype
    adj = node_adj.to(device=state.device, dtype=dtype)
    r_inc = road_inc.to(device=state.device, dtype=dtype)

    settle = state[:, SETTLEMENTS].view(b, NUM_NODES, NUM_PLAYERS)
    city = state[:, CITIES].view(b, NUM_NODES, NUM_PLAYERS)
    owned = settle + city  # (B, 54, 4) binary
    prod_w = settle + 2.0 * city  # (B, 54, 4): 1 for settlement, 2 for city

    node_feat = state[:, NODE_FEATURES].view(b, NUM_NODES, 22)
    node_pips = node_feat[..., 0:5]  # pips / 15 per resource
    node_dice = node_feat[..., 5:15]  # adjacent tiles / 2 per dice slot
    node_robber = node_feat[..., 15:16]  # 1 if robber on adjacent producing tile
    node_ports = node_feat[..., 16:22]  # 5 x 2:1 resource ports + 3:1 port
    node_total_pips = node_pips.sum(dim=-1)  # (B, 54)
    node_has_port = node_ports.amax(dim=-1)  # (B, 54)

    owned_t = owned.transpose(1, 2)  # (B, 4, 54)
    prod_t = prod_w.transpose(1, 2)  # (B, 4, 54)
    settle_t = settle.transpose(1, 2)  # (B, 4, 54)

    # Owned ports, robber pain, dice coverage, raw production, best city spot.
    owned_ports = (owned_t @ node_ports).clamp(max=1.0)  # (B, 4, 6)
    robber_hit_pips = prod_t @ (node_pips * node_robber)  # (B, 4, 5)
    robber_hit_weight = (prod_t @ node_robber) / 4.0  # (B, 4, 1)
    dice_cov = ((prod_t @ node_dice) > 0.0).to(dtype).mean(dim=-1, keepdim=True)  # (B, 4, 1)
    total_raw_pips = (prod_t @ node_pips).sum(dim=-1, keepdim=True)  # (B, 4, 1)
    best_city_upgrade = (settle_t * node_total_pips.unsqueeze(1)).amax(
        dim=-1, keepdim=True
    )  # (B, 4, 1)

    # Exact distance rule: a node is legally open iff neither it nor any
    # road-adjacent node holds a building.
    occupied = owned.sum(dim=-1) > 0.5  # (B, 54)
    blocked = occupied | ((occupied.to(dtype) @ adj) > 0.5)
    open_node = (~blocked).to(dtype)  # (B, 54)
    open_board_frac = open_node.mean(dim=-1, keepdim=True)  # (B, 1)

    # Exact 0-road (`f0`) and 1-road (`f1`) legal settlement frontiers per seat.
    # A road network cannot pass through an opponent's settlement/city, and
    # 1-road extensions must use an unoccupied road edge.
    roads = state[:, ROADS].view(b, NUM_ROADS, NUM_PLAYERS)
    road_touched = (roads.transpose(1, 2) @ r_inc) > 0.5  # (B, 4, 54)
    f0 = road_touched.to(dtype) * open_node.unsqueeze(1)  # (B, 4, 54)

    opp_occupied = occupied.unsqueeze(1) & (owned_t < 0.5)  # (B, 4, 54)
    passable_nodes = (road_touched & (~opp_occupied)).to(dtype)  # (B, 4, 54)
    empty_roads = roads.sum(dim=-1) < 0.5  # (B, 72)
    can_build_road = (
        ((passable_nodes @ r_inc.transpose(0, 1)) > 0.5) & empty_roads.unsqueeze(1)
    ).to(dtype)  # (B, 4, 72)
    f1 = (
        ((can_build_road @ r_inc) > 0.5).to(dtype)
        * open_node.unsqueeze(1)
        * (1.0 - f0)
    )  # (B, 4, 54)

    f0_count = (f0.sum(dim=-1, keepdim=True) / 5.0).clamp(max=1.0)
    f0_best_pips = (f0 * node_total_pips.unsqueeze(1)).amax(dim=-1, keepdim=True)
    f0_port = (f0 * node_has_port.unsqueeze(1)).amax(dim=-1, keepdim=True)

    f1_count = (f1.sum(dim=-1, keepdim=True) / 8.0).clamp(max=1.0)
    f1_best_pips = (f1 * node_total_pips.unsqueeze(1)).amax(dim=-1, keepdim=True)
    f1_port = (f1 * node_has_port.unsqueeze(1)).amax(dim=-1, keepdim=True)

    player_board = torch.cat(
        [
            owned_ports,
            robber_hit_pips,
            robber_hit_weight,
            dice_cov,
            total_raw_pips,
            best_city_upgrade,
            f0_count,
            f0_best_pips,
            f0_port,
            f1_count,
            f1_best_pips,
            f1_port,
        ],
        dim=-1,
    )

    globals_ = torch.cat(
        [
            state[:, PHASE],  # 6
            state[:, BEFORE_ROLL_PHASE],  # 1
            state[:, TRADE_PHASE],  # 3
            state[:, AWAITING_ROLL],  # 1
            state[:, PENDING_DEV],  # 3
            state[:, TO_DISCARD],  # 1
            state[:, USED_DEV_THIS_TURN],  # 1
            state[:, BANK],  # 5
            state[:, DEV_DECK_LEFT],  # 1
            state[:, OFFER_GIVES],  # 5
            state[:, OFFER_WANTS],  # 5
            state[:, OFFERS_LEFT_SLICE],  # 1
            open_board_frac,  # 1
        ],
        dim=-1,
    )
    return player_board, globals_


class SeatAttentionBlock(nn.Module):
    """Pre-norm residual 4-seat self-attention (QK-Norm, 0.1x attention
    residual scaling so player identities aren't washed out at init) + SiLU FFN."""

    def __init__(self, seat_dim: int, heads: int):
        super().__init__()
        if seat_dim % heads:
            raise ValueError(
                f"seat_dim ({seat_dim}) must be divisible by heads ({heads})"
            )
        self.seat_dim = seat_dim
        self.heads = heads
        self.head_dim = seat_dim // heads

        self.attn_norm = nn.LayerNorm(seat_dim)
        self.qkv = nn.Linear(seat_dim, 3 * seat_dim, bias=False)
        self.q_norm = make_rms_norm(self.head_dim)
        self.k_norm = make_rms_norm(self.head_dim)
        self.attn_out = nn.Linear(seat_dim, seat_dim)

        self.ffn_norm = nn.LayerNorm(seat_dim)
        self.ffn = nn.Sequential(
            nn.Linear(seat_dim, 2 * seat_dim),
            nn.SiLU(),
            nn.Linear(2 * seat_dim, seat_dim),
        )

    def forward(self, p: torch.Tensor) -> torch.Tensor:
        b = p.shape[0]
        x = self.attn_norm(p)
        q, k, v = (
            self.qkv(x)
            .unflatten(-1, (3 * self.heads, self.head_dim))
            .transpose(1, 2)
            .chunk(3, dim=1)
        )
        attn = F.scaled_dot_product_attention(self.q_norm(q), self.k_norm(k), v)
        p = p + 0.1 * self.attn_out(
            attn.transpose(1, 2).reshape(b, NUM_PLAYERS, self.seat_dim)
        )
        return p + self.ffn(self.ffn_norm(p))


class PlayerHLGaussCritic(nn.Module):
    """Player-centric 51-bin HL-Gauss critic with per-seat threat attention.

    Call `logits(state)` during training to compute HL-Gauss cross-entropy via
    `hl_gauss_loss`; call `forward(state)` (the standard `nn.Module` entry
    point) for expected scalar state values `(B, 1)` used by GAE and logging.
    """

    def __init__(
        self,
        road_endpoints: torch.Tensor,
        *,
        hidden_size: int = PLAYER_CRITIC_HIDDEN_SIZE,
        heads: int = PLAYER_CRITIC_HEADS,
        privileged: bool = True,
        num_bins: int = HL_GAUSS_NUM_BINS,
        v_min: float = HL_GAUSS_V_MIN,
        v_max: float = HL_GAUSS_V_MAX,
    ):
        super().__init__()
        if hidden_size <= 0 or hidden_size % heads:
            raise ValueError(
                f"hidden_size ({hidden_size}) must be a positive multiple of heads ({heads})"
            )
        if num_bins < 2 or not v_min < v_max:
            raise ValueError(
                f"expected num_bins >= 2 and v_min < v_max, got {num_bins}, [{v_min}, {v_max}]"
            )
        self.hidden_size = hidden_size
        self.heads = heads
        self.privileged = privileged
        self.num_bins = num_bins
        self.v_min = float(v_min)
        self.v_max = float(v_max)
        self.sigma = HL_GAUSS_SIGMA_RATIO * float((v_max - v_min) / num_bins)
        self.expected_state_len = STATE_LEN + (PRIVILEGED_LEN if privileged else 0)

        node_adj, road_inc = build_board_topology(road_endpoints)
        self.register_buffer("node_adj", node_adj, persistent=False)
        self.register_buffer("road_inc", road_inc, persistent=False)
        self.register_buffer(
            "seat_onehot",
            torch.eye(NUM_PLAYERS, dtype=torch.float32).unsqueeze(0),
            persistent=False,
        )
        edges = torch.linspace(v_min, v_max, num_bins + 1, dtype=torch.float32)
        centers = 0.5 * (edges[:-1] + edges[1:])
        self.register_buffer("bin_edges", edges, persistent=False)
        self.register_buffer("bin_centers", centers, persistent=False)

        player_dim = PLAYER_PRIV_RAW_DIM if privileged else PLAYER_RAW_DIM
        raw_seat_dim = player_dim + PLAYER_BOARD_SUMMARY_DIM

        # Shared per-seat MLP (4 seats share weights).
        self.seat_in = nn.Sequential(
            nn.Linear(raw_seat_dim + NUM_PLAYERS, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.SiLU(),
        )
        # Single 4-seat comparison block + output LayerNorm.
        self.seat_block = SeatAttentionBlock(hidden_size, heads)
        self.out_norm = nn.LayerNorm(hidden_size)

        # Learned per-seat threat gate over opponents 1..3 (1 scalar/opponent,
        # softmax-normalized across the 3 opponents so both learned and raw
        # skip features pull from intact opponents rather than blending stats).
        # No bias: a shared scalar offset cancels identically in 3-way softmax.
        self.threat_gate = nn.Linear(hidden_size, 1, bias=False)

        # [Me, Mean(Opp), ThreatAttn(Opp)] for both learned (64) and raw (54),
        # plus dynamic table-wide globals (34) -> 51 HL-Gauss bin logits.
        in_dim = 3 * hidden_size + 3 * raw_seat_dim + CRITIC_GLOBAL_DIM
        self.value_head = nn.Sequential(
            nn.Linear(in_dim, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, num_bins),
        )

    def logits(self, state: torch.Tensor) -> torch.Tensor:
        """Return `(B, num_bins)` raw HL-Gauss bin logits for training."""
        b = state.shape[0]
        priv = extract_player_features(state, privileged=self.privileged)
        board_p, globals_ = extract_player_board_summary(
            state, self.node_adj, self.road_inc
        )
        raw = torch.cat([priv, board_p], dim=-1)  # (B, 4, 54 | 43)

        seat_oh = self.seat_onehot.to(dtype=raw.dtype).expand(b, -1, -1)
        p = self.seat_in(torch.cat([raw, seat_oh], dim=-1))  # (B, 4, H)
        p = self.out_norm(self.seat_block(p))

        w = self.threat_gate(p[:, 1:]).softmax(dim=1)  # (B, 3, 1)
        feats = torch.cat(
            [
                p[:, 0],
                p[:, 1:].mean(dim=1),
                (w * p[:, 1:]).sum(dim=1),
                raw[:, 0],
                raw[:, 1:].mean(dim=1),
                (w * raw[:, 1:]).sum(dim=1),
                globals_,
            ],
            dim=-1,
        )
        return self.value_head(feats)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """Return `(B, 1)` float32 expected values `sum_k softmax(logits)_k * center_k`."""
        probs = self.logits(state).float().softmax(dim=-1)
        return (probs * self.bin_centers).sum(dim=-1, keepdim=True)
