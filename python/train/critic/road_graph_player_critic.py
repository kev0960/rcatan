"""Graph critic with board-grounded player embeddings (`critic_network = "multi_graph"`).

Combines the board encoder from `train/shared/road_graph_encoder.py` with a
small network shared across the four seats.

MultiGraphCritic (shown at graph width 128)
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

import torch
import torch.nn.functional as F
from torch import nn

from train.shared.player_features import (
    PLAYER_PRIV_RAW_DIM,
    PLAYER_RAW_DIM,
    extract_player_features,
)
from train.shared.rms_norm import make_rms_norm
from train.shared.road_graph_encoder import (
    HIDDEN_SIZE as GRAPH_HIDDEN_SIZE,
    GraphEncoder,
    _pool,
    pooled_dim,
)
from train.shared.state_action_layout import (
    CITIES,
    NUM_NODES,
    NUM_PLAYERS,
    PRIVILEGED_LEN,
    SETTLEMENTS,
    STATE_LEN,
)

PLAYER_HIDDEN_SIZE = 32
PLAYER_ATTN_HEADS = 2
MULTI_GRAPH_CRITIC_VERSION = 2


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
