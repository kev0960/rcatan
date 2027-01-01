"""Offline critic architecture & training benchmark on completed self-play games.

Generates (or loads cached) completed games played by a fixed trained actor,
splits them by whole games into sequential rollout chunks (train) and a
held-out validation set (unseen boards), then trains and compares critic
architectures/hyperparameters apples-to-apples in ~1-2 minutes instead of
multi-hour PPO runs.

Reports held-out explained variance (`ev_mc`, overall and by game third),
Pearson correlation `r`, train/val MSE memorization ratio, static-tile vs VP
swap sensitivity ratio (detects static-board fingerprinting), and training time.

CUDA collection compiles the actor for graph replay by default. Small numerical
differences can change sampled games. Use --no-compile-actor for eager inference
or --load-cache to compare critics on exactly the same games.

Games are staged on disk in the current working directory. Allow about 2 GB
per 1,000 games there, plus the compressed .npz if requested. Temporary files
are released when the dataset is no longer in use.

From the `python/` directory:

    uv run --no-sync python -m bench.critic 20261229-232848 --games 2000
    uv run --no-sync python -m bench.critic 20261229-232848 --games 10000 --cache critic_10k.npz
    uv run --no-sync python -m bench.critic --load-cache critic_10k.npz --candidates graph,graph_lowlr,player_mlp
"""

from __future__ import annotations

import argparse
import math
import shutil
import tempfile
import time
import zipfile
from contextlib import ExitStack
from dataclasses import dataclass, fields
from pathlib import Path
from typing import BinaryIO, Callable

import numpy as np
import torch
import torch.nn.functional as F
from catan_engine import Engine
from torch import nn
from tqdm import tqdm
from train.compare import resolve_checkpoint
from train.critic.hl_gauss import (
    HL_GAUSS_NUM_BINS,
    HL_GAUSS_SIGMA_RATIO,
    HL_GAUSS_V_MAX,
    HL_GAUSS_V_MIN,
    hl_gauss_targets,
)
from train.critic.road_graph_critic import GraphCritic
from train.critic.road_graph_player_critic import PLAYER_HIDDEN_SIZE, MultiGraphCritic
from train.ppo import (
    DEVICE,
    DISCOUNT_FACTOR,
    IGNORE_WINNER,
    MAX_GRAD_NORM,
    SEED,
    WINNER_LABEL_SMOOTHING,
    DirectOfferActor,
    fold_offers,
    load_actor,
    uses_offer_mask,
)
from train.shared.player_features import PLAYER_PRIV_RAW_DIM, extract_player_features
from train.shared.rms_norm import make_rms_norm
from train.shared.road_graph_encoder import GraphEncoder, _pool, pooled_dim
from train.shared.state_action_layout import (
    AWAITING_ROLL,
    BANK,
    BEFORE_ROLL_PHASE,
    CITIES,
    DEV_DECK_LEFT,
    END_TURN,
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
    TRADE_OFFERS,
    TRADE_PHASE,
    USED_DEV_THIS_TURN,
    VPS,
)

CRITIC_INPUT_LEN = STATE_LEN + PRIVILEGED_LEN


# ---------------------------------------------------------------------------
# Offline Dataset Representation & Collection
# ---------------------------------------------------------------------------


def _map_member(archive: zipfile.ZipFile, name: str) -> np.memmap:
    """Stream one NPY member to disk. np.load(mmap_mode=...) ignores mmap for NPZ."""
    with (
        archive.open(f"{name}.npy") as src,
        tempfile.TemporaryFile(dir=".") as dst,
    ):
        version = np.lib.format.read_magic(src)
        if version == (1, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(src)
        elif version == (2, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(src)
        else:
            raise ValueError(f"Unsupported NPY version {version} for {name}")
        if dtype.hasobject:
            raise ValueError(f"Object arrays are not supported for {name}")
        shutil.copyfileobj(src, dst, length=1024 * 1024)
        if dst.tell() != math.prod(shape) * dtype.itemsize:
            raise ValueError(f"Invalid array size for {name}")
        # The mapping keeps the anonymous file alive. Copy-on-write also gives
        # torch.from_numpy a writable buffer without changing the original data.
        return np.memmap(
            dst, dtype=dtype, mode="c", shape=shape, order="F" if fortran else "C"
        )


@dataclass
class CriticDataset:
    """Completed self-play games stored contiguously with game boundaries.

    Per-position arrays are memory-mapped on disk. Float16 states (~4.3 KB/step)
    are cast to float32 per minibatch. Both `win_returns` (pure +1/-1 terminal
    reward) and `vp_returns` (intermediate +0.1/VP rewards only) are stored so
    any `--vp-reward-scale` can be formed without re-simulating games.
    """

    states: np.ndarray  # (N, 2140) float16
    win_returns: np.ndarray  # (N,) float32, discounted terminal +1/-1
    vp_returns: np.ndarray  # (N,) float32, discounted intermediate VP rewards
    winners: np.ndarray  # (N,) int8, rotated winning seat in 0..3
    progress: np.ndarray  # (N,) float32 in [0, 1]
    game_offsets: np.ndarray  # (num_games + 1,) int64 slice boundaries
    game_turns: np.ndarray  # (num_games,) int32 completed turns per game

    @property
    def num_games(self) -> int:
        return len(self.game_offsets) - 1

    @property
    def num_positions(self) -> int:
        return len(self.states)

    def returns(self, vp_reward_scale: float) -> np.ndarray:
        if vp_reward_scale == 0.0:
            return self.win_returns
        return (self.win_returns + vp_reward_scale * self.vp_returns).astype(
            np.float32
        )

    def save(self, path: Path, *, state_file: BinaryIO | None = None) -> None:
        if path.suffix != ".npz":
            path = Path(f"{path}.npz")
        path.parent.mkdir(parents=True, exist_ok=True)
        # Stream standard NPY members and publish only a complete archive.
        with tempfile.TemporaryDirectory(dir=path.parent, prefix=".critic-") as tmp:
            partial = Path(tmp) / "cache.npz"
            with zipfile.ZipFile(
                partial, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1
            ) as archive:
                for field in fields(self):
                    name = field.name
                    array = getattr(self, name)
                    with archive.open(f"{name}.npy", "w", force_zip64=True) as member:
                        if name == "states" and state_file is not None:
                            # Read the raw spool directly so saving doesn't page
                            # the entire state mapping into the process.
                            np.lib.format.write_array_header_1_0(
                                member, np.lib.format.header_data_from_array_1_0(array)
                            )
                            state_file.seek(0)
                            shutil.copyfileobj(state_file, member, length=1024 * 1024)
                        else:
                            np.save(member, array, allow_pickle=False)
            partial.replace(path)

    @classmethod
    def load(cls, path: Path) -> CriticDataset:
        with zipfile.ZipFile(path) as data:
            return cls(**{f.name: _map_member(data, f.name) for f in fields(cls)})


class _GameWriter:
    """Append completed games in launch order, spilling out-of-order games to disk."""

    def __init__(self, num_games: int, stack: ExitStack):
        self.directory = Path(
            stack.enter_context(tempfile.TemporaryDirectory(dir=".", prefix=".critic-"))
        )
        self.columns = [
            stack.enter_context(tempfile.TemporaryFile(dir=self.directory))
            for _ in range(5)
        ]
        self.offsets = np.zeros(num_games + 1, dtype=np.int64)
        self.turns = np.empty(num_games, dtype=np.int32)
        self.next_id = 0

    def add(self, gid: int, turns: int, *arrays: np.ndarray) -> None:
        self.turns[gid] = turns
        self.offsets[gid + 1] = len(arrays[0])
        if gid != self.next_id:
            with (self.directory / str(gid)).open("wb") as pending:
                for array in arrays:
                    np.save(pending, array, allow_pickle=False)
            return

        for column, array in zip(self.columns, arrays, strict=True):
            array.tofile(column)
        self.next_id += 1
        while self.next_id < len(self.turns) and self.offsets[self.next_id + 1]:
            path = self.directory / str(self.next_id)
            with path.open("rb") as pending:
                for column in self.columns:
                    np.load(pending, allow_pickle=False).tofile(column)
            path.unlink()
            self.next_id += 1

    def finish(self, cache_path: Path | None = None) -> CriticDataset:
        assert self.next_id == len(self.turns)
        np.cumsum(self.offsets, out=self.offsets)
        states, win, vp, winners, progress = self.columns
        dataset = CriticDataset(
            states=np.memmap(
                states, mode="c", dtype=np.float16,
                shape=(int(self.offsets[-1]), CRITIC_INPUT_LEN),
            ),
            win_returns=np.memmap(win, mode="c", dtype=np.float32),
            vp_returns=np.memmap(vp, mode="c", dtype=np.float32),
            winners=np.memmap(winners, mode="c", dtype=np.int8),
            progress=np.memmap(progress, mode="c", dtype=np.float32),
            game_offsets=self.offsets,
            game_turns=self.turns,
        )
        if cache_path is not None:
            dataset.save(cache_path, state_file=states)
        return dataset


def compute_game_targets(
    players: np.ndarray,
    rewards: np.ndarray,
    end_turn: np.ndarray,
    discount_factor: float = DISCOUNT_FACTOR,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact turn-discounted MC returns and rotated winners for one
    completed game of length `T` (matching `PPO.compute_discounted_rewards` and
    `PPO.compute_winners`).

    Returns `(win_returns, vp_returns, winners)`:
      - `win_returns`: discounted terminal +1/-1 reward from the final step.
      - `vp_returns`: discounted intermediate (+0.1/VP) rewards before game end.
      - `winners`: winning seat rotated to each step's acting player `(w - p) % 4`.
    """
    T = len(players)
    win_ret = np.empty(T, dtype=np.float32)
    vp_ret = np.empty(T, dtype=np.float32)
    winners = np.full(T, IGNORE_WINNER, dtype=np.int8)

    has_win = bool(rewards[-1].max() > 0)
    win_seat = int(np.argmax(rewards[-1]))
    fut_win = np.zeros(4, dtype=np.float32)
    fut_vp = np.zeros(4, dtype=np.float32)

    for t in reversed(range(T)):
        if end_turn[t]:
            fut_win *= discount_factor
            fut_vp *= discount_factor
        if t == T - 1:
            fut_win += rewards[t]
        else:
            fut_vp += rewards[t]
        p = int(players[t])
        win_ret[t] = fut_win[p]
        vp_ret[t] = fut_vp[p]
        if has_win:
            winners[t] = (win_seat - p) % 4

    return win_ret, vp_ret, winners


@torch.no_grad()
def collect_games(
    actor_path: Path,
    num_games: int,
    *,
    batch_size: int = 128,
    stride: int = 1,
    seed: int = SEED + 50_000,
    device: str | torch.device = DEVICE,
    greedy: bool = False,
    compile_actor: bool = True,
    cache_path: Path | None = None,
) -> CriticDataset:
    """Play `num_games` completed self-play games with `actor_path` and return
    a `CriticDataset`. Slots immediately roll into new games upon completion so
    the batch stays saturated."""
    if num_games < 1:
        raise ValueError(f"num_games must be positive, got {num_games}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    if stride < 1:
        raise ValueError(f"stride must be positive, got {stride}")

    wrapped = load_actor(actor_path, device=device)
    direct = isinstance(wrapped, DirectOfferActor)
    actor = wrapped.actor if direct else wrapped
    actor.eval()
    need_offers = uses_offer_mask(actor)
    # Like PPO rollouts, collection keeps a fixed batch size for CUDA graph replay.
    if compile_actor and torch.device(device).type == "cuda":
        actor = torch.compile(actor, mode="reduce-overhead", dynamic=False)

    effective_batch = min(batch_size, num_games)
    engine = Engine(batch_size=effective_batch, seed=seed)

    # Per-slot trajectory buffers and launch IDs. Keeping games ordered by
    # launch ID (and waiting for all `0..num_games-1` launched games to finish)
    # avoids completion-order game-length bias between early chunks and val.
    slot_game_id = list(range(effective_batch))
    next_game_id = effective_batch
    slot_states: list[list[np.ndarray]] = [[] for _ in range(effective_batch)]
    slot_players: list[list[int]] = [[] for _ in range(effective_batch)]
    slot_rewards: list[list[np.ndarray]] = [[] for _ in range(effective_batch)]
    slot_endturn: list[list[bool]] = [[] for _ in range(effective_batch)]

    completed = 0

    with ExitStack() as stack, tqdm(total=num_games, desc="collect games") as pbar:
        writer = _GameWriter(num_games, stack)
        while completed < num_games:
            states, players, privileged = engine.state_with_privileged()
            masks = engine.get_action_mask(direct_offers=direct)

            st_t = torch.from_numpy(
                np.ascontiguousarray(states[:, :STATE_LEN])
            ).float().to(device)
            mk_t = torch.from_numpy(masks).bool().to(device)
            if need_offers:
                offers = (
                    mk_t[:, TRADE_OFFERS]
                    if direct
                    else torch.from_numpy(
                        engine.get_action_mask(direct_offers=True)[:, TRADE_OFFERS]
                    )
                    .bool()
                    .to(device)
                )
                logits = actor(st_t, offers)
            else:
                logits = actor(st_t)

            if direct:
                logits, _ = fold_offers(logits, mk_t)
            else:
                logits = logits.masked_fill(~mk_t, -float("inf"))

            if greedy:
                actions = logits.argmax(dim=-1).cpu().numpy()
            else:
                actions = (
                    torch.distributions.Categorical(logits=logits, validate_args=False)
                    .sample()
                    .cpu()
                    .numpy()
                )

            rewards, ended, _ = engine.step(actions.tolist())
            full_fp16 = np.concatenate(
                [states[:, :STATE_LEN], privileged], axis=-1
            ).astype(np.float16)

            for b in range(effective_batch):
                gid = slot_game_id[b]
                if gid < num_games:
                    # Keep all rewards for discounting but only the requested
                    # states. A row view would pin the entire batch in memory.
                    if len(slot_players[b]) % stride == 0:
                        slot_states[b].append(full_fp16[b].copy())
                    slot_players[b].append(int(players[b]))
                    slot_rewards[b].append(rewards[b].copy())
                    slot_endturn[b].append(bool(actions[b] == END_TURN))

                if ended[b]:
                    if gid < num_games:
                        g_players = np.asarray(slot_players[b], dtype=np.int64)
                        g_rewards = np.asarray(slot_rewards[b], dtype=np.float32)
                        g_endturn = np.asarray(slot_endturn[b], dtype=bool)
                        win_r, vp_r, win_s = compute_game_targets(
                            g_players, g_rewards, g_endturn
                        )
                        T = len(g_players)
                        prog = np.linspace(0.0, 1.0, T, dtype=np.float32)
                        writer.add(
                            gid,
                            int(g_endturn.sum()) + 1,
                            np.stack(slot_states[b]),
                            win_r[::stride],
                            vp_r[::stride],
                            win_s[::stride],
                            prog[::stride],
                        )
                        completed += 1
                        pbar.update(1)
                    slot_states[b].clear()
                    slot_players[b].clear()
                    slot_rewards[b].clear()
                    slot_endturn[b].clear()
                    slot_game_id[b] = next_game_id
                    next_game_id += 1

        pbar.close()
        if cache_path is not None:
            print(f"Writing compressed cache to {cache_path} ...", flush=True)
        return writer.finish(cache_path)


# ---------------------------------------------------------------------------
# Candidate Critic Architectures
# ---------------------------------------------------------------------------


class MultiGraphCriticV1(nn.Module):
    """V1 MultiGraphCritic (`20261229-232848`): GraphEncoder(128) + 1-layer
    ReLU player_encoder(32) + ReLU value_head(128). Kept here for direct A/B
    comparison against GraphCritic and newer candidates."""

    def __init__(self, road_endpoints: torch.Tensor, hidden_size: int = 128):
        super().__init__()
        self.graph_encoder = GraphEncoder(
            road_endpoints, state_len=CRITIC_INPUT_LEN, hidden_size=hidden_size
        )
        self.register_buffer(
            "seat_onehot",
            torch.eye(NUM_PLAYERS, dtype=torch.float32).unsqueeze(0),
            persistent=False,
        )
        player_in = 2 * hidden_size + PLAYER_PRIV_RAW_DIM + NUM_PLAYERS
        self.player_encoder = nn.Sequential(
            nn.Linear(player_in, PLAYER_HIDDEN_SIZE),
            nn.ReLU(),
        )
        value_in = pooled_dim(CRITIC_INPUT_LEN, hidden_size) + 3 * PLAYER_HIDDEN_SIZE
        self.value_head = nn.Sequential(
            nn.Linear(value_in, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        b = state.shape[0]
        h, _, globals_ = self.graph_encoder(state)
        p_settle = (
            torch.einsum(
                "bnp,bnh->bph",
                state[:, SETTLEMENTS].view(b, NUM_NODES, NUM_PLAYERS).to(h.dtype),
                h,
            )
            / 5.0
        )
        p_city = (
            torch.einsum(
                "bnp,bnh->bph",
                state[:, CITIES].view(b, NUM_NODES, NUM_PLAYERS).to(h.dtype),
                h,
            )
            / 4.0
        )
        raw = extract_player_features(state, privileged=True).to(h.dtype)
        seat_oh = self.seat_onehot.to(h.dtype).expand(b, -1, -1)
        p = self.player_encoder(torch.cat([p_settle, p_city, raw, seat_oh], dim=-1))
        combined = torch.cat(
            [_pool(h, globals_), p[:, 0], p[:, 1:].mean(1), p[:, 1:].amax(1)], dim=-1
        )
        return self.value_head(combined)


class PlayerCentricCritic(nn.Module):
    """Board-free player-centric critic: reads only aligned privileged player
    features (4 x 33) + seat one-hot + game-global scalars, with a tiny 4-seat
    attention block. Cannot fingerprint the 54-node static tile layout."""

    def __init__(self, seat_dim: int = 64, heads: int = 4):
        super().__init__()
        self.seat_dim = seat_dim
        self.heads = heads
        self.head_dim = seat_dim // heads
        self.register_buffer(
            "seat_onehot",
            torch.eye(NUM_PLAYERS, dtype=torch.float32).unsqueeze(0),
            persistent=False,
        )
        self.seat_in = nn.Sequential(
            nn.Linear(PLAYER_PRIV_RAW_DIM + NUM_PLAYERS, seat_dim),
            nn.SiLU(),
            nn.Linear(seat_dim, seat_dim),
            nn.SiLU(),
        )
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
        self.out_norm = nn.LayerNorm(seat_dim)
        # Value head combines [P0, mean(P1..3), max(P1..3)] + raw player skip.
        in_dim = 3 * seat_dim + 3 * PLAYER_PRIV_RAW_DIM
        self.value_head = nn.Sequential(
            nn.Linear(in_dim, seat_dim),
            nn.SiLU(),
            nn.Linear(seat_dim, 1),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        b = state.shape[0]
        raw = extract_player_features(state, privileged=True)  # (B, 4, 33)
        seat_oh = self.seat_onehot.to(raw.dtype).expand(b, -1, -1)
        p = self.seat_in(torch.cat([raw, seat_oh], dim=-1))
        x = self.attn_norm(p)
        q, k, v = (
            self.qkv(x)
            .unflatten(-1, (3 * self.heads, self.head_dim))
            .transpose(1, 2)
            .chunk(3, dim=1)
        )
        attn = F.scaled_dot_product_attention(self.q_norm(q), self.k_norm(k), v)
        p = p + 0.1 * self.attn_out(attn.transpose(1, 2).reshape(b, NUM_PLAYERS, self.seat_dim))
        p = p + self.ffn(self.ffn_norm(p))
        p = self.out_norm(p)
        feats = torch.cat(
            [
                p[:, 0],
                p[:, 1:].mean(1),
                p[:, 1:].amax(1),
                raw[:, 0],
                raw[:, 1:].mean(1),
                raw[:, 1:].amax(1),
            ],
            dim=-1,
        )
        return self.value_head(feats)


PLAYER_BOARD_SUMMARY_DIM = 21
CRITIC_GLOBAL_DIM = 34


def build_board_topology(
    road_endpoints: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build static `(node_adj [54, 54], road_inc [72, 54])` float32 matrices."""
    ep = torch.as_tensor(road_endpoints, dtype=torch.long)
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
    *,
    include_f0_res: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract compact player-grounded board features `(B, 4, 21 [+5])` and
    dynamic game-global scalars `(B, 34)` without exposing the raw 54-node
    static layout.

    Per-seat board features (21):
      - owned ports (6): 5 x 2:1 resource ports + 3:1 generic port
      - robber-blocked pips per resource (5) + robber-blocked building weight (1)
      - dice number coverage fraction (1) + total raw pip sum (1)
      - best settlement-to-city upgrade pip value (1)
      - ready-to-settle open spots on own roads: count, best pips, port flag (3)
      - 1-road-away legal open spots (respecting opponent blocks): count, best pips, port flag (3)
    Optional (`include_f0_res=True`, +5):
      - max pips per resource available across ready-to-settle `f0` spots (5)
    """
    b = state.shape[0]
    dtype = state.dtype
    adj = node_adj.to(device=state.device, dtype=dtype)
    r_inc = road_inc.to(device=state.device, dtype=dtype)

    settle = state[:, SETTLEMENTS].view(b, NUM_NODES, NUM_PLAYERS)
    city = state[:, CITIES].view(b, NUM_NODES, NUM_PLAYERS)
    owned = settle + city
    prod_w = settle + 2.0 * city

    node_feat = state[:, NODE_FEATURES].view(b, NUM_NODES, 22)
    node_pips = node_feat[..., 0:5]
    node_dice = node_feat[..., 5:15]
    node_robber = node_feat[..., 15:16]
    node_ports = node_feat[..., 16:22]
    node_total_pips = node_pips.sum(dim=-1)  # (B, 54)
    node_has_port = node_ports.amax(dim=-1)  # (B, 54)

    owned_t = owned.transpose(1, 2)  # (B, 4, 54)
    prod_t = prod_w.transpose(1, 2)  # (B, 4, 54)
    settle_t = settle.transpose(1, 2)  # (B, 4, 54)

    owned_ports = (owned_t @ node_ports).clamp(max=1.0)  # (B, 4, 6)
    robber_hit_pips = prod_t @ (node_pips * node_robber)  # (B, 4, 5)
    robber_hit_weight = (prod_t @ node_robber) / 4.0  # (B, 4, 1)
    dice_cov = ((prod_t @ node_dice) > 0.0).to(dtype).mean(dim=-1, keepdim=True)  # (B, 4, 1)
    total_raw_pips = (prod_t @ node_pips).sum(dim=-1, keepdim=True)  # (B, 4, 1)
    best_city_upgrade = (settle_t * node_total_pips.unsqueeze(1)).amax(
        dim=-1, keepdim=True
    )  # (B, 4, 1)

    # Exact distance rule for legally open settlement intersections.
    occupied = owned.sum(dim=-1) > 0.5  # (B, 54)
    blocked = occupied | ((occupied.to(dtype) @ adj) > 0.5)
    open_node = (~blocked).to(dtype)  # (B, 54)
    open_board_frac = open_node.mean(dim=-1, keepdim=True)  # (B, 1)

    # Exact 0-road and 1-road open settlement frontiers per player.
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

    parts = [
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
    ]
    if include_f0_res:
        f0_best_res_pips = (f0.unsqueeze(-1) * node_pips.unsqueeze(1)).amax(dim=2)
        parts.append(f0_best_res_pips)
    player_board = torch.cat(parts, dim=-1)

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
    """Pre-norm residual 4-seat self-attention (QK-Norm, 0.1x attn residual) + SiLU FFN."""

    def __init__(self, seat_dim: int, heads: int):
        super().__init__()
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


def _extract_build_affordability(priv: torch.Tensor) -> torch.Tensor:
    """Exact per-seat binary build affordability `[road, settle, city, dev]`
    from privileged exact hands `priv[..., 22:27]` (counts / 10, clipped)."""
    cards = (priv[..., 22:27] * 10.0).round()
    brick, lumber, ore, grain, wool = cards.unbind(dim=-1)
    can_road = (brick >= 1.0) & (lumber >= 1.0)
    can_settle = can_road & (grain >= 1.0) & (wool >= 1.0)
    can_city = (ore >= 3.0) & (grain >= 2.0)
    can_dev = (ore >= 1.0) & (grain >= 1.0) & (wool >= 1.0)
    return torch.stack([can_road, can_settle, can_city, can_dev], dim=-1).to(priv.dtype)


class PlayerCentricPlusCritic(nn.Module):
    """Player-centric critic enriched with player-grounded board summaries
    (owned ports, robber-blocked pips, dice coverage, city-upgrade potential,
    and 0/1-road expansion frontiers) plus dynamic game globals.

    Supports both scalar MSE and 51-bin HL-Gauss heads, stacked 4-seat
    attention blocks (`num_layers`), optional richer tactical features
    (`rich_features`), and an optional shared per-seat `winner_head`.
    """

    def __init__(
        self,
        road_endpoints: torch.Tensor,
        seat_dim: int = 64,
        heads: int = 4,
        *,
        num_layers: int = 1,
        include_board: bool = True,
        rich_features: bool = False,
        pool_mode: str = "mean_max",
        value_dim: int | None = None,
        distributional: bool = False,
        num_bins: int = HL_GAUSS_NUM_BINS,
        v_min: float = HL_GAUSS_V_MIN,
        v_max: float = HL_GAUSS_V_MAX,
    ):
        super().__init__()
        if pool_mode not in ("mean_max", "turn_order", "vp_sorted", "threat_attn"):
            raise ValueError(f"unknown pool_mode {pool_mode!r}")
        self.seat_dim = seat_dim
        self.heads = heads
        self.include_board = include_board
        self.rich_features = rich_features
        self.pool_mode = pool_mode
        self.distributional = distributional

        node_adj, road_inc = build_board_topology(road_endpoints)
        self.register_buffer("node_adj", node_adj, persistent=False)
        self.register_buffer("road_inc", road_inc, persistent=False)
        self.register_buffer(
            "seat_onehot",
            torch.eye(NUM_PLAYERS, dtype=torch.float32).unsqueeze(0),
            persistent=False,
        )
        self.register_buffer(
            "turn_tiebreak",
            torch.tensor([[2e-4, 1e-4, 0.0]], dtype=torch.float32),
            persistent=False,
        )

        raw_seat_dim = PLAYER_PRIV_RAW_DIM
        if include_board:
            raw_seat_dim += PLAYER_BOARD_SUMMARY_DIM + (5 if rich_features else 0)
        if rich_features:
            raw_seat_dim += 4  # exact build affordability per seat
        global_dim_in = CRITIC_GLOBAL_DIM if include_board else 0

        self.seat_in = nn.Sequential(
            nn.Linear(raw_seat_dim + NUM_PLAYERS, seat_dim),
            nn.SiLU(),
            nn.Linear(seat_dim, seat_dim),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList(
            [SeatAttentionBlock(seat_dim, heads) for _ in range(num_layers)]
        )
        self.out_norm = nn.LayerNorm(seat_dim)
        self.winner_head = nn.Linear(seat_dim, 1, bias=False)
        self.threat_gate = (
            nn.Linear(seat_dim, 1) if pool_mode == "threat_attn" else None
        )

        seat_slots = 4 if pool_mode in ("turn_order", "vp_sorted") else 3
        v_hidden = seat_dim if value_dim is None else value_dim
        in_dim = seat_slots * seat_dim + seat_slots * raw_seat_dim + global_dim_in
        out_dim = num_bins if distributional else 1
        self.value_head = nn.Sequential(
            nn.Linear(in_dim, v_hidden),
            nn.SiLU(),
            nn.Linear(v_hidden, out_dim),
        )

        if distributional:
            edges = torch.linspace(v_min, v_max, num_bins + 1)
            centers = 0.5 * (edges[:-1] + edges[1:])
            self.register_buffer("bin_edges", edges, persistent=False)
            self.register_buffer("bin_centers", centers, persistent=False)
            self.sigma = HL_GAUSS_SIGMA_RATIO * float((v_max - v_min) / num_bins)

    def _encode(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b = state.shape[0]
        priv = extract_player_features(state, privileged=True)  # (B, 4, 33)
        raw_parts = [priv]
        globals_: torch.Tensor | None = None
        if self.include_board:
            board_p, globals_ = extract_player_board_summary(
                state,
                self.node_adj,
                self.road_inc,
                include_f0_res=self.rich_features,
            )
            raw_parts.append(board_p)
        if self.rich_features:
            raw_parts.append(_extract_build_affordability(priv))
        raw = torch.cat(raw_parts, dim=-1)

        seat_oh = self.seat_onehot.to(raw.dtype).expand(b, -1, -1)
        p = self.seat_in(torch.cat([raw, seat_oh], dim=-1))
        for block in self.blocks:
            p = block(p)
        p = self.out_norm(p)

        if self.pool_mode == "turn_order":
            feat_parts = [p.reshape(b, -1), raw.reshape(b, -1)]
        elif self.pool_mode == "vp_sorted":
            # Sort opponents 1..3 by true privileged VP descending, ties by turn order.
            opp_vp = priv[:, 1:, -1].float() + self.turn_tiebreak.to(state.device)
            order = opp_vp.argsort(dim=1, descending=True)  # (B, 3)
            p_opp = p[:, 1:].gather(1, order.unsqueeze(-1).expand(-1, -1, p.shape[-1]))
            r_opp = raw[:, 1:].gather(
                1, order.unsqueeze(-1).expand(-1, -1, raw.shape[-1])
            )
            feat_parts = [
                p[:, 0],
                p_opp.reshape(b, -1),
                raw[:, 0],
                r_opp.reshape(b, -1),
            ]
        elif self.pool_mode == "threat_attn":
            assert self.threat_gate is not None
            w = self.threat_gate(p[:, 1:]).softmax(dim=1)  # (B, 3, 1)
            feat_parts = [
                p[:, 0],
                p[:, 1:].mean(1),
                (w * p[:, 1:]).sum(1),
                raw[:, 0],
                raw[:, 1:].mean(1),
                (w * raw[:, 1:]).sum(1),
            ]
        else:
            feat_parts = [
                p[:, 0],
                p[:, 1:].mean(1),
                p[:, 1:].amax(1),
                raw[:, 0],
                raw[:, 1:].mean(1),
                raw[:, 1:].amax(1),
            ]
        if globals_ is not None:
            feat_parts.append(globals_)
        return p, torch.cat(feat_parts, dim=-1)

    def logits(self, state: torch.Tensor) -> torch.Tensor:
        _, feats = self._encode(state)
        return self.value_head(feats)

    def logits_with_winner(
        self, state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        p, feats = self._encode(state)
        return self.value_head(feats), self.winner_head(p).squeeze(-1)

    def forward_with_winner(
        self, state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        out, w_logits = self.logits_with_winner(state)
        if self.distributional:
            probs = out.softmax(dim=-1)
            out = (probs * self.bin_centers).sum(dim=-1, keepdim=True)
        return out, w_logits

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        out = self.logits(state)
        if self.distributional:
            probs = out.softmax(dim=-1)
            return (probs * self.bin_centers).sum(dim=-1, keepdim=True)
        return out


class HLGaussGraphCritic(nn.Module):
    """GraphCritic with a 51-bin HL-Gauss distributional value head."""

    def __init__(
        self,
        road_endpoints: torch.Tensor,
        hidden_size: int = 128,
        num_bins: int = HL_GAUSS_NUM_BINS,
        v_min: float = HL_GAUSS_V_MIN,
        v_max: float = HL_GAUSS_V_MAX,
    ):
        super().__init__()
        self.encoder = GraphEncoder(
            road_endpoints, state_len=CRITIC_INPUT_LEN, hidden_size=hidden_size
        )
        self.value_head = nn.Sequential(
            nn.Linear(pooled_dim(CRITIC_INPUT_LEN, hidden_size), hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, num_bins),
        )
        edges = torch.linspace(v_min, v_max, num_bins + 1)
        centers = 0.5 * (edges[:-1] + edges[1:])
        self.register_buffer("bin_edges", edges, persistent=False)
        self.register_buffer("bin_centers", centers, persistent=False)
        self.sigma = HL_GAUSS_SIGMA_RATIO * float((v_max - v_min) / num_bins)

    def logits(self, state: torch.Tensor) -> torch.Tensor:
        h, _, globals_ = self.encoder(state)
        return self.value_head(_pool(h, globals_))

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        probs = self.logits(state).softmax(dim=-1)
        return (probs * self.bin_centers).sum(dim=-1, keepdim=True)


class SmallSiLUGraphCritic(nn.Module):
    """Narrower GraphCritic(64) with SiLU value head (less board capacity)."""

    def __init__(self, road_endpoints: torch.Tensor, hidden_size: int = 64):
        super().__init__()
        self.encoder = GraphEncoder(
            road_endpoints, state_len=CRITIC_INPUT_LEN, hidden_size=hidden_size
        )
        self.value_head = nn.Sequential(
            nn.Linear(pooled_dim(CRITIC_INPUT_LEN, hidden_size), hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        h, _, globals_ = self.encoder(state)
        return self.value_head(_pool(h, globals_))


@dataclass(frozen=True)
class CandidateSpec:
    name: str
    description: str
    build: Callable[[torch.Tensor], nn.Module] | None
    lr: float = 1e-4
    weight_decay: float = 0.0
    mini_batch_size: int = 1024
    winner_loss_coef: float = 0.0
    winner_label_smoothing: float = WINNER_LABEL_SMOOTHING
    replay_chunks: int = 1  # >1 keeps a sliding FIFO window of past chunks
    sample_fraction: float = 1.0  # <1 subsamples positions per rollout chunk
    distributional: bool = False


def build_registry() -> dict[str, CandidateSpec]:
    specs = [
        CandidateSpec(
            name="linear_players",
            description="Closed-form ridge on 99 privileged player features (no board graph)",
            build=None,
        ),
        CandidateSpec(
            name="graph",
            description="GraphCritic(128), lr=1e-4, mb=1024 (current PPO baseline)",
            build=lambda ep: GraphCritic(ep, state_len=CRITIC_INPUT_LEN, hidden_size=128),
            lr=1e-4,
            weight_decay=0.0,
            mini_batch_size=1024,
        ),
        CandidateSpec(
            name="graph_lowlr",
            description="GraphCritic(128), lr=3e-5, mb=1024 (gentler steps per rollout)",
            build=lambda ep: GraphCritic(ep, state_len=CRITIC_INPUT_LEN, hidden_size=128),
            lr=3e-5,
            weight_decay=0.0,
            mini_batch_size=1024,
        ),
        CandidateSpec(
            name="graph_mb4096",
            description="GraphCritic(128), lr=1e-4, mb=4096 (4x fewer steps per rollout)",
            build=lambda ep: GraphCritic(ep, state_len=CRITIC_INPUT_LEN, hidden_size=128),
            lr=1e-4,
            weight_decay=0.0,
            mini_batch_size=4096,
        ),
        CandidateSpec(
            name="graph_replay4",
            description="GraphCritic(128), lr=1e-4, 4-chunk replay window (same step budget)",
            build=lambda ep: GraphCritic(ep, state_len=CRITIC_INPUT_LEN, hidden_size=128),
            lr=1e-4,
            weight_decay=0.0,
            mini_batch_size=1024,
            replay_chunks=4,
        ),
        CandidateSpec(
            name="multi_graph_v1",
            description="MultiGraphCritic v1 (20261229): ReLU player_encoder + ReLU value_head",
            build=lambda ep: MultiGraphCriticV1(ep, hidden_size=128),
            lr=1e-4,
            weight_decay=0.01,
            mini_batch_size=1024,
        ),
        CandidateSpec(
            name="multi_graph_v2",
            description="MultiGraphCritic v2: SiLU + seat attn + winner_loss=0.02 (ls=0.15)",
            build=lambda ep: MultiGraphCritic(ep, hidden_size=128, privileged=True),
            lr=1e-4,
            weight_decay=0.01,
            mini_batch_size=1024,
            winner_loss_coef=0.02,
        ),
        CandidateSpec(
            name="player_mlp",
            description="Board-free PlayerCentricCritic (seat attn + skip, ~59K params), lr=1e-4",
            build=lambda ep: PlayerCentricCritic(seat_dim=64, heads=4),
            lr=1e-4,
            weight_decay=0.01,
            mini_batch_size=1024,
        ),
        CandidateSpec(
            name="player_mlp_plus",
            description="PlayerCentricPlusCritic(64): +ports/robber/frontiers/globals (~76K params), lr=1e-4",
            build=lambda ep: PlayerCentricPlusCritic(ep, seat_dim=64, heads=4),
            lr=1e-4,
            weight_decay=0.01,
            mini_batch_size=1024,
        ),
        CandidateSpec(
            name="player_mlp_plus_w128",
            description="PlayerCentricPlusCritic(128): wider seat attn + board summaries, lr=1e-4",
            build=lambda ep: PlayerCentricPlusCritic(ep, seat_dim=128, heads=4),
            lr=1e-4,
            weight_decay=0.01,
            mini_batch_size=1024,
        ),
        CandidateSpec(
            name="player_mlp_hl_gauss",
            description="PlayerCentricPlusCritic(64) + 51-bin HL-Gauss, lr=1e-4",
            build=lambda ep: PlayerCentricPlusCritic(
                ep, seat_dim=64, heads=4, distributional=True
            ),
            lr=1e-4,
            weight_decay=0.01,
            mini_batch_size=1024,
            distributional=True,
        ),
        CandidateSpec(
            name="player_mlp_hl_turn",
            description="PlayerCentricPlusCritic(64) + HL-Gauss, intact turn-ordered [P0..P3]",
            build=lambda ep: PlayerCentricPlusCritic(
                ep, seat_dim=64, heads=4, pool_mode="turn_order", distributional=True
            ),
            lr=1e-4,
            weight_decay=0.01,
            mini_batch_size=1024,
            distributional=True,
        ),
        CandidateSpec(
            name="player_mlp_hl_vpsort",
            description="PlayerCentricPlusCritic(64) + HL-Gauss, intact VP-sorted [Me,Ldr,2nd,3rd]",
            build=lambda ep: PlayerCentricPlusCritic(
                ep, seat_dim=64, heads=4, pool_mode="vp_sorted", distributional=True
            ),
            lr=1e-4,
            weight_decay=0.01,
            mini_batch_size=1024,
            distributional=True,
        ),
        CandidateSpec(
            name="player_mlp_hl_threat",
            description="PlayerCentricPlusCritic(64) + HL-Gauss, per-seat threat attention pool",
            build=lambda ep: PlayerCentricPlusCritic(
                ep, seat_dim=64, heads=4, pool_mode="threat_attn", distributional=True
            ),
            lr=1e-4,
            weight_decay=0.01,
            mini_batch_size=1024,
            distributional=True,
        ),
        CandidateSpec(
            name="player_mlp_base_hl",
            description="Board-free PlayerCentricCritic(64) + 51-bin HL-Gauss, lr=1e-4",
            build=lambda ep: PlayerCentricPlusCritic(
                ep, seat_dim=64, heads=4, include_board=False, distributional=True
            ),
            lr=1e-4,
            weight_decay=0.01,
            mini_batch_size=1024,
            distributional=True,
        ),
        CandidateSpec(
            name="player_mlp_hl_w128",
            description="PlayerCentricPlusCritic(128) + 51-bin HL-Gauss, lr=1e-4",
            build=lambda ep: PlayerCentricPlusCritic(
                ep, seat_dim=128, heads=4, distributional=True
            ),
            lr=1e-4,
            weight_decay=0.01,
            mini_batch_size=1024,
            distributional=True,
        ),
        CandidateSpec(
            name="player_mlp_hl_l2",
            description="PlayerCentricPlusCritic(64, 2 attn layers) + 51-bin HL-Gauss, lr=1e-4",
            build=lambda ep: PlayerCentricPlusCritic(
                ep, seat_dim=64, heads=4, num_layers=2, distributional=True
            ),
            lr=1e-4,
            weight_decay=0.01,
            mini_batch_size=1024,
            distributional=True,
        ),
        CandidateSpec(
            name="player_mlp_hl_sub25",
            description="PlayerCentricPlusCritic(64) + 51-bin HL-Gauss, 25% step subsample",
            build=lambda ep: PlayerCentricPlusCritic(
                ep, seat_dim=64, heads=4, distributional=True
            ),
            lr=1e-4,
            weight_decay=0.01,
            mini_batch_size=1024,
            sample_fraction=0.25,
            distributional=True,
        ),
        CandidateSpec(
            name="player_mlp_hl_w128_sub25",
            description="PlayerCentricPlusCritic(128) + 51-bin HL-Gauss, 25% step subsample",
            build=lambda ep: PlayerCentricPlusCritic(
                ep, seat_dim=128, heads=4, distributional=True
            ),
            lr=1e-4,
            weight_decay=0.01,
            mini_batch_size=1024,
            sample_fraction=0.25,
            distributional=True,
        ),
        CandidateSpec(
            name="player_mlp_hl_lowlr",
            description="PlayerCentricPlusCritic(64) + 51-bin HL-Gauss, lr=5e-5",
            build=lambda ep: PlayerCentricPlusCritic(
                ep, seat_dim=64, heads=4, distributional=True
            ),
            lr=5e-5,
            weight_decay=0.01,
            mini_batch_size=1024,
            distributional=True,
        ),
        CandidateSpec(
            name="player_mlp_hl_rich",
            description="PlayerCentricPlusCritic(64, 2L, v128, +f0_res+afford) + HL-Gauss",
            build=lambda ep: PlayerCentricPlusCritic(
                ep,
                seat_dim=64,
                heads=4,
                num_layers=2,
                rich_features=True,
                value_dim=128,
                distributional=True,
            ),
            lr=1e-4,
            weight_decay=0.01,
            mini_batch_size=1024,
            distributional=True,
        ),
        CandidateSpec(
            name="player_mlp_winner",
            description="PlayerCentricPlusCritic(64) + 4-seat winner aux (coef=0.05, ls=0.1)",
            build=lambda ep: PlayerCentricPlusCritic(ep, seat_dim=64, heads=4),
            lr=1e-4,
            weight_decay=0.01,
            mini_batch_size=1024,
            winner_loss_coef=0.05,
            winner_label_smoothing=0.10,
        ),
        CandidateSpec(
            name="player_mlp_hl_winner",
            description="PlayerCentricPlusCritic(64) + 51-bin HL-Gauss + winner aux (0.05)",
            build=lambda ep: PlayerCentricPlusCritic(
                ep, seat_dim=64, heads=4, distributional=True
            ),
            lr=1e-4,
            weight_decay=0.01,
            mini_batch_size=1024,
            winner_loss_coef=0.05,
            winner_label_smoothing=0.10,
            distributional=True,
        ),
        CandidateSpec(
            name="graph_silu_small",
            description="SmallSiLUGraphCritic(64), lr=3e-5, wd=0.01 (~92K params)",
            build=lambda ep: SmallSiLUGraphCritic(ep, hidden_size=64),
            lr=3e-5,
            weight_decay=0.01,
            mini_batch_size=1024,
        ),
        CandidateSpec(
            name="graph_hl_gauss",
            description="HLGaussGraphCritic(128, 51 bins), lr=3e-5, mb=1024",
            build=lambda ep: HLGaussGraphCritic(ep, hidden_size=128),
            lr=3e-5,
            weight_decay=0.0,
            mini_batch_size=1024,
            distributional=True,
        ),
        CandidateSpec(
            name="graph_sub15",
            description="GraphCritic(128), lr=1e-4, mb=1024, 15% step subsample per chunk",
            build=lambda ep: GraphCritic(ep, state_len=CRITIC_INPUT_LEN, hidden_size=128),
            lr=1e-4,
            weight_decay=0.0,
            mini_batch_size=1024,
            sample_fraction=0.15,
        ),
        CandidateSpec(
            name="graph_hl_gauss_sub15",
            description="HLGaussGraphCritic(128, 51 bins), lr=1e-4, mb=1024, 15% step subsample",
            build=lambda ep: HLGaussGraphCritic(ep, hidden_size=128),
            lr=1e-4,
            weight_decay=0.0,
            mini_batch_size=1024,
            sample_fraction=0.15,
            distributional=True,
        ),
        CandidateSpec(
            name="multi_graph_v2_sub15",
            description="MultiGraphCritic v2, lr=1e-4, winner_loss=0.02, 15% step subsample",
            build=lambda ep: MultiGraphCritic(ep, hidden_size=128, privileged=True),
            lr=1e-4,
            weight_decay=0.01,
            mini_batch_size=1024,
            winner_loss_coef=0.02,
            sample_fraction=0.15,
        ),
    ]
    return {s.name: s for s in specs}


DEFAULT_CANDIDATES = (
    "linear_players",
    "graph",
    "graph_lowlr",
    "graph_mb4096",
    "graph_sub15",
    "multi_graph_v2",
    "player_mlp",
    "player_mlp_plus",
    "player_mlp_hl_gauss",
    "player_mlp_winner",
    "graph_hl_gauss",
)


# ---------------------------------------------------------------------------
# Evaluation, Feature-Swap Ablations, and Training Loop
# ---------------------------------------------------------------------------


@dataclass
class BenchResult:
    name: str
    params: int
    ev_all: float
    r_all: float
    ev_t1: float
    ev_t2: float
    ev_t3: float
    val_mse: float
    train_mse: float
    mem_ratio: float
    tile_swap: float
    vp_swap: float
    tile_vp_ratio: float
    grad_norm: float
    seconds: float
    ev_curve: list[float]


def _ev_r_mse(y: np.ndarray, yhat: np.ndarray) -> tuple[float, float, float]:
    mse = float(np.mean((y - yhat) ** 2))
    var = float(np.var(y))
    ev = 1.0 - float(np.var(y - yhat)) / (var + 1e-8)
    r = float(np.corrcoef(y, yhat)[0, 1]) if np.std(yhat) > 1e-8 and np.std(y) > 1e-8 else 0.0
    return ev, r, mse


@torch.no_grad()
def _predict(
    model: nn.Module, states_fp16: np.ndarray, device: torch.device, batch_size: int = 2048
) -> np.ndarray:
    was_training = model.training
    model.eval()
    preds = []
    for start in range(0, len(states_fp16), batch_size):
        x = torch.from_numpy(states_fp16[start : start + batch_size]).to(
            device=device, dtype=torch.float32
        )
        preds.append(model(x).squeeze(-1).cpu().numpy())
    model.train(was_training)
    return np.concatenate(preds, axis=0)


@torch.no_grad()
def _feature_swap_ratio(
    model: nn.Module, mid_states_fp16: np.ndarray, device: torch.device
) -> tuple[float, float]:
    """Return `(tile_diff_std, vp_diff_std)` on mid-game held-out states."""
    was_training = model.training
    model.eval()
    x = torch.from_numpy(mid_states_fp16).to(device=device, dtype=torch.float32)
    perm = torch.roll(x, shifts=1, dims=0)
    v0 = model(x).squeeze(-1)

    x_tile = x.clone()
    x_tile[:, NODE_FEATURES] = perm[:, NODE_FEATURES]
    tile_std = (model(x_tile).squeeze(-1) - v0).std().item()

    x_vp = x.clone()
    x_vp[:, VPS] = perm[:, VPS]
    vp_std = (model(x_vp).squeeze(-1) - v0).std().item()

    model.train(was_training)
    return tile_std, vp_std


def _eval_linear_players(
    dataset: CriticDataset,
    train_end: int,
    val_start: int,
    returns: np.ndarray,
    mid_states: np.ndarray,
) -> BenchResult:
    t0 = time.perf_counter()

    def featurize(states_fp16: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(states_fp16).float()
        pf = extract_player_features(x, privileged=True).numpy()
        bias = np.ones((len(pf), 1), dtype=np.float32)
        return np.concatenate(
            [pf[:, 0], pf[:, 1:].mean(axis=1), pf[:, 1:].max(axis=1), bias], axis=1
        )

    # Accumulate the normal equations in batches. The full feature matrix
    # and its float64 copy can otherwise consume several GB each.
    dim = 3 * PLAYER_PRIV_RAW_DIM + 1
    gram = np.zeros((dim, dim), dtype=np.float64)
    rhs = np.zeros(dim, dtype=np.float64)
    y_sq = 0.0
    batch = 8192
    for start in range(0, train_end, batch):
        sl = slice(start, min(start + batch, train_end))
        x = featurize(dataset.states[sl]).astype(np.float64)
        y = returns[sl].astype(np.float64)
        gram += x.T @ x
        rhs += x.T @ y
        y_sq += y @ y

    reg = np.eye(dim, dtype=np.float64)
    reg[-1, -1] = 0.0
    w = np.linalg.solve(gram + reg, rhs)
    # Expand ||y - Xw||² to reuse the same statistics without a second scan.
    train_mse = max(0.0, float(y_sq - 2 * w @ rhs + w @ gram @ w) / train_end)
    w = w.astype(np.float32)

    y_val = returns[val_start:]
    p_val = dataset.progress[val_start:]
    yhat_val = np.empty(len(y_val), dtype=np.float32)
    for start in range(0, len(y_val), batch):
        x_val = featurize(dataset.states[val_start + start : val_start + start + batch])
        yhat_val[start : start + batch] = x_val @ w
    ev_all, r_all, val_mse = _ev_r_mse(y_val, yhat_val)
    ev_t1, _, _ = _ev_r_mse(y_val[p_val < 1 / 3], yhat_val[p_val < 1 / 3])
    ev_t2, _, _ = _ev_r_mse(
        y_val[(p_val >= 1 / 3) & (p_val < 2 / 3)], yhat_val[(p_val >= 1 / 3) & (p_val < 2 / 3)]
    )
    ev_t3, _, _ = _ev_r_mse(y_val[p_val >= 2 / 3], yhat_val[p_val >= 2 / 3])

    # Swap check (linear_players ignores NODE_FEATURES -> tile_swap == 0).
    x_mid = mid_states.astype(np.float32)
    perm = np.roll(x_mid, shift=1, axis=0)
    v0 = featurize(x_mid) @ w
    x_vp = x_mid.copy()
    x_vp[:, VPS] = perm[:, VPS]
    vp_swap = float(np.std((featurize(x_vp) @ w) - v0))

    return BenchResult(
        name="linear_players",
        params=dim,
        ev_all=ev_all,
        r_all=r_all,
        ev_t1=ev_t1,
        ev_t2=ev_t2,
        ev_t3=ev_t3,
        val_mse=val_mse,
        train_mse=train_mse,
        mem_ratio=train_mse / max(val_mse, 1e-8),
        tile_swap=0.0,
        vp_swap=vp_swap,
        tile_vp_ratio=0.0,
        grad_norm=0.0,
        seconds=time.perf_counter() - t0,
        ev_curve=[ev_all],
    )


def benchmark_candidate(
    spec: CandidateSpec,
    dataset: CriticDataset,
    *,
    val_games: int,
    chunk_games: int,
    epochs: int,
    vp_reward_scale: float,
    seed: int,
    device: torch.device,
    road_endpoints: torch.Tensor,
    mid_states: np.ndarray,
) -> BenchResult:
    """Train one candidate across sequential game chunks and evaluate on the
    held-out `val_games`."""
    train_games = dataset.num_games - val_games
    train_end = int(dataset.game_offsets[train_games])
    val_start = train_end
    returns = dataset.returns(vp_reward_scale)

    if spec.build is None:
        return _eval_linear_players(dataset, train_end, val_start, returns, mid_states)

    t0 = time.perf_counter()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    model = spec.build(road_endpoints).to(device)
    params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.Adam(model.parameters(), lr=spec.lr)
    decayed = [p for p in model.parameters() if p.ndim >= 2]

    # Build sequential rollout chunk boundaries over the training games.
    chunks: list[tuple[int, int]] = []
    for g_lo in range(0, train_games, chunk_games):
        g_hi = min(g_lo + chunk_games, train_games)
        chunks.append((int(dataset.game_offsets[g_lo]), int(dataset.game_offsets[g_hi])))

    val_states = dataset.states[val_start:]
    val_returns = returns[val_start:]
    val_prog = dataset.progress[val_start:]

    ev_curve: list[float] = []
    last_train_mse = float("nan")
    grad_norms: list[float] = []
    window: list[tuple[int, int]] = []

    for _ in range(epochs):
        for lo, hi in chunks:
            window.append((lo, hi))
            if len(window) > spec.replay_chunks:
                window.pop(0)

            # Match single-pass step budget (or subsample when sample_fraction < 1).
            chunk_n = hi - lo
            step_n = max(1, int(round(chunk_n * spec.sample_fraction)))
            if len(window) == 1:
                if step_n < chunk_n:
                    indices = rng.choice(chunk_n, size=step_n, replace=False) + lo
                else:
                    indices = rng.permutation(chunk_n) + lo
            else:
                pool_idx = np.concatenate([np.arange(a, b) for a, b in window])
                indices = rng.choice(pool_idx, size=min(step_n, len(pool_idx)), replace=False)

            model.train()
            for start in range(0, len(indices), spec.mini_batch_size):
                mb_idx = indices[start : start + spec.mini_batch_size]
                x = torch.from_numpy(dataset.states[mb_idx]).to(
                    device=device, dtype=torch.float32
                )
                y = torch.from_numpy(returns[mb_idx]).to(device=device)

                optimizer.zero_grad()
                if spec.distributional:
                    if spec.winner_loss_coef > 0 and hasattr(model, "logits_with_winner"):
                        bin_logits, w_logits = model.logits_with_winner(x)
                    else:
                        bin_logits, w_logits = model.logits(x), None
                    targets = hl_gauss_targets(y, model.bin_edges, model.sigma)
                    loss = -(targets * F.log_softmax(bin_logits, dim=-1)).sum(-1).mean()
                    if w_logits is not None:
                        w_targets = torch.from_numpy(dataset.winners[mb_idx]).to(
                            device=device, dtype=torch.long
                        )
                        if (w_targets != IGNORE_WINNER).any():
                            w_loss = F.cross_entropy(
                                w_logits,
                                w_targets,
                                ignore_index=IGNORE_WINNER,
                                label_smoothing=spec.winner_label_smoothing,
                            )
                            loss = loss + spec.winner_loss_coef * w_loss
                elif spec.winner_loss_coef > 0 and hasattr(model, "forward_with_winner"):
                    pred, w_logits = model.forward_with_winner(x)
                    pred = pred.squeeze(-1)
                    mse = ((pred - y) ** 2).mean()
                    w_targets = torch.from_numpy(dataset.winners[mb_idx]).to(
                        device=device, dtype=torch.long
                    )
                    valid = w_targets != IGNORE_WINNER
                    if valid.any():
                        w_loss = F.cross_entropy(
                            w_logits,
                            w_targets,
                            ignore_index=IGNORE_WINNER,
                            label_smoothing=spec.winner_label_smoothing,
                        )
                        loss = 0.5 * mse + spec.winner_loss_coef * w_loss
                    else:
                        loss = 0.5 * mse
                else:
                    pred = model(x).squeeze(-1)
                    mse = ((pred - y) ** 2).mean()
                    loss = 0.5 * mse

                loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), MAX_GRAD_NORM
                ).item()
                grad_norms.append(gn)
                optimizer.step()
                if spec.weight_decay > 0 and decayed:
                    with torch.no_grad():
                        torch._foreach_mul_(decayed, 1.0 - spec.lr * spec.weight_decay)

            v_val = _predict(model, val_states, device)
            ev_now, _, _ = _ev_r_mse(val_returns, v_val)
            ev_curve.append(ev_now)

    # Evaluate final weights on the last training chunk (true post-update
    # memorization gap, apples-to-apples with held-out val_mse).
    last_lo, last_hi = chunks[-1]
    if last_hi - last_lo > 50_000:
        tr_idx = rng.choice(np.arange(last_lo, last_hi), size=50_000, replace=False)
        v_tr = _predict(model, dataset.states[tr_idx], device)
        last_train_mse = float(np.mean((returns[tr_idx] - v_tr) ** 2))
    else:
        v_tr = _predict(model, dataset.states[last_lo:last_hi], device)
        last_train_mse = float(np.mean((returns[last_lo:last_hi] - v_tr) ** 2))

    v_val = _predict(model, val_states, device)
    ev_all, r_all, val_mse = _ev_r_mse(val_returns, v_val)
    ev_t1, _, _ = _ev_r_mse(val_returns[val_prog < 1 / 3], v_val[val_prog < 1 / 3])
    ev_t2, _, _ = _ev_r_mse(
        val_returns[(val_prog >= 1 / 3) & (val_prog < 2 / 3)],
        v_val[(val_prog >= 1 / 3) & (val_prog < 2 / 3)],
    )
    ev_t3, _, _ = _ev_r_mse(val_returns[val_prog >= 2 / 3], v_val[val_prog >= 2 / 3])
    tile_swap, vp_swap = _feature_swap_ratio(model, mid_states, device)

    return BenchResult(
        name=spec.name,
        params=params,
        ev_all=ev_all,
        r_all=r_all,
        ev_t1=ev_t1,
        ev_t2=ev_t2,
        ev_t3=ev_t3,
        val_mse=val_mse,
        train_mse=last_train_mse,
        mem_ratio=last_train_mse / max(val_mse, 1e-8),
        tile_swap=tile_swap,
        vp_swap=vp_swap,
        tile_vp_ratio=tile_swap / max(vp_swap, 1e-6),
        grad_norm=float(np.mean(grad_norms)) if grad_norms else 0.0,
        seconds=time.perf_counter() - t0,
        ev_curve=ev_curve,
    )


def select_midgame_states(
    dataset: CriticDataset, val_game_start: int, count: int = 256, seed: int = 0
) -> np.ndarray:
    """Pick up to `count` mid-game states from distinct held-out games so that
    `torch.roll` in `_feature_swap_ratio` always swaps tiles between different
    boards."""
    rng = np.random.default_rng(seed)
    val_games = dataset.num_games - val_game_start
    if val_games < 2:
        val_start = int(dataset.game_offsets[val_game_start])
        val_prog = dataset.progress[val_start:]
        mid = np.flatnonzero((val_prog >= 0.35) & (val_prog <= 0.70))
        if len(mid) < 2:
            mid = np.arange(len(val_prog))
        chosen = rng.choice(mid, size=min(count, len(mid)), replace=False)
        return dataset.states[val_start + chosen]

    game_ids = rng.choice(
        np.arange(val_game_start, dataset.num_games),
        size=min(count, val_games),
        replace=False,
    )
    picked = []
    for g in game_ids:
        lo = int(dataset.game_offsets[g])
        hi = int(dataset.game_offsets[g + 1])
        prog = dataset.progress[lo:hi]
        mid = np.flatnonzero((prog >= 0.35) & (prog <= 0.70))
        idx = int(rng.choice(mid)) if len(mid) > 0 else (hi - lo) // 2
        picked.append(lo + idx)
    return dataset.states[np.asarray(picked, dtype=np.int64)]


def print_table(results: list[BenchResult]) -> None:
    hdr = (
        f"{'candidate':25s} | {'params':>8s} | {'val_ev':>7s} | {'val_r':>6s} | "
        f"{'1st':>6s} {'2nd':>6s} {'3rd':>6s} | {'tr/vaMSE':>8s} | "
        f"{'tile/VP':>7s} | {'gnorm':>5s} | {'time':>6s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in sorted(results, key=lambda x: x.ev_all, reverse=True):
        ratio_s = f"{r.tile_vp_ratio:6.2f}x" if r.vp_swap > 1e-6 else "   n/a "
        print(
            f"{r.name:25s} | {r.params:8,d} | {r.ev_all:+7.4f} | {r.r_all:6.4f} | "
            f"{r.ev_t1:+6.3f} {r.ev_t2:+6.3f} {r.ev_t3:+6.3f} | "
            f"{r.mem_ratio:8.3f} | {ratio_s:>7s} | {r.grad_norm:5.2f} | {r.seconds:5.1f}s"
        )
    print("\nHeld-out ev_mc after each rollout chunk:")
    for r in sorted(results, key=lambda x: x.ev_all, reverse=True):
        curve = " ".join(f"{v:+.3f}" for v in r.ev_curve)
        print(f"  {r.name:25s}: {curve}")


def main() -> None:
    registry = build_registry()
    parser = argparse.ArgumentParser(
        prog="python -m bench.critic",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "actor",
        nargs="?",
        help="actor run name, directory, or .pt checkpoint used to generate games "
        "(omit when using --load-cache)",
    )
    parser.add_argument(
        "--games",
        type=int,
        default=1000,
        help="total completed games to collect (train + val, default: 1000)",
    )
    parser.add_argument(
        "--val-games",
        type=int,
        help="completed games held out for evaluation (default: 20%% of --games, capped at 1000)",
    )
    parser.add_argument(
        "--chunk-games",
        type=int,
        default=500,
        help="games per sequential training chunk (mimics PPO rollouts, default: 500)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=1,
        help="passes over all training chunks (default: 1)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help="parallel games during collection (default: 128)",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=1,
        help="keep every Nth step per game to save disk space and RAM (default: 1)",
    )
    parser.add_argument(
        "--vp-reward-scale",
        type=float,
        default=0.0,
        help="scale on intermediate +0.1/VP rewards (0.0 = pure win/loss, default: 0.0)",
    )
    parser.add_argument(
        "--greedy",
        action="store_true",
        help="play argmax instead of sampling from the actor policy during collection",
    )
    parser.add_argument(
        "--compile-actor",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="compile the actor for CUDA graph replay during collection "
        "(default on CUDA, use --no-compile-actor to skip startup cost)",
    )
    parser.add_argument(
        "--candidates",
        default=",".join(DEFAULT_CANDIDATES),
        help="comma-separated candidate names, or 'all' (use --list-candidates to inspect)",
    )
    parser.add_argument(
        "--list-candidates",
        action="store_true",
        help="print available critic candidates and exit",
    )
    parser.add_argument(
        "--cache",
        type=Path,
        metavar="FILE.npz",
        help="stream collected games to a compressed FILE.npz for reuse",
    )
    parser.add_argument(
        "--load-cache",
        type=Path,
        metavar="FILE.npz",
        help="load previously saved games from FILE.npz instead of simulating",
    )
    parser.add_argument(
        "--device",
        default=DEVICE,
        help=f"torch device for collection and training (default: {DEVICE})",
    )
    parser.add_argument("--seed", type=int, default=SEED, help=f"RNG seed (default: {SEED})")
    args = parser.parse_args()

    if args.list_candidates:
        for spec in registry.values():
            print(f"  {spec.name:25s}  {spec.description}")
        return

    if args.load_cache is None and args.actor is None:
        parser.error("provide an actor checkpoint or --load-cache FILE.npz")
    if args.games < 2:
        parser.error("--games must be at least 2")
    if args.chunk_games < 1 or args.epochs < 1 or args.batch_size < 1 or args.stride < 1:
        parser.error("--chunk-games, --epochs, --batch-size and --stride must be positive")

    names = (
        list(registry.keys())
        if args.candidates.strip().lower() == "all"
        else [n.strip() for n in args.candidates.split(",") if n.strip()]
    )
    unknown = [n for n in names if n not in registry]
    if unknown:
        parser.error(
            f"unknown candidates {unknown}; available: {', '.join(registry.keys())}"
        )

    device = torch.device(args.device)
    if args.load_cache is not None:
        t0 = time.perf_counter()
        dataset = CriticDataset.load(args.load_cache)
        print(
            f"Loaded {dataset.num_games:,} games ({dataset.num_positions:,} positions, "
            f"avg {dataset.game_turns.mean():.1f} turns) from {args.load_cache} "
            f"in {time.perf_counter() - t0:.1f}s"
        )
    else:
        actor_path = resolve_checkpoint(args.actor)
        t0 = time.perf_counter()
        dataset = collect_games(
            actor_path,
            args.games,
            batch_size=args.batch_size,
            stride=args.stride,
            seed=args.seed + 50_000,
            device=device,
            greedy=args.greedy,
            compile_actor=args.compile_actor,
            cache_path=args.cache,
        )
        print(
            f"Collected {dataset.num_games:,} games ({dataset.num_positions:,} positions, "
            f"avg {dataset.game_turns.mean():.1f} turns, "
            f"{dataset.states.nbytes / 1e9:.2f} GB) from {actor_path} "
            f"in {time.perf_counter() - t0:.1f}s"
        )
        if args.cache is not None:
            print(f"Saved dataset cache to {args.cache}")

    val_games = (
        args.val_games
        if args.val_games is not None
        else min(max(dataset.num_games // 5, 1), 1000)
    )
    if not 1 <= val_games < dataset.num_games:
        parser.error(
            f"--val-games ({val_games}) must be between 1 and total games - 1 ({dataset.num_games - 1})"
        )
    train_games = dataset.num_games - val_games
    val_start = int(dataset.game_offsets[train_games])
    mid_states = select_midgame_states(dataset, train_games, count=256, seed=args.seed)
    road_endpoints = torch.from_numpy(Engine.road_endpoints())

    print(
        f"\nSplit: {train_games:,} train games ({val_start:,} pos, "
        f"chunks of {min(args.chunk_games, train_games)}, {args.epochs} epoch(s)) | "
        f"{val_games:,} held-out games ({dataset.num_positions - val_start:,} pos) | "
        f"vp_reward_scale={args.vp_reward_scale:g} | device={device}\n"
    )

    results = []
    for name in names:
        spec = registry[name]
        res = benchmark_candidate(
            spec,
            dataset,
            val_games=val_games,
            chunk_games=args.chunk_games,
            epochs=args.epochs,
            vp_reward_scale=args.vp_reward_scale,
            seed=args.seed,
            device=device,
            road_endpoints=road_endpoints,
            mid_states=mid_states,
        )
        results.append(res)
        print(
            f"  finished {res.name:25s}: val_ev={res.ev_all:+.4f}, r={res.r_all:.4f}, "
            f"tr/vaMSE={res.mem_ratio:.3f}, tile/VP={res.tile_vp_ratio:.2f}x ({res.seconds:.1f}s)",
            flush=True,
        )

    print()
    print_table(results)


if __name__ == "__main__":
    main()
