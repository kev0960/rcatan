import os
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
from catan_engine import Engine
from torch import nn
from torch.distributions import Categorical
from tqdm import tqdm

from train.network_ff import FeedForwardNN
from train.network_graph import (
    BEFORE_ROLL_STATE_LEN,
    CARD_ESTIMATE_STATE_LEN,
    END_TURN,
    HIDDEN_SIZE,
    INITIATE_TRADE,
    LEGACY_NUM_ACTIONS,
    LEGACY_STATE_LEN,
    MAX_TRADE_OFFERS_PER_TURN,
    NORMAL_TURN_PHASE,
    NUM_ACTIONS,
    NUM_LAYERS,
    NUM_TILES,
    OFFERS_LEFT,
    OTHER_ACTIONS_START,
    PRE_TRADE_ALLOWANCE_STATE_LEN,
    PRE_TRADE_NUM_ACTIONS,
    PRE_TRADE_STATE_LEN,
    PROPOSE_TRADE_PHASE,
    REJECT_TRADE,
    ROLL_DICE,
    SELECT_NO_TRADE_PARTNER,
    STATE_LEN,
    TRADE_OFFERS,
    TRAINING_STATE_LENS,
    GraphActor,
    GraphCritic,
)
from train.network_multi_graph import (
    MULTI_GRAPH_CRITIC_VERSION,
    PLAYER_HIDDEN_SIZE,
    MultiGraphActor,
    MultiGraphCritic,
    hl_gauss_loss,
)
from train.network_multi_graph import NUM_LAYERS as MULTI_GRAPH_NUM_LAYERS
from train.network_player_critic import (
    PLAYER_CRITIC_HIDDEN_SIZE,
    PLAYER_CRITIC_VERSION,
    PLAYER_CRITIC_WEIGHT_DECAY,
    PlayerHLGaussCritic,
)
from train.network_transformer import TransformerActor
from train.trade_metrics import rollout_metrics

SEED = 42
DEVICE = (
    "cuda"
    if torch.cuda.is_available()
    else "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)
# Let float32 matmuls use TF32 tensor cores: float32's range with about 10
# mantissa bits. Several times faster on matmul-heavy networks (the transformer
# actor), and the rounding is far below minibatch gradient noise. Runs from
# before 2026-11-04 used full float32.
torch.set_float32_matmul_precision("high")
# Both gamma and GAE lambda apply once per EndTurn, for all four players.
DISCOUNT_FACTOR = 0.996
EPSILON = 0.2
# Gradient-norm clipping, applied to the actor's and the critic's gradients
# separately, just before each optimizer step: if the gradient's total L2 norm
# (over all of that network's parameters) is above this, the whole gradient is
# scaled down to this norm. Its direction is unchanged; below the threshold it
# does nothing.
#
# This is not the same as PPO's ratio clip (EPSILON). The ratio clip works per
# sample, inside the loss: once a sample's ratio has left [1 - EPSILON,
# 1 + EPSILON] in the direction its advantage pushes, that sample's gradient
# is 0. But it is checked against the weights before the step, and it never
# scales down the samples still inside the range. So one minibatch with an
# unusually large gradient (all ratios still near 1) can take one huge step,
# and Adam can enlarge it further for weights whose recent gradients were
# small. Norm clipping caps every single step. It is standard in PPO
# implementations (OpenAI baselines, CleanRL, Stable-Baselines3), at 0.5.
#
# Added 2026-11-05 after KL spikes in the transformer runs (0.043 at iteration
# 221 of 20261104-230947, 0.050 at iteration 46 of 20261105-210942, against a
# usual 0.005-0.007). Earlier runs had no clipping. None disables it.
#
# Raised from 0.5 to 2.0 on 2026-11-06. In 20261105-222120 (0.5) the actor's
# mean norm grew from 0.05 to about 0.95 as training went on, so from
# iteration 51 every single step was clipped (scaled by about 0.5). With Adam a
# steady scale like that changes little, but it means the clip no longer tells
# outliers apart. Within an iteration the largest step was usually only about
# 1.5x the mean, while the outliers were 5-35x (25.2 at iteration 41). 2.0 is
# about 2x the typical actor norm: ordinary steps pass, outliers are still
# capped. The critic's norm (about 0.2-0.3) is then practically never clipped.
MAX_GRAD_NORM = 2.0
GAE_LAMBDA = 0.95
ENTROPY_COEF = 0.01
# Auxiliary hidden-state belief loss weight for MultiGraphActor: trains its
# belief_head to predict opponents' privileged cards/devs/VP from P[:, 1:4].
BELIEF_LOSS_COEF = 0.1
# Auxiliary 4-player winner cross-entropy loss weight for MultiGraphCritic:
# trains its shared per-seat winner_head against the eventual game winner
# (rotated to the acting player's seat order) on completed games in the rollout.
# Kept small (0.02) with label smoothing (0.15) so repeated rollout boards
# don't drive overconfident logits whose gradients overpower critic_loss.
WINNER_LOSS_COEF = 0.02
WINNER_LABEL_SMOOTHING = 0.15
# Sentinel target for transitions in unfinished games at the rollout cutoff.
IGNORE_WINNER = -100


# Direct offers: a trade offer is one decision instead of two. On for new
# runs since 2026-12-18; a checkpoint without a "direct_offers" entry was
# trained on the two-step route.
#
# Why. On the two-step route the policy first plays InitiateTrade, the engine
# moves the same player to ProposeTrade, and the network runs again to pick
# the offer. Nothing happens in between (no dice, no new information), and
# the network already scores all 320 offers on every call: in the main phase
# those scores were simply masked. In self-play that second look was 17% of
# all decisions (2026-12-17), so every iteration covered that many fewer
# games. With direct offers the engine lists the legal offers in the main
# phase (`get_action_mask(direct_offers=True)`), one forward pass picks
# between "build / end turn / ... / this offer", and InitiateTrade is never
# played.
DIRECT_OFFERS = True


def fold_offers(
    logits: torch.Tensor, masks: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Combine the two-level trade policy into one masked logit vector per row
    (see DIRECT_OFFERS).

    In a direct-offer mask, `InitiateTrade` is masked out and legal offers in
    `TRADE_OFFERS` appear alongside the other main-phase actions. Putting raw
    offer logits directly into one flat softmax over ~12 main actions and ~45
    legal offers would make an untrained policy trade ~80% of the time, and
    the entropy bonus would keep pushing probability toward trading just
    because there are many offers.

    Instead, we keep the decision two-level:
    1. Whether to trade: `logit(InitiateTrade)` competes as a single option
       against the other legal main-phase actions, giving `P(trade)`.
    2. Which offer: a softmax over the legal offers alone gives
       `P(offer | trade)`.

    Replacing each legal offer's logit with

        logit(InitiateTrade) + log P(offer | trade)

    packs both levels into a single softmax. Summing `exp(...)` over the legal
    offers gives `exp(logit(InitiateTrade)) * sum P(offer | trade) =
    exp(logit(InitiateTrade))`, the exact weight `InitiateTrade` would have
    had on its own. In the full-row softmax:
    - non-trade actions keep the same probabilities as if trading were one
      option,
    - all legal offers together sum to `P(trade)`, and
    - each legal offer gets `P(offer) = P(trade) * P(offer | trade)`.

    Folding both levels into one distribution lets PPO store one action and
    one log-prob per step: `log P(offer) = log P(trade) + log P(offer | trade)`,
    so gradients from a chosen offer update both how often to trade
    (`InitiateTrade`) and which offer to pick (matching the two buffer rows of
    the two-step route).

    Returns `(folded_logits, offer_log_probs)`, where `folded_logits` is ready
    for `Categorical(logits=...)` and `offer_log_probs` is
    `log P(offer | trade)` over `TRADE_OFFERS` (for `offer_entropy`).

    Expects direct-offer masks (`Engine.get_action_mask(direct_offers=True)`).
    In rows with no legal offers, all offer slots are masked to `-inf` and the
    other logits pass through unchanged."""
    offer_mask = masks[:, TRADE_OFFERS]
    scores = logits[:, TRADE_OFFERS].masked_fill(~offer_mask, -float("inf"))
    # Rows with no legal offers would be all -inf and give NaN in log_softmax.
    # Substituting zeros keeps log_softmax finite; those slots are masked back
    # to -inf below.
    has_offers = offer_mask.any(dim=-1, keepdim=True)
    scores = torch.where(has_offers, scores, torch.zeros_like(scores))

    # log P(offer | trade)
    offer_log_probs = scores.log_softmax(dim=-1)

    folded = torch.cat(
        [
            logits[:, : TRADE_OFFERS.start],
            # Broadcast logit(InitiateTrade) to the log P(offer | trade) rows.
            offer_log_probs + logits[:, INITIATE_TRADE : INITIATE_TRADE + 1],
            logits[:, TRADE_OFFERS.stop :],
        ],
        dim=-1,
    )
    return folded.masked_fill(~masks, -float("inf")), offer_log_probs


def offer_entropy(
    dist: Categorical, offer_log_probs: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """For a `fold_offers` distribution: P(trade), and the entropy of the
    choice among the legal offers. The row's entropy splits exactly into

        H = H(main-phase choice, trading as one option)
            + P(trade) * H(offer | trade)

    which is what the two-step route spent on its two decisions, on average.
    Rows without a legal offer have P(trade) = 0."""
    p_trade = dist.probs[:, TRADE_OFFERS].sum(dim=-1)
    # As Categorical.entropy does: 0 * -inf would be NaN.
    floor = torch.finfo(offer_log_probs.dtype).min
    among_offers = -(offer_log_probs.clamp(min=floor) * offer_log_probs.exp()).sum(-1)
    return p_trade, among_offers


def entropy_bonus(
    entropy: torch.Tensor,
    actions: torch.Tensor,
    trade_proposal_entropy_coef: float,
    *,
    entropy_coef: float = ENTROPY_COEF,
    p_trade: torch.Tensor | None = None,
    among_offers: torch.Tensor | None = None,
) -> torch.Tensor:
    """Weight offer selection separately, keeping the full minibatch denominator.

    Two-step route: a row is either an offer selection or not, by its action.
    Direct offers: one row holds both kinds, so pass `p_trade` and
    `among_offers` from `offer_entropy`. The row's entropy splits into
    `main_entropy = entropy - p_trade * among_offers` (weighted by
    `entropy_coef`) plus `p_trade.detach() * among_offers` (weighted by
    `trade_proposal_entropy_coef`). Detaching `p_trade` in the proposal term
    blocks the extra gradient through `P(trade)` that would otherwise push
    `InitiateTrade` up whenever many offers are legal, matching the two-step
    route's entropy gradient in expectation."""
    if (p_trade is None) != (among_offers is None):
        raise ValueError("p_trade and among_offers must be passed together")
    if p_trade is not None:
        assert among_offers is not None
        main_entropy = entropy - p_trade * among_offers
        return (
            entropy_coef * main_entropy
            + trade_proposal_entropy_coef * p_trade.detach() * among_offers
        ).mean()
    if trade_proposal_entropy_coef == entropy_coef:
        return entropy_coef * entropy.mean()
    proposal = (actions >= TRADE_OFFERS.start) & (actions < TRADE_OFFERS.stop)
    coef = torch.where(proposal, trade_proposal_entropy_coef, entropy_coef)
    return (coef * entropy).mean()


def vp_reward_scale(fade: tuple[int, int] | None, iteration: int) -> float:
    """How much of the +0.1 per VP reward the 0-based `iteration` keeps.

    `fade` is (start, end): the full VP reward before `start`, falling
    linearly to none at `end`, then none. None keeps it all the whole run.
    """
    if fade is None:
        return 1.0
    start, end = fade
    if iteration < start:
        return 1.0
    if iteration >= end:
        return 0.0
    return 1.0 - (iteration - start) / (end - start)


def scale_vp_rewards(
    rewards: np.ndarray, game_ended: np.ndarray, scale: float
) -> np.ndarray:
    """Scales the VP-change rewards, (batch, 4), by `scale`. A game's last
    step keeps its +1 / -1: the engine gives the win reward instead of the VP
    change on it, and games only end with a winner."""
    if scale == 1.0:
        return rewards
    return np.where(game_ended[:, None], rewards, rewards * scale).astype(rewards.dtype)


# How advantages and critic targets are computed: "gae" (GAE(lambda), see
# `compute_gae`) or "mc" (Monte Carlo discounted returns).
ADVANTAGES = ("gae", "mc")
DEFAULT_ADVANTAGE = "gae"

# Actor, critic and optimizer state saved in each run's checkpoint dir so
# training can resume; see `PPO.save_training_state`.
TRAINING_STATE = "train_latest.pt"

ACTOR_INPUT_SIZE = STATE_LEN
# Hidden information (opponents' true hands, dev cards and VPs) appended to
# the critic's input when the critic is privileged; the actor never sees it.
# See `privileged_to_vec` in crates/engine_py/src/lib.rs.
PRIVILEGED_LEN = Engine.PRIVILEGED_LEN
# Asymmetric actor-critic: the critic sees the state plus PRIVILEGED_LEN
# floats of hidden information. It only shapes the advantages during
# training, so the policy never depends on what a player couldn't know. It
# gets the actor's observation (with the card estimates) as well as the true
# values: a critic of the hidden state alone can bias the policy gradient
# under partial observability (Baisero & Amato, 2022). Added 2026-12-05;
# checkpoints without a "critic_privileged" entry have a plain critic.
CRITIC_PRIVILEGED = True
# Decoupled weight decay on the actor (as in AdamW): after each optimizer
# step, every weight matrix is scaled by (1 - lr * decay). Biases and
# LayerNorm parameters (1-D) are left alone. It holds back the weight growth
# that comes with a sharpening policy (both 900-iteration runs grew their
# weights about 30% while entropy fell to 0.27). Applied outside Adam, so the
# optimizer state is the same with or without it and checkpoints load either
# way. 0 = off, as in every run before 2026-12-06.
ACTOR_WEIGHT_DECAY = 0.0
# Retain the multi_graph training default for the graph and player encoders.
MULTI_GRAPH_CRITIC_WEIGHT_DECAY = 0.01
# Actors trained on an older state read only the prefix they learned from.
LOADABLE_STATE_LENS = (
    STATE_LEN,
    PRE_TRADE_ALLOWANCE_STATE_LEN,
    PRE_TRADE_STATE_LEN,
    BEFORE_ROLL_STATE_LEN,
    CARD_ESTIMATE_STATE_LEN,
    LEGACY_STATE_LEN,
)
ACTOR_OUTPUT_SIZE = NUM_ACTIONS
# Action space sizes `load_actor` accepts: the current one, the one before
# trades between players (see NoTradeActor), and the one before RollDice (see
# RollFirstActor).
LOADABLE_NUM_ACTIONS = (NUM_ACTIONS, PRE_TRADE_NUM_ACTIONS, LEGACY_NUM_ACTIONS)

# Actor architectures: "graph", "multi_graph", or "ff".
NETWORKS = ("graph", "multi_graph", "ff")
# Critic architectures: actor networks plus the standalone player-centric
# HL-Gauss critic ("player_hl", see `train/network_player_critic.py`).
CRITIC_NETWORKS = ("graph", "multi_graph", "player_hl", "ff")
DEFAULT_NETWORK = "graph"
MULTI_GRAPH_HIDDEN_SIZE = 128
MULTI_GRAPH_HEAD_DIM = 32


def _multi_graph_heads(hidden_size: int) -> int:
    if hidden_size <= 0 or hidden_size % MULTI_GRAPH_HEAD_DIM:
        raise ValueError(
            "multi_graph hidden_size must be a positive multiple of "
            f"{MULTI_GRAPH_HEAD_DIM}, got {hidden_size}"
        )
    return hidden_size // MULTI_GRAPH_HEAD_DIM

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

# Passes over each collected buffer per `train` call. The critic does fewer on
# the graph network: more passes let it memorize the buffer's games instead of
# learning values that carry over to new ones.
ACTOR_PASSES = 4
# Adam learning rate for the actor at the start of training.
LEARNING_RATE = 1e-4
# The critic's learning rate is this multiple of the actor's, so it follows the
# same schedule. 10x made the critic's predictions worse (explained_var_mc
# about 0.04 lower) and the actor a few points weaker than 1x.
CRITIC_LR_SCALE = 1.0
CRITIC_PASSES = {"graph": 2, "multi_graph": 2, "player_hl": 1, "ff": 4}
# Batch size for scoring the collected rollout with the fixed critic before GAE
# and the PPO update (see `PPO._score_values`). Large enough to saturate the
# GPU without holding a huge activation spike alongside the rollout buffer.
VALUE_BATCH_SIZE = 2048


def build_actor(
    network: str,
    num_layers: int = NUM_LAYERS,
    actor_head: str = DEFAULT_ACTOR_HEAD,
    state_len: int = ACTOR_INPUT_SIZE,
    num_actions: int = ACTOR_OUTPUT_SIZE,
    hidden_size: int | None = None,
) -> nn.Module:
    """Build the actor; layer count applies to graph/multi_graph, actor_head
    applies to graph, and hidden_size applies to multi_graph. `state_len` is
    the state the actor was trained on (see LOADABLE_STATE_LENS); it always
    runs on the current state. `num_actions` is the action space it outputs
    logits for (see LOADABLE_NUM_ACTIONS)."""
    if network == "multi_graph":
        if state_len != ACTOR_INPUT_SIZE:
            raise ValueError(
                f"multi_graph requires full state_len={ACTOR_INPUT_SIZE}, got {state_len}"
            )
        if num_actions != ACTOR_OUTPUT_SIZE:
            raise ValueError(
                f"multi_graph requires num_actions={ACTOR_OUTPUT_SIZE}, got {num_actions}"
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


def critic_input_size(privileged: bool, state_len: int = ACTOR_INPUT_SIZE) -> int:
    return state_len + (PRIVILEGED_LEN if privileged else 0)


def build_critic(
    network: str,
    privileged: bool = False,
    state_len: int = ACTOR_INPUT_SIZE,
    hidden_size: int | None = None,
) -> nn.Module:
    """A critic over the state, plus the privileged features if
    `privileged` (see CRITIC_PRIVILEGED)."""
    input_size = critic_input_size(privileged, state_len)
    if network == "multi_graph":
        if state_len != ACTOR_INPUT_SIZE:
            raise ValueError(
                f"multi_graph requires full state_len={ACTOR_INPUT_SIZE}, got {state_len}"
            )
        return MultiGraphCritic(
            torch.from_numpy(Engine.road_endpoints()),
            hidden_size=MULTI_GRAPH_HIDDEN_SIZE if hidden_size is None else hidden_size,
            privileged=privileged,
        )
    if network == "player_hl":
        if state_len != ACTOR_INPUT_SIZE:
            raise ValueError(
                f"player_hl requires full state_len={ACTOR_INPUT_SIZE}, got {state_len}"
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


class RollFirstActor(nn.Module):
    """Runs an actor trained before RollDice existed (300 actions) in the
    current action space. Its RollDice logit is far above any other, so
    before the roll it always rolls: exactly how it played when the engine
    rolled on its own. RollDice is never legal after the roll, so the other
    300 logits are used unchanged there."""

    # Far above any trained logit, and finite so that log-softmax stays
    # finite.
    ROLL_LOGIT = 1e4

    def __init__(self, actor: nn.Module):
        super().__init__()
        assert ROLL_DICE == LEGACY_NUM_ACTIONS
        self.actor = actor

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        logits = self.actor(state)
        roll = logits.new_full((*logits.shape[:-1], 1), self.ROLL_LOGIT)
        return torch.cat([logits, roll], dim=-1)


class NoTradeActor(nn.Module):
    """Runs an actor trained before trades between players existed (301
    actions) in the current action space. It never starts a trade, and it
    rejects every offer made to it.

    The trade actions get a logit far below any trained one, except
    RejectTrade and SelectTradePartner(None), which get one far above:
    - On its own turn InitiateTrade is legal next to the actions it knows,
      and loses to all of them, so it plays as it did before.
    - Answering an offer, only AcceptTrade and RejectTrade are legal, so it
      rejects.
    - It never offers, so it never picks a partner. Should it get there, it
      picks nobody."""

    # Far from any trained logit, and finite so that log-softmax stays
    # finite.
    TRADE_LOGIT = 1e4

    def __init__(self, actor: nn.Module):
        super().__init__()
        self.actor = actor

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        logits = self.actor(state)
        trade = logits.new_full(
            (*logits.shape[:-1], NUM_ACTIONS - PRE_TRADE_NUM_ACTIONS),
            -self.TRADE_LOGIT,
        )
        for action in (REJECT_TRADE, SELECT_NO_TRADE_PARTNER):
            trade[..., action - PRE_TRADE_NUM_ACTIONS] = self.TRADE_LOGIT
        return torch.cat([logits, trade], dim=-1)


class DirectOfferActor(nn.Module):
    """Runs an actor trained with direct offers (see DIRECT_OFFERS) on the
    two-step route, which matches, validation, the server and the browser
    client all play.

    Such an actor learned its offer scores in the main phase and never saw
    a ProposeTrade state. But the two-step route is the same policy read in
    two calls:
    - Main phase: its raw logits already hold "trade" as one option, the
      InitiateTrade logit, so it initiates exactly as often as it would have
      picked some offer.
    - ProposeTrade: only offers are legal, so the softmax (or argmax) over
      its offer scores is its choice among offers. It has to compute them
      from the state it was trained on, so this wrapper turns the state back
      into the main-phase one. InitiateTrade changed nothing else: the phase
      flags and the one offer it used up."""

    def __init__(self, actor: nn.Module):
        super().__init__()
        self.actor = actor
        undo = torch.zeros(STATE_LEN)
        undo[NORMAL_TURN_PHASE] = 1
        undo[PROPOSE_TRADE_PHASE] = -1
        undo[OFFERS_LEFT] = 1 / MAX_TRADE_OFFERS_PER_TURN
        # Not persistent: derived from the state layout, not a learned weight.
        self.register_buffer("undo_initiate", undo, persistent=False)

    def forward(
        self, state: torch.Tensor, offer_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        # 1 in ProposeTrade and 0 elsewhere, so other states pass unchanged.
        proposing = state[:, PROPOSE_TRADE_PHASE : PROPOSE_TRADE_PHASE + 1]
        main = state + proposing * self.undo_initiate
        if offer_mask is not None:
            return self.actor(main, offer_mask)
        return self.actor(main)


def uses_offer_mask(actor: nn.Module) -> bool:
    if isinstance(actor, DirectOfferActor):
        actor = actor.actor
    return isinstance(actor, MultiGraphActor)


def legal_offer_mask(engine: Engine) -> np.ndarray:
    """Proposals available now or after InitiateTrade, excluding failed offers."""
    return engine.get_action_mask(direct_offers=True)[:, TRADE_OFFERS]


def load_actor(path: str | Path, device: str | torch.device = DEVICE) -> nn.Module:
    """Load a trained actor from `path` for inference (sets eval mode).

    The actor plays the two-step trade route (`Engine.get_action_mask()`
    without direct offers): one trained with direct offers comes back
    wrapped in DirectOfferActor.

    Checkpoints record their network and state size. Older checkpoints are a
    bare feed-forward state dict. Actors trained on an older state (see
    LOADABLE_STATE_LENS) load too and read only the floats they knew.
    Actors trained on the 301-action space (before trades between players)
    come back wrapped in NoTradeActor, and those trained on the 300-action
    space (before RollDice) in RollFirstActor too. Raises ValueError for any
    other size."""
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if "state_dict" in checkpoint:
        network = checkpoint["network"]
        state_len = checkpoint["state_len"]
        state_dict = checkpoint["state_dict"]
        num_layers = checkpoint.get("num_layers", NUM_LAYERS)
    else:
        network, state_dict, num_layers = "ff", checkpoint, NUM_LAYERS
        state_len = state_dict["fc1.weight"].shape[1]
    # Checkpoints from before RollDice don't record it.
    num_actions = checkpoint.get("num_actions", LEGACY_NUM_ACTIONS)

    if state_len not in LOADABLE_STATE_LENS:
        raise ValueError(
            f"{path} was trained on a {state_len}-float state, but the engine "
            f"now produces {ACTOR_INPUT_SIZE}; retrain it"
        )
    if num_actions not in LOADABLE_NUM_ACTIONS:
        raise ValueError(
            f"{path} outputs {num_actions} actions, but the engine now has "
            f"{ACTOR_OUTPUT_SIZE}; retrain it"
        )

    _reject_global_fusion(checkpoint, path)
    _reject_adaln(checkpoint, path)
    actor = build_actor(
        network,
        num_layers,
        checkpoint.get("actor_head", LEGACY_ACTOR_HEAD),
        state_len,
        num_actions,
        hidden_size=checkpoint.get("hidden_size") if network == "multi_graph" else None,
    )
    actor.load_state_dict(state_dict)
    if num_actions == LEGACY_NUM_ACTIONS:
        actor = RollFirstActor(actor)
    if num_actions in (LEGACY_NUM_ACTIONS, PRE_TRADE_NUM_ACTIONS):
        actor = NoTradeActor(actor)
    if checkpoint.get("direct_offers", False):
        actor = DirectOfferActor(actor)
    actor.to(device)
    actor.eval()
    return actor


def argmax_actions(
    actor: nn.Module,
    states: np.ndarray,
    masks: np.ndarray,
    idx: np.ndarray,
    offers: np.ndarray | None,
) -> np.ndarray:
    """Score a subset of games with two-step action selection."""
    state = torch.as_tensor(states[idx], device=DEVICE)
    if uses_offer_mask(actor):
        assert offers is not None
        logits = actor(state, torch.as_tensor(offers[idx], device=DEVICE))
    else:
        logits = actor(state)
    mask = torch.as_tensor(masks[idx], device=DEVICE)
    return logits.masked_fill(~mask, -torch.inf).argmax(dim=-1).cpu().numpy()


def play_matches(
    actor: nn.Module,
    opponent_actor: nn.Module | None,
    num_matches: int,
    desc: str,
    seed: int = SEED + 10_000,
    num_seats: int = 1,
) -> dict[str, float]:
    """Play `num_matches` games with `actor` in `num_seats` randomized
    seats. Other seats are filled by `opponent_actor` (argmax) if provided,
    otherwise by a uniform-random agent over valid actions. Both actors'
    train/eval modes are restored afterwards.

    A match counts as a win if any of `actor`'s seats wins. `avg_vp` and
    `avg_opp_vp` are per-seat averages."""
    if not 1 <= num_seats <= 3:
        raise ValueError(f"num_seats must be 1..3, got {num_seats}")
    engine = Engine(batch_size=num_matches, seed=seed)
    rng = np.random.default_rng(seed + 1)
    # trained_seats[b, p]: seat p of match b is played by `actor`.
    seat_order = rng.permuted(np.tile(np.arange(4), (num_matches, 1)), axis=1)
    trained_seats = np.zeros((num_matches, 4), dtype=bool)
    np.put_along_axis(trained_seats, seat_order[:, :num_seats], True, axis=1)
    batch_idx = np.arange(num_matches)

    wins = 0
    finished = 0
    total_steps = 0
    total_vp = 0
    total_opp_vp = 0
    steps_since_start = np.zeros(num_matches, dtype=np.int64)

    need_offers = uses_offer_mask(actor) or (
        opponent_actor is not None and uses_offer_mask(opponent_actor)
    )

    was_training = actor.training
    opp_was_training = opponent_actor is not None and opponent_actor.training
    actor.eval()
    if opponent_actor is not None:
        opponent_actor.eval()
    try:
        with (
            torch.no_grad(),
            tqdm(total=num_matches, desc=desc, leave=False) as pbar,
        ):
            while finished < num_matches:
                states, players = engine.state()
                masks = engine.get_action_mask()
                offers = legal_offer_mask(engine) if need_offers else None

                actions = np.zeros(num_matches, dtype=np.int64)

                is_trained = trained_seats[batch_idx, players]
                trained_idx = np.where(is_trained)[0]
                if trained_idx.size > 0:
                    actions[trained_idx] = argmax_actions(
                        actor, states, masks, trained_idx, offers
                    )

                opp_idx = np.where(~is_trained)[0]
                if opp_idx.size > 0:
                    if opponent_actor is None:
                        for i in opp_idx:
                            valid = np.flatnonzero(masks[i])
                            actions[i] = rng.choice(valid)
                    else:
                        actions[opp_idx] = argmax_actions(
                            opponent_actor, states, masks, opp_idx, offers
                        )

                rewards, ended_mask, final_vps = engine.step(actions.tolist())
                steps_since_start += 1

                for i in range(len(ended_mask)):
                    if not ended_mask[i]:
                        continue
                    if finished < num_matches:
                        mine = trained_seats[i]
                        if any(rewards[i][s] > 0 for s in np.flatnonzero(mine)):
                            wins += 1
                        total_vp += int(final_vps[i][mine].sum())
                        total_opp_vp += int(final_vps[i][~mine].sum())
                        total_steps += int(steps_since_start[i])
                        finished += 1
                        pbar.update(1)
                    steps_since_start[i] = 0
    finally:
        actor.train(was_training)
        if opponent_actor is not None:
            opponent_actor.train(opp_was_training)

    return {
        "win_rate": wins / finished if finished > 0 else 0.0,
        "avg_steps": total_steps / finished if finished > 0 else 0.0,
        "avg_vp": total_vp / (finished * num_seats) if finished > 0 else 0.0,
        "avg_opp_vp": (
            total_opp_vp / (finished * (4 - num_seats)) if finished > 0 else 0.0
        ),
    }


# `PPO.init_from` starts the InitiateTrade logit this far below EndTurn's
# when the donor never traded. The donor's logits have no fixed level (a
# softmax only reads their differences), so a constant would mean nothing;
# EndTurn is the action "trade" most often competes with. At -2 the new
# actor trades about 1/7 as often as the donor ended its turn there, and
# hardly ever where the donor preferred to build: it plays almost as the
# donor did, and still tries enough trades to learn from.
INIT_TRADE_LOGIT_OFFSET = -2.0

# Layers whose last inputs are the global features (see `split_state`), in
# the actor and the critic. A donor trained on fewer globals has narrower
# ones.
_GLOBAL_INPUT_WEIGHTS = (
    "encoder.input.weight",
    "robber_head.0.weight",
    "pooled_head.0.weight",
    "trade_branch.project.weight",
    "value_head.0.weight",
)
# The pooled readout: one row per action outside the entity and trade heads.
_POOLED_READOUT = ("pooled_head.2.weight", "pooled_head.2.bias")


def _split_trade_weights(donor: dict) -> dict:
    """Move an entity-trade-shared actor's trading outputs to their own
    branch. Duplicating the shared projection preserves all 628 logits."""
    weights = {
        name.replace("trade_head.", "trade_branch.evaluator."): value
        for name, value in donor.items()
    }
    start = INITIATE_TRADE - OTHER_ACTIONS_START - NUM_TILES
    for key in ("weight", "bias"):
        weights[f"trade_branch.project.{key}"] = donor[f"pooled_head.0.{key}"]
        readout = donor[f"pooled_head.2.{key}"]
        weights[f"pooled_head.2.{key}"] = readout[:start]
        weights[f"trade_branch.readout.{key}"] = readout[start:]
    return weights


def _adopt_weights(
    network: nn.Module, donor: dict, path: str | Path, private_inputs: int = 0
) -> list[str]:
    """Copy `donor` (a state dict) into `network`, which may read more
    global features and score more actions than the donor did. Returns the
    parameters the donor doesn't have, which keep their fresh values.

    - New global features sit after the donor's public ones and before the
      last `private_inputs` (the critic's privileged features, always at
      the end). Their weights start at zero, so each layer computes exactly
      what it did in the donor until training gives them a use.
    - New pooled actions come after the donor's (see PRE_TRADE_NUM_ACTIONS),
      so its readout rows are copied in place and the new rows stay fresh.

    Raises ValueError for any other difference in shape."""
    weights = network.state_dict()
    unknown = sorted(donor.keys() - weights.keys())
    if unknown:
        raise ValueError(f"{path} has weights this network lacks: {unknown}")
    fresh = []
    for name, own in weights.items():
        if name not in donor:
            fresh.append(name)
            continue
        given = donor[name].to(own)
        if given.shape == own.shape:
            weights[name] = given
        elif (
            name in _GLOBAL_INPUT_WEIGHTS
            and given.shape[0] == own.shape[0]
            and private_inputs <= given.shape[1] < own.shape[1]
        ):
            public = given.shape[1] - private_inputs
            added = given.new_zeros(own.shape[0], own.shape[1] - given.shape[1])
            weights[name] = torch.cat(
                [given[:, :public], added, given[:, public:]], dim=1
            )
        elif (
            name in _POOLED_READOUT
            and given.shape[1:] == own.shape[1:]
            and given.shape[0] < own.shape[0]
        ):
            weights[name] = torch.cat([given, own[given.shape[0] :]])
        else:
            raise ValueError(
                f"{path}: {name} is {tuple(given.shape)}, but this run needs "
                f"{tuple(own.shape)}"
            )
    network.load_state_dict(weights)
    return fresh


class ResumeCheckpoint(NamedTuple):
    path: Path
    network: str
    actor_layers: int
    actor_head: str
    state_len: int
    critic_hidden_size: int | None
    critic_privileged: bool
    # Whether a trade offer is one decision (see DIRECT_OFFERS).
    direct_offers: bool
    config: dict | None = None
    hidden_size: int | None = None
    critic_network: str | None = None


def find_resume_checkpoint(run: str | Path) -> ResumeCheckpoint:
    return read_resume_checkpoint(run)[0]


def read_resume_checkpoint(run: str | Path) -> tuple[ResumeCheckpoint, dict]:
    """Read the architecture of the checkpoint a resume starts from. For a
    run directory that is its full training state or, for older runs, the
    newest `actor_iter_N.pt` (actor only). A file is used as given: one of
    the run's `train_iter_N.pt` snapshots, to go back to iteration N."""
    run_dir = Path(run)
    path = run_dir if run_dir.is_file() else run_dir / TRAINING_STATE
    if not path.is_file():
        actors = sorted(
            run_dir.glob("actor_iter_*.pt"), key=lambda p: _checkpoint_iter(p)
        )
        if not actors:
            raise FileNotFoundError(
                f"no {TRAINING_STATE} or actor_iter_*.pt in {run_dir}"
            )
        path = actors[-1]
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    _reject_global_fusion(checkpoint, path)
    _reject_adaln(checkpoint, path)
    network = checkpoint.get("network", "ff")
    critic_network = checkpoint.get("critic_network", network)
    config = checkpoint.get("config") or {}
    default_layers = MULTI_GRAPH_NUM_LAYERS if network == "multi_graph" else NUM_LAYERS
    hidden_size = (
        checkpoint.get("hidden_size", MULTI_GRAPH_HIDDEN_SIZE)
        if network == "multi_graph"
        else None
    )
    default_critic_width = (
        (hidden_size if hidden_size is not None else MULTI_GRAPH_HIDDEN_SIZE)
        if critic_network == "multi_graph"
        else (
            PLAYER_CRITIC_HIDDEN_SIZE
            if critic_network == "player_hl"
            else (HIDDEN_SIZE if critic_network == "graph" else None)
        )
    )
    resume = ResumeCheckpoint(
        path=path,
        network=network,
        actor_layers=checkpoint.get("num_layers", default_layers),
        actor_head=checkpoint.get("actor_head", LEGACY_ACTOR_HEAD),
        state_len=checkpoint.get("state_len", ACTOR_INPUT_SIZE),
        critic_hidden_size=checkpoint.get("critic_hidden_size", default_critic_width),
        critic_privileged=checkpoint.get(
            "critic_privileged", config.get("critic_privileged", False)
        ),
        direct_offers=checkpoint.get("direct_offers", False),
        config=checkpoint.get("config"),
        hidden_size=hidden_size,
        critic_network=critic_network,
    )
    return resume, checkpoint


def _reject_global_fusion(checkpoint: dict, path: str | Path) -> None:
    """Global fusion (pooling the board into every node after each graph
    convolution) was removed on 2026-11-05: its only run, 20261103-185950,
    ended at parity with the runs without it. Checkpoints from 2026-11-03 to
    2026-11-05 record `global_fusion`; those with it off still load, and those
    with it on can't, since their encoder has layers this code no longer has."""
    if checkpoint.get("global_fusion", False):
        raise ValueError(
            f"{path} was trained with global fusion, which was removed; "
            "it can't be loaded by this version"
        )


def _reject_adaln(checkpoint: dict, path: str | Path) -> None:
    """AdaLN global conditioning for `GraphEncoder` was removed on 2026-12-27:
    its runs (20261224-195342, 20261224-202821, 20261224-223904) trailed the
    concat encoder. Checkpoints from that window record `global_conditioning`;
    those with `"concat"` still load, and those with `"adaln"` can't, since
    their encoder layers were removed."""
    conditioning = checkpoint.get("global_conditioning", "concat")
    if conditioning != "concat":
        raise ValueError(
            f"{path} was trained with global_conditioning={conditioning!r} "
            "(AdaLN), which was removed; it can't be loaded by this version"
        )


def _checkpoint_iter(path: Path) -> int:
    """N from `actor_iter_N.pt`."""
    return int(path.stem.rsplit("_", 1)[1])


class _DecisionIntervals(NamedTuple):
    """One entry per decision, up to the same player's next decision or cutoff."""

    rewards: np.ndarray  # Rewards discounted to the start of the interval.
    turns: np.ndarray  # Number of EndTurn actions in the interval.
    discounts: np.ndarray  # gamma ** turns


class _ActorWithBelief(nn.Module):
    """Thin module wrapper so `torch.compile(..., dynamic=True)` compiles
    `MultiGraphActor.forward_with_belief` while sharing `self.actor`'s weights."""

    def __init__(self, actor: MultiGraphActor):
        super().__init__()
        self.actor = actor

    def forward(
        self, state: torch.Tensor, offer_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.actor.forward_with_belief(state, offer_mask)


class _CriticWithWinner(nn.Module):
    """Thin module wrapper so `torch.compile(..., dynamic=True)` compiles
    `MultiGraphCritic.forward_with_winner` while sharing `self.critic`'s weights."""

    def __init__(self, critic: MultiGraphCritic):
        super().__init__()
        self.critic = critic

    def forward(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.critic.forward_with_winner(state)


class _CriticLogits(nn.Module):
    """Thin module wrapper so `torch.compile(..., dynamic=True)` compiles
    `PlayerHLGaussCritic.logits` while sharing `self.critic`'s weights."""

    def __init__(self, critic: PlayerHLGaussCritic):
        super().__init__()
        self.critic = critic

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.critic.logits(state)


def _atomic_save(checkpoint: dict, path: str | Path) -> None:
    """`torch.save` through a temporary file (parent dirs created if needed).
    An interrupted save, e.g. a preempted spot instance, leaves the previous
    checkpoint at `path` intact, and readers never see a half-written file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        torch.save(checkpoint, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


class PPO:
    discount_factor = DISCOUNT_FACTOR

    def __init__(
        self,
        batch_size: int,
        network: str = DEFAULT_NETWORK,
        compile: bool = False,
        advantage: str = DEFAULT_ADVANTAGE,
        gae_lambda: float = GAE_LAMBDA,
        critic_passes: int | None = None,
        actor_passes: int = ACTOR_PASSES,
        actor_layers: int | None = None,
        critic_lr_scale: float = CRITIC_LR_SCALE,
        actor_head: str = DEFAULT_ACTOR_HEAD,
        max_grad_norm: float | None = MAX_GRAD_NORM,
        critic_privileged: bool = CRITIC_PRIVILEGED,
        actor_weight_decay: float = ACTOR_WEIGHT_DECAY,
        critic_weight_decay: float | None = None,
        state_len: int = ACTOR_INPUT_SIZE,
        critic_network: str | None = None,
        critic_hidden_size: int | None = None,
        trade_proposal_entropy_coef: float = ENTROPY_COEF,
        direct_offers: bool = DIRECT_OFFERS,
        hidden_size: int | None = None,
        belief_loss_coef: float = BELIEF_LOSS_COEF,
        winner_loss_coef: float = WINNER_LOSS_COEF,
        discount_factor: float = DISCOUNT_FACTOR,
        clip_epsilon: float = EPSILON,
        entropy_coef: float = ENTROPY_COEF,
        seed: int = SEED,
    ):
        if state_len not in TRAINING_STATE_LENS.values():
            raise ValueError(
                f"unsupported public state length for training: {state_len}"
            )
        if network != "graph" and state_len != ACTOR_INPUT_SIZE:
            raise ValueError("a shorter public state only applies to graph networks")
        if critic_network is None:
            critic_network = network
        if critic_network not in CRITIC_NETWORKS:
            raise ValueError(
                f"unknown critic_network: {critic_network!r} (expected {CRITIC_NETWORKS})"
            )
        if actor_layers is None:
            actor_layers = (
                MULTI_GRAPH_NUM_LAYERS if network == "multi_graph" else NUM_LAYERS
            )
        if network == "multi_graph":
            hidden_size = (
                MULTI_GRAPH_HIDDEN_SIZE if hidden_size is None else hidden_size
            )
        elif hidden_size is not None:
            raise ValueError("hidden_size only applies to multi_graph networks")
        if critic_network == "multi_graph" and critic_hidden_size is None:
            critic_hidden_size = (
                hidden_size if hidden_size is not None else MULTI_GRAPH_HIDDEN_SIZE
            )
        if critic_network == "player_hl" and critic_hidden_size is None:
            critic_hidden_size = PLAYER_CRITIC_HIDDEN_SIZE
        if critic_network == "graph" and critic_hidden_size is None:
            critic_hidden_size = HIDDEN_SIZE
        if advantage not in ADVANTAGES:
            raise ValueError(
                f"unknown advantage: {advantage!r} (expected {ADVANTAGES})"
            )
        if critic_passes is None:
            critic_passes = min(CRITIC_PASSES[critic_network], actor_passes)
        if actor_passes < 1:
            raise ValueError(f"actor_passes must be at least 1, got {actor_passes}")
        # The critic trains on the first `critic_passes` of the actor's passes.
        if not 1 <= critic_passes <= actor_passes:
            raise ValueError(
                f"critic_passes must be between 1 and actor_passes "
                f"({actor_passes}), got {critic_passes}"
            )
        if actor_weight_decay < 0:
            raise ValueError(
                f"actor_weight_decay must be 0 or positive, got {actor_weight_decay}"
            )
        if critic_weight_decay is None:
            critic_weight_decay = (
                PLAYER_CRITIC_WEIGHT_DECAY
                if critic_network == "player_hl"
                else (
                    MULTI_GRAPH_CRITIC_WEIGHT_DECAY
                    if critic_network == "multi_graph"
                    else 0.0
                )
            )
        if critic_weight_decay < 0:
            raise ValueError(
                f"critic_weight_decay must be 0 or positive, got {critic_weight_decay}"
            )
        if max_grad_norm is not None and max_grad_norm <= 0:
            raise ValueError(
                f"max_grad_norm must be positive or None, got {max_grad_norm}"
            )
        if not 0 <= trade_proposal_entropy_coef < float("inf"):
            raise ValueError(
                "trade_proposal_entropy_coef must be finite and nonnegative"
            )
        if not 0 <= belief_loss_coef < float("inf"):
            raise ValueError("belief_loss_coef must be finite and nonnegative")
        if not 0 <= winner_loss_coef < float("inf"):
            raise ValueError("winner_loss_coef must be finite and nonnegative")
        self.trade_proposal_entropy_coef = trade_proposal_entropy_coef
        self.entropy_coef = entropy_coef
        self.discount_factor = discount_factor
        self.clip_epsilon = clip_epsilon
        self.belief_loss_coef = (
            belief_loss_coef if network == "multi_graph" else 0.0
        )
        self.winner_loss_coef = (
            winner_loss_coef if critic_network == "multi_graph" else 0.0
        )
        self.direct_offers = direct_offers
        self.actor_passes = actor_passes
        self.critic_passes = critic_passes
        self.max_grad_norm = max_grad_norm
        self.network = network
        self.advantage = advantage
        self.gae_lambda = gae_lambda
        self.actor_layers = actor_layers
        self.hidden_size = hidden_size
        # The feed-forward and multi_graph actors each have a single head.
        self.actor_head = actor_head if network == "graph" else LEGACY_ACTOR_HEAD
        self.state_len = state_len
        self.actor = build_actor(
            network,
            actor_layers,
            self.actor_head,
            state_len,
            hidden_size=hidden_size,
        ).to(DEVICE)
        # The actor as matches play it: on the two-step route (see
        # DirectOfferActor). Shares the actor's parameters.
        self.match_actor = (
            DirectOfferActor(self.actor).to(DEVICE) if direct_offers else self.actor
        )
        self.critic_network = critic_network
        self.critic_privileged = critic_privileged
        self.critic_hidden_size = critic_hidden_size
        self.actor_weight_decay = actor_weight_decay
        self.critic_weight_decay = critic_weight_decay
        self.critic = build_critic(
            critic_network,
            critic_privileged,
            state_len,
            critic_hidden_size,
        ).to(DEVICE)
        # Compiled wrappers share parameters with the modules above; collection
        # and training run through them. Checkpoints and validation use the
        # plain modules, so saved state dicts keep their usual key names.
        # dynamic=True: mini-batches and the last partial mini-batch have
        # different batch sizes.
        if compile:
            self._actor = torch.compile(self.actor, dynamic=True)
            self._critic = torch.compile(self.critic, dynamic=True)
        else:
            self._actor, self._critic = self.actor, self.critic
        # Collection always runs one batch size, so there the actor can be
        # recorded as a CUDA graph: the CPU launches it with one call instead
        # of one per kernel, which took longer than the GPU's own work. It
        # reads the live weights, so optimizer steps need no new recording.
        # Each call overwrites the previous call's output: never store it.
        self._rollout_actor = (
            torch.compile(self.actor, mode="reduce-overhead", dynamic=False)
            if compile
            else self.actor
        )
        if network == "multi_graph" and self.belief_loss_coef > 0:
            belief_actor = _ActorWithBelief(self.actor)
            self._actor_with_belief = (
                torch.compile(belief_actor, dynamic=True) if compile else belief_actor
            )
        else:
            self._actor_with_belief = None
        if critic_network == "multi_graph" and self.winner_loss_coef > 0:
            winner_critic = _CriticWithWinner(self.critic)
            self._critic_with_winner = (
                torch.compile(winner_critic, dynamic=True) if compile else winner_critic
            )
        else:
            self._critic_with_winner = None
        if critic_network == "player_hl":
            logits_critic = _CriticLogits(self.critic)
            self._critic_logits = (
                torch.compile(logits_critic, dynamic=True) if compile else logits_critic
            )
        else:
            self._critic_logits = None
        # Collect privileged opponent features whenever either the critic or
        # the actor's training-only belief head needs them.
        self._collect_privileged = self.critic_privileged or (
            self._actor_with_belief is not None
        )
        self.engine = Engine(batch_size=batch_size, seed=seed)
        # Per game slot, the turns completed so far in the game in progress.
        # Kept between rollouts, as the games are (see `rollout_metrics`).
        self.game_turns = torch.zeros(batch_size, dtype=torch.int64, device=DEVICE)

        # Keep the groups and Adam state across stage changes. The first
        # group is board play, the optional second one is all trading.
        if self.actor_head == "entity-trade-split":
            trade = list(self.actor.trade_branch.parameters())
            trade_set = set(trade)
            board = [p for p in self.actor.parameters() if p not in trade_set]
            groups = [{"params": board}, {"params": trade}]
        else:
            groups = [{"params": list(self.actor.parameters())}]
        self.actor_optimizer = torch.optim.Adam(groups, lr=LEARNING_RATE)
        self._decayed_params = [
            [p for p in group["params"] if p.ndim >= 2] for group in groups
        ]
        self.critic_lr_scale = critic_lr_scale
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(), lr=LEARNING_RATE * critic_lr_scale
        )
        self._decayed_critic_params = [
            p for p in self.critic.parameters() if p.ndim >= 2
        ]

        # The run's config, saved into every checkpoint (see `train.__main__`).
        self.config: dict | None = None
        # Multiplier on the VP-change rewards collected (see
        # `vp_reward_scale`); the win / loss reward is never scaled.
        self.vp_reward_scale = 1.0

        # Optional mixed-play controller, configured by the training CLI.
        self.mixed_play = None
        self.buf_roles = []
        self.buf_states = []
        self.buf_players = []
        self.buf_actions = []
        # Per step, the entropy of the decision. With direct offers, of the
        # main-phase choice with trading as one option; the choice among the
        # legal offers is in `buf_offer_entropies` (see `offer_entropy`).
        self.buf_entropies = []
        self.buf_offer_entropies = []
        self.buf_log_probs = []
        self.buf_rewards = []
        self.buf_game_ended_mask = []
        self.buf_masks = []
        # Only two-step multi-graph rollouts need a separate proposal mask.
        # With direct offers these bits are already in buf_masks.
        self.buf_offer_masks = []
        # The privileged features per step, (B, PRIVILEGED_LEN), if the critic
        # is privileged. Kept apart from the states and joined per
        # micro-batch: storing whole critic inputs would copy every state.
        self.buf_privileged = []

    def _checkpoint_metadata(self) -> dict:
        metadata = {
            "network": self.network,
            "critic_network": self.critic_network,
            "num_layers": self.actor_layers,
            "actor_head": self.actor_head,
            "state_len": self.state_len,
            "num_actions": ACTOR_OUTPUT_SIZE,
            "critic_privileged": self.critic_privileged,
            "direct_offers": self.direct_offers,
            "config": self.config,
        }
        if self.critic_network in ("graph", "multi_graph", "player_hl"):
            metadata["critic_hidden_size"] = self.critic_hidden_size
        if self.network == "multi_graph":
            metadata["hidden_size"] = self.hidden_size
        if self.critic_network == "multi_graph":
            metadata["critic_player_hidden_size"] = PLAYER_HIDDEN_SIZE
            metadata["critic_version"] = MULTI_GRAPH_CRITIC_VERSION
        elif self.critic_network == "player_hl":
            assert isinstance(self.critic, PlayerHLGaussCritic)
            metadata["critic_version"] = PLAYER_CRITIC_VERSION
            metadata["critic_hl_bins"] = self.critic.num_bins
            metadata["critic_hl_bounds"] = [self.critic.v_min, self.critic.v_max]
        return metadata

    def save_actor(self, path: str | Path) -> None:
        """Persist the actor's weights to `path` (parent dirs created if needed),
        along with its network, layer count and state size so `load_actor`
        can rebuild it."""
        _atomic_save(
            {**self._checkpoint_metadata(), "state_dict": self.actor.state_dict()},
            path,
        )

    @property
    def actor_lr(self) -> float:
        """The board rate, or the whole actor's rate for a single group."""
        return self.actor_optimizer.param_groups[0]["lr"]

    @property
    def trade_lr(self) -> float:
        return self.actor_optimizer.param_groups[-1]["lr"]

    @property
    def critic_lr(self) -> float:
        return self.critic_optimizer.param_groups[0]["lr"]

    def _set_board_frozen(self, frozen: bool) -> None:
        if self.actor.board_frozen != frozen:
            self.actor.board_frozen = frozen
            for param in self.actor_optimizer.param_groups[0]["params"]:
                param.requires_grad_(not frozen)
                param.grad = None

    def set_actor_lr(self, lr: float, *, trade_lr: float | None = None) -> None:
        """A zero board rate freezes that group, including its Adam moments.
        The critic follows the trading rate throughout staged training."""
        groups = self.actor_optimizer.param_groups
        if trade_lr is not None and len(groups) != 2:
            raise ValueError("separate trading rates require entity-trade-split")
        groups[0]["lr"] = lr
        if len(groups) == 2:
            self._set_board_frozen(lr == 0)
            groups[1]["lr"] = lr if trade_lr is None else trade_lr
        for group in self.critic_optimizer.param_groups:
            group["lr"] = self.trade_lr * self.critic_lr_scale

    def save_training_state(self, path: str | Path, iteration: int) -> None:
        """Persist everything needed to resume training after `iteration`
        completed iterations: actor, critic and both optimizers."""
        _atomic_save(
            {
                **self._checkpoint_metadata(),
                "iteration": iteration,
                "actor": self.actor.state_dict(),
                "critic": self.critic.state_dict(),
                "actor_optimizer": self.actor_optimizer.state_dict(),
                "critic_optimizer": self.critic_optimizer.state_dict(),
            },
            path,
        )

    def load_checkpoint(self, path: str | Path) -> tuple[int, bool]:
        """Load a training state or an actor checkpoint from `path`. Returns
        (completed iterations, whether the critic was restored). An actor
        checkpoint only restores the actor; the critic and optimizers start
        fresh and the iteration comes from its `actor_iter_N.pt` name."""
        path = Path(path)
        # Load onto the CPU: load_state_dict copies weights and Adam's moments
        # to the parameters' device, but leaves Adam's step counter where it
        # is, and Adam expects it on the CPU (on the GPU it syncs every step).
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint.get("network", "ff") != self.network:
            raise ValueError(
                f"{path} is a {checkpoint.get('network', 'ff')} checkpoint, "
                f"but this run uses {self.network}"
            )
        if checkpoint.get("num_layers", NUM_LAYERS) != self.actor_layers:
            raise ValueError(
                f"{path} has a {checkpoint.get('num_layers', NUM_LAYERS)}-layer "
                f"actor, but this run uses {self.actor_layers}"
            )
        _reject_global_fusion(checkpoint, path)
        _reject_adaln(checkpoint, path)
        saved_head = checkpoint.get("actor_head", LEGACY_ACTOR_HEAD)
        if saved_head != self.actor_head:
            raise ValueError(
                f"{path} has actor_head={saved_head}, but this run uses "
                f"actor_head={self.actor_head}; resume with the checkpoint's "
                "architecture or start a new run"
            )
        saved_len = checkpoint.get("state_len", ACTOR_INPUT_SIZE)
        if saved_len != self.state_len:
            raise ValueError(
                f"{path} was trained on a {saved_len}-float state, "
                f"but this run uses {self.state_len}"
            )
        if self.network == "multi_graph":
            saved_dim = checkpoint.get("hidden_size", MULTI_GRAPH_HIDDEN_SIZE)
            if saved_dim != self.hidden_size:
                raise ValueError(
                    f"{path} has hidden_size={saved_dim}, "
                    f"but this run uses {self.hidden_size}"
                )
        saved_critic_network = checkpoint.get(
            "critic_network", checkpoint.get("network", "ff")
        )
        default_saved_critic_width = (
            (self.hidden_size if self.hidden_size is not None else MULTI_GRAPH_HIDDEN_SIZE)
            if saved_critic_network == "multi_graph"
            else (
                PLAYER_CRITIC_HIDDEN_SIZE
                if saved_critic_network == "player_hl"
                else HIDDEN_SIZE
            )
        )
        saved_width = checkpoint.get("critic_hidden_size", default_saved_critic_width)
        if (
            saved_critic_network == self.critic_network
            and self.critic_network in ("graph", "multi_graph", "player_hl")
            and "critic" in checkpoint
            and saved_width != self.critic_hidden_size
        ):
            raise ValueError(
                f"{path} has critic_hidden_size={saved_width}, "
                f"but this run uses {self.critic_hidden_size}"
            )
        saved_direct = checkpoint.get("direct_offers", False)
        if saved_direct != self.direct_offers:
            # The offer scores were learned in a different phase.
            raise ValueError(
                f"{path} was trained with direct_offers={saved_direct}, but "
                f"this run uses direct_offers={self.direct_offers}; resume "
                "with the checkpoint's setting or start a new run"
            )
        saved_actions = checkpoint.get("num_actions", LEGACY_NUM_ACTIONS)
        if saved_actions != ACTOR_OUTPUT_SIZE:
            raise ValueError(
                f"{path} outputs {saved_actions} actions, but the engine now "
                f"has {ACTOR_OUTPUT_SIZE}; start a new run"
            )

        if "critic" in checkpoint:
            self.actor.load_state_dict(checkpoint["actor"])
            self.actor_optimizer.load_state_dict(checkpoint["actor_optimizer"])
            if self.actor_head == "entity-trade-split":
                # requires_grad isn't part of a state dict.
                self._set_board_frozen(self.actor_lr == 0)
            if (
                saved_critic_network != self.critic_network
                or checkpoint.get("critic_privileged", False) != self.critic_privileged
            ):
                # The critic architecture or input changed. Start it fresh.
                return checkpoint["iteration"], False
            if (
                self.critic_network == "multi_graph"
                and (
                    checkpoint.get("critic_player_hidden_size") != PLAYER_HIDDEN_SIZE
                    or checkpoint.get("critic_version") != MULTI_GRAPH_CRITIC_VERSION
                )
            ):
                # Older multi_graph critics used an incompatible architecture.
                # Restore the actor but leave the new critic and its optimizer fresh.
                return checkpoint["iteration"], False
            if self.critic_network == "player_hl" and (
                checkpoint.get("critic_version") != PLAYER_CRITIC_VERSION
                or checkpoint.get("critic_hl_bins") != self.critic.num_bins
                or checkpoint.get("critic_hl_bounds")
                != [self.critic.v_min, self.critic.v_max]
            ):
                return checkpoint["iteration"], False
            self.critic.load_state_dict(checkpoint["critic"])
            self.critic_optimizer.load_state_dict(checkpoint["critic_optimizer"])
            return checkpoint["iteration"], True

        self.actor.load_state_dict(checkpoint.get("state_dict", checkpoint))
        return _checkpoint_iter(path), False

    def init_from(self, path: str | Path) -> bool:
        """Start a new run from the weights of another model, which may
        predate trading: `path` is a training state or an actor checkpoint.
        Returns whether the critic was copied too.

        Why: a trading game takes over three times the decisions of a game
        without trades, most of them about trades, so a trading run started
        from scratch gets about a third of the board-play practice per
        iteration. The trading runs of 2026-12-17 and 12-18 ended about 150
        Elo below the best actors that never trade. Starting from one of
        those keeps its board play and leaves only trading to learn.

        What is copied and what starts fresh:
        - Everything the donor has is copied. Global features it never read
          get zero weights (see `_adopt_weights`), so on states it knew the
          new networks compute what the donor did.
        - A donor that never traded has no InitiateTrade logit: it starts
          INIT_TRADE_LOGIT_OFFSET below EndTurn's. The trade head and the
          partner-selection logits start at their fresh values.
        - The critic is copied from a training state when it is the same
          kind (privileged or not, same width). Otherwise it starts fresh,
          and its first advantages are noise.
        - Both optimizers start fresh and the run starts at iteration 0.

        Unlike `load_checkpoint`, this never continues the donor's run."""
        if self.network != "graph":
            raise ValueError("init_from only applies to graph networks")
        path = Path(path)
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        donor_actor = checkpoint.get("actor", checkpoint.get("state_dict"))
        if checkpoint.get("network", "ff") != "graph" or donor_actor is None:
            raise ValueError(f"{path} is not a graph checkpoint")
        _reject_global_fusion(checkpoint, path)
        _reject_adaln(checkpoint, path)
        donor_layers = checkpoint.get("num_layers", NUM_LAYERS)
        if donor_layers != self.actor_layers:
            raise ValueError(
                f"{path} has a {donor_layers}-layer actor, but this run uses "
                f"{self.actor_layers}; pass --actor-layers {donor_layers}"
            )
        donor_len = checkpoint.get("state_len", ACTOR_INPUT_SIZE)
        if donor_len not in LOADABLE_STATE_LENS or donor_len > self.state_len:
            raise ValueError(
                f"{path} was trained on a {donor_len}-float state, which this "
                f"run's {self.state_len} floats don't start with"
            )
        donor_actions = checkpoint.get("num_actions", LEGACY_NUM_ACTIONS)
        if donor_actions not in (ACTOR_OUTPUT_SIZE, PRE_TRADE_NUM_ACTIONS):
            raise ValueError(
                f"{path} outputs {donor_actions} actions; only actors with "
                f"{PRE_TRADE_NUM_ACTIONS} or {ACTOR_OUTPUT_SIZE} can start a run"
            )
        trades = donor_actions == ACTOR_OUTPUT_SIZE
        if trades and checkpoint.get("direct_offers", False) != self.direct_offers:
            # The offer scores were learned in a different phase.
            raise ValueError(
                f"{path} was trained with direct_offers="
                f"{checkpoint.get('direct_offers', False)}, but this run uses "
                f"direct_offers={self.direct_offers}"
            )

        split = self.actor_head == "entity-trade-split"
        if split and trades and checkpoint.get("actor_head") == "entity-trade-shared":
            donor_actor = _split_trade_weights(donor_actor)
        fresh = _adopt_weights(self.actor, donor_actor, path)
        # Only a head the donor lacks may start fresh: anything else missing
        # means a different architecture.
        allowed = "trade_branch." if split and not trades else "trade_head."
        missing = [name for name in fresh if not name.startswith(allowed)]
        if missing:
            raise ValueError(f"{path} lacks actor weights: {missing}")
        if not trades:
            # Pooled rows follow the action order without the robber moves:
            # [180, 185) discards, then [204, 302).
            def row(action: int) -> int:
                return action - OTHER_ACTIONS_START - NUM_TILES

            board = self.actor.pooled_head[-1]
            if split:
                # Start from the same features as EndTurn. The new projection
                # can learn the extra global inputs while board play is frozen.
                branch = self.actor.trade_branch
                branch.project.load_state_dict(self.actor.pooled_head[0].state_dict())
                readout, gate = branch.readout, 0
            else:
                readout, gate = board, row(INITIATE_TRADE)
            with torch.no_grad():
                readout.weight[gate] = board.weight[row(END_TURN)]
                readout.bias[gate] = board.bias[row(END_TURN)] + INIT_TRADE_LOGIT_OFFSET

        config = checkpoint.get("config") or {}
        donor_privileged = checkpoint.get(
            "critic_privileged", config.get("critic_privileged", False)
        )
        donor_critic_network = checkpoint.get(
            "critic_network", checkpoint.get("network", "ff")
        )
        default_donor_critic_width = (
            PLAYER_CRITIC_HIDDEN_SIZE
            if donor_critic_network == "player_hl"
            else HIDDEN_SIZE
        )
        if (
            "critic" not in checkpoint
            or donor_critic_network != self.critic_network
            or donor_privileged != self.critic_privileged
            or (
                self.critic_network == "multi_graph"
                and (
                    checkpoint.get("critic_player_hidden_size") != PLAYER_HIDDEN_SIZE
                    or checkpoint.get("critic_version") != MULTI_GRAPH_CRITIC_VERSION
                )
            )
            or (
                self.critic_network == "player_hl"
                and (
                    checkpoint.get("critic_version") != PLAYER_CRITIC_VERSION
                    or checkpoint.get("critic_hl_bins") != self.critic.num_bins
                    or checkpoint.get("critic_hl_bounds")
                    != [self.critic.v_min, self.critic.v_max]
                )
            )
            or checkpoint.get("critic_hidden_size", default_donor_critic_width)
            != self.critic_hidden_size
        ):
            return False
        fresh = _adopt_weights(
            self.critic,
            checkpoint["critic"],
            path,
            private_inputs=PRIVILEGED_LEN if self.critic_privileged else 0,
        )
        if fresh:
            raise ValueError(f"{path} lacks critic weights: {fresh}")
        return True

    # Collection never backpropagates, so skip building autograd graphs.
    @torch.no_grad()
    def observe(self, steps: int):
        for _ in tqdm(range(steps), desc="observe", leave=False):
            offer_mask = self._two_step_offers()
            (
                states,
                players,
                actions,
                log_probs,
                rewards,
                game_ended_mask,
                masks,
                entropy,
                privileged,
                offer_entropies,
                roles,
            ) = self._step(offer_mask)

            if roles is not None:
                self.buf_roles.append(roles)
            self.buf_states.append(states)
            if privileged is not None:
                self.buf_privileged.append(privileged)
            self.buf_players.append(players)
            self.buf_actions.append(actions)
            self.buf_entropies.append(entropy)
            if offer_entropies is not None:
                self.buf_offer_entropies.append(offer_entropies)
            self.buf_log_probs.append(log_probs)
            self.buf_rewards.append(rewards)
            self.buf_game_ended_mask.append(game_ended_mask)
            self.buf_masks.append(masks)
            if offer_mask is not None:
                self.buf_offer_masks.append(offer_mask)

    @torch.no_grad()
    def _score_values(
        self,
        flat_states: torch.Tensor,
        flat_privileged: torch.Tensor | None,
        batch_size: int = VALUE_BATCH_SIZE,
    ) -> torch.Tensor:
        """Score every collected state with the fixed pre-update critic."""
        n = flat_states.shape[0]
        values = torch.empty(n, device=flat_states.device, dtype=torch.float32)
        for start in range(0, n, batch_size):
            end = start + batch_size
            states = flat_states[start:end]
            if self.critic_privileged:
                assert flat_privileged is not None
                states = torch.cat([states, flat_privileged[start:end]], dim=-1)
            values[start:end] = self._critic(states).squeeze(-1)
        return values

    def train(self, mini_batch_size: int, micro_batch_size: int | None = None):
        """One PPO update on the collected buffer.

        mini_batch_size: samples per optimizer step.
        micro_batch_size: samples per forward/backward pass, at most
            mini_batch_size (default: the same, i.e. no accumulation). Each
            minibatch is split into micro-batches whose gradients add up in
            `.grad` before the single optimizer step (gradient accumulation).
            Only one micro-batch's activations are in memory at a time, so a
            4096 update fits in the memory of a 1024 one. The step is the same
            as one 4096 forward/backward (up to float rounding): every loss
            here is a per-sample mean, so each micro-batch's mean is weighted
            by its share of the minibatch, and the advantages are normalized
            over the whole buffer, not per minibatch.

        Bigger minibatches mean fewer, less noisy steps per iteration. With a
        fixed buffer, 4096 instead of 1024 is 4x fewer actor steps per pass,
        each averaging 4x more samples, so the policy drifts less from the one
        that collected the data (lower KL and clip_frac per iteration).
        """
        micro_batch_size = micro_batch_size or mini_batch_size
        if not 1 <= micro_batch_size <= mini_batch_size:
            raise ValueError(
                f"micro_batch_size={micro_batch_size} must be between 1 and "
                f"mini_batch_size={mini_batch_size}"
            )
        T = len(self.buf_states)
        B = self.buf_states[0].shape[0]

        # Stack (T, B, ...) rollout buffers and merge time and game dims into
        # (T * B, ...) in (t, b) order; `.view(T, B)` reverses this below.
        # Release the per-step lists right away so both copies don't sit in
        # VRAM during value scoring and updates.
        flat_log_probs_old = torch.stack(self.buf_log_probs).flatten(0, 1)
        # Categorical validation would sync twice per step. Check the sampled
        # log probabilities once per rollout before consuming any buffers.
        if not torch.isfinite(flat_log_probs_old).all():
            raise ValueError("Non-finite action log probabilities in PPO rollout")
        self.buf_log_probs.clear()

        flat_states = torch.stack(self.buf_states).flatten(0, 1)
        self.buf_states.clear()

        flat_privileged = (
            torch.stack(self.buf_privileged).flatten(0, 1)
            if self._collect_privileged
            else None
        )
        self.buf_privileged.clear()

        flat_mask = torch.stack(self.buf_masks).flatten(0, 1)
        self.buf_masks.clear()

        flat_offer_mask = (
            torch.stack(self.buf_offer_masks).flatten(0, 1)
            if self.buf_offer_masks
            else None
        )
        self.buf_offer_masks.clear()

        actions = torch.stack(self.buf_actions)
        self.buf_actions.clear()

        diagnostics = rollout_metrics(
            actions,
            flat_mask,
            torch.stack(self.buf_entropies),
            torch.as_tensor(self.engine.get_action_mask(), device=DEVICE),
            torch.as_tensor(np.asarray(self.buf_game_ended_mask), device=DEVICE),
            self.game_turns,
            offer_entropy=(
                torch.stack(self.buf_offer_entropies) if self.direct_offers else None
            ),
        )
        self.buf_entropies.clear()
        self.buf_offer_entropies.clear()

        # Score the collected states with the fixed critic in large chunks
        # instead of once per collection step.
        values = self._score_values(flat_states, flat_privileged).view(T, B)

        # Both return estimators use the same per-player reward intervals.
        intervals = self._decision_intervals(actions)
        mc_returns = torch.from_numpy(self.compute_discounted_rewards(intervals)).to(
            DEVICE
        )

        # `returns` are the critic's targets: lambda-returns for GAE, discounted
        # returns for Monte Carlo.
        if self.advantage == "gae":
            advantages, returns = self.compute_gae(
                values.cpu().numpy(), self.gae_lambda, intervals=intervals
            )
            advantages = torch.from_numpy(advantages).to(DEVICE)
            returns = torch.from_numpy(returns).to(DEVICE)
        else:
            returns = mc_returns
            advantages = returns - values

        flat_winners = (
            torch.from_numpy(self.compute_winners()).to(DEVICE).flatten()
            if self._critic_with_winner is not None
            else None
        )

        self.buf_players.clear()
        self.buf_rewards.clear()
        self.buf_game_ended_mask.clear()

        # All moves count for timing, reward attribution and per-seat GAE.
        # Only learner decisions enter the statistics and optimizer passes.
        # Keep the large buffers in place and shuffle learner indices below.
        flat_returns = returns.flatten()
        learner_idx = None
        stats_advantages = advantages
        if self.buf_roles:
            from train.mixed_play import learner_indices

            learner_idx, counts = learner_indices(self.buf_roles, DEVICE)
            self.buf_roles.clear()
            diagnostics.update(counts)
            values = values.flatten()[learner_idx]
            returns = flat_returns[learner_idx]
            mc_returns = mc_returns.flatten()[learner_idx]
            stats_advantages = advantages.flatten()[learner_idx]

        # How much of the target variance the critic explained, using the
        # values predicted before training on this batch.
        # 1 = perfect, 0 = no better than predicting the mean. GAE targets are
        # built partly from the critic's own values, so against them this
        # flatters the critic and is not comparable across the two modes.
        explained_var = 1 - (returns - values).var() / (returns.var() + 1e-8)
        # The same against the Monte Carlo returns, which the critic cannot
        # influence: comparable across modes and runs. Equal to explained_var
        # in Monte Carlo mode.
        explained_var_mc = 1 - (mc_returns - values).var() / (mc_returns.var() + 1e-8)

        advantages = (advantages - stats_advantages.mean()) / (
            stats_advantages.std() + 1e-8
        )

        flat_actions = actions.flatten(0, 1)
        flat_advantages = advantages.flatten(0, 1)

        N = returns.numel()

        # Summed on the GPU and read once at the end: calling .item() per
        # minibatch makes the CPU wait for the GPU before it can queue the
        # next one.
        zero = torch.zeros((), device=DEVICE)
        sum_actor_loss = zero.clone()
        sum_belief_loss = zero.clone()
        sum_critic_loss = zero.clone()
        sum_winner_loss = zero.clone()
        sum_winner_valid = zero.clone()
        sum_entropy = zero.clone()
        sum_loss = zero.clone()
        sum_approx_kl = zero.clone()
        sum_clip_frac = zero.clone()
        # Gradient norms before clipping (see MAX_GRAD_NORM): the mean and max
        # over this iteration's steps, and the share of actor steps that were
        # clipped. A KL spike from one huge step shows up as a max far above
        # the mean. If nearly every step is clipped, the threshold is too low
        # and is acting as a lower learning rate.
        sum_actor_grad_norm = zero.clone()
        max_actor_grad_norm = zero.clone()
        sum_actor_clipped = zero.clone()
        sum_critic_grad_norm = zero.clone()
        max_critic_grad_norm = zero.clone()
        n_updates = 0
        n_critic_updates = 0

        for pass_ in tqdm(range(self.actor_passes), desc="train", leave=False):
            # The critic only trains on the first `critic_passes` passes.
            train_critic = pass_ < self.critic_passes
            # On the GPU, so indexing doesn't copy the indices over each time.
            perm = torch.randperm(N, device=DEVICE)
            if learner_idx is not None:
                perm = learner_idx[perm]
            for start in range(0, N, mini_batch_size):
                idx = perm[start : start + mini_batch_size]
                # A Python int (slicing is resolved on the CPU), so no GPU sync.
                mb_len = idx.shape[0]

                self.actor_optimizer.zero_grad()
                self.critic_optimizer.zero_grad()

                mb_valid_winners = (
                    (flat_winners[idx] != IGNORE_WINNER).sum().clamp_min(1)
                    if train_critic and flat_winners is not None
                    else None
                )

                # Gradient accumulation: forward/backward one micro-batch at a
                # time; .backward() adds into .grad, and the optimizers step
                # once below. With micro_batch_size == mini_batch_size this
                # loop runs once and is a plain minibatch update.
                for micro_start in range(0, mb_len, micro_batch_size):
                    micro_idx = idx[micro_start : micro_start + micro_batch_size]
                    # This micro-batch's share of the minibatch. Its losses
                    # are means over its own samples, so scaling each by its
                    # share and summing gives the mean over the minibatch,
                    # also when the last micro-batch is short.
                    weight = micro_idx.shape[0] / mb_len

                    mb_states = flat_states[micro_idx]
                    mb_privileged = (
                        flat_privileged[micro_idx]
                        if flat_privileged is not None
                        else None
                    )
                    mb_critic_states = (
                        torch.cat([mb_states, mb_privileged], dim=-1)
                        if self.critic_privileged
                        else mb_states
                    )
                    mb_mask = flat_mask[micro_idx]
                    mb_actions = flat_actions[micro_idx]
                    mb_log_probs_old = flat_log_probs_old[micro_idx]
                    mb_returns = flat_returns[micro_idx]
                    mb_advantages = flat_advantages[micro_idx]

                    # Computing the pi_theta (a_t | s_t) on the updated actor
                    mb_offers = (
                        flat_offer_mask[micro_idx] if flat_offer_mask is not None else None
                    )
                    actor_inputs = self._actor_inputs(mb_states, mb_mask, mb_offers)
                    if self._actor_with_belief is not None:
                        logits, pred_priv = self._actor_with_belief(*actor_inputs)
                        belief_loss = F.smooth_l1_loss(pred_priv, mb_privileged)
                    else:
                        logits = self._actor(*actor_inputs)
                        belief_loss = None
                    if self.direct_offers:
                        logits, offer_log_probs = fold_offers(logits, mb_mask)
                    else:
                        logits = logits.masked_fill(~mb_mask, -float("inf"))
                    dist = Categorical(logits=logits, validate_args=False)
                    logp_new = dist.log_prob(mb_actions)

                    # Compute pi_theta (a_t | s_t) / pi_theta_old (a_t | s_t)
                    ratio = torch.exp(logp_new - mb_log_probs_old)

                    unclipped = ratio * mb_advantages
                    clipped = (
                        torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon)
                        * mb_advantages
                    )

                    # Minimize the PPO-Clip objective.
                    actor_loss = -torch.min(unclipped, clipped).mean()

                    entropy = dist.entropy()
                    if self.direct_offers:
                        p_trade, among_offers = offer_entropy(dist, offer_log_probs)
                        bonus = entropy_bonus(
                            entropy,
                            mb_actions,
                            self.trade_proposal_entropy_coef,
                            entropy_coef=self.entropy_coef,
                            p_trade=p_trade,
                            among_offers=among_offers,
                        )
                    else:
                        bonus = entropy_bonus(
                            entropy,
                            mb_actions,
                            self.trade_proposal_entropy_coef,
                            entropy_coef=self.entropy_coef,
                        )
                    loss = actor_loss - bonus
                    if belief_loss is not None:
                        loss = loss + self.belief_loss_coef * belief_loss
                        sum_belief_loss += belief_loss.detach() * weight
                    winner_term = None
                    if train_critic:
                        # Value function fitting: HL-Gauss cross-entropy for
                        # `player_hl`, or scalar MSE (+ optional 4-player
                        # winner aux head on `multi_graph` critics).
                        if self._critic_logits is not None:
                            assert isinstance(self.critic, PlayerHLGaussCritic)
                            bin_logits = self._critic_logits(mb_critic_states)
                            critic_loss = hl_gauss_loss(
                                bin_logits,
                                mb_returns,
                                self.critic.bin_edges,
                                self.critic.sigma,
                            )
                            loss = loss + critic_loss
                        elif self._critic_with_winner is not None:
                            pred_values, winner_logits = self._critic_with_winner(
                                mb_critic_states
                            )
                            assert flat_winners is not None and mb_valid_winners is not None
                            mb_winners = flat_winners[micro_idx]
                            winner_per_sample = F.cross_entropy(
                                winner_logits,
                                mb_winners,
                                ignore_index=IGNORE_WINNER,
                                reduction="none",
                                label_smoothing=WINNER_LABEL_SMOOTHING,
                            )
                            winner_term = winner_per_sample.sum() / mb_valid_winners
                            sum_winner_loss += winner_per_sample.sum().detach()
                            sum_winner_valid += (
                                mb_winners != IGNORE_WINNER
                            ).sum().detach()
                            critic_loss = (
                                (pred_values.squeeze(-1) - mb_returns) ** 2
                            ).mean()
                            loss = loss + 0.5 * critic_loss
                        else:
                            pred_values = self._critic(mb_critic_states)
                            critic_loss = (
                                (pred_values.squeeze(-1) - mb_returns) ** 2
                            ).mean()
                            loss = loss + 0.5 * critic_loss

                    step_loss = loss * weight
                    if winner_term is not None:
                        step_loss = step_loss + self.winner_loss_coef * winner_term
                    step_loss.backward()

                    # Metrics: weighted the same way, so each update adds its
                    # minibatch mean, and the logged value is the average over
                    # updates as before.
                    if train_critic:
                        sum_critic_loss += critic_loss.detach() * weight
                    sum_actor_loss += actor_loss.detach() * weight
                    sum_entropy += entropy.detach().mean() * weight
                    sum_loss += step_loss.detach()

                    # How far this update moved the policy: KL(old || new)
                    # estimated as E[(r - 1) - log r], and the share of
                    # samples where the ratio left the clip range.
                    with torch.no_grad():
                        log_ratio = logp_new - mb_log_probs_old
                        sum_approx_kl += ((ratio - 1) - log_ratio).mean() * weight
                        sum_clip_frac += (
                            (ratio - 1).abs() > self.clip_epsilon
                        ).float().mean() * weight

                # The gradient of the whole minibatch is complete here (all
                # micro-batches added up), so the norm is the minibatch's, the
                # same with or without accumulation. Clipped per network: the
                # critic's gradient is typically much larger than the actor's
                # and would otherwise dominate a joint norm.
                actor_grad_norm = self._clip_gradients(self.actor)
                sum_actor_grad_norm += actor_grad_norm
                max_actor_grad_norm = torch.maximum(
                    max_actor_grad_norm, actor_grad_norm
                )
                if self.max_grad_norm is not None:
                    sum_actor_clipped += (actor_grad_norm > self.max_grad_norm).float()
                self.actor_optimizer.step()
                if self.actor_weight_decay:
                    self._decay_actor_weights()
                if train_critic:
                    critic_grad_norm = self._clip_gradients(self.critic)
                    sum_critic_grad_norm += critic_grad_norm
                    max_critic_grad_norm = torch.maximum(
                        max_critic_grad_norm, critic_grad_norm
                    )
                    self.critic_optimizer.step()
                    if self.critic_weight_decay:
                        self._decay_critic_weights()
                    n_critic_updates += 1
                n_updates += 1

        return {
            "loss": sum_loss.item() / n_updates,
            "actor_loss": sum_actor_loss.item() / n_updates,
            "critic_loss": sum_critic_loss.item() / n_critic_updates,
            "entropy": sum_entropy.item() / n_updates,
            "return_mean": returns.mean().item(),
            "return_std": returns.std().item(),
            "value_mean": values.mean().item(),
            "value_std": values.std().item(),
            "explained_var": explained_var.item(),
            "explained_var_mc": explained_var_mc.item(),
            "approx_kl": sum_approx_kl.item() / n_updates,
            "clip_frac": sum_clip_frac.item() / n_updates,
            "actor_grad_norm": sum_actor_grad_norm.item() / n_updates,
            "actor_grad_norm_max": max_actor_grad_norm.item(),
            "actor_grad_clipped": sum_actor_clipped.item() / n_updates,
            "critic_grad_norm": sum_critic_grad_norm.item() / n_critic_updates,
            "critic_grad_norm_max": max_critic_grad_norm.item(),
            "actor_weight_norm": self.actor_weight_norm(),
            **(
                {"belief_loss": sum_belief_loss.item() / n_updates}
                if self._actor_with_belief is not None
                else {}
            ),
            **(
                {
                    "winner_loss": (
                        sum_winner_loss / sum_winner_valid.clamp_min(1)
                    ).item()
                }
                if self._critic_with_winner is not None
                else {}
            ),
            **diagnostics,
        }

    @torch.no_grad()
    def _decay_actor_weights(self) -> None:
        """Shrink each active group's matrices at its own learning rate."""
        for group, matrices in zip(self.actor_optimizer.param_groups, self._decayed_params):
            if group["lr"]:
                torch._foreach_mul_(matrices, 1 - group["lr"] * self.actor_weight_decay)

    @torch.no_grad()
    def _decay_critic_weights(self) -> None:
        """Shrink the critic's 2D+ weight matrices at the critic learning rate."""
        lr = self.critic_lr
        if lr and self._decayed_critic_params:
            torch._foreach_mul_(
                self._decayed_critic_params, 1 - lr * self.critic_weight_decay
            )

    @torch.no_grad()
    def actor_weight_norm(self) -> float:
        """L2 norm of all the actor's parameters together."""
        return torch.linalg.vector_norm(
            torch.stack([torch.linalg.vector_norm(p) for p in self.actor.parameters()])
        ).item()

    def _clip_gradients(self, network: nn.Module) -> torch.Tensor:
        """Scale `network`'s gradients down to `max_grad_norm` if their total
        norm is above it (see MAX_GRAD_NORM). Returns the norm before clipping,
        as a GPU tensor (no sync). With clipping off, only measures it."""
        params = [p for p in network.parameters() if p.grad is not None]
        if self.max_grad_norm is None:
            return torch.nn.utils.get_total_norm([p.grad for p in params])
        return torch.nn.utils.clip_grad_norm_(params, self.max_grad_norm)

    def _decision_intervals(
        self, actions: torch.Tensor | None = None
    ) -> _DecisionIntervals:
        """Group rewards between decisions, measuring time in completed turns.

        Each EndTurn advances every player's clock after its immediate reward.
        Answering an offer or discarding changes the actor without advancing
        time. A seat can also go several turns without a decision.
        """
        players = np.asarray(self.buf_players)
        ended = np.asarray(self.buf_game_ended_mask, dtype=bool)
        if actions is None:
            actions = torch.stack(self.buf_actions)
        end_turn = (actions == END_TURN).cpu().numpy()
        T, B = players.shape
        gamma = (self.discount_factor ** np.arange(T + 1)).astype(np.float32)
        rewards = np.empty((T, B), dtype=np.float32)
        turns = np.empty((T, B), dtype=np.int32)

        # One pending decision per game and seat. A reward on another
        # player's turn gets the discount at the time it was earned.
        previous = np.full((B, 4), -1, dtype=np.int32)
        accum = np.zeros((B, 4), dtype=np.float32)
        elapsed = np.zeros((B, 4), dtype=np.int32)
        batch = np.arange(B)

        def finish(b, p):
            rows = previous[b, p]
            rewards[rows, b] = accum[b, p]
            turns[rows, b] = elapsed[b, p]
            accum[b, p] = 0
            elapsed[b, p] = 0
            previous[b, p] = -1

        for i, p in enumerate(players):
            seen = previous[batch, p] >= 0
            finish(batch[seen], p[seen])
            previous[batch, p] = i

            # As before, rewards before a seat's first decision in the
            # buffer go to that decision. Its clock starts when it acts.
            accum += self.buf_rewards[i] * gamma[elapsed]
            elapsed += end_turn[i, :, None] & (previous >= 0)

            if ended[i].any():
                finish(*np.where(ended[i, :, None] & (previous >= 0)))
                # Clear rewards even for seats that never acted in this game.
                accum[ended[i]] = 0

        finish(*np.where(previous >= 0))
        return _DecisionIntervals(rewards, turns, gamma[turns])

    def compute_rewards(self) -> np.ndarray:
        """Discounted rewards up to each acting player's next decision."""
        return self._decision_intervals().rewards

    def compute_discounted_rewards(
        self, intervals: _DecisionIntervals | None = None
    ) -> np.ndarray:
        """Monte Carlo returns through the game end or rollout cutoff."""
        if intervals is None:
            intervals = self._decision_intervals()
        players = np.asarray(self.buf_players)
        ended = np.asarray(self.buf_game_ended_mask, dtype=bool)
        T, B = players.shape
        returns = np.empty_like(intervals.rewards)
        future = np.zeros((B, 4), dtype=np.float32)
        batch = np.arange(B)

        for i in reversed(range(T)):
            future[ended[i]] = 0
            p = players[i]
            returns[i] = (
                intervals.rewards[i] + intervals.discounts[i] * future[batch, p]
            )
            future[batch, p] = returns[i]

        return returns

    def compute_winners(self) -> np.ndarray:
        """For each buffered decision `(t, b)`, return the eventual winner of
        that game rotated to the acting player's perspective (`0` = acting
        player, `1..3` = next seats in turn order), or `IGNORE_WINNER` if the
        game did not finish before the rollout cutoff."""
        players = np.asarray(self.buf_players, dtype=np.int64)
        ended = np.asarray(self.buf_game_ended_mask, dtype=bool)
        rewards = np.asarray(self.buf_rewards, dtype=np.float32)
        T, B = players.shape
        winners = np.full((T, B), IGNORE_WINNER, dtype=np.int64)
        current = np.full(B, IGNORE_WINNER, dtype=np.int64)

        for i in reversed(range(T)):
            if ended[i].any():
                step_end = ended[i]
                has_win = step_end & (rewards[i].max(axis=1) > 0)
                current = np.where(step_end, IGNORE_WINNER, current)
                current = np.where(has_win, rewards[i].argmax(axis=1), current)
            known = current >= 0
            if known.any():
                winners[i, known] = (current[known] - players[i, known]) % 4

        return winners

    def compute_gae(
        self,
        values: np.ndarray,
        gae_lambda: float = GAE_LAMBDA,
        *,
        intervals: _DecisionIntervals | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return advantages and critic targets, each shaped (steps, games).

        For d completed turns up to the same player's next decision,

            delta = R + gamma**d * V_next - V
            A     = delta + (gamma * lambda)**d * A_next

        R discounts each intervening reward by its own elapsed turns. When
        d is zero both multipliers are one, even for lambda = 0. At a rollout
        cutoff, bootstrap from the seat's own last value as before, discounted
        only by the turns that elapsed from its decision to the cutoff.
        """
        if intervals is None:
            intervals = self._decision_intervals()
        T, B = values.shape
        players = np.asarray(self.buf_players)
        ended = np.asarray(self.buf_game_ended_mask, dtype=bool)
        trace = intervals.discounts * np.power(
            gae_lambda, intervals.turns, dtype=np.float32
        )
        advantages = np.empty_like(intervals.rewards)
        next_value = np.zeros((B, 4), dtype=np.float32)
        next_advantage = np.zeros((B, 4), dtype=np.float32)
        bootstrap = np.ones((B, 4), dtype=bool)
        batch = np.arange(B)

        for i in reversed(range(T)):
            # A terminal transition has no continuation for any seat. Only
            # the unfinished game at the end of each slot can bootstrap.
            if ended[i].any():
                next_value[ended[i]] = 0
                next_advantage[ended[i]] = 0
                bootstrap[ended[i]] = False

            p = players[i]
            v = values[i]
            v_next = np.where(bootstrap[batch, p], v, next_value[batch, p])
            delta = intervals.rewards[i] + intervals.discounts[i] * v_next - v
            advantages[i] = delta + trace[i] * next_advantage[batch, p]

            next_value[batch, p] = v
            next_advantage[batch, p] = advantages[i]
            bootstrap[batch, p] = False

        return advantages, advantages + values

    def _play_eval(
        self,
        num_matches: int,
        opponent_actor: nn.Module | None,
        desc: str,
    ) -> dict[str, float]:
        return play_matches(self.match_actor, opponent_actor, num_matches, desc)

    def validate(
        self,
        current_iter: int,
        num_matches_random: int = 100,
        num_matches_checkpoint: int = 200,
        checkpoint_dir: str | Path = "checkpoints",
        checkpoint_step: int = 10,
        baseline_checkpoint: str | Path | None = None,
    ) -> dict[str, float]:
        """Validate the trained actor against a random agent and past
        checkpoints at 75% and 50% of `current_iter` (each floored to a
        multiple of `checkpoint_step`). Plays `num_matches_random` against the
        random agent and `num_matches_checkpoint` per checkpoint opponent.

        If `baseline_checkpoint` is given, also plays `num_matches_checkpoint`
        games against it with two trained seats and two baseline seats, so
        parity is a 50% win rate (a win for either trained seat counts). This
        compares runs, e.g. graph vs feed-forward; the other numbers only
        compare a run with itself. NaN if not given.

        Up to 2026-11-07 this was one trained seat vs three baseline seats
        (`*_vs_baseline` columns, parity 25%). The lone seat there loses a few
        points to whichever policy holds the other three seats, whatever their
        strength, so 2 vs 2 measures strength more fairly. The new columns are
        named `*_vs_baseline_2v2` so the two are never mixed up.

        Results are cached by target iter so duplicates aren't re-run:
        percentages that floor to the same checkpoint share a single eval.
        A percentage that floors to 0 falls back to the random agent and is
        re-run at `num_matches_checkpoint` so its sample size matches the
        other checkpoint comparisons. Win rate / avg steps are NaN if a
        positive target's checkpoint is missing."""
        checkpoint_dir = Path(checkpoint_dir)
        out: dict[str, float] = {}

        random_metrics = self._play_eval(
            num_matches_random, opponent_actor=None, desc="validate vs random"
        )
        out["win_rate_vs_random"] = random_metrics["win_rate"]
        out["avg_steps_vs_random"] = random_metrics["avg_steps"]
        out["avg_vp_vs_random"] = random_metrics["avg_vp"]
        out["avg_opp_vp_vs_random"] = random_metrics["avg_opp_vp"]

        cache: dict[int, dict[str, float]] = {}

        for pct, label in [(0.75, "75"), (0.5, "50")]:
            target_iter = int(pct * current_iter)
            target_iter = (target_iter // checkpoint_step) * checkpoint_step

            if target_iter not in cache:
                if target_iter == 0:
                    cache[target_iter] = self._play_eval(
                        num_matches_checkpoint,
                        opponent_actor=None,
                        desc=f"validate vs {label}% (random)",
                    )
                else:
                    ckpt_path = checkpoint_dir / f"actor_iter_{target_iter}.pt"
                    if not ckpt_path.exists():
                        cache[target_iter] = {
                            "win_rate": float("nan"),
                            "avg_steps": float("nan"),
                            "avg_vp": float("nan"),
                            "avg_opp_vp": float("nan"),
                        }
                    else:
                        opponent = load_actor(ckpt_path, DEVICE)
                        cache[target_iter] = self._play_eval(
                            num_matches_checkpoint,
                            opponent_actor=opponent,
                            desc=f"validate vs {label}% (iter {target_iter})",
                        )

            metrics = cache[target_iter]
            out[f"win_rate_vs_{label}"] = metrics["win_rate"]
            out[f"avg_steps_vs_{label}"] = metrics["avg_steps"]
            out[f"avg_vp_vs_{label}"] = metrics["avg_vp"]
            out[f"avg_opp_vp_vs_{label}"] = metrics["avg_opp_vp"]

        if baseline_checkpoint is not None:
            metrics = play_matches(
                self.match_actor,
                load_actor(baseline_checkpoint, DEVICE),
                num_matches_checkpoint,
                desc="validate 2 vs 2 baseline",
                num_seats=2,
            )
        else:
            metrics = dict.fromkeys(
                ("win_rate", "avg_steps", "avg_vp", "avg_opp_vp"), float("nan")
            )
        out["win_rate_vs_baseline_2v2"] = metrics["win_rate"]
        out["avg_steps_vs_baseline_2v2"] = metrics["avg_steps"]
        out["avg_vp_vs_baseline_2v2"] = metrics["avg_vp"]
        out["avg_opp_vp_vs_baseline_2v2"] = metrics["avg_opp_vp"]

        return out

    def _two_step_offers(self) -> torch.Tensor | None:
        if self.network == "multi_graph" and not self.direct_offers:
            return torch.as_tensor(legal_offer_mask(self.engine), device=DEVICE)
        return None

    def _actor_inputs(self, states, masks, two_step_offers):
        # Use identical offer context at collection and when recomputing log
        # probabilities. The normal two-step mask hides offers until initiation.
        if self.network != "multi_graph":
            return (states,)
        offers = masks[:, TRADE_OFFERS] if self.direct_offers else two_step_offers
        assert offers is not None
        return states, offers

    def step(self):
        return self._step(self._two_step_offers())[:-1]

    def _step(self, two_step_offers: torch.Tensor | None):
        if self._collect_privileged:
            states, players, privileged = self.engine.state_with_privileged()
        else:
            states, players = self.engine.state()

        # (batch_size, NUM_ACTIONS) bool. With direct offers the main phase
        # lists the legal offers instead of InitiateTrade (see DIRECT_OFFERS).
        masks = (
            torch.from_numpy(
                self.engine.get_action_mask(direct_offers=self.direct_offers)
            )
            .bool()
            .to(DEVICE)
        )

        # Cut the public state before appending private features and buffering
        # it. Otherwise the critic would read the extra board features instead.
        public = np.ascontiguousarray(states[:, : self.state_len])
        state_tensor = torch.from_numpy(public).float().to(DEVICE)
        logits = self._rollout_actor(
            *self._actor_inputs(state_tensor, masks, two_step_offers)
        )
        roles = None
        if self.mixed_play is not None and self.mixed_play.active is not None:
            logits, roles = self.mixed_play.route(logits, state_tensor, masks, players)

        # Set invalid actions to -inf.
        if self.direct_offers:
            logits, offer_log_probs = fold_offers(logits, masks)
        else:
            logits[~masks] = -float("inf")
        dist = Categorical(logits=logits, validate_args=False)

        # (batch_size,)
        actions = dist.sample()
        log_probs = dist.log_prob(actions)
        entropy = dist.entropy()
        offer_entropies = None
        if self.direct_offers:
            # Logged as the two decisions the row replaces: the main-phase
            # choice and the choice among offers.
            p_trade, offer_entropies = offer_entropy(dist, offer_log_probs)
            entropy = entropy - p_trade * offer_entropies

        if self._collect_privileged:
            privileged = torch.from_numpy(privileged).to(DEVICE)
        else:
            privileged = None

        rewards, game_ended_mask, _ = self.engine.step(actions.cpu().numpy())
        if roles is not None:
            self.mixed_play.advance(game_ended_mask)
        rewards = scale_vp_rewards(rewards, game_ended_mask, self.vp_reward_scale)

        return (
            state_tensor,
            players,
            actions,
            log_probs,
            rewards,
            game_ended_mask,
            masks,
            entropy,
            privileged,
            offer_entropies,
            roles,
        )
