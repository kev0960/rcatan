import argparse
import csv
import json
import os
import subprocess
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import torch
from tqdm import tqdm

from train.actor.build import (
    ACTOR_HEADS,
    DEFAULT_ACTOR_HEAD,
    DEFAULT_NETWORK,
    LEGACY_ACTOR_HEAD,
    MULTI_GRAPH_HEAD_DIM,
    NETWORKS,
)
from train.actor.entity_graph_encoder import NUM_LAYERS as MULTI_GRAPH_NUM_LAYERS
from train.config import confirm_run, parse_experiment
from train.critic.build import CRITIC_NETWORKS
from train.critic.player_hl_gauss_critic import (
    PLAYER_CRITIC_HIDDEN_SIZE,
    PLAYER_CRITIC_WEIGHT_DECAY,
)
from train.mixed_play import MIX_METRICS, MixedTables, resolve_mix, table_counts
from train.ppo import (
    ACTOR_PASSES,
    ACTOR_WEIGHT_DECAY,
    ADVANTAGES,
    BELIEF_LOSS_COEF,
    CRITIC_LR_SCALE,
    CRITIC_PASSES,
    CRITIC_PRIVILEGED,
    DEFAULT_ADVANTAGE,
    DIRECT_OFFERS,
    DISCOUNT_FACTOR,
    ENTROPY_COEF,
    EPSILON,
    GAE_LAMBDA,
    LEARNING_RATE,
    MAX_GRAD_NORM,
    MULTI_GRAPH_CRITIC_WEIGHT_DECAY,
    PPO,
    TRAINING_STATE,
    WINNER_LOSS_COEF,
    ResumeCheckpoint,
    find_resume_checkpoint,
    read_resume_checkpoint,
    vp_reward_scale,
)
from train.shared.road_graph_encoder import (
    HIDDEN_SIZE,
    MULTI_GRAPH_HIDDEN_SIZE,
    NUM_HEADS,
    NUM_LAYERS,
)
from train.shared.state_action_layout import GLOBAL_DIM, TRAINING_STATE_LENS, global_dim
from train.trade_metrics import ROLLOUT_METRICS
from train.trade_schedule import TradeStage, resolve_trade_stages, trade_rates

BATCH_SIZE = 64
SEED = 42
NUM_STEPS = 3000
NUM_ITERATIONS = 300
MINI_BATCH_SIZE = 1024
LR_DECAYS = ("constant", "linear")
# Floor for single-rate training. Staged runs specify both rates directly.
ACTOR_LR_MIN = 3e-5
# Runs from before --critic-lr-scale trained the critic at the actor's rate.
LEGACY_CRITIC_LR_SCALE = 1.0
VALIDATE_EVERY = 10
# Keep the full training state (actor, critic and optimizers) of every
# 500th iteration as `train_iter_N.pt`, so a run can be resumed from an
# earlier point: `train_latest.pt` only ever holds the newest one. About
# 9 MB each for the graph network. A multiple of VALIDATE_EVERY, so each
# snapshot has a validation row and an `actor_iter_N.pt` beside it.
SNAPSHOT_EVERY = 500
VALIDATE_MATCHES_RANDOM = 100
VALIDATE_MATCHES_CHECKPOINT = 200
LOG_DIR = Path("logs")
RUN_TIMESTAMP = datetime.now().strftime("%Y%m%d-%H%M%S")
CHECKPOINT_ROOT = Path("checkpoints")
# The run's settings, in its checkpoint dir.
RUN_CONFIG = "config.json"
# Actor checkpoint from another run to play head-to-head during validation,
# e.g. the feed-forward baseline when training the graph network.
BASELINE_CHECKPOINT = os.environ.get("CATAN_BASELINE_CHECKPOINT")


def _open_csv(path: Path, header: list[str]):
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    f = path.open("w", newline="", buffering=1)
    writer = csv.writer(f)
    writer.writerow(header)
    f.flush()
    return f, writer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m train", allow_abbrev=False)
    parser.add_argument("--config", type=Path, metavar="FILE.json",
                        help="load training settings from JSON. Explicit flags override the file")
    parser.add_argument("-y", "--yes", action="store_true",
                        help="start without prompting after printing the resolved training plan")
    parser.add_argument(
        "--network",
        choices=NETWORKS,
        help="actor (and default critic) architecture: graph (road-only graph "
        "attention), multi_graph (heterogeneous node/road/tile/player/resource "
        f"graph), or ff (feed-forward) (default: {DEFAULT_NETWORK}, or the "
        "resumed run's)",
    )
    parser.add_argument(
        "--critic-network",
        choices=CRITIC_NETWORKS,
        help="critic architecture: graph (road graph, default width 128), "
        "multi_graph (road graph plus board-grounded player embeddings), "
        "player_hl (player-centric 51-bin HL-Gauss critic with per-seat "
        f"threat attention, default width {PLAYER_CRITIC_HIDDEN_SIZE}), or ff. "
        "Changing it on a resumed run keeps the actor and starts the critic "
        "fresh (default: matches --network, or the resumed run's)",
    )
    parser.add_argument(
        "--hidden-size",
        type=int,
        help="entity width for --network multi_graph (also the default critic "
        f"width). Must be a positive multiple of {MULTI_GRAPH_HEAD_DIM} "
        f"(default: {MULTI_GRAPH_HIDDEN_SIZE}, or the resumed run's)",
    )
    parser.add_argument(
        "--global-features",
        type=int,
        choices=TRAINING_STATE_LENS,
        help="public global features shared by the graph actor and critic. "
        f"Training includes the trade features (default: {GLOBAL_DIM}).",
    )
    parser.add_argument(
        "--critic-hidden-size",
        type=int,
        help="width of the graph/multi_graph/player_hl critic encoder and value head. "
        f"Must be a positive multiple of {NUM_HEADS} (default: {HIDDEN_SIZE} for graph, "
        f"--hidden-size for multi_graph, {PLAYER_CRITIC_HIDDEN_SIZE} for player_hl, "
        "or the resumed run's)",
    )
    parser.add_argument(
        "--actor-layers",
        type=int,
        help="layers in the graph/multi_graph actor; the critic keeps "
        f"{NUM_LAYERS} (default: {NUM_LAYERS} for graph, "
        f"{MULTI_GRAPH_NUM_LAYERS} for multi_graph, or the resumed run's)",
    )
    parser.add_argument(
        "--actor-head",
        choices=ACTOR_HEADS,
        help="how the graph actor scores actions. entity-trade-shared uses "
        "the pooled hidden layer and a common evaluator for proposals and "
        "responses, with separate outputs. entity-trade-split gives all "
        "trading decisions their own branch. entity-trade scores proposals "
        "separately and uses the pooled head for responses. entity-robber: "
        "a road from its two end nodes, a settlement or city from its node, a robber move "
        "from its tile's six corners, everything else from a pooled board "
        "summary. entity: the same, but robber moves come from the pooled "
        "summary too (graph runs up to 2026-11-06). transformer: a board transformer over the node, "
        "road and global tokens, then learned action tokens that read the board "
        "through cross-attention; each logit is read from its action token. "
        "transformer-wired: the same, but each action token starts from the "
        "board tokens it acts on (its road and end nodes, its node, its tile's "
        "corners, or the global token). Both transformer heads are slower and "
        "run in bfloat16 on the GPU "
        f"(default: {DEFAULT_ACTOR_HEAD}, or the resumed run's)",
    )
    parser.add_argument(
        "--resume",
        metavar="RUN",
        help="continue a run: a run name under checkpoints/ or a run "
        "directory. Restores the actor, critic and optimizers from its "
        f"{TRAINING_STATE}; older runs without one restore only the actor "
        "from their newest actor_iter_N.pt. To go back to an earlier point, "
        "give one of the run's train_iter_N.pt snapshots (saved every "
        f"{SNAPSHOT_EVERY} iterations): training continues in the same run, "
        "so its later checkpoints are overwritten as it goes",
    )
    parser.add_argument(
        "--init-from",
        metavar="CHECKPOINT",
        help="start a new run from another model's weights: a run name under "
        f"checkpoints/, a run directory (its {TRAINING_STATE}, which holds the "
        "critic too) or a checkpoint file. The model may predate trading or "
        "read fewer global features; what it lacks starts fresh (see "
        "PPO.init_from). --actor-layers defaults to the model's. Optimizers "
        "and the iteration count start fresh; not with --resume",
    )
    parser.add_argument(
        "--staged-trading",
        action="store_true",
        help="start with --init-from and train a separate trading branch. "
        "Freeze board play for 500 iterations, then train jointly for 1000. "
        "Either stage flag enables this mode. Give 0 to skip a stage. "
        "Each LR accepts a constant or "
        "START:END for linear decay across that stage. The critic follows "
        "the trading LR. VP shaping defaults to zero.",
    )
    parser.add_argument(
        "--learn-trading",
        nargs="+",
        metavar="VALUE",
        help="ITERATIONS [TRADE_LR] with board play frozen (default 500 1e-4:6e-5)",
    )
    parser.add_argument(
        "--joint",
        nargs="+",
        metavar="VALUE",
        help="ITERATIONS [BOARD_LR TRADE_LR] for joint training "
        "(default 1000 3e-5 6e-5:3e-5)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        help="games played in parallel while collecting; each iteration "
        f"collects --batch-size x {NUM_STEPS} decisions (default: {BATCH_SIZE}, "
        "or the resumed run's)",
    )
    parser.add_argument(
        "--mixed-play",
        action=argparse.BooleanOptionalAction,
        help="train with one random frozen seat in some games. Any --mix-* "
        "option enables this. A resume keeps the saved settings by default.",
    )
    parser.add_argument(
        "--mix-after", type=int, metavar="N",
        help="start mixing after N completed iterations (default 1000)",
    )
    parser.add_argument(
        "--mix-fraction", type=float, metavar="F",
        help="target fraction of learner decisions from mixed games (default 0.30)",
    )
    parser.add_argument(
        "--mix-interval", type=int, metavar="N",
        help="draw an opponent every N iterations (default 25)",
    )
    parser.add_argument(
        "--mix-opponent", action="append", metavar="ACTOR.pt",
        help="external frozen actor to rotate alongside this run's history. "
        "Repeat for multiple actors. Use numbered actor checkpoints.",
    )
    parser.add_argument(
        "--mix-frozen-seats", type=int, choices=(1, 2, 3), metavar="K",
        help="frozen opponent seats per mixed table (1=3v1, 2=2v2, 3=1v3; default 1)",
    )
    parser.add_argument(
        "--mini-batch-size",
        type=int,
        help="samples per optimizer step. Bigger means fewer, less noisy "
        "updates per iteration, so the policy drifts less from the one that "
        "collected the data. Doesn't need to fit in GPU memory: see "
        f"--micro-batch-size (default: {MINI_BATCH_SIZE}, or the resumed run's)",
    )
    parser.add_argument(
        "--micro-batch-size",
        type=int,
        help="samples per forward/backward pass, at most --mini-batch-size. "
        "A smaller value splits each minibatch into micro-batches and adds up "
        "their gradients before one optimizer step (gradient accumulation): "
        "the same update with less GPU memory. E.g. --mini-batch-size 4096 "
        "--micro-batch-size 1024 updates on 4096 samples with the memory of "
        "1024 (default: the resumed run's, or --mini-batch-size, i.e. no "
        "accumulation)",
    )
    parser.add_argument(
        "--max-grad-norm",
        type=float,
        help="before each optimizer step, scale the actor's and the critic's "
        "gradients (separately) down to this total norm if they are above it; "
        "caps the size of any single update. 0 turns it off. Runs from before "
        f"2026-11-05 had none (default: {MAX_GRAD_NORM:g}, or the resumed run's)",
    )
    parser.add_argument(
        "--actor-passes",
        type=int,
        help="passes over each iteration's buffer for the actor "
        f"(default: {ACTOR_PASSES}, or the resumed run's)",
    )
    parser.add_argument(
        "--critic-passes",
        type=int,
        help="passes for the critic, at most --actor-passes (default: "
        + ", ".join(f"{n} {p}" for n, p in CRITIC_PASSES.items())
        + ", capped at --actor-passes; or the resumed run's)",
    )
    parser.add_argument(
        "--direct-offers",
        action=argparse.BooleanOptionalAction,
        help="a trade offer is one decision: the policy picks the offer in "
        "the main phase instead of playing InitiateTrade and then choosing "
        "it in a second step that shows nothing new (17%% of all decisions "
        "on the two-step route). --no-direct-offers trains on the two-step "
        "route, as every run before 2026-12-18 did (default: on for a new "
        "run, or the resumed run's)",
    )
    parser.add_argument(
        "--trade-proposal-entropy-coef",
        type=float,
        help="entropy bonus coefficient when choosing offer terms. All other "
        f"decisions keep {ENTROPY_COEF:g} (default: {ENTROPY_COEF:g}, or the resumed run's)",
    )
    parser.add_argument(
        "--actor-lr",
        type=float,
        help="the actor's learning rate at the start of a new run. Lower it "
        "with --init-from so the first updates don't undo the copied weights "
        f"(default: {LEARNING_RATE:g}); not with --resume",
    )
    parser.add_argument(
        "--lr-decay",
        choices=LR_DECAYS,
        help=f"constant: keep the learning rate where it starts ({LEARNING_RATE:g}, "
        "or where a resumed run stopped). linear: lower it linearly from "
        f"{LEARNING_RATE:g} to --actor-lr-min by --lr-decay-to. A resumed run "
        "continues its own schedule, and stays at --actor-lr-min past its end "
        "(default: constant, or the resumed run's)",
    )
    parser.add_argument(
        "--lr-decay-to",
        type=int,
        help="absolute iteration at which linear decay reaches --actor-lr-min. "
        "Later iterations stay at the minimum (default: the last iteration "
        "of a new run, or the saved endpoint on resume).",
    )
    parser.add_argument(
        "--actor-lr-min",
        type=float,
        help="the actor's lowest learning rate: where a linear decay ends, and what a "
        f"resumed run with a lower rate is raised to (default: {ACTOR_LR_MIN:g}, "
        "or the resumed run's)",
    )
    parser.add_argument(
        "--critic-lr-scale",
        type=float,
        help="the critic's learning rate as a multiple of the actor's; it "
        f"follows the same decay (default: {CRITIC_LR_SCALE:g}, or the resumed "
        "run's)",
    )
    parser.add_argument(
        "--critic-privileged",
        action=argparse.BooleanOptionalAction,
        help="give the critic hidden information the actor doesn't see "
        "(opponents' true hands, dev cards and VPs); the policy still plays "
        "from public information only. Changing it on a resumed run starts "
        "the critic fresh (default: on for a new run, or the resumed run's)",
    )
    parser.add_argument(
        "--actor-weight-decay",
        type=float,
        help="decoupled weight decay on the actor's weight matrices: each step "
        "scales them by (1 - lr * decay), as AdamW does. Holds back the "
        "weight growth of a sharpening policy; 0 is off (default: "
        f"{ACTOR_WEIGHT_DECAY:g}, or the resumed run's)",
    )
    parser.add_argument(
        "--vp-reward-fade",
        metavar="START:END",
        help="fade out the +0.1 per VP reward over training: full until "
        "iteration START, falling linearly to none at END, then only the "
        "+1 / -1 for winning or losing (e.g. 150:450). 'off' keeps it all "
        "run long. 0:0 keeps only win/loss rewards (the staged default). "
        "Otherwise defaults to off or the resumed run's setting.",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        help="additional iterations to train in this invocation. Defaults to "
        f"the remaining schedule for staged or resumed runs, {NUM_ITERATIONS} otherwise",
    )
    parser.add_argument(
        "--compile",
        action=argparse.BooleanOptionalAction,
        help="run the actor and critic through torch.compile for faster "
        "training; the first iterations are slower while it compiles "
        "(default: on)",
    )
    parser.add_argument(
        "--advantage",
        choices=ADVANTAGES,
        help="how advantages and critic targets are computed: gae "
        "(generalized advantage estimation) or mc (Monte Carlo discounted "
        f"returns) (default: {DEFAULT_ADVANTAGE}, or the resumed run's)",
    )
    parser.add_argument(
        "--gae-lambda",
        type=float,
        help="GAE lambda per completed turn. 0 stops the trace at a turn "
        "boundary and 1 keeps it through game end. Only used with "
        f"--advantage gae (default: {GAE_LAMBDA:g}, or the resumed run's)",
    )
    args = parse_experiment(parser)
    if args.actor_layers is not None and args.actor_layers < 1:
        parser.error("--actor-layers must be at least 1")
    if args.hidden_size is not None and (
        args.hidden_size <= 0 or args.hidden_size % MULTI_GRAPH_HEAD_DIM
    ):
        parser.error(
            f"--hidden-size must be a positive multiple of {MULTI_GRAPH_HEAD_DIM}"
        )
    if args.critic_hidden_size is not None and (
        args.critic_hidden_size <= 0 or args.critic_hidden_size % NUM_HEADS
    ):
        parser.error(f"--critic-hidden-size must be a positive multiple of {NUM_HEADS}")
    if args.actor_weight_decay is not None and args.actor_weight_decay < 0:
        parser.error("--actor-weight-decay must be 0 or positive")
    if args.trade_proposal_entropy_coef is not None and not (
        0 <= args.trade_proposal_entropy_coef < float("inf")
    ):
        parser.error("--trade-proposal-entropy-coef must be finite and nonnegative")
    if args.lr_decay_to is not None and args.lr_decay_to < 2:
        parser.error("--lr-decay-to must be at least 2")
    if args.critic_lr_scale is not None and args.critic_lr_scale <= 0:
        parser.error("--critic-lr-scale must be positive")
    if args.actor_lr_min is not None and args.actor_lr_min <= 0:
        parser.error("--actor-lr-min must be positive")
    if args.actor_lr is not None and args.actor_lr <= 0:
        parser.error("--actor-lr must be positive")
    if args.resume and args.init_from:
        parser.error("--init-from starts a new run; it can't be used with --resume")
    if args.resume and args.actor_lr is not None:
        parser.error("--actor-lr only applies to a new run; a resume keeps its schedule")
    if args.iterations is not None and args.iterations < 1:
        parser.error("--iterations must be at least 1")
    if args.vp_reward_fade is not None:
        args.vp_reward_fade = parse_fade(parser, args.vp_reward_fade)
    return args


def parse_fade(parser: argparse.ArgumentParser, value: str) -> list[int] | str:
    """`START:END` as [start, end], or "off"."""
    if value == "off":
        return value
    try:
        start, end = (int(v) for v in value.split(":"))
    except ValueError:
        parser.error(f"--vp-reward-fade must be START:END or off, got {value!r}")
    if not (0 <= start < end or start == end == 0):
        parser.error(f"--vp-reward-fade needs 0 <= START < END or 0:0, got {value!r}")
    return [start, end]


def git_revision() -> dict:
    """Commit the code ran from, and whether it had uncommitted changes."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"], capture_output=True, text=True, check=True
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}
    return {"commit": commit, "dirty": bool(status.strip())}


def init_checkpoint(value: str) -> Path:
    """The checkpoint --init-from names: a file, or a run (a directory or a
    name under checkpoints/), whose training state is preferred because it
    holds the critic too."""
    path = Path(value)
    if path.is_file():
        return path
    run_dir = path if path.is_dir() else CHECKPOINT_ROOT / value
    for name in (TRAINING_STATE, "actor_latest.pt"):
        if (run_dir / name).is_file():
            return run_dir / name
    raise SystemExit(f"--init-from: no checkpoint at {value} or in {run_dir}")


def read_config(checkpoint_dir: Path) -> dict | None:
    path = checkpoint_dir / RUN_CONFIG
    return json.loads(path.read_text()) if path.is_file() else None


def resolve_network_settings(
    args: argparse.Namespace, resume: ResumeCheckpoint | None
) -> None:
    """Restore the saved architecture or use the defaults for a new run."""
    network = resume.network if resume else args.network or DEFAULT_NETWORK
    saved_critic_network = (
        (resume.critic_network or resume.network) if resume else None
    )
    critic_network = args.critic_network or saved_critic_network or network
    critic_switched = resume is not None and critic_network != saved_critic_network

    if network != "multi_graph" and args.hidden_size is not None:
        raise SystemExit("--hidden-size only applies to --network multi_graph")
    if network == "ff":
        graph_options = ("global_features",)
        if not resume:
            graph_options += ("actor_layers", "actor_head")
        for name in graph_options:
            if getattr(args, name) is not None:
                raise SystemExit(
                    f"--{name.replace('_', '-')} only applies to --network graph"
                )
    elif network == "multi_graph":
        if not resume and args.actor_head is not None:
            raise SystemExit("--actor-head only applies to --network graph")
        if args.global_features is not None:
            raise SystemExit("--global-features only applies to --network graph")

    if critic_network == "ff" and args.critic_hidden_size is not None:
        raise SystemExit(
            "--critic-hidden-size only applies to graph, multi_graph, or "
            "player_hl critics"
        )

    if resume:
        if resume.state_len not in TRAINING_STATE_LENS.values():
            raise SystemExit(
                f"cannot resume a {resume.state_len}-float state for training"
            )
        saved = {
            "network": resume.network,
            "actor_layers": resume.actor_layers,
            "actor_head": resume.actor_head,
            "global_features": global_dim(resume.state_len),
            "hidden_size": resume.hidden_size,
            # The offer scores were learned in a different phase.
            "direct_offers": resume.direct_offers,
        }
        if not critic_switched:
            saved["critic_hidden_size"] = resume.critic_hidden_size
        for name, value in saved.items():
            requested = getattr(args, name)
            if requested is not None and requested != value:
                raise SystemExit(
                    f"--{name.replace('_', '-')} {requested} doesn't match "
                    f"{resume.path} ({value}); start a new run to change it"
                )
            setattr(args, name, value)
        args.critic_network = critic_network
        if critic_switched:
            if critic_network == "graph":
                args.critic_hidden_size = args.critic_hidden_size or HIDDEN_SIZE
            elif critic_network == "multi_graph":
                args.critic_hidden_size = args.critic_hidden_size or (
                    args.hidden_size
                    if args.hidden_size is not None
                    else MULTI_GRAPH_HIDDEN_SIZE
                )
            elif critic_network == "player_hl":
                args.critic_hidden_size = (
                    args.critic_hidden_size or PLAYER_CRITIC_HIDDEN_SIZE
                )
            else:
                args.critic_hidden_size = None
    else:
        args.network = network
        args.critic_network = critic_network
        args.actor_head = args.actor_head or DEFAULT_ACTOR_HEAD
        default_layers = (
            MULTI_GRAPH_NUM_LAYERS if network == "multi_graph" else NUM_LAYERS
        )
        args.actor_layers = args.actor_layers or default_layers
        args.global_features = args.global_features or GLOBAL_DIM
        if args.network == "multi_graph":
            args.hidden_size = args.hidden_size or MULTI_GRAPH_HIDDEN_SIZE
        if critic_network == "graph":
            args.critic_hidden_size = args.critic_hidden_size or HIDDEN_SIZE
        elif critic_network == "multi_graph":
            args.critic_hidden_size = args.critic_hidden_size or (
                args.hidden_size
                if args.hidden_size is not None
                else MULTI_GRAPH_HIDDEN_SIZE
            )
        elif critic_network == "player_hl":
            args.critic_hidden_size = (
                args.critic_hidden_size or PLAYER_CRITIC_HIDDEN_SIZE
            )
        else:
            args.critic_hidden_size = None
        if args.direct_offers is None:
            args.direct_offers = DIRECT_OFFERS
    if args.critic_privileged is None:
        args.critic_privileged = (
            resume.critic_privileged if resume else CRITIC_PRIVILEGED
        )


def resolve_training_settings(args: argparse.Namespace, previous: dict | None) -> None:
    """Fill in the collection and update flags that weren't given: from the
    resumed run's config.json, so a resume trains the way the run did, else
    the defaults. Then check them."""
    prev = previous or {}
    if args.compile is None:
        args.compile = prev.get("compile", True)
    defaults = {
        "num_steps": NUM_STEPS,
        "validate_every": VALIDATE_EVERY,
        "validate_matches_random": VALIDATE_MATCHES_RANDOM,
        "validate_matches_checkpoint": VALIDATE_MATCHES_CHECKPOINT,
        "snapshot_every": SNAPSHOT_EVERY,
        "discount_factor": DISCOUNT_FACTOR,
        "clip_epsilon": EPSILON,
        "entropy_coef": ENTROPY_COEF,
        "belief_loss_coef": BELIEF_LOSS_COEF,
        "winner_loss_coef": WINNER_LOSS_COEF,
        "seed": None,
    }
    for key, default in defaults.items():
        if not hasattr(args, key):
            setattr(args, key, prev.get(key, default))
    if not hasattr(args, "baseline_checkpoint"):
        args.baseline_checkpoint = BASELINE_CHECKPOINT or prev.get("baseline_checkpoint")
    if not hasattr(args, "critic_weight_decay"):
        default_decay = (
            PLAYER_CRITIC_WEIGHT_DECAY
            if args.critic_network == "player_hl"
            else (
                MULTI_GRAPH_CRITIC_WEIGHT_DECAY
                if args.critic_network == "multi_graph"
                else 0.0
            )
        )
        if prev.get("critic_network", prev.get("network")) == args.critic_network:
            default_decay = prev.get("critic_weight_decay", default_decay)
        args.critic_weight_decay = default_decay
    for key in ("num_steps", "validate_every", "validate_matches_random",
                "validate_matches_checkpoint", "snapshot_every"):
        if getattr(args, key) < 1:
            raise SystemExit(f"{key} must be positive")
    if args.snapshot_every % args.validate_every:
        raise SystemExit("snapshot_every must be a multiple of validate_every")
    if args.seed is not None and not 0 <= args.seed < 2**63:
        raise SystemExit("seed must be a nonnegative 63-bit integer")
    if not 0 <= args.discount_factor <= 1 or not 0 < args.clip_epsilon <= 1:
        raise SystemExit("expected 0 <= discount_factor <= 1 and 0 < clip_epsilon <= 1")
    for key in ("entropy_coef", "belief_loss_coef", "winner_loss_coef", "critic_weight_decay"):
        if getattr(args, key) < 0:
            raise SystemExit(f"{key} must be nonnegative")
    if args.batch_size is None:
        args.batch_size = prev.get("batch_size", BATCH_SIZE)
    if args.mini_batch_size is None:
        args.mini_batch_size = prev.get("mini_batch_size", MINI_BATCH_SIZE)
    if args.micro_batch_size is None:
        # Runs from before 2026-11-05 had no accumulation.
        micro = prev.get("micro_batch_size", args.mini_batch_size)
        args.micro_batch_size = min(micro, args.mini_batch_size)
    if args.max_grad_norm is None:
        # The config records an off clip as null; runs from before it was
        # recorded get the default.
        if "max_grad_norm" in prev:
            args.max_grad_norm = prev["max_grad_norm"] or 0.0
        else:
            args.max_grad_norm = MAX_GRAD_NORM
    if args.actor_passes is None:
        args.actor_passes = prev.get("actor_passes", ACTOR_PASSES)
    if args.critic_passes is None and "critic_passes" in prev:
        args.critic_passes = min(prev["critic_passes"], args.actor_passes)
    if args.advantage is None:
        args.advantage = prev.get("advantage", DEFAULT_ADVANTAGE)
    if args.gae_lambda is None:
        args.gae_lambda = prev.get("gae_lambda", GAE_LAMBDA)
    if args.trade_proposal_entropy_coef is None:
        args.trade_proposal_entropy_coef = prev.get(
            "trade_proposal_entropy_coef", args.entropy_coef
        )

    if args.batch_size < 1:
        raise SystemExit("--batch-size must be at least 1")
    if args.mini_batch_size < 1:
        raise SystemExit("--mini-batch-size must be at least 1")
    if not 1 <= args.micro_batch_size <= args.mini_batch_size:
        raise SystemExit("--micro-batch-size must be between 1 and --mini-batch-size")
    if args.max_grad_norm < 0:
        raise SystemExit("--max-grad-norm must be 0 (off) or positive")
    if args.actor_passes < 1:
        raise SystemExit("--actor-passes must be at least 1")
    if args.critic_passes is None:
        args.critic_passes = min(CRITIC_PASSES[args.critic_network], args.actor_passes)
    if args.critic_passes is not None and not (
        1 <= args.critic_passes <= args.actor_passes
    ):
        raise SystemExit("--critic-passes must be between 1 and --actor-passes")
    if not 0 <= args.gae_lambda <= 1:
        raise SystemExit("--gae-lambda must be between 0 and 1")


def resolve_lr_settings(
    args: argparse.Namespace,
    previous: dict | None,
    start_iter: int,
    stages: dict[str, TradeStage] | None = None,
) -> None:
    """Fill in the learning-rate flags, --vp-reward-fade and --iterations
    that weren't given: from the resumed run's config.json, else the
    defaults."""
    prev = previous or {}
    if stages:
        args.lr_decay = "staged"
    elif args.lr_decay is None:
        args.lr_decay = prev.get("lr_decay", "constant")
    if args.lr_decay_to is not None and args.lr_decay != "linear":
        raise SystemExit("--lr-decay-to requires --lr-decay linear")
    if not stages and args.actor_lr_min is None:
        # Runs from before --actor-lr-min recorded only where the decay ended.
        legacy_end = prev.get("lr_end") if prev.get("lr_decay") == "linear" else None
        args.actor_lr_min = prev.get("actor_lr_min", legacy_end or ACTOR_LR_MIN)
    if args.critic_lr_scale is None:
        args.critic_lr_scale = (
            prev.get("critic_lr_scale", LEGACY_CRITIC_LR_SCALE)
            if previous
            else CRITIC_LR_SCALE
        )
    if args.actor_weight_decay is None:
        # Runs from before --actor-weight-decay had none.
        args.actor_weight_decay = prev.get("actor_weight_decay", ACTOR_WEIGHT_DECAY)
    if args.vp_reward_fade is None:
        # Runs from before --vp-reward-fade kept the VP reward throughout.
        args.vp_reward_fade = prev.get("vp_reward_fade", [0, 0] if stages else None)
    elif args.vp_reward_fade == "off":
        args.vp_reward_fade = None
    if args.iterations is None:
        if stages:
            total = sum(s.iterations for s in stages.values())
            # An interrupted extension may have targeted more iterations
            # than the final stage. Respect explicit changes to stage lengths.
            if not any(getattr(args, name) for name in stages):
                total = max(total, prev.get("iterations", 0))
            args.iterations = total - start_iter
            if args.iterations < 1:
                raise SystemExit(
                    "the trading schedule is complete. Pass --iterations to train more"
                )
        elif not start_iter:
            args.iterations = NUM_ITERATIONS
        else:
            remaining = prev.get("iterations", 0) - start_iter
            if remaining < 1:
                raise SystemExit(
                    f"the run already finished its {start_iter} iterations; "
                    "pass --iterations to train more"
                )
            args.iterations = remaining


def lr_schedule(
    args: argparse.Namespace, previous: dict | None, start_iter: int, current_lr: float
) -> dict:
    """A resumed linear schedule keeps its original range unless overridden."""
    if args.lr_decay == "constant":
        return {"actor_lr_start": max(current_lr, args.actor_lr_min)}
    prev = previous or {}
    if prev.get("lr_decay") == "linear":
        start = prev.get("actor_lr_start", prev.get("lr_start"))
        # Older configs only know the total; that is the range as long as the
        # run was never resumed.
        legacy = not prev.get("resumes")
        decay_from = prev.get("lr_decay_from", 0 if legacy else None)
        decay_to = prev.get("lr_decay_to", prev.get("iterations") if legacy else None)
        if None not in (start, decay_from, decay_to):
            return {
                "actor_lr_start": start,
                "actor_lr_end": args.actor_lr_min,
                "lr_decay_from": decay_from,
                "lr_decay_to": args.lr_decay_to or decay_to,
            }
    # A new decay: from here (a fresh run's 1e-4, or where a resumed run
    # stopped) down to --actor-lr-min over this invocation.
    return {
        "actor_lr_start": max(current_lr, args.actor_lr_min),
        "actor_lr_end": args.actor_lr_min,
        "lr_decay_from": start_iter,
        "lr_decay_to": args.lr_decay_to or start_iter + args.iterations,
    }


def scheduled_actor_lr(schedule: dict, iteration: int, lr_min: float) -> float:
    """The actor's learning rate for 0-based `iteration`."""
    start = schedule["actor_lr_start"]
    if "lr_decay_to" not in schedule:
        return max(start, lr_min)
    span = max(schedule["lr_decay_to"] - schedule["lr_decay_from"] - 1, 1)
    progress = min(max((iteration - schedule["lr_decay_from"]) / span, 0.0), 1.0)
    return max(start + (schedule["actor_lr_end"] - start) * progress, lr_min)


def write_config(checkpoint_dir: Path, config: dict, start_iter: int) -> dict:
    """Write the run's `config.json` and return it. A resumed run keeps its
    `started_at`, takes this invocation's settings, and adds an entry to
    `resumes` with the settings that changed ({name: [old, new]})."""
    path = checkpoint_dir / RUN_CONFIG
    now = datetime.now().isoformat(timespec="seconds")
    previous = json.loads(path.read_text()) if path.is_file() else None
    if previous is not None:
        # Older runs applied gamma and lambda at each of a player's decisions.
        previous.setdefault("discount_unit", "decision")
        previous.setdefault("critic_network", previous.get("network"))
    resumes = previous["resumes"] if previous else []
    if start_iter:
        changed = {
            key: [previous.get(key), value]
            for key, value in config.items()
            if previous is not None
            and key not in ("iterations", "git")
            and previous.get(key) != value
        }
        resumes = resumes + [{"at": now, "from_iter": start_iter, "changed": changed}]
    config = {
        "run": checkpoint_dir.name,
        "started_at": previous["started_at"] if previous else now,
        **config,
        "resumes": resumes,
    }
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config, indent=2) + "\n")
    return config


def main():
    args = parse_args()

    resume = None
    start_iter = 0
    initial_lr = args.actor_lr or LEARNING_RATE
    previous_config = None
    if args.resume:
        # A run, or one of its snapshots: both also by name under checkpoints/.
        target = Path(args.resume)
        if not target.exists():
            target = CHECKPOINT_ROOT / args.resume
        checkpoint_dir = target.parent if target.is_file() else target
        resume, state = read_resume_checkpoint(target)
        if "critic" in state:
            start_iter = state["iteration"]
            initial_lr = state["actor_optimizer"]["param_groups"][0]["lr"]
        else:
            start_iter = int(resume.path.stem.rsplit("_", 1)[1])
        del state
        previous_config = read_config(checkpoint_dir) or resume.config
    else:
        checkpoint_dir = CHECKPOINT_ROOT / RUN_TIMESTAMP
    stages = resolve_trade_stages(args, previous_config)
    init_from = init_checkpoint(args.init_from) if args.init_from else None
    if init_from and args.actor_layers is None:
        # The copied encoder has to keep its depth.
        donor = torch.load(init_from, map_location="cpu", weights_only=True)
        args.actor_layers = donor.get("num_layers", NUM_LAYERS)
    resolve_network_settings(args, resume)
    resolve_training_settings(args, previous_config)
    mix = resolve_mix(args, previous_config)
    latest_checkpoint = checkpoint_dir / "actor_latest.pt"
    training_state = checkpoint_dir / TRAINING_STATE

    resolve_lr_settings(args, previous_config, start_iter, stages)
    if stages:
        schedule = {"trade_stages": {k: asdict(v) for k, v in stages.items()}}
    else:
        schedule = lr_schedule(args, previous_config, start_iter, initial_lr)

    # Logs are named after the run; its settings are in config.json. A resumed
    # run's "-fromN" keeps each invocation's logs separate. Iteration numbers
    # continue across them.
    run_name = checkpoint_dir.name
    if start_iter:
        run_name += f"-from{start_iter}"
    train_log = LOG_DIR / f"train-{run_name}.csv"
    validation_log = LOG_DIR / f"validation-{run_name}.csv"

    config = {
        # Total iterations once this invocation finishes.
        "iterations": start_iter + args.iterations,
        "network": args.network,
        "critic_network": args.critic_network,
        "actor_layers": args.actor_layers,
        "actor_head": args.actor_head if args.network == "graph" else LEGACY_ACTOR_HEAD,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "advantage": args.advantage,
        "gae_lambda": args.gae_lambda,
        "discount_factor": args.discount_factor,
        "clip_epsilon": args.clip_epsilon,
        "entropy_coef": args.entropy_coef,
        "seed": args.seed,
        "discount_unit": "turn",
        "batch_size": args.batch_size,
        "num_steps": args.num_steps,
        "mini_batch_size": args.mini_batch_size,
        # Samples per forward/backward; below mini_batch_size means gradient
        # accumulation. Runs from before 2026-11-05 had no accumulation.
        "micro_batch_size": args.micro_batch_size,
        "actor_passes": args.actor_passes,
        "critic_passes": args.critic_passes,
        # null: no gradient clipping, as in runs from before 2026-11-05.
        "max_grad_norm": args.max_grad_norm or None,
        "lr_decay": args.lr_decay,
        "actor_lr_min": args.actor_lr_min,
        # actor_lr_start, and for linear actor_lr_end and the 0-based
        # iterations it decays over (lr_decay_from to lr_decay_to).
        **schedule,
        "critic_lr_scale": args.critic_lr_scale,
        # Whether the critic also sees hidden information (see
        # CRITIC_PRIVILEGED). Absent: a plain critic.
        "critic_privileged": args.critic_privileged,
        # Decoupled weight decay on the actor's weight matrices; absent: 0.
        "actor_weight_decay": args.actor_weight_decay,
        "trade_proposal_entropy_coef": args.trade_proposal_entropy_coef,
        # A trade offer is one decision instead of two (see
        # `train.ppo.DIRECT_OFFERS`). Absent: the two-step route.
        "direct_offers": args.direct_offers,
        # [start, end] of the VP reward fade-out (0-based iterations).
        # [0, 0] is win/loss only. null keeps the full +0.1 per VP.
        "vp_reward_fade": args.vp_reward_fade,
        "compile": args.compile,
        "baseline_checkpoint": args.baseline_checkpoint,
        "validate_every": args.validate_every,
        "validate_matches_random": args.validate_matches_random,
        "validate_matches_checkpoint": args.validate_matches_checkpoint,
        "snapshot_every": args.snapshot_every,
        # The checkpoint the run's weights started from (see
        # `PPO.init_from`), or null: a fresh start. A resume keeps it.
        "init_from": str(init_from) if init_from else (previous_config or {}).get("init_from"),
        "git": git_revision(),
    }
    if args.network == "graph":
        config["global_features"] = args.global_features
    elif args.network == "multi_graph":
        config["hidden_size"] = args.hidden_size
        config["belief_loss_coef"] = args.belief_loss_coef
    if args.critic_network in ("graph", "multi_graph", "player_hl"):
        config["critic_hidden_size"] = args.critic_hidden_size
    if args.critic_network == "multi_graph":
        config["winner_loss_coef"] = args.winner_loss_coef
    if args.critic_weight_decay or args.critic_network in ("multi_graph", "player_hl"):
        config["critic_weight_decay"] = args.critic_weight_decay
    if mix:
        config["mixed_play"] = {name: pool.settings() for name, pool in mix.items()}
    elif (previous_config or {}).get("mixed_play"):
        config["mixed_play"] = None

    if args.baseline_checkpoint and not Path(args.baseline_checkpoint).is_file():
        raise SystemExit(f"Unknown baseline checkpoint {args.baseline_checkpoint}")
    counts = table_counts(mix, args.batch_size) if mix else {}
    if not confirm_run(args, config, checkpoint_dir, start_iter, resume, train_log, counts):
        print("Training cancelled.")
        return
    if args.seed is not None:
        torch.manual_seed(args.seed)
    ppo = PPO(
        batch_size=args.batch_size,
        network=args.network,
        compile=args.compile,
        advantage=args.advantage,
        gae_lambda=args.gae_lambda,
        actor_layers=args.actor_layers,
        actor_passes=args.actor_passes,
        critic_passes=args.critic_passes,
        actor_head=args.actor_head,
        max_grad_norm=args.max_grad_norm or None,
        critic_privileged=args.critic_privileged,
        state_len=TRAINING_STATE_LENS[args.global_features],
        critic_network=args.critic_network,
        critic_hidden_size=args.critic_hidden_size,
        trade_proposal_entropy_coef=args.trade_proposal_entropy_coef,
        direct_offers=args.direct_offers,
        hidden_size=args.hidden_size,
        critic_weight_decay=args.critic_weight_decay,
        belief_loss_coef=args.belief_loss_coef,
        winner_loss_coef=args.winner_loss_coef,
        discount_factor=args.discount_factor,
        clip_epsilon=args.clip_epsilon,
        entropy_coef=args.entropy_coef,
        seed=SEED if args.seed is None else args.seed,
    )
    if resume:
        restored_iter, critic_restored = ppo.load_checkpoint(resume.path)
        if restored_iter != start_iter:
            raise SystemExit("The checkpoint advanced during confirmation. Review the new run plan.")
        tqdm.write(
            f"resumed {resume.path} after iteration {start_iter}"
            + ("" if critic_restored else " (actor only; critic starts fresh)")
        )
    if init_from:
        try:
            critic_copied = ppo.init_from(init_from)
        except ValueError as error:
            raise SystemExit(f"--init-from: {error}")
        tqdm.write(
            f"initialized from {init_from}"
            + ("" if critic_copied else " (actor only; critic starts fresh)")
        )
    if args.actor_lr is not None:
        ppo.set_actor_lr(args.actor_lr)
    if mix:
        try:
            ppo.mixed_play = MixedTables(mix, checkpoint_dir, args.batch_size, args.compile)
        except (OSError, ValueError, RuntimeError) as error:
            raise SystemExit(f"--mixed-play: {error}") from error
    ppo.critic_lr_scale = args.critic_lr_scale
    ppo.actor_weight_decay = args.actor_weight_decay

    def set_rates(iteration: int) -> str | None:
        if stages:
            name, board_lr, trade_lr = trade_rates(stages, iteration)
            ppo.set_actor_lr(board_lr, trade_lr=trade_lr)
            return name
        ppo.set_actor_lr(scheduled_actor_lr(schedule, iteration, args.actor_lr_min))
        return None

    set_rates(start_iter)

    # Every checkpoint saved from here on carries the run's config.
    ppo.config = write_config(checkpoint_dir, config, start_iter)
    train_file, train_writer = _open_csv(
        train_log,
        [
            "iter",
            "loss",
            "actor_loss",
            "critic_loss",
            "entropy",
            "return_mean",
            "return_std",
            "value_mean",
            "value_std",
            "explained_var",
            "approx_kl",
            "clip_frac",
            "explained_var_mc",
            "actor_lr",
            "critic_lr",
            # Gradient norms before clipping: mean and max over the
            # iteration's steps, and the share of actor steps clipped.
            "actor_grad_norm",
            "actor_grad_norm_max",
            "actor_grad_clipped",
            "critic_grad_norm",
            "critic_grad_norm_max",
            # Share of the +0.1 per VP reward this iteration collected with.
            "vp_reward_scale",
            # L2 norm of all the actor's parameters after the update. Added
            # 2026-12-06: it grows as the policy sharpens unless the weight
            # decay holds it back.
            "actor_weight_norm",
            *ROLLOUT_METRICS,
            *(["belief_loss"] if ppo.belief_loss_coef > 0 else []),
            *(["winner_loss"] if ppo.winner_loss_coef > 0 else []),
            *(["trade_stage", "trade_lr"] if stages else []),
            *(MIX_METRICS if mix else ()),
        ],
    )
    val_file, val_writer = _open_csv(
        validation_log,
        [
            "iter",
            "win_rate_vs_random",
            "avg_steps_vs_random",
            "avg_vp_vs_random",
            "avg_opp_vp_vs_random",
            "win_rate_vs_50",
            "avg_steps_vs_50",
            "avg_vp_vs_50",
            "avg_opp_vp_vs_50",
            "win_rate_vs_75",
            "avg_steps_vs_75",
            "avg_vp_vs_75",
            "avg_opp_vp_vs_75",
            "win_rate_vs_baseline_2v2",
            "avg_steps_vs_baseline_2v2",
            "avg_vp_vs_baseline_2v2",
            "avg_opp_vp_vs_baseline_2v2",
        ],
    )

    try:
        completed = start_iter
        pbar = tqdm(
            range(start_iter, start_iter + args.iterations),
            desc="iter",
            initial=start_iter,
            total=start_iter + args.iterations,
        )
        for i in pbar:
            stage = set_rates(i)
            if stage:
                pbar.set_description(stage.replace("_", "-"), refresh=False)
            ppo.vp_reward_scale = vp_reward_scale(args.vp_reward_fade, i)
            if mix:
                for name, path, count in ppo.mixed_play.begin(i, fresh_engine=i == start_iter):
                    fs = mix[name].frozen_seats if name in mix else 1
                    seating = f" ({4 - fs}v{fs})" if fs > 1 else ""
                    tqdm.write(f"[iter {i + 1}] {name}: {path} for {count} mixed tables{seating}")
            ppo.observe(args.num_steps)
            metrics = ppo.train(
                mini_batch_size=args.mini_batch_size,
                micro_batch_size=args.micro_batch_size,
            )
            pbar.set_postfix(
                loss=f"{metrics['loss']:.3f}",
                actor=f"{metrics['actor_loss']:.3f}",
                critic=f"{metrics['critic_loss']:.3f}",
                entropy=f"{metrics['entropy']:.3f}",
                norm_entropy=f"{metrics['normalized_entropy']:.2f}",
                trades_done=f"{metrics['trade_completion_rate']:.1%}",
                ev=f"{metrics['explained_var']:.2f}",
                ev_mc=f"{metrics['explained_var_mc']:.2f}",
                actor_lr=f"{ppo.actor_lr:.2g}",
                **({"belief": f"{metrics['belief_loss']:.4f}"} if "belief_loss" in metrics else {}),
                **({"winner": f"{metrics['winner_loss']:.4f}"} if "winner_loss" in metrics else {}),
                **({"trade_lr": f"{ppo.trade_lr:.2g}"} if stage else {}),
                kl=f"{metrics['approx_kl']:.4f}",
                gnorm=f"{metrics['actor_grad_norm']:.2f}",
                vp=f"{ppo.vp_reward_scale:.2f}",
            )

            train_writer.writerow(
                [
                    i + 1,
                    f"{metrics['loss']:.6f}",
                    f"{metrics['actor_loss']:.6f}",
                    f"{metrics['critic_loss']:.6f}",
                    f"{metrics['entropy']:.6f}",
                    f"{metrics['return_mean']:.6f}",
                    f"{metrics['return_std']:.6f}",
                    f"{metrics['value_mean']:.6f}",
                    f"{metrics['value_std']:.6f}",
                    f"{metrics['explained_var']:.6f}",
                    f"{metrics['approx_kl']:.6f}",
                    f"{metrics['clip_frac']:.6f}",
                    f"{metrics['explained_var_mc']:.6f}",
                    f"{ppo.actor_lr:.3g}",
                    f"{ppo.critic_lr:.3g}",
                    f"{metrics['actor_grad_norm']:.6f}",
                    f"{metrics['actor_grad_norm_max']:.6f}",
                    f"{metrics['actor_grad_clipped']:.6f}",
                    f"{metrics['critic_grad_norm']:.6f}",
                    f"{metrics['critic_grad_norm_max']:.6f}",
                    f"{ppo.vp_reward_scale:.4f}",
                    f"{metrics['actor_weight_norm']:.4f}",
                    *(f"{metrics[key]:.6f}" for key in ROLLOUT_METRICS),
                    *(
                        [f"{metrics['belief_loss']:.6f}"]
                        if ppo.belief_loss_coef > 0
                        else []
                    ),
                    *(
                        [f"{metrics['winner_loss']:.6f}"]
                        if ppo.winner_loss_coef > 0
                        else []
                    ),
                    *([list(stages).index(stage) + 1, f"{ppo.trade_lr:.3g}"] if stage else []),
                    *(
                        [
                            metrics.get("learner_steps", args.batch_size * args.num_steps),
                            metrics.get("frozen_steps", 0),
                            *(f"{metrics.get(k, 0):.6f}" for k in MIX_METRICS[2:]),
                        ]
                        if mix else []
                    ),
                ]
            )
            train_file.flush()
            completed = i + 1

            if (i + 1) % args.validate_every == 0:
                val_metrics = ppo.validate(
                    current_iter=i + 1,
                    num_matches_random=args.validate_matches_random,
                    num_matches_checkpoint=args.validate_matches_checkpoint,
                    checkpoint_dir=checkpoint_dir,
                    checkpoint_step=args.validate_every,
                    baseline_checkpoint=args.baseline_checkpoint,
                )
                tqdm.write(
                    f"[iter {i + 1}] "
                    f"vs random: win {val_metrics['win_rate_vs_random']:.2%} "
                    f"vp {val_metrics['avg_vp_vs_random']:.2f}/{val_metrics['avg_opp_vp_vs_random']:.2f} | "
                    f"vs 50%: win {val_metrics['win_rate_vs_50']:.2%} "
                    f"vp {val_metrics['avg_vp_vs_50']:.2f}/{val_metrics['avg_opp_vp_vs_50']:.2f} | "
                    f"vs 75%: win {val_metrics['win_rate_vs_75']:.2%} "
                    f"vp {val_metrics['avg_vp_vs_75']:.2f}/{val_metrics['avg_opp_vp_vs_75']:.2f} | "
                    f"2 vs 2 baseline: win {val_metrics['win_rate_vs_baseline_2v2']:.2%} "
                    f"vp {val_metrics['avg_vp_vs_baseline_2v2']:.2f}/{val_metrics['avg_opp_vp_vs_baseline_2v2']:.2f} "
                    f"(random: {args.validate_matches_random}, ckpt: {args.validate_matches_checkpoint} matches)"
                )
                val_writer.writerow(
                    [
                        i + 1,
                        f"{val_metrics['win_rate_vs_random']:.6f}",
                        f"{val_metrics['avg_steps_vs_random']:.2f}",
                        f"{val_metrics['avg_vp_vs_random']:.4f}",
                        f"{val_metrics['avg_opp_vp_vs_random']:.4f}",
                        f"{val_metrics['win_rate_vs_50']:.6f}",
                        f"{val_metrics['avg_steps_vs_50']:.2f}",
                        f"{val_metrics['avg_vp_vs_50']:.4f}",
                        f"{val_metrics['avg_opp_vp_vs_50']:.4f}",
                        f"{val_metrics['win_rate_vs_75']:.6f}",
                        f"{val_metrics['avg_steps_vs_75']:.2f}",
                        f"{val_metrics['avg_vp_vs_75']:.4f}",
                        f"{val_metrics['avg_opp_vp_vs_75']:.4f}",
                        f"{val_metrics['win_rate_vs_baseline_2v2']:.6f}",
                        f"{val_metrics['avg_steps_vs_baseline_2v2']:.2f}",
                        f"{val_metrics['avg_vp_vs_baseline_2v2']:.4f}",
                        f"{val_metrics['avg_opp_vp_vs_baseline_2v2']:.4f}",
                    ]
                )
                val_file.flush()

                ppo.save_actor(checkpoint_dir / f"actor_iter_{i + 1}.pt")
                ppo.save_actor(latest_checkpoint)
                ppo.save_training_state(training_state, completed)
                if completed % args.snapshot_every == 0:
                    ppo.save_training_state(
                        checkpoint_dir / f"train_iter_{completed}.pt", completed
                    )

    finally:
        train_file.close()
        val_file.close()
        ppo.save_actor(latest_checkpoint)
        ppo.save_training_state(training_state, completed)


if __name__ == "__main__":
    main()
