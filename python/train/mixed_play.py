"""Mixed-play opponent pools (1, 2, or 3 frozen seats per mixed table) with
fixed-size rollout batches."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from train.ppo import (
    DEVICE,
    SEED,
    TRADE_OFFERS,
    DirectOfferActor,
    NoTradeActor,
    load_actor,
    uses_offer_mask,
)

MIX_METRICS = (
    "learner_steps", "frozen_steps", "mixed_learner_fraction",
    "history_learner_fraction", "external_learner_fraction",
)
PURE, MIXED, FROZEN, HISTORY, EXTERNAL = range(5)

# All C(4, k) seat masks of length 4 for k in {1, 2, 3} frozen seats per table.
_SEAT_MASKS = {
    1: np.eye(4, dtype=bool),
    2: np.array(
        [
            [True, True, False, False],
            [True, False, True, False],
            [True, False, False, True],
            [False, True, True, False],
            [False, True, False, True],
            [False, False, True, True],
        ],
        dtype=bool,
    ),
    3: ~np.eye(4, dtype=bool),
}


@dataclass(frozen=True)
class MixConfig:
    after: int = 1000
    fraction: float = 0.30
    interval: int = 25
    opponents: tuple[str, ...] = ()
    frozen_seats: int = 1

    kind: str = "combined"
    refresh_every: int = 100
    progress: tuple[float, ...] = (0.5, 0.7, 0.9)
    weights: tuple[float, ...] = ()
    seed: int = SEED

    def settings(self) -> dict:
        out = {"after": self.after, "fraction": self.fraction, "interval": self.interval}
        if self.frozen_seats != 1:
            out["frozen_seats"] = self.frozen_seats
        if self.kind != "external":
            out.update(refresh_every=self.refresh_every, progress=list(self.progress))
        if self.kind != "history":
            out["opponents"] = list(self.opponents)
        if self.weights:
            out["weights"] = list(self.weights)
        return out

    def slots(self, batch_size: int) -> int:
        # m tables with (4 - s) learners and B - m with 4:
        # f = (4 - s) * m / (4B - s * m) => m = 4B * f / ((4 - s) + s * f).
        s = self.frozen_seats
        return round(4 * batch_size * self.fraction / ((4 - s) + s * self.fraction))


def _pool(kind: str, data: dict, seed: int) -> MixConfig:
    def fail(message):
        raise SystemExit(f"mixed_play.{kind}: {message}")

    if not isinstance(data, dict):
        fail("expected an object")
    allowed = {"after", "fraction", "interval", "weights", "frozen_seats"}
    if kind != "external":
        allowed.update(("refresh_every", "progress"))
    if kind != "history":
        allowed.add("opponents")
    if unknown := set(data) - allowed:
        fail(f"unknown settings {sorted(unknown)}")
    options = dict(data)
    for key in ("after", "interval", "refresh_every"):
        minimum = 0 if key == "after" else 1
        if key in options and (type(options[key]) is not int or options[key] < minimum):
            fail(f"{key} must be an integer >= {minimum}")
    if "frozen_seats" in options and (
        type(options["frozen_seats"]) is not int
        or not 1 <= options["frozen_seats"] <= 3
    ):
        fail("frozen_seats must be an integer in 1..3")
    for key in ("progress", "weights", "opponents"):
        if key in options:
            if not isinstance(options[key], (list, tuple)):
                fail(f"{key} must be an array")
            options[key] = tuple(options[key])
    if "weights" not in options and kind != "external":
        options["weights"] = (15, 25, 30) if "progress" not in options else ()
    config = MixConfig(kind=kind, seed=seed, **options)
    if type(config.fraction) not in (int, float) or not 0 < config.fraction < 1:
        fail("fraction must be between zero and one")
    if not config.progress or any(
        type(x) not in (int, float) or not 0 < x < 1 for x in config.progress
    ):
        fail("progress must contain fractions between zero and one")
    if kind == "external" and not config.opponents:
        fail("opponents must contain at least one actor checkpoint")
    for path in config.opponents:
        if not isinstance(path, str) or not path or not Path(path).is_file():
            fail(f"unknown opponent checkpoint {path!r}")
    choices = config.opponents if kind == "external" else config.progress
    if "weights" in data and not config.weights:
        fail("weights cannot be empty")
    if config.weights and (
        len(config.weights) != len(choices)
        or any(type(x) not in (float, int) or x < 0 for x in config.weights)
        or not 0 < sum(config.weights) < float("inf")
    ):
        fail("provide one nonnegative weight per choice with a positive finite sum")
    return config


def table_counts(pools: dict[str, MixConfig], batch_size: int) -> dict[str, int]:
    """Allocate disjoint slots, accounting for all frozen seats across pools."""
    total = sum(p.fraction for p in pools.values())
    if total >= 1:
        raise SystemExit("mixed_play fractions must sum to less than 1")
    # Pool j has s_j frozen seats and l_j = 4 - s_j learner seats per table.
    # Requiring l_j * m_j / L = f_j with L = 4B - sum(s_j * m_j) gives
    # L = 4B / (1 + sum(s_j * f_j / l_j)) and m_j = L * f_j / l_j.
    denom = 1.0 + sum(
        p.frozen_seats * p.fraction / (4 - p.frozen_seats) for p in pools.values()
    )
    learner_seats = 4.0 * batch_size / denom
    # Use cumulative rounding so allocated slots add up to the rounded total.
    used = 0
    target = 0.0
    counts = {}
    for name, pool in pools.items():
        target += learner_seats * pool.fraction / (4 - pool.frozen_seats)
        counts[name] = round(target) - used
        used += counts[name]
    if min(counts.values()) < 1 or used >= batch_size:
        raise SystemExit("mixed_play needs at least one table per pool and one pure table")
    return counts


def resolve_mix(args, previous: dict | None) -> dict[str, MixConfig]:
    saved = (previous or {}).get("mixed_play") or {}
    overrides = {
        "after": args.mix_after,
        "fraction": args.mix_fraction,
        "interval": args.mix_interval,
        "opponents": args.mix_opponent,
        "frozen_seats": getattr(args, "mix_frozen_seats", None),
    }
    overrides = {k: v for k, v in overrides.items() if v is not None}
    if args.mixed_play is False:
        if overrides:
            raise SystemExit("--no-mixed-play conflicts with --mix-* options")
        return {}
    if args.mix_sections is None and not (args.mixed_play or saved or overrides):
        return {}
    if not args.direct_offers:
        raise SystemExit("Mixed play requires --direct-offers")
    sections = args.mix_sections if args.mix_sections is not None else saved
    if not sections and args.mix_sections is not None:
        raise SystemExit("mixed_play needs a history or external section")
    # Legacy flags and flat run records rotate a single pool of opponents.
    if not sections or set(sections) <= {
        "fraction", "after", "interval", "opponents", "frozen_seats"
    }:
        sections = {"combined": sections}
    if set(sections) == {"combined"}:
        if not isinstance(sections["combined"], dict):
            raise SystemExit("mixed_play.combined: expected an object")
        sections = {"combined": {**sections["combined"], **overrides}}
    elif overrides:
        raise SystemExit("Set pool-specific settings in mixed_play.history or mixed_play.external")
    elif invalid := set(sections) - {"history", "external"}:
        raise SystemExit(f"Unknown mixed_play sections {sorted(invalid)}")
    seed = SEED if args.seed is None else args.seed
    pools = {
        k: _pool(k, sections[k], seed + i)
        for i, k in enumerate(("combined", "history", "external")) if k in sections
    }
    table_counts(pools, args.batch_size)
    return pools


def choose_opponent(config: MixConfig, directory: Path, block: int) -> Path | None:
    """Draw a historical snapshot, an external actor or a legacy pool member.

    Key the draw to the absolute block so resuming midway repeats the choice.
    Never use future snapshots left by resuming an older training state.
    """
    completed = config.after + block * config.interval
    if config.kind == "external" and config.weights:
        rng = np.random.default_rng([config.seed, block])
        weights = np.array(config.weights, dtype=float)
        return Path(rng.choice(config.opponents, p=weights / weights.sum()))

    has_history = int(config.kind != "external")
    cycle, position = divmod(block, len(config.opponents) + has_history)
    rng = np.random.default_rng([config.seed, cycle])
    source = rng.permutation(len(config.opponents) + has_history)[position]
    if source >= has_history:
        return Path(config.opponents[source - has_history])

    anchor = completed // config.refresh_every * config.refresh_every or completed
    history = {}
    for path in directory.glob("actor_iter_*.pt"):
        number = path.stem.removeprefix("actor_iter_")
        if number.isdigit() and 0 < int(number) < anchor:
            history[int(number)] = path
    if not history:
        # A new run may have no snapshots yet.
        return Path(rng.choice(config.opponents)) if config.opponents else None
    weights = np.array(config.weights or [1] * len(config.progress), dtype=float)
    fraction = rng.choice(config.progress, p=weights / weights.sum())
    target = anchor * fraction
    return history[min(history, key=lambda n: (abs(n - target), n))]


def _load_frozen(path: Path):
    # Constructing the module initializes random weights before loading them.
    # Avoid perturbing the trainer's RNG when rotating opponents.
    with torch.random.fork_rng(devices=[]):
        actor = load_actor(path, device="cpu")
    if isinstance(actor, DirectOfferActor):
        actor = actor.actor  # Train on the one-step route, unlike validation.
    elif not isinstance(actor, NoTradeActor):
        raise ValueError(f"{path}: mixed play needs a direct-offer or pre-trade actor")
    return actor.eval().requires_grad_(False)


class MixedPlay:
    """The first m engine slots can have `config.frozen_seats` (1, 2, or 3)
    frozen seats each, all playing the active opponent for that rotation block.

    An all-False row in `frozen_mask` means the current game in that slot is
    pure self-play. At a rotation, let all outgoing mixed games finish,
    starting pure games in the meantime. This keeps just one frozen forward
    per step and never changes policy midgame.
    """

    def __init__(
        self, config: MixConfig, directory: Path, batch_size: int, compile: bool,
        *, slots: int | None = None,
    ):
        self.config = config
        self.directory = directory
        self.compile = compile
        n = slots or config.slots(batch_size)
        self.frozen_mask = np.zeros((n, 4), dtype=bool)
        self.rng = np.random.default_rng(config.seed)
        self.block = -1
        self.active: Path | None = None
        self.pending: Path | None = None
        self._history_actor = None
        self._history_forward = None
        # Check external actors before starting a potentially long pure stage.
        self._external = {Path(p): _load_frozen(Path(p)) for p in config.opponents}
        self._external_forwards = {}

    def _sample_masks(self, count: int) -> np.ndarray:
        choices = _SEAT_MASKS[self.config.frozen_seats]
        return choices[self.rng.integers(len(choices), size=count)]

    def begin(self, completed: int, fresh_engine: bool) -> Path | None:
        """Called at rollout boundaries. Return a newly scheduled opponent."""
        if completed < self.config.after:
            return None
        block = (completed - self.config.after) // self.config.interval
        if block == self.block:
            return None
        self.block = block
        path = choose_opponent(self.config, self.directory, block)
        if path is None or path == self.active:
            self.pending = None
            return None
        self.pending = path
        if not self.frozen_mask.any():
            self._switch()
            if fresh_engine:
                self.frozen_mask[:] = self._sample_masks(len(self.frozen_mask))
        return path

    def _prepare(self, actor):
        actor.to(DEVICE)
        if self.compile:
            return torch.compile(actor, mode="reduce-overhead", dynamic=False)
        return actor

    def _switch(self):
        path = self.pending
        assert path is not None
        if path in self._external:
            actor = self._external[path]
            if path not in self._external_forwards:
                self._external_forwards[path] = self._prepare(actor)
            self.forward = self._external_forwards[path]
        else:
            actor = _load_frozen(path)
            if self._history_actor is None:
                self._history_actor = actor
                self._history_forward = self._prepare(actor)
            else:
                # Same-run snapshots share a layout. Keep graph addresses stable.
                self._history_actor.load_state_dict(actor.state_dict())
            self.forward = self._history_forward
        self.needs_offers = uses_offer_mask(actor)
        self.active, self.pending = path, None

    def route(self, live_logits, states, masks, players):
        """Select raw logits before folding trades and sampling one action."""
        n = len(self.frozen_mask)
        roles = np.zeros(len(players), dtype=np.int8)
        frozen = self.frozen_mask[np.arange(n), players[:n]]
        mixed_slot = self.frozen_mask.any(axis=1)
        use_other = torch.from_numpy(frozen).to(live_logits.device, non_blocking=True)
        role = {"history": HISTORY, "external": EXTERNAL}.get(self.config.kind, MIXED)
        roles[:n] = np.where(frozen, FROZEN, np.where(mixed_slot, role, PURE))
        # Save the live output before another compiled forward can reuse storage.
        logits = live_logits.clone()
        inputs = (states[:n],)
        if self.needs_offers:
            inputs += (masks[:n, TRADE_OFFERS],)
        other = self.forward(*inputs)
        logits[:n] = torch.where(use_other[:, None], other, logits[:n])
        return logits, roles

    def advance(self, ended):
        reset = ended[: len(self.frozen_mask)]
        if not reset.any():
            return
        if self.pending is not None:
            self.frozen_mask[reset] = False
            if self.frozen_mask.any():
                return
            self._switch()
        self.frozen_mask[reset] = self._sample_masks(int(reset.sum()))


class MixedTables:
    """Give each pool its own fixed batch, seat assignments and rotation clock."""

    def __init__(self, pools, directory, batch_size, compile):
        self.groups = []
        offset = 0
        for name, n in table_counts(pools, batch_size).items():
            group = MixedPlay(pools[name], directory, batch_size, compile, slots=n)
            self.groups.append((slice(offset, offset + n), group))
            offset += n

    @property
    def active(self):
        return next((g.active for _, g in self.groups if g.active is not None), None)

    def begin(self, completed, fresh_engine):
        scheduled = []
        for _, group in self.groups:
            path = group.begin(completed, fresh_engine)
            if path is not None:
                scheduled.append((group.config.kind, path, len(group.frozen_mask)))
        return scheduled

    def route(self, live_logits, states, masks, players):
        logits = live_logits.clone()
        roles = np.zeros(len(players), dtype=np.int8)
        for rows, group in self.groups:
            if group.active is not None:
                logits[rows], roles[rows] = group.route(
                    logits[rows], states[rows], masks[rows], players[rows]
                )
        return logits, roles

    def advance(self, ended):
        for rows, group in self.groups:
            if group.active is not None:
                group.advance(ended[rows])


def learner_indices(roles, device):
    rows = np.asarray(roles).ravel()
    idx = np.flatnonzero(rows != FROZEN)
    return torch.as_tensor(idx, device=device), {
        "learner_steps": len(idx),
        "frozen_steps": len(rows) - len(idx),
        "mixed_learner_fraction": 1 - np.count_nonzero(rows == PURE) / len(idx),
        "history_learner_fraction": np.count_nonzero(rows == HISTORY) / len(idx),
        "external_learner_fraction": np.count_nonzero(rows == EXTERNAL) / len(idx),
    }
