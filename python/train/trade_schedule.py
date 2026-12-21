"""Learning rates for transferring a board policy to player trading."""

from dataclasses import dataclass, replace
from math import isfinite


@dataclass(frozen=True)
class TradeStage:
    iterations: int
    board_lr: float
    trade_lr: float
    board_lr_end: float | None = None
    trade_lr_end: float | None = None

    def rates(self, index: int) -> tuple[float, float]:
        """Zero-based index within this stage. Hold the last rates past it."""

        def rate(start: float, end: float | None) -> float:
            if end is None:
                return start
            if index >= self.iterations - 1:
                return end
            return start + (end - start) * index / (self.iterations - 1)

        return (
            rate(self.board_lr, self.board_lr_end),
            rate(self.trade_lr, self.trade_lr_end),
        )


DEFAULT_STAGES = {
    "learn_trading": TradeStage(500, 0.0, 1e-4, trade_lr_end=6e-5),
    "joint": TradeStage(1000, 3e-5, 6e-5, trade_lr_end=3e-5),
}


def _parse_rate(value: str, iterations: int) -> tuple[float, float | None]:
    parts = value.split(":")
    if len(parts) > 2:
        raise ValueError("expected LR or START:END")
    rates = [float(v) for v in parts]
    if not all(isfinite(v) and v > 0 for v in rates):
        raise ValueError("learning rates must be finite and positive")
    if len(rates) == 1:
        return rates[0], None
    if iterations < 2:
        raise ValueError("linear decay needs at least two iterations")
    return rates[0], rates[1]


def _override(stage: TradeStage, values: list[str], frozen: bool) -> TradeStage:
    iterations = int(values[0])
    if iterations < 0:
        raise ValueError("iterations must be nonnegative")
    if len(values) == 1:
        if iterations == 1:
            # A single update uses the starting rates of the inherited schedule.
            return TradeStage(1, stage.board_lr, stage.trade_lr)
        return replace(stage, iterations=iterations)
    if frozen and len(values) != 2:
        raise ValueError("expected ITERATIONS [TRADE_LR]")
    if not frozen and len(values) != 3:
        raise ValueError("expected ITERATIONS [BOARD_LR TRADE_LR]")
    board, board_end = (0.0, None) if frozen else _parse_rate(values[1], iterations)
    trade, trade_end = _parse_rate(values[-1], iterations)
    return TradeStage(iterations, board, trade, board_end, trade_end)


def resolve_trade_stages(args, previous: dict | None) -> dict[str, TradeStage]:
    """Restore a run's absolute schedule and apply explicit stage overrides."""
    saved = (previous or {}).get("trade_stages")
    if not (saved or args.staged_trading or any(getattr(args, k) for k in DEFAULT_STAGES)):
        return {}
    if not args.resume and not args.init_from:
        raise SystemExit("--staged-trading requires --init-from for a new run")
    if args.network not in (None, "graph") or args.actor_head not in (
        None, "entity-trade-split"
    ):
        raise SystemExit(
            "--staged-trading requires --network graph --actor-head entity-trade-split"
        )
    args.actor_head = "entity-trade-split"
    for option in ("actor_lr", "actor_lr_min", "lr_decay", "lr_decay_to"):
        if getattr(args, option) is not None:
            raise SystemExit(
                f"--{option.replace('_', '-')} conflicts with staged trading. "
                "Set LR or START:END on each stage instead."
            )
    stages = {}
    for name, default in DEFAULT_STAGES.items():
        stage = TradeStage(**saved[name]) if saved else default
        values = getattr(args, name)
        if values:
            try:
                stage = _override(stage, values, frozen=name == "learn_trading")
            except ValueError as error:
                raise SystemExit(f"--{name.replace('_', '-')}: {error}") from error
        stages[name] = stage
    if not any(s.iterations for s in stages.values()):
        raise SystemExit("at least one trading stage must have positive iterations")
    return stages


def trade_rates(stages: dict[str, TradeStage], iteration: int) -> tuple[str, float, float]:
    """Map an absolute iteration to the active stage and its two actor rates."""
    learn, joint = stages["learn_trading"], stages["joint"]
    if iteration < learn.iterations or not joint.iterations:
        return "learn_trading", *learn.rates(iteration)
    return "joint", *joint.rates(iteration - learn.iterations)
