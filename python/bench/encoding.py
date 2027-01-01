"""Time the engine -> Python -> torch path of a rollout step, stage by stage.

Runs the real `PPO._step`, the step `PPO.observe` repeats, with the network
replaced by a stub that returns all-zero logits. What is left is the engine,
the state and mask encoding, the conversion to tensors and the sampling. Games
play out as an untrained policy would play them, from fixed seeds.

From the python directory:

    uv run --no-sync python -m bench.encoding
    CUDA_VISIBLE_DEVICES= uv run --no-sync python -m bench.encoding   # no upload

`cargo bench -p rcatan -- encode` splits the Rust half of `engine.state` and
`engine.action_mask` further.
"""

import argparse
from time import perf_counter_ns

import numpy as np
import torch

from train.ppo import DEVICE, PPO, SEED
from train.shared.state_action_layout import NUM_ACTIONS

# In the order `PPO._step` goes through them.
STATE = "engine.state"
MASK = "engine.action_mask"
UPLOAD = "to torch + upload"
# Folding the offers into one distribution, drawing the actions with their log
# probabilities and entropies, and copying them to the CPU. That copy waits for
# the GPU, so this includes any time spent queued behind other GPU work.
SAMPLE = "sample actions (GPU wait)"
STEP = "engine.step"
REWARDS = "scale rewards, return"
STAGES = (STATE, MASK, UPLOAD, SAMPLE, STEP, REWARDS)


class StepClock:
    """Splits each step into consecutive laps, so the stages of a step add up
    to the whole step."""

    def __init__(self):
        self.laps: dict[str, list[int]] = {stage: [] for stage in STAGES}
        self.start()

    def start(self):
        self.last = perf_counter_ns()

    def lap(self, stage: str):
        now = perf_counter_ns()
        self.laps[stage].append(now - self.last)
        self.last = now


class TimedEngine:
    """The engine calls `_step` makes, with a lap around each."""

    def __init__(self, engine, clock: StepClock):
        self.engine = engine
        self.clock = clock

    def state_with_privileged(self):
        self.clock.start()
        out = self.engine.state_with_privileged()
        self.clock.lap(STATE)
        return out

    def get_action_mask(self, direct_offers: bool):
        out = self.engine.get_action_mask(direct_offers=direct_offers)
        self.clock.lap(MASK)
        return out

    def step(self, actions):
        # `_step` copied the actions to the CPU for this call, which waited for
        # all the sampling work queued on the GPU.
        self.clock.lap(SAMPLE)
        out = self.engine.step(actions)
        self.clock.lap(STEP)
        return out


def measure(batch_size: int, steps: int, warmup: int) -> dict[str, np.ndarray]:
    """Nanoseconds per step for each stage, over `steps` steps."""
    torch.manual_seed(SEED)
    ppo = PPO(batch_size, network="graph", critic_privileged=True)
    logits = torch.zeros(batch_size, NUM_ACTIONS, device=DEVICE)
    clock = StepClock()

    def stub(states):
        # Uploads return before they finish; wait, so they count here and not
        # in the sampling.
        if states.is_cuda:
            torch.cuda.synchronize()
        clock.lap(UPLOAD)
        return logits.clone()

    ppo._actor = stub
    ppo.engine = TimedEngine(ppo.engine, clock)
    with torch.no_grad():
        for i in range(warmup + steps):
            if i == warmup:
                clock.laps = {stage: [] for stage in STAGES}
            ppo._step(None)
            clock.lap(REWARDS)

    # If `_step` changes the calls it makes, the stages above no longer
    # describe it. Fail rather than print a misleading table.
    counts = {stage: len(laps) for stage, laps in clock.laps.items()}
    if set(counts.values()) != {steps}:
        raise RuntimeError(f"PPO._step no longer matches the stages: {counts}")
    return {stage: np.array(laps) for stage, laps in clock.laps.items()}


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--batch-size", type=int, default=128, help="games per step (default: 128)"
    )
    parser.add_argument(
        "--steps", type=int, default=2000, help="steps to time (default: 2000)"
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=300,
        help="untimed steps first, to get past the opening (default: 300)",
    )
    args = parser.parse_args()
    if args.batch_size < 1 or args.steps < 1 or args.warmup < 0:
        parser.error("--batch-size and --steps must be positive, --warmup at least 0")

    laps = measure(args.batch_size, args.steps, args.warmup)
    total = sum(laps.values())
    print(f"{args.batch_size} games, {args.steps} steps, tensors on {DEVICE}\n")
    print(f"{'':26}{'mean us':>9}{'p50':>9}{'p95':>9}{'ns/game':>9}{'share':>8}")
    for name, ns in [*laps.items(), ("whole step", total)]:
        p50, p95 = np.percentile(ns, (50, 95)) / 1e3
        print(
            f"{name:26}{ns.mean() / 1e3:9.1f}{p50:9.1f}{p95:9.1f}"
            f"{ns.mean() / args.batch_size:9.0f}{ns.sum() / total.sum():8.1%}"
        )
    rate = args.batch_size * 1e9 / total.mean()
    print(f"\n{rate:,.0f} decisions/s without the network")


if __name__ == "__main__":
    main()
