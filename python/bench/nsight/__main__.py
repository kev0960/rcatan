"""Profile a short PPO rollout and update in memory, without saving training state.

From the python directory, run ./bench/nsight/capture.sh [RUN] [--steps N].
"""

import argparse
import inspect
import json
from pathlib import Path

import torch
from torch.cuda.nvtx import range as nvtx

from train.ppo import PPO, SEED, TRAINING_STATE, vp_reward_scale


def resolve_run(run: Path | None) -> Path:
    root = Path("checkpoints")
    if run is not None:
        return run if run.is_dir() else root / run
    # Run directories are named by timestamp. Skip actor-only runs.
    for checkpoint in sorted(root.glob(f"*/{TRAINING_STATE}"), reverse=True):
        if (checkpoint.parent / "config.json").is_file():
            return checkpoint.parent
    raise FileNotFoundError(f"No run with config.json and {TRAINING_STATE} in {root}")


def trace_network(name, forward):
    # Autograd launches the backward kernels from a different CPU thread.
    # Mark the compiled node on that thread so Nsight can attribute its kernels.
    def begin(grad_outputs):
        torch.cuda.nvtx.range_push(f"{name}.backward")

    def end(grad_inputs, grad_outputs):
        torch.cuda.nvtx.range_pop()

    def call(*inputs):
        phase = "forward" if torch.is_grad_enabled() else "inference"
        with nvtx(f"{name}.{phase}"):
            output = forward(*inputs)
        tensor = output[0] if isinstance(output, tuple) else output
        node = tensor.grad_fn
        if node is not None and "CompiledFunction" in node.name():
            node.register_prehook(begin)
            node.register_hook(end)
        return output

    return call


class TracedEngine:
    """The engine with a range around each call a rollout step makes. What
    `rollout.step` shows between them is tensor conversion and sampling."""

    def __init__(self, engine):
        self.state = nvtx("engine.state")(engine.state)
        self.state_with_privileged = nvtx("engine.state")(engine.state_with_privileged)
        self.get_action_mask = nvtx("engine.action_mask")(engine.get_action_mask)
        self.step = nvtx("engine.step")(engine.step)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "run", type=Path, nargs="?", help="Run name or directory (default: newest full run)"
    )
    parser.add_argument(
        "--steps", type=int, default=64, help="Steps per environment to capture (default: 64)"
    )
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    run = resolve_run(args.run)
    config = json.loads((run / "config.json").read_text())
    checkpoint = run / TRAINING_STATE
    torch.manual_seed(SEED)
    ppo = PPO(**{k: config[k] for k in inspect.signature(PPO).parameters if k in config})
    iteration, restored = ppo.load_checkpoint(checkpoint)
    if not restored:
        raise RuntimeError("Expected a full actor and critic checkpoint")
    ppo.vp_reward_scale = vp_reward_scale(config.get("vp_reward_fade"), iteration)
    batch = config["mini_batch_size"]
    micro = config["micro_batch_size"]
    print(f"Loaded {checkpoint} at iteration {iteration}. Warming up outside capture.", flush=True)
    # Match the usual critic scoring and optimizer batch shapes during warm-up.
    ppo.observe(min(32, args.steps))
    ppo.train(batch, micro)
    ppo.load_checkpoint(checkpoint)
    torch.manual_seed(SEED)

    # Wrap the compiled callables from outside their graphs. Changes exist only
    # in this process. Both observe() and train() use the real PPO implementation.
    ppo._actor = trace_network("actor", ppo._actor)
    if ppo._actor_with_belief is not None:
        ppo._actor_with_belief = trace_network("actor", ppo._actor_with_belief)
    ppo._critic = trace_network("critic", ppo._critic)
    if ppo._critic_with_winner is not None:
        ppo._critic_with_winner = trace_network("critic", ppo._critic_with_winner)
    ppo.engine = TracedEngine(ppo.engine)
    ppo._step = nvtx("rollout.step")(ppo._step)
    ppo._score_values = nvtx("rollout.score_values")(ppo._score_values)
    ppo._decision_intervals = nvtx("returns.intervals")(ppo._decision_intervals)
    ppo.compute_gae = nvtx("returns.gae")(ppo.compute_gae)
    ppo._clip_gradients = nvtx("clip_gradients")(ppo._clip_gradients)
    ppo.actor_optimizer.step = nvtx("adam.actor")(ppo.actor_optimizer.step)
    ppo.critic_optimizer.step = nvtx("adam.critic")(ppo.critic_optimizer.step)
    torch.cuda.synchronize()
    print(f"Capturing {args.steps * config['batch_size']} samples.", flush=True)
    with torch.cuda.profiler.profile():
        try:
            with nvtx("PPO.observe"):
                ppo.observe(args.steps)
            with nvtx("PPO.train"):
                metrics = ppo.train(batch, micro)
        finally:
            torch.cuda.synchronize()
    print(f"Capture finished. Loss {metrics['loss']:.6f}. No training state saved.")


if __name__ == "__main__":
    main()
