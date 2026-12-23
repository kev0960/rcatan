"""Export trained actors to ONNX for the in-browser client (play/).

    uv run --group export python -m train.export_onnx 20261206-150746 \\
        --out ../play/public/models

Each run's actor becomes `<out>/<run>.onnx`, taking the engine's state
vector (float32 [batch, STATE_LEN]) and returning raw logits (float32
[batch, NUM_ACTIONS]). Multi-graph models also take `offer_mask` (bool
[batch, 320]) for scoring proposals. The client masks illegal actions
itself. `<out>/index.json` lists the exported models for the client's
picker, the first run named being the default.

Only the runs named are exported: nothing is published by accident. Every
export is checked against PyTorch on states from real games before it is
written to the index.
"""

from __future__ import annotations

import argparse
import json
import zlib
from pathlib import Path

import numpy as np
import torch

from catan_engine import Engine

from server.app import resolve_checkpoint

from .ppo import ACTOR_INPUT_SIZE, legal_offer_mask, load_actor, uses_offer_mask

# Largest logit difference allowed between PyTorch and ONNX Runtime. Only
# the argmax matters for play, but a loose bound would hide real bugs.
TOLERANCE = 1e-3


def sample_inputs(num: int, seed: int, with_offers: bool) -> dict[str, np.ndarray]:
    """States from random-move games: setup, robber and late-game positions,
    not just the empty board."""
    engine = Engine(batch_size=1, seed=seed)
    rng = np.random.default_rng(seed)
    states = []
    offers = []
    while len(states) < num:
        s, _ = engine.state()
        states.append(s[0].copy())
        if with_offers:
            offers.append(legal_offer_mask(engine)[0])
        mask = engine.get_action_mask()[0]
        engine.step([int(rng.choice(np.flatnonzero(mask)))])
    inputs = {"state": np.stack(states).astype(np.float32)}
    if with_offers:
        inputs["offer_mask"] = np.stack(offers)
    return inputs


def export_run(run: str, out_dir: Path) -> dict:
    path = resolve_checkpoint(run)
    if path is None:
        raise SystemExit(f"no checkpoint for run {run!r}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    actor = load_actor(path, device="cpu")
    out = out_dir / f"{run}.onnx"
    inputs = sample_inputs(400, zlib.crc32(run.encode()), uses_offer_mask(actor))
    tensors = tuple(torch.from_numpy(x) for x in inputs.values())
    torch.onnx.export(
        actor,
        tuple(x[:1] for x in tensors),
        str(out),
        input_names=list(inputs),
        output_names=["logits"],
        dynamic_axes={name: {0: "batch"} for name in [*inputs, "logits"]},
        opset_version=17,
        dynamo=False,
    )

    import onnxruntime as ort

    session = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    got = session.run(None, inputs)[0]
    with torch.no_grad():
        want = actor(*tensors).numpy()
    diff = float(np.abs(got - want).max())
    argmax_agree = float((got.argmax(1) == want.argmax(1)).mean())
    if diff > TOLERANCE:
        out.unlink()
        raise SystemExit(f"{run}: ONNX logits differ from PyTorch by {diff}")
    print(
        f"{run}: {out} ({out.stat().st_size // 1024} KB), "
        f"max logit diff {diff:.2e}, argmax agreement {argmax_agree:.1%}"
    )
    network = checkpoint.get("network", "ff") if "state_dict" in checkpoint else "ff"
    return {
        "id": run,
        "file": out.name,
        "network": network,
        "state_len": ACTOR_INPUT_SIZE,
        "num_actions": int(want.shape[1]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("runs", nargs="+", help="checkpoint runs to export")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "play" / "public" / "models",
        help="output directory (default: play/public/models)",
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    models = [export_run(run, args.out) for run in args.runs]
    index = {"default": models[0]["id"], "models": models}
    (args.out / "index.json").write_text(json.dumps(index, indent=2) + "\n")
    print(f"wrote {args.out / 'index.json'} ({len(models)} models)")


if __name__ == "__main__":
    main()
