"""Training-state snapshots (see `train.__main__.SNAPSHOT_EVERY`)."""

import json
import sys

import pytest
import torch

from train import __main__ as cli
from train.ppo import PPO, TRAINING_STATE, _atomic_save


def test_a_run_keeps_snapshots_and_resumes_from_one(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    # Checkpoints are saved at each validation: make that every iteration,
    # and skip its matches, which take minutes between untrained actors.
    monkeypatch.setattr(cli, "NUM_STEPS", 12)
    monkeypatch.setattr(cli, "VALIDATE_EVERY", 1)
    monkeypatch.setattr(cli, "SNAPSHOT_EVERY", 2)
    metrics = {
        f"{stat}_vs_{opponent}": 0.0
        for stat in ("win_rate", "avg_steps", "avg_vp", "avg_opp_vp")
        for opponent in ("random", "50", "75", "baseline_2v2")
    }
    monkeypatch.setattr(PPO, "validate", lambda self, *args, **kwargs: metrics)
    flags = ["--yes", "--no-compile", "--batch-size", "2", "--actor-passes", "1"]
    monkeypatch.setattr(sys, "argv", ["train", *flags, "--iterations", "5"])
    cli.main()

    run = cli.CHECKPOINT_ROOT / cli.RUN_TIMESTAMP
    assert sorted(p.name for p in run.glob("train_iter_*.pt")) == [
        "train_iter_2.pt",
        "train_iter_4.pt",
    ]
    snapshot = torch.load(run / "train_iter_2.pt", weights_only=True)
    latest = torch.load(run / TRAINING_STATE, weights_only=True)
    assert (snapshot["iteration"], latest["iteration"]) == (2, 5)
    # The whole state, as in train_latest.pt: enough to continue training.
    assert snapshot.keys() == latest.keys()
    weight = "encoder.input.weight"
    assert not torch.equal(snapshot["actor"][weight], latest["actor"][weight])

    # Go back to iteration 2 and train one more, by path and by name.
    for target in (str(run / "train_iter_2.pt"), f"{run.name}/train_iter_2.pt"):
        monkeypatch.setattr(
            sys, "argv", ["train", "--resume", target, *flags, "--iterations", "1"]
        )
        cli.main()
        resumed = torch.load(run / TRAINING_STATE, weights_only=True)
        assert resumed["iteration"] == 3
        assert not torch.equal(resumed["actor"][weight], snapshot["actor"][weight])
        assert (cli.LOG_DIR / f"train-{run.name}-from2.csv").is_file()
    config = json.loads((run / cli.RUN_CONFIG).read_text())
    assert [r["from_iter"] for r in config["resumes"]] == [2, 2]
    assert config["iterations"] == 3


def test_interrupted_save_keeps_the_previous_checkpoint(tmp_path, monkeypatch):
    path = tmp_path / "run" / TRAINING_STATE
    _atomic_save({"iteration": 10}, path)

    def die_midway(checkpoint, f):
        f.write(b"partial")
        raise KeyboardInterrupt

    monkeypatch.setattr(torch, "save", die_midway)
    with pytest.raises(KeyboardInterrupt):
        _atomic_save({"iteration": 20}, path)

    assert torch.load(path, weights_only=True) == {"iteration": 10}
