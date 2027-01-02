"""Experiment file, launch confirmation and independent opponent pools."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from train import __main__ as cli
from train.mixed_play import (
    EXTERNAL,
    FROZEN,
    HISTORY,
    PURE,
    MixedTables,
    choose_opponent,
    resolve_mix,
    table_counts,
)
from train.ppo import ACTOR_INPUT_SIZE, ACTOR_OUTPUT_SIZE, DEVICE, PPO


@pytest.fixture
def experiment(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "BASELINE_CHECKPOINT", None)
    path = tmp_path / "example.json"

    def set_file(data, *flags):
        path.write_text(json.dumps(data))
        monkeypatch.setattr(sys, "argv", ["train", "--config", str(path), *flags])
        return path

    return set_file


def test_preview_overrides_and_decline_before_allocation(experiment, monkeypatch, capsys):
    experiment({
        "run": {"iterations": 4, "compile": True},
        "model": {"network": "multi_graph", "hidden_size": 64},
        "ppo": {"batch_size": 64, "vp_reward_fade": [1, 4]},
        "mixed_play": {"history": {"after": 2, "fraction": 0.1}},
    }, "--iterations", "5", "--no-compile", "--batch-size", "128")
    monkeypatch.setattr(cli, "PPO", lambda **kw: pytest.fail("allocated before approval"))
    monkeypatch.setattr("builtins.input", lambda prompt: "")
    cli.main()
    text = capsys.readouterr().out
    assert "1 through 5" in text and "128 games" in text and "compile=false" in text
    assert "10.0% from iteration 3, 17 tables" in text and "hidden_size=64" in text
    assert "Training cancelled" in text
    assert not cli.CHECKPOINT_ROOT.exists() and not cli.LOG_DIR.exists()


def test_no_stdin_never_implies_consent(experiment, monkeypatch):
    experiment({})

    def closed(prompt):
        raise EOFError

    monkeypatch.setattr("builtins.input", closed)
    with pytest.raises(SystemExit, match="--yes"):
        cli.main()
    assert not cli.CHECKPOINT_ROOT.exists()


@pytest.mark.parametrize("bad", [
    {"ppo": {"batch_szie": 128}}, {"yes": True}, {"compile": "false"},
    {"model": {"actor_layers": True}}, {"num_steps": 0}, {"discount_factor": 2},
    {"max_grad_norm": float("nan")}, {"network": "missing"},
    {"iterations": 8, "run": {"iterations": 9}},
    {"mixed_play": {"history": {"weights": [1]}}},
    {"mixed_play": {"history": {"progress": [0, 0.5]}}},
    {"mixed_play": {"history": {"interval": 0}}},
    {"mixed_play": {"history": {"frozen_seats": 0}}},
    {"mixed_play": {"history": {"frozen_seats": 4}}},
    {"mixed_play": {"history": {"frozen_seats": True}}},
    {"mixed_play": {"external": {"opponents": ["missing.pt"]}}},
    {"mixed_play": {"external": {}}},
    {"mixed_play": {"combined": False}},
])
def test_bad_config_before_training(bad, experiment, monkeypatch):
    experiment(bad)
    monkeypatch.setattr("builtins.input", lambda _: pytest.fail("invalid plan"))
    with pytest.raises(SystemExit):
        cli.main()
    assert not cli.CHECKPOINT_ROOT.exists()


def test_duplicate_keys(experiment, capsys):
    experiment({}).write_text('{"iterations": 2, "iterations": 7}')
    with pytest.raises(SystemExit):
        cli.parse_args()
    assert "duplicate key" in capsys.readouterr().err


def test_approved_run_and_resume_without_source_file(experiment, monkeypatch):
    path = experiment({
        "run": {"iterations": 1, "compile": False, "seed": 1234},
        "model": {"network": "ff"},
        "ppo": {"num_steps": 10, "batch_size": 8, "actor_passes": 1,
                "discount_factor": 0.91, "clip_epsilon": 0.12, "entropy_coef": 0.004},
        "optimizer": {"actor_lr": 0.0002, "critic_weight_decay": 0.007},
        "validation": {"snapshot_every": 2, "validate_every": 2,
                       "validate_matches_random": 2, "validate_matches_checkpoint": 3},
        "mixed_play": {"history": {"after": 1, "fraction": 0.25}},
    })
    prompts = []
    monkeypatch.setattr("builtins.input", lambda prompt: prompts.append(prompt) or "yes")
    calls = []

    def validate(self, **kw):
        calls.append(kw)
        assert (self.discount_factor, self.clip_epsilon) == (0.91, 0.12)
        assert self.entropy_coef == self.trade_proposal_entropy_coef == 0.004
        assert self.critic_weight_decay == 0.007
        return {
            f"{stat}_vs_{opp}": 0
            for stat in ("win_rate", "avg_steps", "avg_vp", "avg_opp_vp")
            for opp in ("random", "50", "75", "baseline_2v2")
        }

    monkeypatch.setattr(PPO, "validate", validate)
    cli.main()
    run = cli.CHECKPOINT_ROOT / cli.RUN_TIMESTAMP
    assert not calls and len(prompts) == 1
    assert not (run / "train_iter_2.pt").exists()
    path.unlink()
    monkeypatch.setattr(sys, "argv", ["train", "--resume", str(run), "--iterations", "1", "--yes"])
    cli.main()
    assert len(prompts) == 1 and len(calls) == 1
    assert (calls[0]["num_matches_random"], calls[0]["num_matches_checkpoint"]) == (2, 3)
    cfg = json.loads((run / "config.json").read_text())
    assert cfg["seed"] == 1234 and not cfg["compile"] and cfg["num_steps"] == 10
    assert cfg["mixed_play"]["history"]["after"] == 1
    assert cfg["resumes"][-1]["changed"] == {}
    assert torch.load(run / "train_iter_2.pt", weights_only=True)["config"] == cfg
    with (cli.LOG_DIR / f"train-{run.name}-from1.csv").open() as f:
        row = next(csv.DictReader(f))
    assert int(row["learner_steps"]) + int(row["frozen_steps"]) == 80


def test_independent_pool_clocks_and_table_ownership(experiment, tmp_path):
    actor = PPO(batch_size=2, network="ff")
    for name in ("actor_iter_100.pt", "actor_iter_250.pt", "actor_iter_1010.pt",
                 "other.pt", "another.pt"):
        actor.save_actor(name)
    experiment({
        "batch_size": 128,
        "mixed_play": {
            "history": {"after": 500, "fraction": 0.1, "interval": 17,
                        "refresh_every": 50, "progress": [0.2, 0.5], "weights": [0, 1]},
            "external": {"after": 1000, "fraction": 0.2, "interval": 33,
                         "opponents": ["other.pt", "another.pt"], "weights": [1, 0]},
        },
    })
    args = cli.parse_args()
    cli.resolve_network_settings(args, None)
    cli.resolve_training_settings(args, None)
    pools = resolve_mix(args, None)
    assert table_counts(pools, 128) == {"history": 16, "external": 31}
    assert choose_opponent(pools["history"], tmp_path, 0).name == "actor_iter_250.pt"
    assert choose_opponent(pools["external"], tmp_path, 0) == Path("other.pt")
    tables = MixedTables(pools, tmp_path, 128, False)
    assert tables.begin(499, True) == [] and tables.active is None
    assert tables.begin(500, False) == [("history", tmp_path / "actor_iter_250.pt", 16)]
    hist, ext = [pool for _, pool in tables.groups]
    assert not hist.frozen_mask.any() and ext.active is None
    tables.advance(np.ones(128, dtype=bool))
    old = hist.frozen_mask.copy()
    tables.begin(1000, False)
    assert np.array_equal(hist.frozen_mask, old) and not ext.frozen_mask.any()
    tables.advance(np.arange(128) >= 16)
    assert np.array_equal(hist.frozen_mask, old) and (ext.frozen_mask.sum(axis=1) == 1).all()
    tables.begin(1032, False)
    assert (hist.block, ext.block) == (31, 0)
    tables.begin(1033, False)
    assert (hist.block, ext.block) == (31, 1)
    hist_seats = hist.frozen_mask.argmax(axis=1)
    ext_seats = ext.frozen_mask.argmax(axis=1)
    players = np.zeros(128, dtype=int)
    players[:16] = (hist_seats + 1) % 4
    players[16:47] = (ext_seats + 1) % 4
    players[0], players[16] = hist_seats[0], ext_seats[0]
    _, roles = tables.route(
        torch.zeros(128, ACTOR_OUTPUT_SIZE, device=DEVICE),
        torch.ones(128, ACTOR_INPUT_SIZE, device=DEVICE),
        torch.ones(128, ACTOR_OUTPUT_SIZE, device=DEVICE, dtype=torch.bool),
        players,
    )
    assert roles.tolist() == [FROZEN] + [HISTORY]*15 + [FROZEN] + [EXTERNAL]*30 + [PURE]*81


def test_mixed_pools_with_1v3_external_allocation_and_preview(experiment, tmp_path, monkeypatch, capsys):
    PPO(batch_size=2, network="ff").save_actor("nt.pt")
    experiment({
        "run": {"iterations": 1, "compile": False},
        "ppo": {"batch_size": 128},
        "mixed_play": {
            "history": {"after": 1500, "fraction": 0.10, "frozen_seats": 1},
            "external": {"after": 3000, "fraction": 0.20, "frozen_seats": 3, "opponents": ["nt.pt"]},
        },
    })
    args = cli.parse_args()
    cli.resolve_network_settings(args, None)
    cli.resolve_training_settings(args, None)
    pools = resolve_mix(args, None)
    assert table_counts(pools, 128) == {"history": 10, "external": 63}
    assert pools["history"].settings().get("frozen_seats") is None
    assert pools["external"].settings()["frozen_seats"] == 3

    monkeypatch.setattr("builtins.input", lambda prompt: "")
    cli.main()
    out = capsys.readouterr().out
    assert "63 tables (1v3)" in out and "10 tables," in out
