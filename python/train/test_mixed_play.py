import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from train import __main__ as cli
from train import mixed_play
from train.mixed_play import FROZEN, MIXED, PURE, MixConfig, MixedPlay, choose_opponent
from train.ppo import ACTOR_INPUT_SIZE, ACTOR_OUTPUT_SIZE, DEVICE, PPO


def test_history_schedule_balances_sources_and_excludes_the_future(tmp_path):
    cfg = MixConfig(opponents=("previous.pt", "graph.pt"))
    assert cfg.slots(128) == 47
    assert choose_opponent(MixConfig(), tmp_path, 0) is None
    for n in (500, 700, 900, 1400):
        (tmp_path / f"actor_iter_{n}.pt").touch()
    choices = [choose_opponent(cfg, tmp_path, k) for k in range(3)]
    assert set(choices) >= {Path(p) for p in cfg.opponents}
    history = [p for p in choices if p.parent == tmp_path]
    assert len(history) == 1
    assert history[0].name in {"actor_iter_500.pt", "actor_iter_700.pt", "actor_iter_900.pt"}
    assert choices == [choose_opponent(cfg, tmp_path, k) for k in range(3)]
    (tmp_path / "actor_iter_1400.pt").unlink()
    assert choices == [choose_opponent(cfg, tmp_path, k) for k in range(3)]


def test_rotation_waits_for_games_and_reuses_frozen_weights(tmp_path, monkeypatch):
    p = PPO(batch_size=6, network="ff")
    paths = [tmp_path / f"actor_iter_{n}.pt" for n in (500, 700)]
    for i, path in enumerate(paths):
        with torch.no_grad():
            for param in p.actor.parameters():
                param.fill_(i)
        p.save_actor(path)
    monkeypatch.setattr(mixed_play, "choose_opponent", lambda cfg, root, k: paths[k])
    mix = MixedPlay(MixConfig(), tmp_path, 6, False)
    assert mix.begin(999, True) is None
    assert mix.begin(1000, False) == paths[0]
    assert mix.seats.tolist() == [-1, -1]  # pure games already in flight
    mix.advance(np.array([True, True, False, False, False, False]))
    assert (mix.seats >= 0).all()
    seat = mix.seats[1]
    param = next(mix.forward.parameters())
    assert not param.requires_grad and (param == 0).all()
    assert mix.begin(1024, False) is None
    assert mix.begin(1025, False) == paths[1]
    mix.advance(np.array([True, False, False, False, False, False]))
    assert mix.seats.tolist() == [-1, seat]
    assert mix.active == paths[0]
    assert (param == 0).all()
    mix.advance(np.array([False, True, False, False, False, False]))
    assert mix.active == paths[1]
    assert mix.seats[0] == -1 and mix.seats[1] >= 0
    assert next(mix.forward.parameters()) is param
    assert (param == 1).all()


def test_fixed_forward_shapes_and_seat_routing(tmp_path):
    mix = MixedPlay(MixConfig(), tmp_path, 8, False)
    mix.seats[:] = [0, 2, -1]
    live = torch.zeros(8, ACTOR_OUTPUT_SIZE)
    states = torch.randn(8, ACTOR_INPUT_SIZE)
    masks = torch.ones_like(live, dtype=torch.bool)
    mix.needs_offers = True

    def frozen(s, offers):
        assert s.shape == (3, ACTOR_INPUT_SIZE)
        torch.testing.assert_close(offers, masks[:3, mixed_play.TRADE_OFFERS])
        return torch.ones_like(live[:3])

    mix.forward = frozen
    for players, expected in [
        ([0, 1, 0], [FROZEN, MIXED, PURE]),
        ([1, 2, 3], [MIXED, FROZEN, PURE]),
        ([3, 0, 1], [MIXED, MIXED, PURE]),
    ]:
        logits, roles = mix.route(live, states, masks, np.array(players + [0] * 5))
        assert roles.tolist() == expected + [PURE] * 5
        assert torch.all(logits[roles == FROZEN] == 1)
        assert torch.all(logits[roles != FROZEN] == 0)
        assert torch.all(live == 0)


@pytest.mark.parametrize("advantage", ["gae", "mc"])
def test_only_learner_decisions_reach_updates(tmp_path, advantage):
    # Different architectures. One minibatch so KL must be zero on live rows.
    path = tmp_path / "other.pt"
    PPO(batch_size=2, network="graph", actor_layers=1).save_actor(path)
    p = PPO(batch_size=8, network="ff", actor_passes=1, advantage=advantage)
    cfg = MixConfig(after=0, opponents=(str(path),))
    p.mixed_play = mix = MixedPlay(cfg, tmp_path, 8, False)
    mix.begin(0, True)
    old = [param.detach().clone() for param in mix.forward.parameters()]
    p.observe(8)
    p.observe(8)
    roles = np.asarray(p.buf_roles)
    assert (roles == FROZEN).any()
    for row, logp in zip(roles, p.buf_log_probs):
        # If any of these reach PPO the probability ratio will overflow.
        logp[torch.as_tensor(row == FROZEN, device=DEVICE)] = -10000
    stats = p.train(128, micro_batch_size=32)
    assert stats["approx_kl"] == pytest.approx(0, abs=1e-6)
    assert stats["frozen_steps"] == (roles == FROZEN).sum()
    assert stats["learner_steps"] + stats["frozen_steps"] == 128
    assert stats["mixed_learner_fraction"] == pytest.approx(
        (roles == MIXED).sum() / stats["learner_steps"]
    )
    assert not p.buf_roles
    assert np.isfinite(list(stats.values())).all()
    for prev, param in zip(old, mix.forward.parameters()):
        assert param.grad is None
        torch.testing.assert_close(prev, param)


def test_cli_opt_in_resume_and_disable(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "NUM_STEPS", 12)
    PPO(batch_size=2, network="ff").save_actor("opponent.pt")

    def run(*flags):
        monkeypatch.setattr(sys, "argv", ["train", "--iterations", "1", "--yes", "--no-compile", *flags])
        cli.main()
        return json.loads((cli.CHECKPOINT_ROOT / cli.RUN_TIMESTAMP / "config.json").read_text())

    first = run("--network", "ff", "--batch-size", "8", "--mix-after", "1",
                "--mix-opponent", "opponent.pt")
    resumed = run("--resume", cli.RUN_TIMESTAMP)
    assert first["mixed_play"] == resumed["mixed_play"]
    for suffix, active in [("", False), ("-from1", True)]:
        with (cli.LOG_DIR / f"train-{cli.RUN_TIMESTAMP}{suffix}.csv").open() as f:
            row = next(csv.DictReader(f))
        assert (float(row["frozen_steps"]) > 0) == active
        assert float(row["learner_steps"]) + float(row["frozen_steps"]) == 96
    assert run("--resume", cli.RUN_TIMESTAMP, "--no-mixed-play")["mixed_play"] is None
