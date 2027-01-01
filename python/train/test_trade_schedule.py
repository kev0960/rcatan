import csv
import json
import sys
from dataclasses import asdict

import pytest
import torch

from train import __main__ as cli
from train.actor.build import build_actor
from train.ppo import DEVICE, PPO, TRAINING_STATE, load_actor
from train.shared.state_action_layout import (
    ACCEPT_TRADE,
    INITIATE_TRADE,
    PRE_TRADE_NUM_ACTIONS,
    PRE_TRADE_STATE_LEN,
    REJECT_TRADE,
    SELECT_NO_TRADE_PARTNER,
    STATE_LEN,
    TRADE_OFFERS,
)
from train.trade_schedule import resolve_trade_stages, trade_rates


def _stages(monkeypatch, *flags):
    monkeypatch.setattr(sys, "argv", ["train", "--init-from", "donor", *flags])
    return resolve_trade_stages(cli.parse_args(), None)


def test_stage_boundaries_and_skipping(monkeypatch):
    plan = _stages(monkeypatch, "--staged-trading")
    assert list(plan) == ["learn_trading", "joint"]
    assert sum(stage.iterations for stage in plan.values()) == 1500
    assert trade_rates(plan, 0) == ("learn_trading", 0, 1e-4)
    assert trade_rates(plan, 499) == ("learn_trading", 0, 6e-5)
    assert trade_rates(plan, 500) == ("joint", 3e-5, 6e-5)
    assert trade_rates(plan, 833)[1:] == pytest.approx((3e-5, 5e-5))
    assert trade_rates(plan, 1499) == trade_rates(plan, 1500) == ("joint", 3e-5, 3e-5)
    rates = [trade_rates(plan, i) for i in range(1500)]
    assert all(board == (0 if i < 500 else 3e-5) for i, (_, board, _) in enumerate(rates))
    assert all(a[2] >= b[2] >= 3e-5 for a, b in zip(rates, rates[1:]))

    plan = _stages(
        monkeypatch, "--learn-trading", "0", "--joint", "3", "1e-5:2e-6",
        "3e-5:1e-5",
    )
    assert trade_rates(plan, 0) == ("joint", 1e-5, 3e-5)
    assert trade_rates(plan, 1)[1:] == pytest.approx((6e-6, 2e-5))
    assert trade_rates(plan, 2) == trade_rates(plan, 10) == ("joint", 2e-6, 1e-5)

    frozen = _stages(monkeypatch, "--joint", "0")
    assert trade_rates(frozen, 500) == ("learn_trading", 0, 6e-5)
    single = _stages(monkeypatch, "--joint", "1")
    assert trade_rates(single, 500) == trade_rates(single, 501) == ("joint", 3e-5, 6e-5)


def test_resume_overrides_and_interrupted_extensions(monkeypatch):
    # A saved run can use a constant trading rate and a lower board endpoint.
    # A change to the defaults must leave both choices intact on resume.
    plan = _stages(
        monkeypatch, "--learn-trading", "500", "1e-4",
        "--joint", "500", "1e-5:5e-6", "3e-5",
    )
    previous = {
        "trade_stages": {name: asdict(stage) for name, stage in plan.items()},
        "iterations": 1600,
    }
    resume = ["train", "--resume", "run"]
    monkeypatch.setattr(sys, "argv", resume)
    args = cli.parse_args()
    restored = resolve_trade_stages(args, previous)
    cli.resolve_lr_settings(args, previous, 1550, restored)
    assert restored == plan and args.iterations == 50
    assert trade_rates(restored, 499) == ("learn_trading", 0, 1e-4)
    assert trade_rates(restored, 1550) == ("joint", 5e-6, 3e-5)

    monkeypatch.setattr(sys, "argv", [*resume, "--joint", "100"])
    args = cli.parse_args()
    shorter = resolve_trade_stages(args, previous)
    cli.resolve_lr_settings(args, previous, 505, shorter)
    assert args.iterations == 95
    assert trade_rates(shorter, 599) == ("joint", 5e-6, 3e-5)


@pytest.mark.parametrize("flags", [
    ["--joint", "-1"],
    ["--learn-trading", "2", "nan"],
    ["--joint", "2", "0", "1e-5"],
    ["--joint", "2", "1e-5"],
    ["--learn-trading", "1", "1e-4:1e-5"],
    ["--staged-trading", "--lr-decay", "linear"],
    ["--staged-trading", "--actor-head", "entity-trade-shared"],
    ["--learn-trading", "0", "--joint", "0"],
])
def test_invalid_stage_settings(monkeypatch, flags):
    with pytest.raises(SystemExit):
        _stages(monkeypatch, *flags)


def test_frozen_actor_can_learn_every_trade_decision():
    torch.manual_seed(1)
    ppo = PPO(2, actor_head="entity-trade-split", actor_weight_decay=0.1)
    ppo.set_actor_lr(0, trade_lr=1e-4)
    board, trade = [g["params"] for g in ppo.actor_optimizer.param_groups]
    assert all(not p.requires_grad for p in board)
    assert set(trade) == set(ppo.actor.trade_branch.parameters())
    before = [p.detach().clone() for p in board]
    branch = ppo.actor.trade_branch
    # Exercise each readout independently of what a short rollout samples.
    logits = ppo.actor(torch.rand(8, STATE_LEN, device=DEVICE))
    actions = [
        INITIATE_TRADE, TRADE_OFFERS.start, ACCEPT_TRADE, REJECT_TRADE,
        *range(SELECT_NO_TRADE_PARTNER, SELECT_NO_TRADE_PARTNER + 4),
    ]
    logits[torch.arange(8), actions].sum().backward()
    assert branch.readout.weight.grad.abs().sum(dim=1).gt(0).all()
    assert branch.evaluator.score.weight.grad.abs().sum() > 0
    assert branch.evaluator.response.weight.grad.abs().sum(dim=1).gt(0).all()
    assert branch.project.weight.grad[:, -1].abs().sum() > 0
    ppo.actor_optimizer.step()
    ppo._decay_actor_weights()
    assert all(torch.equal(old, p) for old, p in zip(before, board))
    assert all(p not in ppo.actor_optimizer.state for p in board)

    ppo.set_actor_lr(0.01, trade_lr=0.02)
    assert all(p.requires_grad for p in board)
    board_before = board[0].detach().clone()
    trade_before = branch.project.weight.detach().clone()
    ppo._decay_actor_weights()
    torch.testing.assert_close(board[0], board_before * 0.999)
    torch.testing.assert_close(branch.project.weight, trade_before * 0.998)


def test_compiled_actor_unfreezes_at_joint_training():
    # Exercise compiled backward graphs without requiring the GPU compiler.
    ppo = PPO(2, actor_layers=1, actor_head="entity-trade-split")
    actor = torch.compile(ppo.actor, backend="aot_eager")
    states = torch.rand(2, STATE_LEN, device=DEVICE)
    for lr in (0, 1e-5):
        ppo.set_actor_lr(lr, trade_lr=3e-5)
        ppo.actor_optimizer.zero_grad()
        actor(states)[:, INITIATE_TRADE].sum().backward()
        assert ppo.actor.trade_branch.readout.weight.grad is not None
        grad = ppo.actor.encoder.input.weight.grad
        if lr:
            assert grad is not None and grad.abs().sum() > 0
        else:
            assert grad is None


def test_cli_resumes_in_frozen_stage_and_finishes_plan(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "NUM_STEPS", 12)
    donor = build_actor("graph", 1, "entity-robber", PRE_TRADE_STATE_LEN, PRE_TRADE_NUM_ACTIONS)
    torch.save({
        "network": "graph", "num_layers": 1, "actor_head": "entity-robber",
        "state_len": PRE_TRADE_STATE_LEN, "num_actions": PRE_TRADE_NUM_ACTIONS,
        "state_dict": donor.state_dict(),
    }, "donor.pt")
    monkeypatch.setattr(sys, "argv", [
        "train", "--init-from", "donor.pt", "--yes", "--no-compile", "--batch-size", "2",
        "--actor-passes", "1", "--iterations", "1", "--critic-lr-scale", "2",
        "--learn-trading", "2", "--joint", "2",
    ])
    cli.main()
    run = cli.CHECKPOINT_ROOT / cli.RUN_TIMESTAMP
    ppo = PPO(2, actor_layers=1, actor_head="entity-trade-split")
    assert ppo.load_checkpoint(run / TRAINING_STATE) == (1, True)
    assert not ppo.actor.encoder.input.weight.requires_grad
    assert ppo.critic.encoder.input.weight.requires_grad
    assert ppo.critic_optimizer.state
    assert ppo.actor_lr == 0 and ppo.trade_lr == 1e-4 and ppo.critic_lr == 2e-4
    before = ppo.actor.encoder.input.weight.detach().clone()
    # The full training state carries the schedule even without config.json.
    (run / cli.RUN_CONFIG).unlink()
    monkeypatch.setattr(sys, "argv", ["train", "--resume", str(run), "--yes", "--no-compile"])
    cli.main()
    assert ppo.load_checkpoint(run / TRAINING_STATE) == (4, True)
    assert ppo.actor.encoder.input.weight.requires_grad
    assert not torch.equal(before, ppo.actor.encoder.input.weight)
    assert ppo.actor_optimizer.state[ppo.actor.trade_branch.readout.weight]["step"] == 4
    assert ppo.actor_optimizer.state[ppo.actor.encoder.input.weight]["step"] == 2
    config = json.loads((run / cli.RUN_CONFIG).read_text())
    assert list(config["trade_stages"]) == ["learn_trading", "joint"]
    assert config["trade_stages"]["learn_trading"]["trade_lr_end"] == 6e-5
    assert config["trade_stages"]["joint"]["trade_lr_end"] == 3e-5
    with (cli.LOG_DIR / f"train-{run.name}-from1.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [row["trade_stage"] for row in rows] == ["1", "2", "2"]
    assert [float(row["actor_lr"]) for row in rows] == [0, 3e-5, 3e-5]
    assert [float(row["trade_lr"]) for row in rows] == [6e-5, 6e-5, 3e-5]
    assert [float(row["critic_lr"]) for row in rows] == [1.2e-4, 1.2e-4, 6e-5]
    assert all(float(row["vp_reward_scale"]) == 0 for row in rows)
    loaded = load_actor(run / "actor_latest.pt")
    states = torch.rand(2, STATE_LEN, device=DEVICE)
    torch.testing.assert_close(loaded(states), ppo.match_actor(states))
