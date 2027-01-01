"""Starting a run from another model's weights (see `PPO.init_from`)."""

import numpy as np
import pytest
import torch

from train.__main__ import init_checkpoint
from train.actor.build import build_actor
from train.critic.build import build_critic
from train.ppo import (
    DEVICE,
    INIT_TRADE_LOGIT_OFFSET,
    PRIVILEGED_LEN,
    PPO,
)
from train.shared.state_action_layout import (
    BEFORE_ROLL_STATE_LEN,
    END_TURN,
    INITIATE_TRADE,
    LEGACY_NUM_ACTIONS,
    PRE_TRADE_NUM_ACTIONS,
    STATE_LEN,
)

# The shape of the strongest actors that never trade (20261213-092119):
# four layers, 125 global features, 301 actions.
DONOR_LAYERS = 4
DONOR_STATE_LEN = BEFORE_ROLL_STATE_LEN


@pytest.fixture(autouse=True)
def exact_matmul():
    """Training lets the GPU round matmuls to TF32 (see `train.ppo`), which
    moves a logit by about 4e-4 once a layer has more input columns, even
    zero ones. Compare the networks at full float32 precision."""
    before = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    yield
    torch.set_float32_matmul_precision(before)


def _no_trade_donor(tmp_path, *, critic: bool = True, **metadata):
    """Save a model from before trading and return (path, actor, critic)."""
    torch.manual_seed(0)
    actor = build_actor(
        "graph", DONOR_LAYERS, "entity-robber", DONOR_STATE_LEN, PRE_TRADE_NUM_ACTIONS
    )
    donor_critic = build_critic("graph", True, DONOR_STATE_LEN, 128)
    checkpoint = {
        "network": "graph",
        "num_layers": DONOR_LAYERS,
        "actor_head": "entity-robber",
        "state_len": DONOR_STATE_LEN,
        "num_actions": PRE_TRADE_NUM_ACTIONS,
        "critic_privileged": True,
        "critic_hidden_size": 128,
        **metadata,
    }
    if critic:
        checkpoint |= {
            "iteration": 1500,
            "actor": actor.state_dict(),
            "critic": donor_critic.state_dict(),
        }
    else:
        checkpoint["state_dict"] = actor.state_dict()
    path = tmp_path / "donor.pt"
    torch.save(checkpoint, path)
    return path, actor.to(DEVICE).eval(), donor_critic.to(DEVICE).eval()


def _states(count: int = 16) -> tuple[torch.Tensor, torch.Tensor]:
    """States and privileged features with every float in use, so a weight
    that should have started at zero would show."""
    generator = torch.Generator().manual_seed(1)
    states = torch.rand(count, STATE_LEN, generator=generator)
    privileged = torch.rand(count, PRIVILEGED_LEN, generator=generator)
    return states.to(DEVICE), privileged.to(DEVICE)


@torch.no_grad()
@pytest.mark.parametrize("head", ["entity-trade-shared", "entity-trade-split"])
def test_a_run_started_from_a_no_trade_model_plays_and_values_as_it_did(tmp_path, head):
    path, donor_actor, donor_critic = _no_trade_donor(tmp_path)
    ppo = PPO(batch_size=2, actor_layers=DONOR_LAYERS, actor_head=head)
    assert ppo.init_from(path) is True

    states, privileged = _states()
    logits = ppo.actor(states)
    # The donor reads only the floats it was trained on.
    torch.testing.assert_close(
        logits[:, :PRE_TRADE_NUM_ACTIONS], donor_actor(states), rtol=0, atol=1e-5
    )
    donor_values = donor_critic(
        torch.cat([states[:, :DONOR_STATE_LEN], privileged], dim=-1)
    )
    torch.testing.assert_close(
        ppo.critic(torch.cat([states, privileged], dim=-1)),
        donor_values,
        rtol=0,
        atol=1e-5,
    )


@torch.no_grad()
@pytest.mark.parametrize("head", ["entity-trade-shared", "entity-trade-split"])
def test_trading_starts_a_fixed_step_below_ending_the_turn(tmp_path, head):
    path, _, _ = _no_trade_donor(tmp_path)
    ppo = PPO(batch_size=2, actor_layers=DONOR_LAYERS, actor_head=head)
    ppo.init_from(path)

    logits = ppo.actor(_states()[0])
    torch.testing.assert_close(
        logits[:, INITIATE_TRADE],
        logits[:, END_TURN] + INIT_TRADE_LOGIT_OFFSET,
        rtol=0,
        atol=1e-5,
    )


def test_what_the_donor_lacks_starts_fresh_and_then_trains(tmp_path):
    path, _, _ = _no_trade_donor(tmp_path)
    ppo = PPO(batch_size=4, actor_layers=DONOR_LAYERS)
    fresh_head = {
        name: value.clone() for name, value in ppo.actor.trade_head.state_dict().items()
    }
    ppo.init_from(path)

    for name, value in ppo.actor.trade_head.state_dict().items():
        torch.testing.assert_close(value, fresh_head[name])
    # The new global features start unread.
    donor_inputs = torch.load(path, weights_only=True)["actor"]["encoder.input.weight"]
    added = STATE_LEN - DONOR_STATE_LEN
    assert not ppo.actor.encoder.input.weight[:, -added:].any()
    assert ppo.actor.encoder.input.weight.shape[1] == donor_inputs.shape[1] + added

    ppo.observe(60)
    metrics = ppo.train(mini_batch_size=64)
    assert all(np.isfinite(value) for value in metrics.values())
    # Training gives the new features a use.
    assert ppo.actor.encoder.input.weight[:, -added:].any()


def test_an_actor_checkpoint_leaves_the_critic_fresh(tmp_path):
    path, donor_actor, _ = _no_trade_donor(tmp_path, critic=False)
    ppo = PPO(batch_size=2, actor_layers=DONOR_LAYERS)
    fresh_critic = {name: v.clone() for name, v in ppo.critic.state_dict().items()}
    assert ppo.init_from(path) is False

    for name, value in ppo.critic.state_dict().items():
        torch.testing.assert_close(value, fresh_critic[name])
    states, _ = _states()
    with torch.no_grad():
        torch.testing.assert_close(
            ppo.actor(states)[:, :PRE_TRADE_NUM_ACTIONS],
            donor_actor(states),
            rtol=0,
            atol=1e-5,
        )


@torch.no_grad()
@pytest.mark.parametrize("head", ["entity-trade-shared", "entity-trade-split"])
def test_a_trading_model_is_copied_whole(tmp_path, head):
    donor = PPO(batch_size=2)
    path = tmp_path / "train_latest.pt"
    donor.save_training_state(path, iteration=7)
    ppo = PPO(batch_size=2, actor_head=head)
    assert ppo.init_from(path) is True

    states, privileged = _states()
    torch.testing.assert_close(ppo.actor(states), donor.actor(states))
    critic_input = torch.cat([states, privileged], dim=-1)
    torch.testing.assert_close(ppo.critic(critic_input), donor.critic(critic_input))


def test_models_that_cannot_start_this_run_are_refused(tmp_path):
    path, _, _ = _no_trade_donor(tmp_path)
    with pytest.raises(ValueError, match="--actor-layers 4"):
        PPO(batch_size=2).init_from(path)

    two_step = tmp_path / "two_step.pt"
    PPO(batch_size=2, direct_offers=False).save_training_state(two_step, iteration=1)
    with pytest.raises(ValueError, match="direct_offers"):
        PPO(batch_size=2, direct_offers=True).init_from(two_step)

    # Before RollDice: its pooled actions are not a prefix of today's.
    old, _, _ = _no_trade_donor(tmp_path, num_actions=LEGACY_NUM_ACTIONS)
    with pytest.raises(ValueError, match="300 actions"):
        PPO(batch_size=2, actor_layers=DONOR_LAYERS).init_from(old)


def test_init_checkpoint_prefers_a_runs_training_state(tmp_path, monkeypatch):
    monkeypatch.setattr("train.__main__.CHECKPOINT_ROOT", tmp_path)
    run = tmp_path / "20261213-092119"
    run.mkdir()
    (run / "actor_latest.pt").touch()
    assert init_checkpoint("20261213-092119") == run / "actor_latest.pt"
    (run / "train_latest.pt").touch()
    assert init_checkpoint("20261213-092119") == run / "train_latest.pt"
    assert init_checkpoint(str(run)) == run / "train_latest.pt"
    assert init_checkpoint(str(run / "actor_latest.pt")) == run / "actor_latest.pt"
    with pytest.raises(SystemExit, match="no checkpoint"):
        init_checkpoint("missing")
