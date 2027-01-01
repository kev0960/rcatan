"""The critic's privileged features (`Engine.state_with_privileged`) and the
privileged critic in PPO."""

import numpy as np
import torch

from catan_engine import Engine
from train.critic.build import build_critic
from train.ppo import ACTOR_INPUT_SIZE, PRIVILEGED_LEN, PPO

RESOURCES = ["brick", "lumber", "ore", "grain", "wool"]
PER_PLAYER = 11


def _random_steps(engine: Engine, rng: np.random.Generator, steps: int) -> None:
    for _ in range(steps):
        mask = engine.get_action_mask()
        engine.step([int(rng.choice(np.flatnonzero(m))) for m in mask])


def test_privileged_features_match_the_hidden_state():
    batch_size = 16
    engine = Engine(batch_size=batch_size, seed=3)
    rng = np.random.default_rng(3)
    checked = 0
    saw_hidden_vp = False
    for _ in range(40):
        _random_steps(engine, rng, 25)
        states, players, privileged = engine.state_with_privileged()
        plain_states, plain_players = engine.state()
        # The state itself is the same one `state()` gives.
        np.testing.assert_array_equal(states, plain_states)
        np.testing.assert_array_equal(players, plain_players)
        assert privileged.shape == (batch_size, PRIVILEGED_LEN)
        assert privileged.dtype == np.float32

        for b in range(batch_size):
            full = engine.full_state(b)
            current = int(players[b])
            assert full["current_player"] == current
            for offset in range(1, 4):
                p = full["players"][(current + offset) % 4]
                row = privileged[b, (offset - 1) * PER_PLAYER : offset * PER_PLAYER]
                cards = np.array([p["cards"][r] for r in RESOURCES])
                np.testing.assert_allclose(
                    row[:5], np.minimum(cards / 10, 1), rtol=0, atol=1e-6
                )
                # Per-type counts are clipped at 5; compare the total when
                # none is.
                dev = row[5:10] * 5
                if (row[5:10] < 1).all():
                    assert round(dev.sum()) == p["dev_cards"]
                assert abs(row[10] * 10 - p["vp"]) < 1e-5
                saw_hidden_vp |= p["vp"] > p["public_vp"]
            checked += 1
    assert checked == 40 * batch_size
    # The VP feature carries something the state doesn't show.
    assert saw_hidden_vp


def test_privileged_critic_takes_the_longer_input():
    for network in ("graph", "ff"):
        critic = build_critic(network, privileged=True)
        x = torch.zeros(3, ACTOR_INPUT_SIZE + PRIVILEGED_LEN)
        assert critic(x).shape == (3, 1)


@torch.no_grad()
def test_wider_critic_sees_private_features_after_public_state():
    ppo = PPO(
        batch_size=3,
        critic_privileged=True,
        critic_hidden_size=192,
    )
    assert ppo.actor.encoder.global_dim == 199
    assert ppo.actor.encoder.input.out_features == 128
    assert ppo.critic.encoder.global_dim == 199 + PRIVILEGED_LEN
    assert ppo.critic.value_head[0].out_features == 192
    for conv in ppo.critic.encoder.convs:
        assert (conv.heads, conv.out_channels) == (4, 48)

    _random_steps(ppo.engine, np.random.default_rng(4), 40)
    states, _, private = ppo.engine.state_with_privileged()
    public = states
    inputs = []
    ppo.critic.register_forward_pre_hook(lambda _, args: inputs.append(args[0]))
    collected, *_, privileged, _ = ppo.step()
    assert not inputs
    np.testing.assert_array_equal(collected.cpu().numpy(), public)
    np.testing.assert_array_equal(privileged.cpu().numpy(), private)
    values = ppo._score_values(collected, privileged)
    np.testing.assert_array_equal(inputs[0].cpu().numpy(), np.hstack([public, private]))
    assert values.shape == (3,) and torch.isfinite(values).all()


@torch.no_grad()
def test_chunked_value_scoring_matches_per_step():
    ppo = PPO(batch_size=3, network="graph", critic_privileged=True)
    ppo.observe(5)
    expected = torch.stack(
        [
            ppo._critic(torch.cat([s, p], dim=-1)).squeeze(-1)
            for s, p in zip(ppo.buf_states, ppo.buf_privileged)
        ]
    )
    flat_states = torch.stack(ppo.buf_states).flatten(0, 1)
    flat_privileged = torch.stack(ppo.buf_privileged).flatten(0, 1)
    # Chunk size 4 over 15 states exercises both full chunks and a short tail.
    chunked = ppo._score_values(flat_states, flat_privileged, batch_size=4).view(5, 3)
    torch.testing.assert_close(chunked, expected, atol=1e-5, rtol=1e-5)


def test_multi_graph_plain_critic_ignores_belief_privileged_features():
    ppo = PPO(batch_size=2, network="multi_graph", critic_privileged=False)
    ppo.observe(4)
    assert len(ppo.buf_privileged) == 4
    metrics = ppo.train(mini_batch_size=4)
    assert np.isfinite(metrics["critic_loss"])
    assert not ppo.buf_states and not ppo.buf_privileged


def test_privileged_ppo_collects_and_trains():
    ppo = PPO(batch_size=4, network="graph", critic_privileged=True)
    ppo.observe(20)
    assert len(ppo.buf_privileged) == 20
    assert ppo.buf_privileged[0].shape == (4, PRIVILEGED_LEN)
    metrics = ppo.train(mini_batch_size=32, micro_batch_size=16)
    assert np.isfinite(metrics["critic_loss"])
    assert not ppo.buf_privileged


def test_resume_across_critic_kinds_keeps_only_the_actor(tmp_path):
    plain = PPO(batch_size=2, network="graph", critic_privileged=False)
    path = tmp_path / "train_latest.pt"
    plain.save_training_state(path, iteration=7)

    privileged = PPO(batch_size=2, network="graph", critic_privileged=True)
    iteration, critic_restored = privileged.load_checkpoint(path)
    assert (iteration, critic_restored) == (7, False)
    for a, b in zip(plain.actor.parameters(), privileged.actor.parameters()):
        assert torch.equal(a.cpu(), b.cpu())

    # The same kind restores the critic too.
    again = PPO(batch_size=2, network="graph", critic_privileged=False)
    assert again.load_checkpoint(path) == (7, True)



def test_actor_weight_decay_shrinks_only_weight_matrices():
    ppo = PPO(batch_size=4, network="graph", actor_weight_decay=0.5)
    ppo.set_actor_lr(0.1)
    # Turn Adam's own update off, so only the decay moves the actor.
    steps = []
    ppo.actor_optimizer.step = lambda: steps.append(1)
    before = {n: p.detach().clone() for n, p in ppo.actor.named_parameters()}
    ppo.observe(4)
    metrics = ppo.train(mini_batch_size=16)
    assert steps
    scale = (1 - 0.1 * 0.5) ** len(steps)
    for n, p in ppo.actor.named_parameters():
        expected = before[n] * scale if p.ndim >= 2 else before[n]
        torch.testing.assert_close(p, expected, msg=n)
    assert metrics["actor_weight_norm"] == ppo.actor_weight_norm()
