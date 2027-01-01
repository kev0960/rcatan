import numpy as np
import pytest
import torch
from catan_engine import Engine

from train.actor.build import build_actor
from train.actor.entity_graph_actor import BilateralExchangeHead
from train.ppo import PPO, DirectOfferActor, fold_offers, legal_offer_mask
from train.shared.state_action_layout import (
    HAND,
    INITIATE_TRADE,
    NUM_TRADE_OFFERS,
    REJECT_TRADE,
    STATE_LEN,
    TRADE_OFFERS,
)


def test_offer_pool_excludes_illegal_rows_and_handles_empty_masks():
    torch.manual_seed(0)
    head = BilateralExchangeHead(16, torch.from_numpy(Engine.trade_offers()))
    state = torch.zeros(3, STATE_LEN)
    state[:, HAND] = 0.3  # Covers every offer in the catalog.
    legal = torch.zeros(3, NUM_TRADE_OFFERS, dtype=torch.bool)
    legal[0, head.active_indices[[0, 10]]] = True
    legal[1, head.active_indices[-1]] = True
    inputs = []
    head.proposal_readout.register_forward_pre_hook(lambda _, args: inputs.append(args[0]))
    *_, summary = head(
        state, torch.randn(3, 16), torch.randn(3, 4, 16), torch.randn(3, 5, 16), legal
    )
    proposals = inputs[0]
    selected = proposals[0, [0, 10]]
    torch.testing.assert_close(summary[0], torch.cat([selected.mean(0), selected.amax(0)]))
    torch.testing.assert_close(summary[1], proposals[1, -1].repeat(2))
    assert torch.equal(summary[2], torch.zeros_like(summary[2]))
    (grad,) = torch.autograd.grad(summary.sum(), proposals)
    assert torch.equal(grad.abs().sum(-1) > 0, legal[:, head.active_indices])


def _after_rejection(choice: int) -> Engine:
    engine = Engine(batch_size=1, seed=0)
    rng = np.random.default_rng(0)
    for _ in range(100):
        mask = engine.get_action_mask()[0]
        if mask[INITIATE_TRADE]:
            break
        engine.step([int(rng.choice(np.flatnonzero(mask)))])
    offers = np.flatnonzero(legal_offer_mask(engine)[0])
    engine.step([TRADE_OFFERS.start + int(offers[choice])])
    while engine.get_action_mask()[0, REJECT_TRADE]:
        engine.step([REJECT_TRADE])
    assert engine.get_action_mask()[0, INITIATE_TRADE]
    assert not legal_offer_mask(engine)[0, offers[choice]]
    return engine


@torch.no_grad()
def test_failed_offer_changes_trade_decision_and_preserves_two_step_policy():
    torch.manual_seed(0)
    games = [_after_rejection(i) for i in (0, 1)]
    states = torch.from_numpy(np.vstack([g.state()[0] for g in games]))
    masks = torch.from_numpy(np.vstack([g.get_action_mask() for g in games]))
    direct = torch.from_numpy(np.vstack([g.get_action_mask(True) for g in games]))
    offers = direct[:, TRADE_OFFERS]
    assert torch.equal(states[0], states[1]) and torch.equal(masks[0], masks[1])
    assert not torch.equal(offers[0], offers[1])

    actor = build_actor("multi_graph", num_layers=1, hidden_size=32)
    wrapped = DirectOfferActor(actor)
    logits = actor(states, offers)
    assert logits[0, INITIATE_TRADE] != logits[1, INITIATE_TRADE]
    folded, _ = fold_offers(logits, direct)
    first = wrapped(states, offers).masked_fill(~masks, -torch.inf).softmax(-1)
    for game in games:
        game.step([INITIATE_TRADE])
    proposing = torch.from_numpy(np.vstack([g.state()[0] for g in games]))
    second = wrapped(proposing, offers)[:, TRADE_OFFERS]
    conditional = second.masked_fill(~offers, -torch.inf).softmax(-1)
    torch.testing.assert_close(
        folded.softmax(-1)[:, TRADE_OFFERS], first[:, INITIATE_TRADE, None] * conditional
    )


@pytest.mark.parametrize("direct", [True, False])
@pytest.mark.parametrize("belief_coef", [0.1, 0.0])
def test_ppo_replays_legal_offers_with_each_observation(direct, belief_coef):
    ppo = PPO(
        batch_size=1,
        network="multi_graph",
        hidden_size=32,
        actor_layers=1,
        actor_passes=1,
        critic_passes=1,
        direct_offers=direct,
        belief_loss_coef=belief_coef,
    )
    ppo.engine = _after_rejection(0)
    expected = legal_offer_mask(ppo.engine)
    seen = []

    def capture(_, args):
        state, *_, offers = args
        seen.extend(zip(state.cpu().numpy(), offers.cpu().numpy()))

    ppo.actor.exchange_head.register_forward_pre_hook(capture)
    ppo.observe(4)
    np.testing.assert_array_equal(seen[0][1], expected[0])
    metrics = ppo.train(mini_batch_size=4, micro_batch_size=2)
    assert np.isfinite(metrics["loss"])
    assert len(seen) == 8
    pairs = [(s.tobytes(), o.tobytes()) for s, o in seen]
    assert sorted(pairs[:4]) == sorted(pairs[4:])
    assert not ppo.buf_offer_masks


@pytest.mark.skipif(not torch.cuda.is_available(), reason="bf16 only runs on the GPU")
def test_bf16_heads_return_float32_logits_close_to_full_precision():
    torch.manual_seed(0)
    actor = build_actor("multi_graph", num_layers=1, hidden_size=64)
    engine = Engine(batch_size=8, seed=0)
    state = torch.from_numpy(np.ascontiguousarray(engine.state()[0][:, :STATE_LEN]))
    offers = torch.ones(8, NUM_TRADE_OFFERS, dtype=torch.bool)
    with torch.no_grad():
        exact = actor.cpu()(state, offers)
        logits = actor.cuda()(state.cuda(), offers.cuda())
    assert logits.dtype == torch.float32
    torch.testing.assert_close(logits.cpu(), exact, atol=0.02, rtol=0)
