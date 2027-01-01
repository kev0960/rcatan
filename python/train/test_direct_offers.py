"""Direct offers: a trade offer as one decision (see `train.ppo.DIRECT_OFFERS`)."""

import numpy as np
import pytest
import torch
from catan_engine import Engine
from torch.distributions import Categorical

from train.actor.build import build_actor
from train.ppo import (
    ENTROPY_COEF,
    PPO,
    DirectOfferActor,
    entropy_bonus,
    fold_offers,
    offer_entropy,
)
from train.shared.state_action_layout import (
    ACCEPT_TRADE,
    END_TURN,
    INITIATE_TRADE,
    MAX_TRADE_OFFERS_PER_TURN,
    NUM_ACTIONS,
    REJECT_TRADE,
    SELECT_NO_TRADE_PARTNER,
    STATE_LEN,
    TRADE_OFFERS,
)
from train.trade_metrics import rollout_metrics


def _main_phase_engine(batch_size: int = 8, seed: int = 0) -> Engine:
    """Games played at random until every one can offer a trade."""
    engine = Engine(batch_size=batch_size, seed=seed)
    rng = np.random.default_rng(seed)
    for _ in range(2000):
        mask = engine.get_action_mask()
        if mask[:, INITIATE_TRADE].all():
            return engine
        # Games that can already offer wait; ending the turn would move on.
        actions = []
        for row in mask:
            legal = np.flatnonzero(row)
            if row[INITIATE_TRADE]:
                waiting = [a for a in legal if a not in (INITIATE_TRADE, END_TURN)]
                actions.append(int(waiting[0]) if waiting else int(END_TURN))
            else:
                actions.append(int(rng.choice(legal)))
        engine.step(actions)
    raise AssertionError("the games never all reached a state that can offer")


def test_direct_mask_lists_the_offers_instead_of_initiate_trade():
    engine = _main_phase_engine()
    two_step = engine.get_action_mask()
    direct = engine.get_action_mask(direct_offers=True)
    assert two_step[:, INITIATE_TRADE].all()
    assert not two_step[:, TRADE_OFFERS].any()
    assert not direct[:, INITIATE_TRADE].any()
    assert direct[:, TRADE_OFFERS].any(axis=1).all()

    # Everything but the trade is the same, and the offers are the ones
    # InitiateTrade leads to.
    rest = np.ones(NUM_ACTIONS, dtype=bool)
    rest[INITIATE_TRADE] = False
    rest[TRADE_OFFERS] = False
    np.testing.assert_array_equal(direct[:, rest], two_step[:, rest])
    engine.step([INITIATE_TRADE] * len(direct))
    np.testing.assert_array_equal(
        engine.get_action_mask()[:, TRADE_OFFERS], direct[:, TRADE_OFFERS]
    )
    # Outside the main phase both masks agree.
    np.testing.assert_array_equal(
        engine.get_action_mask(direct_offers=True), engine.get_action_mask()
    )


def test_a_direct_offer_plays_like_initiate_then_offer():
    direct, two_step = _main_phase_engine(), _main_phase_engine()
    mask = direct.get_action_mask(direct_offers=True)
    offers = [
        TRADE_OFFERS.start + int(np.flatnonzero(row[TRADE_OFFERS])[0]) for row in mask
    ]
    direct.step(offers)
    two_step.step([INITIATE_TRADE] * len(offers))
    two_step.step(offers)
    np.testing.assert_array_equal(direct.state()[0], two_step.state()[0])
    np.testing.assert_array_equal(direct.state()[1], two_step.state()[1])
    np.testing.assert_array_equal(direct.get_action_mask(), two_step.get_action_mask())


def _rows():
    """Logits and a direct-offer mask: a main-phase row with three legal
    offers, one with a single offer, and one where no offer is legal."""
    torch.manual_seed(0)
    logits = torch.randn(3, NUM_ACTIONS)
    masks = torch.zeros(3, NUM_ACTIONS, dtype=torch.bool)
    masks[0, [5, END_TURN, 310, 400, 621]] = True
    masks[1, [END_TURN, 302]] = True
    masks[2, [1, 2, END_TURN]] = True
    return logits, masks


def test_fold_offers_gives_p_trade_times_p_offer_given_trade():
    logits, masks = _rows()
    folded, offer_log_probs = fold_offers(logits, masks)
    probs = Categorical(logits=folded).probs
    assert torch.isfinite(probs).all()
    assert not probs[~masks].any()

    # Row 0, the two-step way: trading is one option of the main phase, then
    # a softmax over the legal offers.
    main = [5, END_TURN, INITIATE_TRADE]
    p_main = logits[0, main].softmax(0)
    offers = [310, 400, 621]
    p_offer = logits[0, offers].softmax(0)
    torch.testing.assert_close(probs[0, [5, END_TURN]], p_main[:2])
    torch.testing.assert_close(probs[0, offers], p_main[2] * p_offer)
    torch.testing.assert_close(offer_log_probs[0, [o - 302 for o in offers]].exp(), p_offer)

    # A single legal offer gets all of P(trade), whatever its own score.
    p_main = logits[1, [END_TURN, INITIATE_TRADE]].softmax(0)
    torch.testing.assert_close(probs[1, [END_TURN, 302]], p_main)

    # No legal offer: plain masking.
    torch.testing.assert_close(probs[2, [1, 2, END_TURN]], logits[2, [1, 2, END_TURN]].softmax(0))


def test_log_prob_of_an_offer_trains_both_choices():
    logits, masks = _rows()
    logits.requires_grad_()
    folded, _ = fold_offers(logits, masks)
    Categorical(logits=folded).log_prob(torch.tensor([400, END_TURN, 1])).sum().backward()
    assert torch.isfinite(logits.grad).all()
    # Whether to trade, and which offer.
    assert logits.grad[0, INITIATE_TRADE] > 0
    assert logits.grad[0, 400] > 0
    assert logits.grad[0, 310] < 0
    # Offers that weren't legal get nothing.
    assert logits.grad[0, 302] == 0
    assert not logits.grad[2, TRADE_OFFERS].any()


def test_entropy_splits_into_the_two_decisions():
    logits, masks = _rows()
    logits.requires_grad_()
    folded, offer_log_probs = fold_offers(logits, masks)
    dist = Categorical(logits=folded)
    p_trade, among_offers = offer_entropy(dist, offer_log_probs)

    main = Categorical(logits=logits[0, [5, END_TURN, INITIATE_TRADE]])
    among = Categorical(logits=logits[0, [310, 400, 621]])
    torch.testing.assert_close(p_trade[0], main.probs[2])
    torch.testing.assert_close(among_offers[0], among.entropy())
    torch.testing.assert_close(
        dist.entropy()[0], main.entropy() + main.probs[2] * among.entropy()
    )
    # One legal offer is no choice; no legal offer is no trade.
    torch.testing.assert_close(among_offers[1], torch.tensor(0.0), atol=1e-6, rtol=0)
    assert p_trade[2] == 0

    (p_trade * among_offers).sum().backward()
    assert torch.isfinite(logits.grad).all()


def test_entropy_bonus_weights_the_offer_part_of_a_direct_row():
    entropy = torch.tensor([1.0, 2.0, 0.5], requires_grad=True)
    p_trade = torch.tensor([0.5, 0.0, 0.25], requires_grad=True)
    among_offers = torch.tensor([0.8, 1.5, 2.0], requires_grad=True)
    actions = torch.tensor([400, END_TURN, 302])
    proposal = p_trade * among_offers
    torch.testing.assert_close(
        entropy_bonus(
            entropy, actions, ENTROPY_COEF, p_trade=p_trade, among_offers=among_offers
        ),
        ENTROPY_COEF * entropy.mean(),
    )
    bonus = entropy_bonus(
        entropy, actions, 0.002, p_trade=p_trade, among_offers=among_offers
    )
    torch.testing.assert_close(
        bonus, (ENTROPY_COEF * (entropy - proposal) + 0.002 * proposal).mean()
    )
    bonus.backward()
    torch.testing.assert_close(entropy.grad, torch.full((3,), ENTROPY_COEF / 3))
    # p_trade only flows through the main_entropy subtraction (not the proposal term).
    torch.testing.assert_close(
        p_trade.grad, -ENTROPY_COEF * among_offers.detach() / 3
    )
    torch.testing.assert_close(
        among_offers.grad, (0.002 - ENTROPY_COEF) * p_trade.detach() / 3
    )


@pytest.mark.parametrize("proposal_coef", [0.002, ENTROPY_COEF, 0.0])
def test_direct_entropy_bonus_matches_two_step_gradients(proposal_coef):
    """Detaching p_trade in the proposal term means the offer entropy never
    pushes InitiateTrade up: gradients on main-phase logits match the
    two-step main-phase entropy alone, and gradients on offer logits match
    P(trade) * proposal_coef * dH(offer | trade)."""
    logits_raw, masks = _rows()
    logits = logits_raw.double().requires_grad_()
    folded, offer_log_probs = fold_offers(logits, masks)
    dist = Categorical(logits=folded)
    p_trade, among_offers = offer_entropy(dist, offer_log_probs)
    actions = torch.tensor([400, END_TURN, 1])

    bonus = entropy_bonus(
        dist.entropy(),
        actions,
        proposal_coef,
        p_trade=p_trade,
        among_offers=among_offers,
    )
    (grad,) = torch.autograd.grad(bonus, logits)
    assert torch.isfinite(grad).all()

    # Compare row 0 (3 legal offers) against independent two-step distributions.
    z_main = logits_raw[0, [5, END_TURN, INITIATE_TRADE]].double().requires_grad_()
    d_main = Categorical(logits=z_main)
    (g_main,) = torch.autograd.grad(ENTROPY_COEF * d_main.entropy() / 3, z_main)
    torch.testing.assert_close(
        grad[0, [5, END_TURN, INITIATE_TRADE]], g_main, atol=1e-12, rtol=1e-9
    )

    z_offer = logits_raw[0, [310, 400, 621]].double().requires_grad_()
    d_offer = Categorical(logits=z_offer)
    (g_offer,) = torch.autograd.grad(
        proposal_coef * d_main.probs[2].detach() * d_offer.entropy() / 3, z_offer
    )
    torch.testing.assert_close(
        grad[0, [310, 400, 621]], g_offer, atol=1e-12, rtol=1e-9
    )

    # Row 1 (single legal offer): main-phase gradient matches, offer grad is 0.
    z_main1 = logits_raw[1, [END_TURN, INITIATE_TRADE]].double().requires_grad_()
    (g_main1,) = torch.autograd.grad(
        ENTROPY_COEF * Categorical(logits=z_main1).entropy() / 3, z_main1
    )
    torch.testing.assert_close(
        grad[1, [END_TURN, INITIATE_TRADE]], g_main1, atol=1e-12, rtol=1e-9
    )
    torch.testing.assert_close(
        grad[1, TRADE_OFFERS], torch.zeros_like(grad[1, TRADE_OFFERS])
    )

    # Row 2 (no legal offers): plain main-phase entropy gradient, zero offer grad.
    z_main2 = logits_raw[2, [1, 2, END_TURN]].double().requires_grad_()
    (g_main2,) = torch.autograd.grad(
        ENTROPY_COEF * Categorical(logits=z_main2).entropy() / 3, z_main2
    )
    torch.testing.assert_close(
        grad[2, [1, 2, END_TURN]], g_main2, atol=1e-12, rtol=1e-9
    )
    torch.testing.assert_close(
        grad[2, TRADE_OFFERS], torch.zeros_like(grad[2, TRADE_OFFERS])
    )


def test_wrapper_turns_propose_trade_back_into_the_main_phase_state():
    engine = _main_phase_engine()
    before = torch.from_numpy(engine.state()[0])
    engine.step([INITIATE_TRADE] * len(before))
    proposing = torch.from_numpy(engine.state()[0])
    assert not torch.equal(proposing, before)

    seen = []

    class Recorder(torch.nn.Module):
        def forward(self, state):
            seen.append(state)
            return state.new_zeros(len(state), NUM_ACTIONS)

    wrapper = DirectOfferActor(Recorder())
    wrapper(proposing)
    torch.testing.assert_close(seen[-1], before, atol=1e-6, rtol=0)
    # Any other state passes through untouched.
    wrapper(before)
    torch.testing.assert_close(seen[-1], before, atol=0, rtol=0)


def test_two_step_play_of_a_direct_actor_is_the_same_policy():
    torch.manual_seed(0)
    engine = _main_phase_engine()
    actor = build_actor("graph").eval()
    wrapped = DirectOfferActor(actor)
    main_state = torch.from_numpy(engine.state()[0])
    direct_mask = torch.from_numpy(engine.get_action_mask(direct_offers=True))
    two_step_mask = torch.from_numpy(engine.get_action_mask())
    engine.step([INITIATE_TRADE] * len(main_state))
    propose_state = torch.from_numpy(engine.state()[0])
    propose_mask = torch.from_numpy(engine.get_action_mask())

    with torch.no_grad():
        folded, _ = fold_offers(actor(main_state), direct_mask)
        direct = Categorical(logits=folded).probs
        first = wrapped(main_state).masked_fill(~two_step_mask, -float("inf")).softmax(-1)
        second = wrapped(propose_state).masked_fill(~propose_mask, -float("inf")).softmax(-1)

    # P(initiate) * P(offer | proposing) on the two-step route is the
    # direct probability of the offer; every other action is unchanged.
    two_step = first.clone()
    two_step[:, TRADE_OFFERS] = first[:, INITIATE_TRADE, None] * second[:, TRADE_OFFERS]
    two_step[:, INITIATE_TRADE] = 0
    torch.testing.assert_close(two_step, direct, atol=1e-5, rtol=1e-4)
    assert MAX_TRADE_OFFERS_PER_TURN == round(1 / float(main_state[0, STATE_LEN - 1] - propose_state[0, STATE_LEN - 1]))


def test_rollout_metrics_count_a_direct_offer_as_its_two_decisions():
    offer = TRADE_OFFERS.start
    decline = SELECT_NO_TRADE_PARTNER
    # The two-step rollout of test_trade_metrics, and the same play with
    # direct offers: each (initiate, offer) pair is one row.
    two_step_legal = [
        [0],
        [INITIATE_TRADE, END_TURN],
        list(range(offer, offer + 4)),
        [REJECT_TRADE, ACCEPT_TRADE],
        [ACCEPT_TRADE, REJECT_TRADE],
        [decline + 2, decline],
        [INITIATE_TRADE, END_TURN],
        [offer, offer + 1],
        [END_TURN, INITIATE_TRADE],
        [1, 2],
    ]
    direct_legal = [
        [0],
        [offer, offer + 1, offer + 2, offer + 3, END_TURN],
        [REJECT_TRADE, ACCEPT_TRADE],
        [ACCEPT_TRADE, REJECT_TRADE],
        [decline + 2, decline],
        [offer, offer + 1, END_TURN],
        [END_TURN, offer],
        [1, 2],
    ]

    def masks_of(legal):
        masks = torch.zeros(len(legal), NUM_ACTIONS, dtype=torch.bool)
        for i, row in enumerate(legal):
            masks[i, row] = True
        return masks

    def won_on_last_step(legal):
        ended = torch.zeros(len(legal), 1, dtype=torch.bool)
        ended[-1] = True
        return ended, torch.zeros(1, dtype=torch.int64)

    two_step_masks = masks_of(two_step_legal)
    probs = two_step_masks.float()
    probs[7, offer + 1] = 0  # Deterministic despite two legal offers.
    two_step_entropy = Categorical(probs=probs).entropy()
    expected = rollout_metrics(
        torch.tensor([[row[0]] for row in two_step_legal]),
        two_step_masks,
        two_step_entropy[:, None],
        two_step_masks[:1],
        *won_on_last_step(two_step_legal),
    )

    # Main-phase entropy (trading as one option) and entropy among offers,
    # taken from the two-step rows each direct row replaces.
    main = two_step_entropy[[0, 1, 3, 4, 5, 6, 8, 9]]
    among = torch.zeros(8)
    among[1], among[5], among[6] = two_step_entropy[2], two_step_entropy[7], 0.0
    direct_masks = masks_of(direct_legal)
    out = rollout_metrics(
        torch.tensor([[row[0]] for row in direct_legal]),
        direct_masks,
        main[:, None],
        direct_masks[:1],
        *won_on_last_step(direct_legal),
        offer_entropy=among[:, None],
    )
    assert out == pytest.approx(expected)


def test_ppo_trains_on_either_route_and_refuses_to_mix_them(tmp_path):
    for direct in (True, False):
        ppo = PPO(batch_size=4, direct_offers=direct)
        ppo.observe(60)
        actions = torch.stack(ppo.buf_actions)
        assert bool((actions == INITIATE_TRADE).any()) is not direct
        metrics = ppo.train(mini_batch_size=64)
        assert all(np.isfinite(v) for v in metrics.values())
        path = tmp_path / f"train_{direct}.pt"
        ppo.save_training_state(path, iteration=1)
        assert torch.load(path, weights_only=True)["direct_offers"] is direct
        with pytest.raises(ValueError, match="direct_offers"):
            PPO(batch_size=4, direct_offers=not direct).load_checkpoint(path)
