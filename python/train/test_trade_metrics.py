import math

import pytest
import torch
from torch.distributions import Categorical

from train.network_graph import (
    ACCEPT_TRADE,
    END_TURN,
    INITIATE_TRADE,
    NUM_ACTIONS,
    REJECT_TRADE,
    SELECT_NO_TRADE_PARTNER,
    TRADE_OFFERS,
)
from train.trade_metrics import ROLLOUT_METRICS, rollout_metrics


def test_rollout_metrics_normalize_each_choice_and_skip_forced_moves():
    offer = TRADE_OFFERS.start
    decline = SELECT_NO_TRADE_PARTNER
    # The first offer gets one rejection and one acceptance. The next is
    # automatically rejected, so there is no policy decision for it.
    legal = [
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
    actions = torch.tensor([[row[0]] for row in legal])
    masks = torch.zeros(len(legal), NUM_ACTIONS, dtype=torch.bool)
    for i, row in enumerate(legal):
        masks[i, row] = True
    probs = masks.float()
    # Deterministic despite having two legal actions.
    probs[7, offer + 1] = 0
    entropy = Categorical(probs=probs).entropy()
    out = rollout_metrics(actions, masks, entropy[:, None], masks[:1])

    assert out["trade_proposal_entropy"] == pytest.approx(math.log(4) / 2)
    assert out["trade_proposal_normalized_entropy"] == pytest.approx(0.5)
    assert out["other_normalized_entropy"] == pytest.approx(1)
    assert out["normalized_entropy"] == pytest.approx(8 / 9)
    assert out["trade_proposal_entropy_share"] == pytest.approx(2 / 9)
    assert out["trade_steps_fraction"] == pytest.approx(7 / 10)
    assert out["non_trade_steps"] == 3
    assert out["trade_initiation_rate"] == pytest.approx(2 / 3)
    assert out["trade_acceptance_rate"] == 0.5
    assert out["trade_completion_rate"] == 0.5
    assert out["trade_offers_per_turn"] == 2
    assert out["trade_completions_per_turn"] == 1


def test_completion_rate_counts_resolutions_across_rollout_boundaries():
    # One trade carried in closes successfully. Two new offers remain open,
    # one awaiting an answer and the other awaiting a partner selection.
    actions = torch.tensor([
        [ACCEPT_TRADE, INITIATE_TRADE],
        [SELECT_NO_TRADE_PARTNER + 1, TRADE_OFFERS.start],
        [INITIATE_TRADE, ACCEPT_TRADE],
        [TRADE_OFFERS.start, REJECT_TRADE],
    ])
    masks = torch.zeros(actions.numel(), NUM_ACTIONS, dtype=torch.bool)
    masks.scatter_(1, actions.reshape(-1, 1), True)
    next_masks = torch.zeros(2, NUM_ACTIONS, dtype=torch.bool)
    next_masks[0, [ACCEPT_TRADE, REJECT_TRADE]] = True
    next_masks[1, SELECT_NO_TRADE_PARTNER:SELECT_NO_TRADE_PARTNER + 2] = True
    out = rollout_metrics(actions, masks, torch.zeros_like(actions).float(), next_masks)
    assert out["trade_completion_rate"] == 1
    assert out["trade_completions_per_turn"] == 0


def test_empty_phases_and_forced_actions_log_finite_zeros():
    masks = torch.zeros(1, NUM_ACTIONS, dtype=torch.bool)
    masks[0, END_TURN] = True
    out = rollout_metrics(torch.tensor([[END_TURN]]), masks, torch.zeros(1, 1), masks)
    assert tuple(out) == ROLLOUT_METRICS
    assert out.pop("non_trade_steps") == 1
    assert all(value == 0.0 for value in out.values())
