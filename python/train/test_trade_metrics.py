import math

import pytest
import torch
from torch.distributions import Categorical

from train.shared.state_action_layout import (
    ACCEPT_TRADE,
    END_TURN,
    INITIATE_TRADE,
    NUM_ACTIONS,
    REJECT_TRADE,
    SELECT_NO_TRADE_PARTNER,
    TRADE_OFFERS,
)
from train.trade_metrics import ROLLOUT_METRICS, rollout_metrics


def _no_finished_games(actions):
    """`game_ended` and `game_turns` for a rollout in which no game ends."""
    return torch.zeros_like(actions, dtype=torch.bool), torch.zeros_like(actions[0])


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
    out = rollout_metrics(
        actions, masks, entropy[:, None], masks[:1], *_no_finished_games(actions)
    )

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
    out = rollout_metrics(
        actions,
        masks,
        torch.zeros_like(actions).float(),
        next_masks,
        *_no_finished_games(actions),
    )
    assert out["trade_completion_rate"] == 1
    assert out["trade_completions_per_turn"] == 0


def test_empty_phases_and_forced_actions_log_finite_zeros():
    masks = torch.zeros(1, NUM_ACTIONS, dtype=torch.bool)
    masks[0, END_TURN] = True
    actions = torch.tensor([[END_TURN]])
    out = rollout_metrics(
        actions, masks, torch.zeros(1, 1), masks, *_no_finished_games(actions)
    )
    assert tuple(out) == ROLLOUT_METRICS
    assert out.pop("non_trade_steps") == 1
    assert all(value == 0.0 for value in out.values())


def test_finished_games_count_turns_from_earlier_rollouts():
    # E ends a turn, W wins the game, . is any other action. One string per
    # game slot; its game carries over from one rollout to the next.
    game_turns = torch.zeros(2, dtype=torch.int64)

    def rollout(*slots):
        steps = list(zip(*slots, strict=True))
        actions = torch.tensor([[END_TURN if s == "E" else 0 for s in step] for step in steps])
        ended = torch.tensor([[s == "W" for s in step] for step in steps])
        masks = torch.zeros(actions.numel(), NUM_ACTIONS, dtype=torch.bool)
        masks.scatter_(1, actions.reshape(-1, 1), True)
        entropy = torch.zeros(actions.shape)
        out = rollout_metrics(actions, masks, entropy, masks[:2], ended, game_turns)
        return out["finished_games"], out["avg_game_turns"]

    # Slot 0 wins in its game's 3rd turn, then ends one turn of a new game.
    assert rollout("EE.WE", "E..E.") == (1, 3)
    # Slot 0: 1 turn from before + 2 + the winning one. Slot 1: 2 from before
    # + the winning one, then a whole one-turn game.
    assert rollout("E.EW", "W.WE") == (3, pytest.approx(8 / 3))
    # No game finished, but slot 1 still counts its turns.
    assert rollout("..", "E.") == (0, 0)
    assert rollout(".", "W") == (1, 3)
