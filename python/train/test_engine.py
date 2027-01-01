import random

import numpy as np
from catan_engine import Engine

from train.shared.state_action_layout import (
    END_TURN,
    INITIATE_TRADE,
    REJECT_TRADE,
    TRADE_OFFERS,
)


def test_offer_allowance_and_failed_terms_in_observations():
    engine = Engine(batch_size=1, seed=0)

    def legal():
        return engine.get_action_mask()[0]

    def check_remaining(n):
        assert engine.full_state(0)["trade_offers_left"] == n
        states, _ = engine.state()
        np.testing.assert_allclose(states[0, -1], n / 3)

    for _ in range(100):
        if legal()[INITIATE_TRADE]:
            break
        engine.step([int(np.flatnonzero(legal())[0])])
    check_remaining(3)
    failed = []
    for left in (2, 1, 0):
        assert legal()[INITIATE_TRADE]
        engine.step([INITIATE_TRADE])
        check_remaining(left)
        mask = legal()
        assert not any(mask[i] for i in failed)
        offer = TRADE_OFFERS.start + int(np.flatnonzero(mask[TRADE_OFFERS])[0])
        engine.step([offer])
        while legal()[REJECT_TRADE]:
            check_remaining(left)
            engine.step([REJECT_TRADE])
        failed.append(offer)
        check_remaining(left)
    assert not legal()[INITIATE_TRADE]
    engine.step([END_TURN])
    check_remaining(3)


def test_engine_runs_one_game_until_end():
    random.seed(42)
    batch_size = 32
    engine = Engine(batch_size=batch_size, seed=42)

    # Random play spends many steps on trades between players (an offer,
    # answers from those who can accept and a choice), so games run longer
    # than before them.
    for _ in range(3000):
        mask = engine.get_action_mask()
        chosen = [int(random.choice(np.flatnonzero(mask[i]))) for i in range(batch_size)]
        _, ended, final_vps = engine.step(chosen)
        if ended.any():
            assert final_vps[ended].max() >= 10
            return

    raise AssertionError("no game ended within 3000 iterations")
