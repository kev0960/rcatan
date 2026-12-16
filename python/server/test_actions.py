import numpy as np
from catan_engine import Engine

from .actions import (
    ACCEPT_TRADE,
    BROADCAST_TRADE_OFFER,
    NUM_ACTIONS,
    RESOURCES,
    TRADE_OFFERS,
    decode_action,
)


def test_num_actions_matches_engine():
    assert NUM_ACTIONS == Engine.NUM_ACTIONS


def test_trade_offers_match_engine():
    engine_offers = Engine.trade_offers()
    assert engine_offers.shape == (ACCEPT_TRADE - BROADCAST_TRADE_OFFER, 2, 5)
    np.testing.assert_array_equal(np.array(TRADE_OFFERS), engine_offers)


def test_every_index_decodes():
    for index in range(NUM_ACTIONS):
        decoded = decode_action(index, current_player=1)
        assert decoded["index"] == index
        assert decoded["label"]


def test_trade_actions():
    offer = decode_action(BROADCAST_TRADE_OFFER, current_player=0)
    assert offer["kind"] == "broadcast_trade_offer"
    assert offer["gives"] == dict(zip(RESOURCES, [1, 0, 0, 0, 0]))
    assert offer["wants"] == dict(zip(RESOURCES, [0, 1, 0, 0, 0]))
    assert offer["label"] == "Offer 1 brick for 1 lumber"

    assert decode_action(622, 0)["kind"] == "accept_trade"
    assert decode_action(623, 0)["kind"] == "reject_trade"
    assert "player_id" not in decode_action(624, 0)
    # The partner is relative to the offerer.
    assert decode_action(625, current_player=3)["player_id"] == 0
    assert decode_action(627, current_player=1)["player_id"] == 0
