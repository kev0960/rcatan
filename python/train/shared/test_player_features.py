import numpy as np
import pytest
import torch
from catan_engine import Engine

from train.shared.player_features import extract_player_features
from train.shared.state_action_layout import HAND, OPP_CARD_ESTIMATES, STATE_LEN, VPS


def test_player_features_align_public_and_private_seats():
    engine = Engine(batch_size=4, seed=13)
    rng = np.random.default_rng(0)
    for _ in range(80):
        engine.step(
            [int(rng.choice(np.flatnonzero(m))) for m in engine.get_action_mask()]
        )
    public, _, private = engine.state_with_privileged()
    state = torch.from_numpy(np.hstack([public, private]))
    hidden = torch.from_numpy(private).view(4, 3, 11)
    players = extract_player_features(state, privileged=True)
    plain = extract_player_features(state[:, :STATE_LEN])
    assert players.shape == (4, 4, 33)
    assert plain.shape == (4, 4, 22)
    torch.testing.assert_close(plain, players[:, :, :22])
    torch.testing.assert_close(plain[:, :, 11], state[:, VPS])
    torch.testing.assert_close(
        plain[:, 1:, :5], state[:, OPP_CARD_ESTIMATES].view(4, 3, 5)
    )
    torch.testing.assert_close(players[:, 0, 22:27], state[:, HAND])
    torch.testing.assert_close(players[:, 0, -1], state[:, VPS.start])
    torch.testing.assert_close(players[:, 1:, 22:], hidden)
    with pytest.raises(ValueError, match="2140"):
        extract_player_features(state[:, :STATE_LEN], privileged=True)
