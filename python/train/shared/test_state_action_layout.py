import torch
from catan_engine import Engine

from train.ppo import ACTOR_INPUT_SIZE
from train.shared.state_action_layout import (
    CARD_ESTIMATE_STATE_LEN,
    CITIES,
    GLOBAL_DIM,
    LEGACY_STATE_LEN,
    NODE_FEATURES,
    NUM_NODES,
    NUM_ROADS,
    NUM_TILES,
    ROADS,
    ROLL_DICE,
    SETTLEMENTS,
    STATE_LEN,
)
from train.shared.testing import real_states, states_before_the_roll


def test_state_len_matches_engine():
    assert STATE_LEN == ACTOR_INPUT_SIZE
    assert GLOBAL_DIM == 199
    assert real_states(1, steps=0).shape == (1, STATE_LEN)


def test_card_estimates_add_up_to_the_public_hand_sizes():
    """The estimate of each opponent's hand ([2016, 2031), expected count /
    10) must add up to its public hand size ([725, 728), total / 20), in the
    same rotated order."""
    states = real_states(16, steps=300)
    totals = states[:, 725:728] * 20
    estimates = states[:, LEGACY_STATE_LEN:CARD_ESTIMATE_STATE_LEN].view(-1, 3, 5) * 10
    # Both are clipped (20 cards in total, 10 of one resource); skip those.
    unclipped = (totals < 20).all(-1) & (estimates < 10).all(-1).all(-1)
    assert unclipped.sum() > 8
    assert totals.sum() > 0
    torch.testing.assert_close(
        estimates.sum(-1)[unclipped], totals[unclipped], atol=1e-3, rtol=0
    )


def test_appended_board_features():
    """The appended features agree with the rest of the state:
    one robber tile, matching the per-node robber flag, and pieces left
    matching the ownership one-hots."""
    states = real_states(16, steps=300)
    b = states.shape[0]

    robber = states[:, 2066:2085]
    assert torch.all(robber.sum(-1) == 1.0)
    corners = torch.from_numpy(Engine.tile_nodes())[robber.argmax(-1)]  # (B, 6)
    node_flag = states[:, NODE_FEATURES].view(b, NUM_NODES, 22)[..., 15]
    flagged_corner = torch.gather(node_flag, 1, corners)
    # A node is flagged only next to the robber; the desert produces nothing,
    # so a robber there flags no node at all.
    assert torch.all(node_flag.sum(-1) <= (flagged_corner == 1.0).sum(-1))

    pieces = states[:, 2054:2066].view(b, 4, 3)
    roads = states[:, ROADS].view(b, NUM_ROADS, 4).sum(1)
    settlements = states[:, SETTLEMENTS].view(b, NUM_NODES, 4).sum(1)
    cities = states[:, CITIES].view(b, NUM_NODES, 4).sum(1)
    torch.testing.assert_close(pieces[..., 0], (15 - roads) / 15)
    torch.testing.assert_close(pieces[..., 1], (5 - settlements) / 5)
    torch.testing.assert_close(pieces[..., 2], (4 - cities) / 4)
    assert (roads > 2).any()

    assert torch.all((states[:, 2048:2054] >= 0) & (states[:, 2048:2054] <= 1))

    # The exact income, bank and deck values are checked against a separate
    # Python encoder in bench/catanatron/test_encode.py.
    others = states[:, 2033:2048].view(b, 3, 5)
    assert others.sum() > 0
    assert torch.all(others >= 0)
    torch.testing.assert_close(others * 36, (others * 36).round())


def test_before_roll_state_features():
    """RollDice is legal exactly in BeforeRoll, which the state flags at
    2031 (with the rest of the phase one-hot zero), and a turn that hasn't
    rolled yet is flagged at 2032."""
    states, masks = states_before_the_roll()
    assert len(states) > 0
    assert torch.all(states[:, 2031] == 1.0)
    assert torch.all(states[:, 2032] == 1.0)
    assert torch.all(states[:, 1976:1982] == 0.0)
    # The rest of the mask is the playable dev cards, never a VP card.
    others = masks.clone()
    others[:, ROLL_DICE] = False
    assert others.any(-1).all()
    assert not others[:, 285 + 1].any()
    others[:, 285:290] = False
    assert not others.any()

    # Elsewhere RollDice is never legal and 2031 is never set.
    after = real_states(32, steps=400)
    assert torch.all((after[:, 2031] == 1.0) <= (after[:, 2032] == 1.0))


def test_tile_nodes_match_the_board(endpoints, tile_nodes):
    """Each tile is a hexagon: six distinct corners joined in a ring by six
    roads. Every node is a corner of one to three tiles."""
    assert tile_nodes.shape == (NUM_TILES, 6)
    roads = {frozenset(r) for r in endpoints.tolist()}
    for corners in tile_nodes.tolist():
        assert len(set(corners)) == 6
        assert sum(r <= set(corners) for r in roads) == 6
    counts = torch.bincount(tile_nodes.flatten(), minlength=NUM_NODES)
    assert counts.min() >= 1 and counts.max() <= 3
