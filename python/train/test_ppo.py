import pytest
import numpy as np
import torch

from train.ppo import DISCOUNT_FACTOR, END_TURN, PPO, entropy_bonus


@pytest.mark.parametrize("bad_log_prob", [torch.nan, torch.inf, -torch.inf])
def test_train_rejects_nonfinite_rollout_log_probs(bad_log_prob):
    ppo = PPO(batch_size=2, network="ff")
    ppo.observe(2)
    ppo.buf_log_probs[-1][1] = bad_log_prob

    with pytest.raises(ValueError, match="Non-finite action log probabilities"):
        ppo.train(mini_batch_size=4)


def test_proposal_entropy_only_weights_offer_selection():
    # End turn, initiate, first and last proposal, accept, reject, partner.
    actions = torch.tensor([END_TURN, 301, 302, 621, 622, 623, 625])
    entropy = torch.linspace(0.1, 0.7, len(actions), requires_grad=True)
    torch.testing.assert_close(entropy_bonus(entropy, actions, 0.01), 0.01 * entropy.mean())
    entropy_bonus(entropy, actions, 0.002).backward()
    expected = torch.tensor([0.01, 0.01, 0.002, 0.002, 0.01, 0.01, 0.01])
    torch.testing.assert_close(entropy.grad, expected / len(actions))


def _make_ppo(buf_players, buf_rewards, buf_game_ended_mask, actions=None):
    # Skip __init__ so we don't construct Engine/networks.
    p = PPO.__new__(PPO)
    if actions is None:
        actions = np.zeros_like(buf_players)  # No EndTurn in this buffer.
    p.buf_actions = list(torch.as_tensor(actions))
    p.buf_players = buf_players
    p.buf_rewards = buf_rewards
    p.buf_game_ended_mask = buf_game_ended_mask
    return p


# Single game, B=1. All these decisions occur in the same turn.
#
#   step  player   rewards at this step: r_p_t = 100*p + t
#   0     0        (  0, 100, 200, 300)
#   1     1        (  1, 101, 201, 301)
#   2     1        (  2, 102, 202, 302)
#   3     1        (  3, 103, 203, 303)
#   4     2        (  4, 104, 204, 304)
#   5     3        (  5, 105, 205, 305)
#   6     0        (  6, 106, 206, 306)  <-- last step, truncation finalizes
def test_compute_rewards_within_one_turn():
    players = [[0], [1], [1], [1], [2], [3], [0]]
    rewards = [
        np.array([[100 * p + t for p in range(4)]], dtype=np.float32) for t in range(7)
    ]
    ended = [[False]] * 7

    ppo = _make_ppo(players, rewards, ended)
    result = ppo.compute_rewards()

    expected = np.array(
        [
            [0 + 1 + 2 + 3 + 4 + 5],  # t=0, player 0: steps 0..5
            [100 + 101],  # t=1, player 1: finalized at step 2
            [102],  # t=2, player 1: finalized at step 3
            [103 + 104 + 105 + 106],  # t=3, player 1: finalized at truncation
            [
                200 + 201 + 202 + 203 + 204 + 205 + 206
            ],  # t=4, player 2: from step 0 through truncation
            [
                300 + 301 + 302 + 303 + 304 + 305 + 306
            ],  # t=5, player 3: from step 0 through truncation
            [6],  # t=6, player 0: finalized at truncation
        ],
        dtype=np.float32,
    )

    assert result.shape == (7, 1)
    np.testing.assert_allclose(result, expected, atol=1e-6)

    discounted_result = ppo.compute_discounted_rewards()
    expected = np.array(
        [
            [expected[0][0] + expected[6][0]],
            [expected[1][0] + expected[2][0] + expected[3][0]],
            [expected[2][0] + expected[3][0]],
            [expected[3][0]],
            [expected[4][0]],
            [expected[5][0]],
            [expected[6][0]],
        ]
    )

    np.testing.assert_allclose(discounted_result, expected, atol=1e-6)


def test_compute_rewards_complex_case():
    players = [[0, 0], [1, 0], [1, 1], [1, 2], [2, 3], [3, 0], [0, 1]]
    rewards = [
        np.array(
            [[100 * p + t for p in range(4)], [100 * p + t for p in range(4)]],
            dtype=np.float32,
        )
        for t in range(7)
    ]
    ended = [[False, False]] * 7

    ppo = _make_ppo(players, rewards, ended)
    result = ppo.compute_rewards()

    expected = np.array(
        [
            [0 + 1 + 2 + 3 + 4 + 5, 0],
            [100 + 101, 1 + 2 + 3 + 4],
            [102, 100 + 101 + 102 + 103 + 104 + 105],
            [103 + 104 + 105 + 106, 200 + 201 + 202 + 203 + 204 + 205 + 206],
            [
                200 + 201 + 202 + 203 + 204 + 205 + 206,
                300 + 301 + 302 + 303 + 304 + 305 + 306,
            ],
            [300 + 301 + 302 + 303 + 304 + 305 + 306, 5 + 6],
            [6, 106],
        ],
        dtype=np.float32,
    )

    assert result.shape == (7, 2)
    np.testing.assert_allclose(result, expected, atol=1e-5)

    discounted_result = ppo.compute_discounted_rewards()
    expected = np.array(
        [
            [
                expected[0][0] + expected[6][0],
                expected[0][1] + expected[1][1] + expected[5][1],
            ],
            [
                expected[1][0] + expected[2][0] + expected[3][0],
                expected[1][1] + expected[5][1],
            ],
            [
                expected[2][0] + expected[3][0],
                expected[2][1] + expected[6][1],
            ],
            [expected[3][0], expected[3][1]],
            [expected[4][0], expected[4][1]],
            [expected[5][0], expected[5][1]],
            [expected[6][0], expected[6][1]],
        ]
    )

    np.testing.assert_allclose(discounted_result, expected, atol=1e-6)


def test_compute_rewards_finalizes_on_game_end():
    players = [[0], [1], [0], [1]]
    rewards = [
        np.array([[1.0, 10.0, 0.0, 0.0]], dtype=np.float32),
        np.array([[2.0, 20.0, 0.0, 0.0]], dtype=np.float32),
        np.array([[4.0, 40.0, 0.0, 0.0]], dtype=np.float32),  # game ends here
        np.array([[8.0, 80.0, 0.0, 0.0]], dtype=np.float32),
    ]
    ended = [[False], [False], [True], [False]]

    ppo = _make_ppo(players, rewards, ended)
    result = ppo.compute_rewards()

    expected = np.array(
        [
            [3.0],  # t=0, p0: r_0_0 + r_0_1
            [70.0],  # t=1, p1: finalized at game end = r_1_0 + r_1_1 + r_1_2
            [4.0],  # t=2, p0: finalized at game end = r_0_2
            [80.0],  # t=3, p1: finalized at truncation = r_1_3
        ],
        dtype=np.float32,
    )

    assert result.shape == (4, 1)
    np.testing.assert_allclose(result, expected, atol=1e-6)

    discounted_result = ppo.compute_discounted_rewards()
    expected = np.array(
        [
            [expected[0][0] + expected[2][0]],
            [expected[1][0]],
            [expected[2][0]],
            [expected[3][0]],
        ]
    )
    np.testing.assert_allclose(discounted_result, expected, atol=1e-6)


def test_compute_rewards_handles_batch_independence():
    players = [
        [0, 1],
        [1, 0],
        [0, 1],
    ]
    rewards = [
        np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.float32),
        np.array([[2, 0, 0, 0], [0, 2, 0, 0]], dtype=np.float32),
        np.array([[4, 0, 0, 0], [0, 4, 0, 0]], dtype=np.float32),
    ]
    ended = [[False, False], [False, False], [False, False]]

    # Only game 0 crosses a turn boundary before its second P0 decision.
    actions = [[END_TURN, 302], [302, 623], [623, 301]]
    ppo = _make_ppo(players, rewards, ended, actions)
    result = ppo.compute_rewards()

    # P0's reward on step 1 is earned after the turn boundary in game 0.
    expected = np.array(
        [
            [1.0 + 2 * DISCOUNT_FACTOR, 3.0],  # t=0
            [0.0, 0.0],  # t=1
            [4.0, 4.0],  # t=2
        ],
        dtype=np.float32,
    )

    assert result.shape == (3, 2)
    np.testing.assert_allclose(result, expected, atol=1e-6)

    discounted_result = ppo.compute_discounted_rewards()
    expected = np.array(
        [
            [
                expected[0][0] + expected[2][0] * DISCOUNT_FACTOR,
                expected[0][1] + expected[2][1],
            ],
            [expected[1][0], expected[1][1]],
            [expected[2][0], expected[2][1]],
        ]
    )
    np.testing.assert_allclose(discounted_result, expected, atol=1e-6)


def test_rewards_during_other_turns_and_at_game_end():
    # P0 answers an offer, earns a reward on P2's turn, then loses to P3
    # without acting again. Both rewards belong to the answer, at different times.
    players = [[0], [1], [2], [3], [2]]
    actions = [[623], [END_TURN], [END_TURN], [72], [301]]
    rewards = np.zeros((5, 1, 4), dtype=np.float32)
    rewards[2, 0, 0] = 0.2
    rewards[3, 0] = [-1, -1, -1, 1]
    ended = [[False], [False], [False], [True], [False]]
    ppo = _make_ppo(players, rewards, ended, actions)
    g = DISCOUNT_FACTOR
    expected = [g * 0.2 - g**2, -(g**2), -g, 1.0, 0.0]
    np.testing.assert_allclose(
        ppo.compute_discounted_rewards()[:, 0], expected, atol=1e-6
    )


def test_rewards_for_a_seat_that_never_acted_do_not_leak_to_next_game():
    rewards = np.zeros((2, 1, 4), dtype=np.float32)
    rewards[0, 0] = [1, -1, -1, -1]
    ppo = _make_ppo([[0], [1]], rewards, [[True], [False]])
    np.testing.assert_array_equal(ppo.compute_discounted_rewards()[:, 0], [1, 0])


def test_vp_reward_scale_fades_linearly_between_start_and_end():
    from train.ppo import vp_reward_scale

    assert vp_reward_scale(None, 500) == 1.0
    fade = (150, 450)
    assert vp_reward_scale(fade, 0) == 1.0
    assert vp_reward_scale(fade, 149) == 1.0
    assert vp_reward_scale(fade, 150) == 1.0
    assert vp_reward_scale(fade, 300) == 0.5
    assert vp_reward_scale(fade, 449) == pytest.approx(1 / 300)
    assert vp_reward_scale(fade, 450) == 0.0
    assert vp_reward_scale(fade, 599) == 0.0


def test_scale_vp_rewards_keeps_the_win_reward():
    from train.ppo import scale_vp_rewards

    rewards = np.array(
        [[0.1, 0.0, -0.1, 0.2], [1.0, -1.0, -1.0, -1.0]], dtype=np.float32
    )
    ended = np.array([False, True])
    scaled = scale_vp_rewards(rewards, ended, 0.25)
    assert scaled.dtype == np.float32
    np.testing.assert_allclose(scaled[0], [0.025, 0.0, -0.025, 0.05])
    np.testing.assert_array_equal(scaled[1], rewards[1])
    assert scale_vp_rewards(rewards, ended, 1.0) is rewards
