import numpy as np
import pytest
import torch

from train.ppo import DISCOUNT_FACTOR, END_TURN, PPO

G = DISCOUNT_FACTOR


def _make_ppo(players, rewards, ended, actions):
    # Skip __init__ so we don't construct Engine/networks.
    p = PPO.__new__(PPO)
    p.buf_actions = list(torch.as_tensor(actions))
    p.buf_players = players
    p.buf_rewards = rewards
    p.buf_game_ended_mask = ended
    return p


def _random_buffer(T, B, seed, end_prob=0.08):
    rng = np.random.default_rng(seed)
    players = [rng.integers(0, 4, size=B).tolist() for _ in range(T)]
    rewards = [rng.normal(size=(B, 4)).astype(np.float32) for _ in range(T)]
    ended = [(rng.random(B) < end_prob).tolist() for _ in range(T)]
    values = rng.normal(size=(T, B)).astype(np.float32)
    actions = np.where(rng.random((T, B)) < 0.3, END_TURN, 0)
    return players, rewards, ended, actions, values


def _reference_gae(ppo, values, lam):
    """Straightforward per-game, per-player GAE to check the vectorized one."""
    rewards = np.asarray(ppo.buf_rewards)
    players = np.asarray(ppo.buf_players)
    actions = torch.stack(ppo.buf_actions).numpy()
    ended = np.asarray(ppo.buf_game_ended_mask, dtype=bool)
    T, B = values.shape
    adv = np.zeros((T, B))

    for b in range(B):
        # Number of completed turns before each action and at the cutoff.
        turn = np.r_[0, np.cumsum(actions[:, b] == END_TURN)]
        # Split this slot's rows into games; the last one may be unfinished.
        games, start = [], 0
        for i in range(T):
            if ended[i, b]:
                games.append((range(start, i + 1), True))
                start = i + 1
        if start < T:
            games.append((range(start, T), False))

        for rows, finished in games:
            for p in range(4):
                mine = [i for i in rows if players[i, b] == p]
                deltas = []
                for k, i in enumerate(mine):
                    if k + 1 < len(mine):
                        stop = mine[k + 1]
                        v_next = values[stop, b]
                    else:
                        stop = rows.stop
                        v_next = 0.0 if finished else values[i, b]
                    start = i if k else rows.start
                    reward = sum(
                        rewards[t, b, p] * G ** max(0, turn[t] - turn[i])
                        for t in range(start, stop)
                    )
                    d = turn[stop] - turn[i]
                    deltas.append(reward + G**d * v_next - values[i, b])
                for k, i in enumerate(mine):
                    adv[i, b] = sum(
                        (G * lam) ** (turn[mine[j]] - turn[i]) * deltas[j]
                        for j in range(k, len(mine))
                    )
    return adv


@pytest.mark.parametrize("lam", [0.0, 0.5, 0.95, 1.0])
def test_matches_reference(lam):
    players, rewards, ended, actions, values = _random_buffer(T=120, B=5, seed=0)
    ppo = _make_ppo(players, rewards, ended, actions)

    advantages, targets = ppo.compute_gae(values, lam)

    np.testing.assert_allclose(
        advantages, _reference_gae(ppo, values, lam), rtol=1e-4, atol=1e-4
    )
    np.testing.assert_allclose(targets, advantages + values, atol=1e-6)


def test_lambda_one_without_truncation_is_monte_carlo():
    """With every game finished inside the buffer, lambda = 1 gives exactly
    the discounted returns, whatever the critic says."""
    players, rewards, ended, actions, values = _random_buffer(T=80, B=4, seed=1)
    for b in range(4):
        ended[-1][b] = True
    ppo = _make_ppo(players, rewards, ended, actions)

    _, targets = ppo.compute_gae(values, 1.0)

    np.testing.assert_allclose(
        targets, ppo.compute_discounted_rewards(), rtol=1e-4, atol=1e-4
    )


def test_lambda_zero_bootstraps_across_the_turn_boundary():
    # Single game, players 0 1 0 1, ends at the last step.
    players = [[0], [1], [0], [1]]
    rewards = [np.array([[1.0, 2.0, 0.0, 0.0]], dtype=np.float32)] * 4
    ended = [[False], [False], [False], [True]]
    values = np.array([[0.1], [0.2], [0.3], [0.4]], dtype=np.float32)
    ppo = _make_ppo(players, rewards, ended, [[623], [END_TURN], [302], [623]])
    R = ppo.compute_rewards()[:, 0]

    advantages, _ = ppo.compute_gae(values, 0.0)

    v = values[:, 0]
    expected = [
        R[0] + G * v[2] - v[0],  # player 0's next decision is step 2
        R[1] + G * v[3] - v[1],  # player 1's next decision is step 3
        R[2] + G * 0.0 - v[2],  # game over: the future is worth 0
        R[3] + G * 0.0 - v[3],
    ]
    np.testing.assert_allclose(advantages[:, 0], expected, rtol=1e-5)


def test_unfinished_game_bootstraps_from_own_last_value():
    players = [[0], [1]]
    rewards = np.zeros((2, 1, 4), dtype=np.float32)
    values = np.array([[0.5], [-0.7]], dtype=np.float32)
    ppo = _make_ppo(players, rewards, [[False], [False]], [[END_TURN], [301]])

    advantages, _ = ppo.compute_gae(values, 0.95)

    # Only P0 crossed a turn boundary before the cutoff.
    np.testing.assert_allclose(advantages[:, 0], [G * 0.5 - 0.5, 0], atol=1e-6)


@pytest.mark.parametrize("lam", [0.0, 0.95, 1.0])
def test_rejected_offers_leave_earlier_returns_and_advantages_unchanged(lam):
    # P0 rolls, optionally makes three offers, then ends the turn. P1 wins.
    # P1's replies also add decisions, but no time passes during an offer.
    def play(offers):
        actions = [300] + [301, 302, 623] * offers + [END_TURN, 72]
        players = [0] + [0, 0, 1] * offers + [0, 1]
        n = len(actions)
        rewards = np.zeros((n, 1, 4), dtype=np.float32)
        rewards[-1, 0] = [-1, 1, -1, -1]
        ended = np.zeros((n, 1), dtype=bool)
        ended[-1] = True
        ppo = _make_ppo(
            np.array(players)[:, None], rewards, ended, np.array(actions)[:, None]
        )
        # Deliberately vary intermediate values. They should cancel within a turn.
        values = np.linspace(-0.3, 0.8, n, dtype=np.float32)[:, None]
        adv, targets = ppo.compute_gae(values, lam)
        mc = ppo.compute_discounted_rewards()
        np.testing.assert_allclose(mc[0, 0], -G, atol=1e-6)
        if offers:
            np.testing.assert_allclose(mc[3, 0], G, atol=1e-6)
            np.testing.assert_allclose(targets[3, 0], G * (0.8 + lam * 0.2), atol=1e-6)
        return adv[0, 0], targets[0, 0], mc[0, 0]

    np.testing.assert_allclose(play(3), play(0), atol=1e-6)


def test_next_game_does_not_leak_into_previous_one():
    players, rewards, ended, actions, values = _random_buffer(
        T=60, B=1, seed=2, end_prob=0
    )
    ended[29][0] = True  # first game ends at step 29
    ppo = _make_ppo(players, rewards, ended, actions)
    before, _ = ppo.compute_gae(values, 0.95)

    values2 = values.copy()
    values2[30:] += 10.0
    for t in range(30, 60):
        rewards[t] = rewards[t] + 10.0
    after, _ = _make_ppo(players, rewards, ended, actions).compute_gae(values2, 0.95)

    np.testing.assert_allclose(after[:30], before[:30], atol=1e-6)
