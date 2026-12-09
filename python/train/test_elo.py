import itertools
import math

import numpy as np
import pytest

from train.elo import ANCHOR_ELO, fit_plackett_luce


def _simulate(true_elo, tables, games, seed=0):
    """Winner counts per table under the Plackett-Luce model."""
    rng = np.random.default_rng(seed)
    gamma = 10 ** (np.asarray(true_elo) / 400)
    out = []
    for players in tables:
        players = list(players)
        p = gamma[players] / gamma[players].sum()
        out.append((list(players), rng.multinomial(games, p).tolist()))
    return out


def test_recovers_ratings_from_four_player_tables():
    true = np.array([1000.0, 1200.0, 900.0, 1400.0, 1100.0, 1300.0])
    tables = list(itertools.combinations(range(6), 4))
    data = _simulate(true, tables, games=5000)
    elo, se = fit_plackett_luce(data, 6, anchor=0)
    assert elo[0] == pytest.approx(ANCHOR_ELO)
    assert se[0] == 0
    np.testing.assert_allclose(elo, true, atol=4 * se.max())


def test_two_player_tables_are_bradley_terry():
    # 60 of 100 wins: Bradley-Terry gives 400 * log10(60 / 40).
    elo, _ = fit_plackett_luce([([0, 1], [40, 60])], 2, anchor=0, prior_games=0)
    assert elo[1] - elo[0] == pytest.approx(400 * math.log10(1.5))


def test_even_results_rate_equal():
    elo, _ = fit_plackett_luce([([0, 1, 2, 3], [25, 25, 25, 25])], 4, anchor=0)
    np.testing.assert_allclose(elo, ANCHOR_ELO)


def test_never_winning_stays_finite():
    data = [([0, 1, 2, 3], [100, 0, 0, 0]), ([0, 1, 2, 3], [100, 0, 0, 0])]
    elo, se = fit_plackett_luce(data, 4, anchor=0)
    assert np.all(np.isfinite(elo)) and np.all(np.isfinite(se))
    assert np.all(elo[1:] < ANCHOR_ELO - 500)


def test_disconnected_raises():
    data = [([0, 1], [5, 5]), ([2, 3], [5, 5])]
    with pytest.raises(ValueError):
        fit_plackett_luce(data, 4, anchor=0)
