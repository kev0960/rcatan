import csv
import itertools
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from train import elo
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


def test_focus_schedules_one_network_and_refits_all(tmp_path, monkeypatch):
    from train import ppo

    monkeypatch.chdir(tmp_path)
    elo.ELO_DIR.mkdir()
    pool = [elo.DEFAULT_ANCHOR, "b", "c", "d"]
    elo.NETWORKS_PATH.write_text("\n".join(pool))
    monkeypatch.setattr(elo, "resolve_checkpoint", Path)
    monkeypatch.setattr(
        elo, "entry_for", lambda p: elo.Entry(p.name, p, "graph", "-", p.name)
    )
    monkeypatch.setattr(ppo, "load_actor", lambda path, device: path)
    played = []

    def play(actors, tables, games, seeds, pbar):
        played.extend(tables)
        return [[40, 30, 20, 10] for _ in tables]

    def ratings():
        with elo.RATINGS_PATH.open(newline="") as f:
            return {row["network"]: row for row in csv.DictReader(f)}

    monkeypatch.setattr(elo, "play_tables", play)
    monkeypatch.setattr(sys, "argv", ["train.elo", "--tables", "1"])
    elo.main()
    assert len(played) == 4
    old = elo.read_tables()
    before = ratings()
    elo.NETWORKS_PATH.write_text("\n".join(pool + ["new"]))

    def run(tables):
        played.clear()
        monkeypatch.setattr(
            sys, "argv", ["train.elo", "--focus", "new", "--tables", str(tables)]
        )
        elo.main()

    run(3)
    assert len(played) == 3
    assert all(t[0] == 4 and len(set(t)) == 4 for t in played)
    run(3)
    assert not played
    run(5)
    assert len(played) == 2
    assert all(t[0] == 4 for t in played)
    assert [r for r in elo.read_tables() if r["focus"] != "new"] == old
    after = ratings()
    assert set(after) == set(pool) | {"new"}
    assert int(after["new"]["games"]) == 500
    assert sum(int(r["games"]) for r in after.values()) == 9 * 100 * 4
    assert any(after[p]["elo"] != before[p]["elo"] for p in pool)
