"""Tests for the offline critic architecture benchmark."""

from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pytest
import torch
from catan_engine import Engine

from bench.critic import (
    CRITIC_GLOBAL_DIM,
    CRITIC_INPUT_LEN,
    PLAYER_BOARD_SUMMARY_DIM,
    CriticDataset,
    _GameWriter,
    benchmark_candidate,
    build_board_topology,
    build_registry,
    collect_games,
    compute_game_targets,
    extract_player_board_summary,
    hl_gauss_targets,
    select_midgame_states,
)
from train.network_graph import END_TURN
from train.network_multi_graph import MY_GENERIC_PORT, MY_RESOURCE_PORTS
from train.ppo import IGNORE_WINNER, PPO


def test_compute_game_targets_matches_ppo_returns_and_winners():
    players = np.array([0, 1, 2, 3, 0, 2], dtype=np.int64)
    actions = np.array([END_TURN, 302, END_TURN, 623, END_TURN, 72], dtype=np.int64)
    end_turn = actions == END_TURN
    rewards = np.array(
        [
            [0.1, 0.0, 0.0, 0.0],
            [0.0, 0.2, 0.0, 0.0],
            [0.0, 0.0, -0.1, 0.0],
            [0.1, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.2],
            [-1.0, -1.0, 1.0, -1.0],
        ],
        dtype=np.float32,
    )
    ended = np.array([False, False, False, False, False, True], dtype=bool)

    win_r, vp_r, winners = compute_game_targets(players, rewards, end_turn)

    for vp_scale in (0.0, 0.35, 1.0):
        ppo = PPO.__new__(PPO)
        ppo.buf_actions = [torch.tensor([a]) for a in actions]
        ppo.buf_players = [np.array([p]) for p in players]
        ppo.buf_game_ended_mask = [np.array([e]) for e in ended]
        scaled = np.where(ended[:, None], rewards, rewards * vp_scale).astype(np.float32)
        ppo.buf_rewards = [scaled[t : t + 1] for t in range(len(players))]

        expected_ret = ppo.compute_discounted_rewards()[:, 0]
        expected_win = ppo.compute_winners()[:, 0]
        np.testing.assert_allclose(
            win_r + vp_scale * vp_r, expected_ret, atol=1e-6, rtol=1e-6
        )
        np.testing.assert_array_equal(winners, expected_win)

    # Drawn game (turn cap, no positive terminal reward) -> IGNORE_WINNER.
    draw_rewards = rewards.copy()
    draw_rewards[-1] = np.zeros(4, dtype=np.float32)
    _, _, draw_winners = compute_game_targets(players, draw_rewards, end_turn)
    np.testing.assert_array_equal(
        draw_winners, np.full(len(players), IGNORE_WINNER, dtype=np.int8)
    )


def test_hl_gauss_targets_sum_to_one_and_recover_expected_value():
    edges = torch.linspace(-1.3, 2.1, 52)
    centers = 0.5 * (edges[:-1] + edges[1:])
    sigma = 0.75 * float((2.1 - (-1.3)) / 51)
    y = torch.tensor([-1.0, -0.4, 0.0, 0.5, 1.2])
    probs = hl_gauss_targets(y, edges, sigma)
    assert probs.shape == (5, 51)
    torch.testing.assert_close(probs.sum(dim=-1), torch.ones(5), atol=1e-5, rtol=0)
    expected = (probs * centers).sum(dim=-1)
    torch.testing.assert_close(expected, y, atol=0.02, rtol=0)


def test_player_board_summary_matches_engine_ports_and_shapes():
    engine = Engine(batch_size=8, seed=23)
    rng = np.random.default_rng(23)
    # Advance past initial placements and into mid-game so ports/roads/robber populate.
    for _ in range(40):
        mk = engine.get_action_mask()
        acts = [int(rng.choice(np.flatnonzero(mk[i]))) for i in range(8)]
        engine.step(acts)

    st, _, pr = engine.state_with_privileged()
    full = torch.from_numpy(np.concatenate([st[:, :2107], pr], axis=-1)).float()
    node_adj, road_inc = build_board_topology(torch.from_numpy(Engine.road_endpoints()))
    board_p, globals_ = extract_player_board_summary(full, node_adj, road_inc)

    assert board_p.shape == (8, 4, PLAYER_BOARD_SUMMARY_DIM)
    assert globals_.shape == (8, CRITIC_GLOBAL_DIM)
    assert torch.isfinite(board_p).all() and torch.isfinite(globals_).all()

    # Seat 0's extracted owned ports must match the engine's own port encoding exactly.
    expected_ports = torch.cat(
        [full[:, MY_RESOURCE_PORTS], full[:, MY_GENERIC_PORT]], dim=-1
    )
    torch.testing.assert_close(board_p[:, 0, :6], expected_ports, atol=1e-6, rtol=0)


def test_disk_collection_preserves_launch_order_and_npz_format(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cache = Path("games.npz")
    with ExitStack() as stack:
        writer = _GameWriter(4, stack)
        assert writer.directory.parent == tmp_path
        for gid in (2, 0, 3, 1):
            n = gid + 1
            values = np.full(n, gid, dtype=np.float32)
            writer.add(
                gid,
                10 + gid,
                np.full((n, CRITIC_INPUT_LEN), gid, dtype=np.float16),
                values,
                -values,
                values.astype(np.int8),
                values / 4,
            )
        ds = writer.finish(cache)

    assert isinstance(ds.states, np.memmap)
    np.testing.assert_array_equal(ds.game_offsets, [0, 1, 3, 6, 10])
    np.testing.assert_array_equal(ds.game_turns, [10, 11, 12, 13])
    expected = np.repeat(np.arange(4), [1, 2, 3, 4])
    np.testing.assert_array_equal(ds.states[:, 0], expected)
    np.testing.assert_array_equal(ds.winners, expected)
    np.testing.assert_array_equal(ds.returns(0.5), expected / 2)

    with np.load(cache) as data:
        for name, array in vars(ds).items():
            np.testing.assert_array_equal(data[name], array, strict=True)

    # Both the new compressed archive and old np.savez archives use disk-backed arrays.
    legacy = Path("legacy.npz")
    np.savez(legacy, **vars(ds))
    for path in (cache, legacy):
        loaded = CriticDataset.load(path)
        assert isinstance(loaded.states, np.memmap)
        for name, array in vars(ds).items():
            np.testing.assert_array_equal(getattr(loaded, name), array, strict=True)
    assert not list(tmp_path.glob(".critic-*"))


def test_interrupted_cache_write_preserves_existing_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = Path("existing.npz")
    path.write_bytes(b"old cache")

    def fail(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(np, "save", fail)
    with pytest.raises(OSError, match="disk full"), ExitStack() as stack:
        writer = _GameWriter(1, stack)
        values = np.zeros(1, dtype=np.float32)
        writer.add(
            0,
            1,
            np.zeros((1, CRITIC_INPUT_LEN), dtype=np.float16),
            values,
            values,
            values.astype(np.int8),
            values,
        )
        writer.finish(path)
    assert path.read_bytes() == b"old cache"
    assert not list(tmp_path.glob(".critic-*"))


def test_collect_cache_and_benchmark_all_candidates_cpu(tmp_path):
    actor_path = tmp_path / "actor.pt"
    PPO(batch_size=2, network="ff").save_actor(actor_path)

    # Synthetic completed games using real engine states so the test runs in <2s.
    engine = Engine(batch_size=6, seed=17)
    rng = np.random.default_rng(17)
    states_list = []
    win_list, vp_list, winner_list, prog_list = [], [], [], []
    offsets = [0]
    for g in range(6):
        g_states, g_players, g_rewards, g_endturn = [], [], [], []
        for step in range(12):
            st, pl, pr = engine.state_with_privileged()
            mk = engine.get_action_mask()
            acts = [int(rng.choice(np.flatnonzero(mk[i]))) for i in range(6)]
            rew, _, _ = engine.step(acts)
            g_states.append(np.concatenate([st[g, :2107], pr[g]]).astype(np.float16))
            g_players.append(int(pl[g]))
            g_rewards.append(rew[g].copy())
            g_endturn.append(acts[g] == END_TURN)
        win_seat = g % 4
        g_rewards[-1] = np.array(
            [1.0 if s == win_seat else -1.0 for s in range(4)], dtype=np.float32
        )
        wr, vr, ws = compute_game_targets(
            np.asarray(g_players), np.asarray(g_rewards), np.asarray(g_endturn)
        )
        states_list.append(np.stack(g_states))
        win_list.append(wr)
        vp_list.append(vr)
        winner_list.append(ws)
        prog_list.append(np.linspace(0.0, 1.0, 12, dtype=np.float32))
        offsets.append(offsets[-1] + 12)

    ds = CriticDataset(
        states=np.concatenate(states_list),
        win_returns=np.concatenate(win_list),
        vp_returns=np.concatenate(vp_list),
        winners=np.concatenate(winner_list),
        progress=np.concatenate(prog_list),
        game_offsets=np.asarray(offsets, dtype=np.int64),
        game_turns=np.full(6, 5, dtype=np.int32),
    )
    cache = tmp_path / "ds.npz"
    ds.save(cache)
    reloaded = CriticDataset.load(cache)
    assert reloaded.num_games == 6 and reloaded.states.shape == (72, CRITIC_INPUT_LEN)

    road_endpoints = torch.from_numpy(Engine.road_endpoints())
    mid = select_midgame_states(reloaded, 4, count=8, seed=0)
    registry = build_registry()
    for name, spec in registry.items():
        res = benchmark_candidate(
            spec,
            reloaded,
            val_games=2,
            chunk_games=2,
            epochs=1,
            vp_reward_scale=0.0,
            seed=42,
            device=torch.device("cpu"),
            road_endpoints=road_endpoints,
            mid_states=mid,
        )
        assert np.isfinite(res.ev_all), name
        assert np.isfinite(res.val_mse) and res.val_mse >= 0, name
        assert np.isfinite(res.train_mse) and res.train_mse >= 0, name
        assert len(res.ev_curve) >= 1, name

    # Verify collect_games runs end-to-end on real completed games (just 1 game).
    real_ds = collect_games(
        actor_path, num_games=1, batch_size=2, stride=4, seed=99, device="cpu"
    )
    assert isinstance(real_ds.states, np.memmap)
    assert real_ds.num_games == 1
    assert real_ds.num_positions > 0
    assert set(np.unique(real_ds.winners)).issubset({0, 1, 2, 3})
