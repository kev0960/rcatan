import json
import sys

import numpy as np
import pytest
import torch
from catan_engine import Engine

from train.network_graph import (
    CITIES,
    GraphCritic,
    HAND,
    INITIATE_TRADE,
    NUM_NODES,
    NUM_TRADE_OFFERS,
    REJECT_TRADE,
    SETTLEMENTS,
    STATE_LEN,
    TRADE_OFFERS,
)
from train.network_multi_graph import (
    AdaLNZero,
    BilateralExchangeHead,
    DenseRoadConv,
    MultiGraphCritic,
    OPP_CARD_ESTIMATES,
    OPP_EXPECTED_PROD,
    PRIVILEGED_LEN,
    VPS,
    build_tile_tables,
    extract_player_features,
    split_multi_graph_state,
)
from train.ppo import (
    IGNORE_WINNER,
    MULTI_GRAPH_CRITIC_WEIGHT_DECAY,
    PPO,
    WINNER_LABEL_SMOOTHING,
    WINNER_LOSS_COEF,
    DirectOfferActor,
    _CriticWithWinner,
    build_actor,
    build_critic,
    fold_offers,
    legal_offer_mask,
)


def test_road_attention_normalizes_combined_keys_and_preserves_values():
    torch.manual_seed(0)
    conv = DenseRoadConv(16, 2, 8, torch.from_numpy(Engine.road_endpoints()))
    nodes = torch.randn(2, 54, 16)
    roads = 100 * torch.randn(2, 72, 8)
    q = conv.q_norm(conv.query(nodes).view(2, 54, 2, 8))
    k = conv.key(nodes).view(2, 54, 2, 8)[:, conv.neighbors]
    v = conv.value(nodes).view(2, 54, 2, 8)[:, conv.neighbors]
    edge = conv.edge(roads).view(2, 72, 2, 8)[:, conv.road_of]
    scores = (q.unsqueeze(2) * conv.k_norm(k + edge)).sum(-1) / 8**0.5
    scores = scores.masked_fill(~conv.valid[None, :, :, None], -torch.inf)
    expected = (scores.softmax(2).unsqueeze(-1) * (v + edge)).sum(2).flatten(2)
    torch.testing.assert_close(conv(nodes, roads), expected)


def test_offer_pool_excludes_illegal_rows_and_handles_empty_masks():
    torch.manual_seed(0)
    head = BilateralExchangeHead(16, torch.from_numpy(Engine.trade_offers()))
    state = torch.zeros(3, STATE_LEN)
    state[:, HAND] = 0.3  # Covers every offer in the catalog.
    legal = torch.zeros(3, NUM_TRADE_OFFERS, dtype=torch.bool)
    legal[0, head.active_indices[[0, 10]]] = True
    legal[1, head.active_indices[-1]] = True
    inputs = []
    head.proposal_readout.register_forward_pre_hook(lambda _, args: inputs.append(args[0]))
    *_, summary = head(
        state, torch.randn(3, 16), torch.randn(3, 4, 16), torch.randn(3, 5, 16), legal
    )
    proposals = inputs[0]
    selected = proposals[0, [0, 10]]
    torch.testing.assert_close(summary[0], torch.cat([selected.mean(0), selected.amax(0)]))
    torch.testing.assert_close(summary[1], proposals[1, -1].repeat(2))
    assert torch.equal(summary[2], torch.zeros_like(summary[2]))
    (grad,) = torch.autograd.grad(summary.sum(), proposals)
    assert torch.equal(grad.abs().sum(-1) > 0, legal[:, head.active_indices])


def _after_rejection(choice: int) -> Engine:
    engine = Engine(batch_size=1, seed=0)
    rng = np.random.default_rng(0)
    for _ in range(100):
        mask = engine.get_action_mask()[0]
        if mask[INITIATE_TRADE]:
            break
        engine.step([int(rng.choice(np.flatnonzero(mask)))])
    offers = np.flatnonzero(legal_offer_mask(engine)[0])
    engine.step([TRADE_OFFERS.start + int(offers[choice])])
    while engine.get_action_mask()[0, REJECT_TRADE]:
        engine.step([REJECT_TRADE])
    assert engine.get_action_mask()[0, INITIATE_TRADE]
    assert not legal_offer_mask(engine)[0, offers[choice]]
    return engine


@torch.no_grad()
def test_failed_offer_changes_trade_decision_and_preserves_two_step_policy():
    torch.manual_seed(0)
    games = [_after_rejection(i) for i in (0, 1)]
    states = torch.from_numpy(np.vstack([g.state()[0] for g in games]))
    masks = torch.from_numpy(np.vstack([g.get_action_mask() for g in games]))
    direct = torch.from_numpy(np.vstack([g.get_action_mask(True) for g in games]))
    offers = direct[:, TRADE_OFFERS]
    assert torch.equal(states[0], states[1]) and torch.equal(masks[0], masks[1])
    assert not torch.equal(offers[0], offers[1])

    actor = build_actor("multi_graph", num_layers=1, hidden_size=32)
    wrapped = DirectOfferActor(actor)
    logits = actor(states, offers)
    assert logits[0, INITIATE_TRADE] != logits[1, INITIATE_TRADE]
    folded, _ = fold_offers(logits, direct)
    first = wrapped(states, offers).masked_fill(~masks, -torch.inf).softmax(-1)
    for game in games:
        game.step([INITIATE_TRADE])
    proposing = torch.from_numpy(np.vstack([g.state()[0] for g in games]))
    second = wrapped(proposing, offers)[:, TRADE_OFFERS]
    conditional = second.masked_fill(~offers, -torch.inf).softmax(-1)
    torch.testing.assert_close(
        folded.softmax(-1)[:, TRADE_OFFERS], first[:, INITIATE_TRADE, None] * conditional
    )


@pytest.mark.parametrize("direct", [True, False])
@pytest.mark.parametrize("belief_coef", [0.1, 0.0])
def test_ppo_replays_legal_offers_with_each_observation(direct, belief_coef):
    ppo = PPO(
        batch_size=1,
        network="multi_graph",
        hidden_size=32,
        actor_layers=1,
        actor_passes=1,
        critic_passes=1,
        direct_offers=direct,
        belief_loss_coef=belief_coef,
    )
    ppo.engine = _after_rejection(0)
    expected = legal_offer_mask(ppo.engine)
    seen = []

    def capture(_, args):
        state, *_, offers = args
        seen.extend(zip(state.cpu().numpy(), offers.cpu().numpy()))

    ppo.actor.exchange_head.register_forward_pre_hook(capture)
    ppo.observe(4)
    np.testing.assert_array_equal(seen[0][1], expected[0])
    metrics = ppo.train(mini_batch_size=4, micro_batch_size=2)
    assert np.isfinite(metrics["loss"])
    assert len(seen) == 8
    pairs = [(s.tobytes(), o.tobytes()) for s, o in seen]
    assert sorted(pairs[:4]) == sorted(pairs[4:])
    assert not ppo.buf_offer_masks


def test_adaln_cond_norm_is_scale_invariant_and_off_for_actor():
    torch.manual_seed(0)
    layer = AdaLNZero(16, norm_cond=True)
    torch.nn.init.normal_(layer.proj.weight, std=0.1)
    torch.nn.init.normal_(layer.proj.bias, std=0.1)
    x = torch.randn(2, 5, 16)
    cond = torch.randn(2, 16)
    mod1, gate1 = layer(x, cond)
    mod2, gate2 = layer(x, cond * 1000.0)
    torch.testing.assert_close(mod1, mod2, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(gate1, gate2, atol=1e-5, rtol=1e-5)

    actor = build_actor("multi_graph", num_layers=1, hidden_size=32)
    assert all(
        not m.norm_cond for m in actor.modules() if isinstance(m, AdaLNZero)
    )


def test_player_features_align_public_and_private_seats_and_resources():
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

    tiles = torch.from_numpy(Engine.tile_nodes())
    decoder = build_tile_tables(tiles)[-1]
    full = split_multi_graph_state(state, tiles, decoder, privileged=True)
    actor = split_multi_graph_state(state[:, :STATE_LEN], tiles, decoder)
    torch.testing.assert_close(actor.players, plain)
    torch.testing.assert_close(full.players, players)
    torch.testing.assert_close(full.resources[:, :, :23], actor.resources)
    torch.testing.assert_close(full.resources[:, :, 0], state[:, HAND])
    torch.testing.assert_close(
        full.resources[:, :, 18:21],
        state[:, OPP_EXPECTED_PROD].view(4, 3, 5).transpose(1, 2),
    )
    torch.testing.assert_close(
        full.resources[:, :, -3:], hidden[:, :, :5].transpose(1, 2)
    )


@pytest.mark.parametrize("privileged", [False, True])
def test_multi_graph_critic_pools_owned_nodes_and_opponent_summary(privileged):
    torch.manual_seed(7)
    critic = build_critic("multi_graph", privileged=privileged)
    assert isinstance(critic, MultiGraphCritic)
    for block in (critic.player_encoder, critic.seat_ffn, critic.value_head):
        assert any(isinstance(m, torch.nn.SiLU) for m in block)
        assert not any(isinstance(m, torch.nn.ReLU) for m in block)

    state = torch.rand(3, STATE_LEN + (PRIVILEGED_LEN if privileged else 0))
    inputs = []
    seat_outputs = []
    critic.value_head.register_forward_pre_hook(lambda _, args: inputs.append(args[0]))
    critic.seat_out_norm.register_forward_hook(
        lambda _, __, out: seat_outputs.append(out)
    )
    values, winner_logits = critic.forward_with_winner(state)
    assert values.shape == (3, 1) and torch.isfinite(values).all()
    assert winner_logits.shape == (3, 4) and torch.isfinite(winner_logits).all()
    assert inputs[0].shape == (3, 584 if privileged else 551)
    with torch.no_grad():
        torch.testing.assert_close(critic(state), values)
        nodes, _, globals_ = critic.graph_encoder(state)
        settle_owner = state[:, SETTLEMENTS].view(3, NUM_NODES, 4)
        city_owner = state[:, CITIES].view(3, NUM_NODES, 4)
        p_settle = torch.einsum("bnp,bnh->bph", settle_owner, nodes) / 5.0
        p_city = torch.einsum("bnp,bnh->bph", city_owner, nodes) / 4.0
        raw = extract_player_features(state, privileged=privileged)
        seat_onehot = torch.eye(4).unsqueeze(0).expand(3, -1, -1)
        player_in = torch.cat([p_settle, p_city, raw, seat_onehot], dim=-1)
        seats = critic.player_encoder(player_in)
        seats = seats + 0.1 * critic._seat_attention(seats)
        seats = seats + critic.seat_ffn(critic.seat_ffn_norm(seats))
        seats = critic.seat_out_norm(seats)
        expected = torch.cat(
            [
                nodes.mean(1),
                nodes.amax(1),
                globals_,
                seats[:, 0],
                seats[:, 1:].mean(dim=1),
                seats[:, 1:].amax(dim=1),
            ],
            dim=-1,
        )
        torch.testing.assert_close(inputs[0], expected)
        torch.testing.assert_close(
            critic.winner_head(seats).squeeze(-1), winner_logits
        )
        if privileged:
            torch.testing.assert_close(
                globals_[:, -PRIVILEGED_LEN:], state[:, STATE_LEN:]
            )

        # Seat self-attention couples seat 0's representation to opponents:
        # changing opponent 1's privileged VP must shift seat 0's token.
        if privileged:
            alt = state.clone()
            alt[:, STATE_LEN + 10] += 0.5
            # Compare _seat_attention directly so graph_encoder globals don't confound.
            raw_alt = extract_player_features(alt, privileged=True)
            seats_alt = critic.player_encoder(
                torch.cat([p_settle, p_city, raw_alt, seat_onehot], dim=-1)
            )
            attn_base = critic._seat_attention(critic.player_encoder(player_in))
            attn_alt = critic._seat_attention(seats_alt)
            assert (attn_base[:, 0] - attn_alt[:, 0]).abs().max() > 1e-5

    # Gradients from winner_logits alone reach graph_encoder, player_encoder, and seat attention.
    winner_logits.square().mean().backward(retain_graph=True)
    for layer in (
        critic.graph_encoder.input,
        critic.player_encoder[0],
        critic.seat_qkv,
        critic.seat_ffn[0],
        critic.winner_head,
    ):
        grad = layer.weight.grad
        assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0

    # Gradients from value alone reach graph_encoder, player_encoder, seat attention, and value_head.
    critic.zero_grad()
    values.square().mean().backward()
    for layer in (
        critic.graph_encoder.input,
        critic.player_encoder[0],
        critic.seat_qkv,
        critic.seat_ffn[0],
        critic.value_head[0],
    ):
        grad = layer.weight.grad
        assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0


def test_multi_graph_critic_weight_decay_and_legacy_resume(tmp_path):
    assert PPO(batch_size=2, network="graph").critic_weight_decay == 0.0

    ppo = PPO(
        batch_size=2,
        network="multi_graph",
        hidden_size=32,
        critic_hidden_size=32,
        actor_layers=1,
        actor_passes=1,
        critic_passes=1,
    )
    assert ppo.critic_weight_decay == MULTI_GRAPH_CRITIC_WEIGHT_DECAY
    ppo.critic_weight_decay = 0.5
    ppo.set_actor_lr(0.1)
    steps = []
    ppo.critic_optimizer.step = lambda: steps.append(1)
    before = {n: p.detach().clone() for n, p in ppo.critic.named_parameters()}
    ppo.observe(4)
    metrics = ppo.train(mini_batch_size=8)
    assert steps
    # No games finished in 4 steps: winner_loss safely reports 0 and stays finite.
    assert metrics["winner_loss"] == 0.0 and np.isfinite(metrics["loss"])
    scale = (1 - 0.1 * 0.5) ** len(steps)
    for n, p in ppo.critic.named_parameters():
        expected = before[n] * scale if p.ndim >= 2 else before[n]
        torch.testing.assert_close(p, expected, msg=n)

    path = tmp_path / "train_latest.pt"
    ppo.save_training_state(path, iteration=12)
    reloaded = PPO(
        batch_size=2,
        network="multi_graph",
        hidden_size=32,
        critic_hidden_size=32,
        actor_layers=1,
    )
    assert reloaded.load_checkpoint(path) == (12, True)

    # Resuming from a v1 MultiGraphCritic checkpoint (has critic_player_hidden_size
    # but lacks critic_version=2) keeps the actor and starts the v2 critic fresh.
    saved = torch.load(path, map_location="cpu", weights_only=True)
    saved_v1 = dict(saved)
    del saved_v1["critic_version"]
    saved_v1["critic"] = {"player_encoder.0.weight": torch.zeros(32, 101)}
    v1_path = tmp_path / "v1_train.pt"
    torch.save(saved_v1, v1_path)
    fresh_critic_before = {
        n: p.detach().clone() for n, p in reloaded.critic.named_parameters()
    }
    assert reloaded.load_checkpoint(v1_path) == (12, False)
    for a, b in zip(ppo.actor.parameters(), reloaded.actor.parameters()):
        assert torch.equal(a.cpu(), b.cpu())
    for n, p in reloaded.critic.named_parameters():
        assert torch.equal(p.cpu(), fresh_critic_before[n].cpu())

    # Even the older AdaLN-normalized MultiGraphBackbone critic starts fresh.
    del saved["critic_player_hidden_size"]
    del saved["critic_version"]
    saved["critic_adaln_norm"] = True
    saved["critic"] = {"backbone.node_in.weight": torch.zeros(32, 30)}
    legacy = tmp_path / "legacy_train.pt"
    torch.save(saved, legacy)
    assert reloaded.load_checkpoint(legacy) == (12, False)
    for n, p in reloaded.critic.named_parameters():
        assert torch.equal(p.cpu(), fresh_critic_before[n].cpu())


def test_compute_winners_rotates_perspective_and_ignores_unfinished():
    ppo = PPO.__new__(PPO)
    # Two games in parallel over 6 steps:
    # Slot 0: game 1 ends at t=2 (seat 2 wins), game 2 ends at t=4 (seat 0 wins),
    #         game 3 starts at t=5 and never finishes.
    # Slot 1: game 1 ends at t=3 with zero rewards (synthetic edge case),
    #         game 2 ends at t=5 (seat 3 wins).
    ppo.buf_players = [
        np.array([0, 2]),
        np.array([1, 3]),
        np.array([2, 0]),
        np.array([0, 1]),
        np.array([1, 2]),
        np.array([3, 3]),
    ]
    ppo.buf_game_ended_mask = [
        np.array([False, False]),
        np.array([False, False]),
        np.array([True, False]),
        np.array([False, True]),
        np.array([True, False]),
        np.array([False, True]),
    ]
    win = lambda s: np.array([1.0 if i == s else -1.0 for i in range(4)], dtype=np.float32)
    zero = np.zeros(4, dtype=np.float32)
    ppo.buf_rewards = [
        np.stack([zero, zero]),
        np.stack([zero, zero]),
        np.stack([win(2), zero]),
        np.stack([zero, zero]),
        np.stack([win(0), zero]),
        np.stack([zero, win(3)]),
    ]
    winners = ppo.compute_winners()
    expected = np.array(
        [
            [2, IGNORE_WINNER],  # t=0: (2-0)%4=2; slot 1 ended with no positive reward
            [1, IGNORE_WINNER],  # t=1: (2-1)%4=1
            [0, IGNORE_WINNER],  # t=2: (2-2)%4=0
            [0, IGNORE_WINNER],  # t=3: (0-0)%4=0
            [3, 1],              # t=4: (0-1)%4=3; slot 1 game 2: (3-2)%4=1
            [IGNORE_WINNER, 0],  # t=5: slot 0 unfinished; slot 1: (3-3)%4=0
        ],
        dtype=np.int64,
    )
    np.testing.assert_array_equal(winners, expected)


def test_winner_aux_loss_trains_and_matches_under_grad_accumulation():
    def run(micro_batch_size):
        torch.manual_seed(11)
        ppo = PPO(
            batch_size=2,
            network="multi_graph",
            hidden_size=32,
            critic_hidden_size=32,
            actor_layers=1,
            actor_passes=1,
            critic_passes=1,
            winner_loss_coef=0.2,
            seed=11,
        )
        ppo.observe(6)
        # Mark step 3 in game 0 as a win for seat 2 so half the buffer has known winners.
        ppo.buf_game_ended_mask[3] = np.array([True, False])
        ppo.buf_rewards[3] = np.array(
            [[-1.0, -1.0, 1.0, -1.0], [0.0, 0.0, 0.0, 0.0]], dtype=np.float32
        )
        before_winner = ppo.critic.winner_head.weight.detach().clone()
        grads = {}
        orig_step = ppo.critic_optimizer.step

        def capture_step():
            for n, p in ppo.critic.named_parameters():
                assert p.grad is not None and torch.isfinite(p.grad).all()
                grads[n] = p.grad.detach().cpu().clone()
            return orig_step()

        ppo.critic_optimizer.step = capture_step
        torch.manual_seed(99)
        metrics = ppo.train(mini_batch_size=12, micro_batch_size=micro_batch_size)
        after_winner = ppo.critic.winner_head.weight.detach().clone()
        assert metrics["winner_loss"] > 0 and np.isfinite(metrics["winner_loss"])
        assert not torch.equal(before_winner, after_winner)
        return metrics, grads

    m_full, g_full = run(12)
    m_acc, g_acc = run(4)
    assert m_full["winner_loss"] == pytest.approx(m_acc["winner_loss"], rel=1e-4, abs=1e-4)
    assert m_full["loss"] == pytest.approx(m_acc["loss"], rel=1e-4, abs=1e-4)
    for k in g_full:
        torch.testing.assert_close(g_full[k], g_acc[k], atol=2e-4, rtol=1e-3, msg=k)


def test_multi_graph_with_graph_critic_and_cli_resume_switch(tmp_path, monkeypatch):
    from train import __main__ as cli

    ppo = PPO(
        batch_size=2,
        network="multi_graph",
        critic_network="graph",
        hidden_size=32,
        actor_layers=1,
        actor_passes=1,
        critic_passes=1,
    )
    assert isinstance(ppo.critic, GraphCritic)
    assert ppo.critic_hidden_size == 128
    assert ppo.critic_weight_decay == 0.0
    ppo.observe(4)
    metrics = ppo.train(mini_batch_size=8)
    assert np.isfinite(metrics["critic_loss"])

    # End-to-end CLI: start a multi_graph run, then switch critic to graph on resume.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "NUM_STEPS", 6)
    monkeypatch.setattr(cli, "MINI_BATCH_SIZE", 8)
    monkeypatch.setattr(cli, "BASELINE_CHECKPOINT", None)
    common = ["--iterations", "1", "--batch-size", "2", "--actor-passes", "1", "--yes", "--no-compile"]
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train",
            *common,
            "--network",
            "multi_graph",
            "--actor-layers",
            "1",
            "--hidden-size",
            "32",
            "--critic-hidden-size",
            "48",  # Four GraphEncoder heads, independent of actor head width.
        ],
    )
    cli.main()
    run_dir = cli.CHECKPOINT_ROOT / cli.RUN_TIMESTAMP
    config_path = run_dir / cli.RUN_CONFIG
    cfg1 = json.loads(config_path.read_text())
    assert cfg1["critic_network"] == "multi_graph"
    assert cfg1["critic_hidden_size"] == 48
    assert cfg1["winner_loss_coef"] == WINNER_LOSS_COEF

    # Resume switching only --critic-network graph: width defaults to 128 and critic starts fresh.
    monkeypatch.setattr(
        sys,
        "argv",
        ["train", *common, "--resume", str(run_dir), "--critic-network", "graph"],
    )
    cli.main()
    cfg2 = json.loads(config_path.read_text())
    assert cfg2["critic_network"] == "graph"
    assert cfg2["critic_hidden_size"] == 128
    assert "critic_weight_decay" not in cfg2
    assert "winner_loss_coef" not in cfg2
    assert cfg2["resumes"][-1]["changed"]["critic_network"] == ["multi_graph", "graph"]
    assert cfg2["resumes"][-1]["changed"]["critic_hidden_size"] == [48, 128]

    # Subsequent resume without --critic-network keeps graph critic and restores both.
    res = cli.find_resume_checkpoint(run_dir)
    assert res.critic_network == "graph"
    assert res.critic_hidden_size == 128
    reloaded = PPO(
        batch_size=2,
        network=res.network,
        critic_network=res.critic_network,
        actor_layers=res.actor_layers,
        hidden_size=res.hidden_size,
        critic_hidden_size=res.critic_hidden_size,
        critic_privileged=res.critic_privileged,
        direct_offers=res.direct_offers,
    )
    assert reloaded.load_checkpoint(res.path) == (2, True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="bf16 only runs on the GPU")
def test_bf16_heads_return_float32_logits_close_to_full_precision():
    torch.manual_seed(0)
    actor = build_actor("multi_graph", num_layers=1, hidden_size=64)
    engine = Engine(batch_size=8, seed=0)
    state = torch.from_numpy(np.ascontiguousarray(engine.state()[0][:, :STATE_LEN]))
    offers = torch.ones(8, NUM_TRADE_OFFERS, dtype=torch.bool)
    with torch.no_grad():
        exact = actor.cpu()(state, offers)
        logits = actor.cuda()(state.cuda(), offers.cuda())
    assert logits.dtype == torch.float32
    torch.testing.assert_close(logits.cpu(), exact, atol=0.02, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_compiled_multi_graph_critic_with_winner_aux_trains_on_cuda():
    torch.manual_seed(0)
    critic = build_critic("multi_graph", privileged=True, hidden_size=64).cuda()
    compiled = torch.compile(_CriticWithWinner(critic), dynamic=True)
    for bs in (16, 12):
        critic.zero_grad()
        state = torch.rand(bs, STATE_LEN + PRIVILEGED_LEN, device="cuda")
        values, winner_logits = compiled(state)
        assert values.shape == (bs, 1) and winner_logits.shape == (bs, 4)
        targets = torch.tensor(
            [i % 4 if i < bs // 2 else IGNORE_WINNER for i in range(bs)],
            device="cuda",
        )
        ce = torch.nn.functional.cross_entropy(
            winner_logits,
            targets,
            ignore_index=IGNORE_WINNER,
            reduction="none",
            label_smoothing=WINNER_LABEL_SMOOTHING,
        ).sum() / (targets != IGNORE_WINNER).sum().clamp_min(1)
        loss = 0.5 * values.square().mean() + 0.1 * ce
        loss.backward()
        for name, param in critic.named_parameters():
            assert param.grad is not None, f"missing grad on {name}"
            assert torch.isfinite(param.grad).all(), f"non-finite grad on {name}"
            assert param.grad.abs().sum() > 0, f"zero grad on {name}"
