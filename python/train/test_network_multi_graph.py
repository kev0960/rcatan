import json
import sys

import numpy as np
import pytest
import torch
from catan_engine import Engine

from train.network_graph import (
    GraphCritic,
    HAND,
    INITIATE_TRADE,
    NUM_TRADE_OFFERS,
    REJECT_TRADE,
    STATE_LEN,
    TRADE_OFFERS,
)
from train.network_multi_graph import (
    AdaLNZero,
    BilateralExchangeHead,
    DenseRoadConv,
    MultiGraphCritic,
)
from train.ppo import (
    MULTI_GRAPH_CRITIC_WEIGHT_DECAY,
    PPO,
    DirectOfferActor,
    build_actor,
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


def test_adaln_cond_norm_enabled_only_on_multi_graph_critic():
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
    critic = MultiGraphCritic(
        torch.from_numpy(Engine.road_endpoints()),
        torch.from_numpy(Engine.tile_nodes()),
        num_layers=1,
        dim=32,
        heads=1,
        privileged=True,
    )
    assert all(
        not m.norm_cond for m in actor.modules() if isinstance(m, AdaLNZero)
    )
    assert all(
        m.norm_cond for m in critic.modules() if isinstance(m, AdaLNZero)
    )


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
    ppo.train(mini_batch_size=8)
    assert steps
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

    # Simulate a pre-fix checkpoint without `critic_adaln_norm`: keep actor,
    # start the fixed critic fresh instead of loading exploded weights.
    saved = torch.load(path, map_location="cpu", weights_only=True)
    del saved["critic_adaln_norm"]
    legacy = tmp_path / "legacy_train.pt"
    torch.save(saved, legacy)
    fresh_critic_before = {
        n: p.detach().clone() for n, p in reloaded.critic.named_parameters()
    }
    assert reloaded.load_checkpoint(legacy) == (12, False)
    for a, b in zip(ppo.actor.parameters(), reloaded.actor.parameters()):
        assert torch.equal(a.cpu(), b.cpu())
    for n, p in reloaded.critic.named_parameters():
        assert torch.equal(p.cpu(), fresh_critic_before[n].cpu())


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
    common = ["--iterations", "1", "--batch-size", "2", "--actor-passes", "1", "--no-compile"]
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
            "32",
        ],
    )
    cli.main()
    run_dir = cli.CHECKPOINT_ROOT / cli.RUN_TIMESTAMP
    config_path = run_dir / cli.RUN_CONFIG
    cfg1 = json.loads(config_path.read_text())
    assert cfg1["critic_network"] == "multi_graph"
    assert cfg1["critic_hidden_size"] == 32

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
    assert cfg2["resumes"][-1]["changed"]["critic_network"] == ["multi_graph", "graph"]
    assert cfg2["resumes"][-1]["changed"]["critic_hidden_size"] == [32, 128]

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
