"""Verification tests for Step 1: fixing global dilution with `AdaLNGraphEncoder`.

Run this file as you fill in the TODOs in `train/network_graph.py`:

    .venv/bin/pytest train/test_adaln_encoder.py -v
"""

import json
import sys

import pytest
import torch
import torch.nn.functional as F
from catan_engine import Engine

from train.network_graph import (
    CITIES,
    GLOBAL_DIM,
    GLOBALS_HEAD,
    GLOBALS_TAIL_START,
    NODE_FEATURES,
    NUM_ACTIONS,
    NUM_NODES,
    NUM_ROADS,
    ROADS,
    SETTLEMENTS,
    STATE_LEN,
    AdaLNGraphEncoder,
    AdaLNZero,
    GraphActor,
    GraphCritic,
    GraphEncoder,
)
from train.ppo import (
    PRIVILEGED_LEN,
    PPO,
    TRAINING_STATE,
    DirectOfferActor,
    find_resume_checkpoint,
    load_actor,
)


@pytest.fixture
def endpoints() -> torch.Tensor:
    return torch.from_numpy(Engine.road_endpoints())


@pytest.fixture
def tile_nodes() -> torch.Tensor:
    return torch.from_numpy(Engine.tile_nodes())


def _real_states(batch_size: int, steps: int = 80) -> torch.Tensor:
    engine = Engine(batch_size=batch_size, seed=0)
    gen = torch.Generator().manual_seed(0)
    for _ in range(steps):
        masks = torch.from_numpy(engine.get_action_mask())
        actions = torch.multinomial(masks.float(), 1, generator=gen).squeeze(-1)
        engine.step(actions.tolist())
    states, _ = engine.state()
    return torch.from_numpy(states)


def _permute_state(state, node_perm, road_perm):
    out = state.clone()
    b = state.shape[0]
    for block, count, width, perm in [
        (ROADS, NUM_ROADS, 4, road_perm),
        (SETTLEMENTS, NUM_NODES, 4, node_perm),
        (CITIES, NUM_NODES, 4, node_perm),
        (NODE_FEATURES, NUM_NODES, 22, node_perm),
    ]:
        rows = state[:, block].view(b, count, width)
        moved = torch.empty_like(rows)
        moved[:, perm] = rows
        out[:, block] = moved.reshape(b, -1)
    return out


def _open_adaln_gates(encoder: AdaLNGraphEncoder, std: float = 0.2) -> None:
    """Give AdaLN projections non-zero weights, simulating post-step-1 state."""
    gen = torch.Generator().manual_seed(42)
    with torch.no_grad():
        for adaln in (*encoder.adalns, *encoder.ffn_adalns):
            adaln.proj.weight.normal_(0.0, std, generator=gen)
            adaln.proj.bias.normal_(0.0, std, generator=gen)
        encoder.out_proj.weight.normal_(0.0, std, generator=gen)
        encoder.out_proj.bias.normal_(0.0, std, generator=gen)


def test_adaln_zero_starts_as_identity_and_ignores_cond():
    torch.manual_seed(0)
    adaln = AdaLNZero(16)
    x = torch.randn(3, NUM_NODES, 16)
    cond_zero = torch.zeros(3, 16)
    cond_huge = 100.0 * torch.randn(3, 16)

    mod_a, gate_a = adaln(x, cond_zero)
    mod_b, gate_b = adaln(x, cond_huge)
    expected = F.layer_norm(x, (16,))

    assert gate_a.shape == (3, 1, 16)
    torch.testing.assert_close(mod_a, expected)
    torch.testing.assert_close(mod_b, expected)
    assert torch.equal(gate_a, torch.ones_like(gate_a))
    assert torch.equal(gate_b, torch.ones_like(gate_b))


def test_adaln_zero_modulates_scale_shift_and_gate():
    torch.manual_seed(0)
    adaln = AdaLNZero(16)
    with torch.no_grad():
        adaln.proj.weight.normal_(0.0, 0.2)
        adaln.proj.bias.normal_(0.0, 0.1)

    x = torch.randn(2, NUM_NODES, 16)
    cond = torch.randn(2, 16)
    mod, gate = adaln(x, cond)

    shift, scale, expected_gate_delta = (
        adaln.proj(F.silu(cond)).unsqueeze(1).chunk(3, dim=-1)
    )
    expected_mod = F.layer_norm(x, (16,)) * (1.0 + scale) + shift
    torch.testing.assert_close(mod, expected_mod)
    torch.testing.assert_close(gate, 1.0 + expected_gate_delta)


def test_adaln_encoder_zero_global_dilution_at_init(endpoints):
    """At step 0, changing every global feature leaves node embeddings identical."""
    torch.manual_seed(0)
    encoder = AdaLNGraphEncoder(endpoints, num_layers=3).eval()
    s1 = _real_states(4)
    s2 = s1.clone()
    s2[:, GLOBALS_HEAD] = torch.rand_like(s2[:, GLOBALS_HEAD]) * 10.0
    s2[:, GLOBALS_TAIL_START:] = torch.rand_like(s2[:, GLOBALS_TAIL_START:]) * 10.0

    with torch.no_grad():
        h1, roads1, g1 = encoder(s1)
        h2, roads2, g2 = encoder(s2)

    assert h1.shape == (4, NUM_NODES, 128)
    assert roads1.shape == (4, NUM_ROADS, 4)
    assert g1.shape == (4, GLOBAL_DIM)
    torch.testing.assert_close(h1, h2)
    torch.testing.assert_close(roads1, roads2)
    assert not torch.allclose(g1, g2)


def test_adaln_encoder_nodes_start_more_distinct_than_concat(endpoints):
    """Without 199 globals stamped onto every node, the 54 node embeddings
    start noticeably less correlated across the board than in `GraphEncoder`."""
    states = _real_states(8, steps=120)

    def mean_pairwise_cosine(encoder):
        with torch.no_grad():
            h, _, _ = encoder(states)
            normed = F.normalize(h, dim=-1)
            sim = torch.bmm(normed, normed.transpose(1, 2))  # (B, 54, 54)
            eye = torch.eye(NUM_NODES, dtype=torch.bool).unsqueeze(0)
            return sim.masked_select(~eye).mean().item()

    torch.manual_seed(0)
    concat_sim = mean_pairwise_cosine(GraphEncoder(endpoints).eval())
    torch.manual_seed(0)
    adaln_sim = mean_pairwise_cosine(AdaLNGraphEncoder(endpoints).eval())
    assert adaln_sim < concat_sim - 0.15


def test_adaln_encoder_globals_modulate_nodes_after_gates_open(endpoints):
    torch.manual_seed(0)
    encoder = AdaLNGraphEncoder(endpoints, num_layers=3).eval()
    _open_adaln_gates(encoder)
    s1 = _real_states(4)
    s2 = s1.clone()
    s2[:, GLOBALS_TAIL_START:] = torch.rand_like(s2[:, GLOBALS_TAIL_START:])

    with torch.no_grad():
        h1, _, _ = encoder(s1)
        h2, _, _ = encoder(s2)

    assert not torch.allclose(h1, h2)


def test_adaln_encoder_messages_travel_one_road_per_layer(endpoints):
    """Even with global AdaLN active, layer 1 at node 0 cannot depend on local
    node features more than one road away."""
    near = {0}
    for _ in range(2):
        near |= {
            n
            for a, b in endpoints.tolist()
            if a in near or b in near
            for n in (a, b)
        }
    distant = next(n for n in range(NUM_NODES) if n not in near)

    torch.manual_seed(0)
    encoder = AdaLNGraphEncoder(endpoints, num_layers=2)
    _open_adaln_gates(encoder)
    states = _real_states(1).requires_grad_()
    second_conv_inputs = []
    hook = encoder.convs[1].register_forward_pre_hook(
        lambda module, args: second_conv_inputs.append(args[0])
    )
    try:
        encoder(states)
    finally:
        hook.remove()
    (gradient,) = torch.autograd.grad(second_conv_inputs[0][0, 0, 0], states)
    distant_gradient = gradient[:, NODE_FEATURES].view(1, NUM_NODES, 22)[0, distant]
    assert torch.count_nonzero(distant_gradient) == 0


def test_adaln_encoder_relabeling_equivariance(endpoints, tile_nodes):
    gen = torch.Generator().manual_seed(1)
    node_perm = torch.randperm(NUM_NODES, generator=gen)
    road_perm = torch.randperm(NUM_ROADS, generator=gen)
    flip = torch.rand(NUM_ROADS, generator=gen) < 0.5

    relabeled = torch.empty_like(endpoints)
    relabeled[road_perm] = node_perm[endpoints]
    relabeled[road_perm[flip]] = relabeled[road_perm[flip]].flip(-1)

    actor = GraphActor(
        endpoints,
        tile_nodes=tile_nodes,
        trade_offers=torch.from_numpy(Engine.trade_offers()),
        global_conditioning="adaln",
    ).eval()
    _open_adaln_gates(actor.encoder)
    actor_relabeled = GraphActor(
        relabeled,
        tile_nodes=node_perm[tile_nodes],
        trade_offers=torch.from_numpy(Engine.trade_offers()),
        global_conditioning="adaln",
    ).eval()
    actor_relabeled.load_state_dict(actor.state_dict())

    critic = GraphCritic(
        endpoints,
        state_len=STATE_LEN + PRIVILEGED_LEN,
        global_conditioning="adaln",
    ).eval()
    _open_adaln_gates(critic.encoder)
    critic_relabeled = GraphCritic(
        relabeled,
        state_len=STATE_LEN + PRIVILEGED_LEN,
        global_conditioning="adaln",
    ).eval()
    critic_relabeled.load_state_dict(critic.state_dict())

    states = _real_states(3)
    states_relabeled = _permute_state(states, node_perm, road_perm)
    priv = torch.randn(3, PRIVILEGED_LEN)
    critic_states = torch.cat([states, priv], dim=-1)
    critic_states_relabeled = torch.cat([states_relabeled, priv], dim=-1)

    with torch.no_grad():
        out = actor(states)
        out_relabeled = actor_relabeled(states_relabeled)
        value = critic(critic_states)
        value_relabeled = critic_relabeled(critic_states_relabeled)

    atol = 1e-4
    torch.testing.assert_close(
        out_relabeled[:, road_perm], out[:, 0:72], atol=atol, rtol=0
    )
    torch.testing.assert_close(
        out_relabeled[:, 72 + node_perm], out[:, 72:126], atol=atol, rtol=0
    )
    torch.testing.assert_close(
        out_relabeled[:, 126 + node_perm], out[:, 126:180], atol=atol, rtol=0
    )
    torch.testing.assert_close(
        out_relabeled[:, 180:], out[:, 180:], atol=atol, rtol=0
    )
    torch.testing.assert_close(value_relabeled, value, atol=atol, rtol=0)


def test_adaln_step_zero_gradients_reach_convs_ffns_and_modulations(
    endpoints, tile_nodes
):
    """At step 0 (before any optimizer update), open `1 + gate` residuals must
    deliver nonzero gradients immediately to every conv, FFN, and AdaLN proj."""
    torch.manual_seed(0)
    actor = GraphActor(
        endpoints,
        num_layers=3,
        tile_nodes=tile_nodes,
        trade_offers=torch.from_numpy(Engine.trade_offers()),
        global_conditioning="adaln",
    )
    states = _real_states(4)
    actor(states).pow(2).mean().backward()

    for name, module in [
        ("convs", actor.encoder.convs),
        ("ffns", actor.encoder.ffns),
        ("adalns", actor.encoder.adalns),
        ("ffn_adalns", actor.encoder.ffn_adalns),
        ("out_proj", actor.encoder.out_proj),
    ]:
        for param_name, param in module.named_parameters():
            assert param.grad is not None, f"{name}.{param_name} missing grad"
            assert param.grad.abs().sum() > 0, f"{name}.{param_name} zero grad at step 0"


def test_adaln_gradients_reach_all_encoder_params_in_ppo():
    """Step 1 opens the zero-initialized residual gates; subsequent mini-batch
    updates must move every parameter in both actor and critic encoders."""
    torch.manual_seed(0)
    ppo = PPO(
        batch_size=4,
        network="graph",
        global_conditioning="adaln",
        actor_passes=2,
        critic_passes=2,
    )
    assert isinstance(ppo.actor.encoder, AdaLNGraphEncoder)
    assert isinstance(ppo.critic.encoder, AdaLNGraphEncoder)

    before_actor = {
        name: param.detach().clone()
        for name, param in ppo.actor.encoder.named_parameters()
    }
    before_critic = {
        name: param.detach().clone()
        for name, param in ppo.critic.encoder.named_parameters()
    }

    ppo.observe(30)
    metrics = ppo.train(mini_batch_size=16)
    assert all(torch.isfinite(torch.tensor(v)) for v in metrics.values())

    for label, encoder, before in [
        ("actor", ppo.actor.encoder, before_actor),
        ("critic", ppo.critic.encoder, before_critic),
    ]:
        for name, param in encoder.named_parameters():
            assert torch.isfinite(param).all(), f"{label}.{name} non-finite"
            assert not torch.equal(
                param.detach(), before[name]
            ), f"{label}.encoder.{name} did not update"


def test_adaln_checkpoint_and_cli_round_trip(tmp_path, monkeypatch):
    from train import __main__ as cli

    ppo = PPO(batch_size=2, network="graph", global_conditioning="adaln")
    actor_path = tmp_path / "actor_iter_5.pt"
    ppo.save_actor(actor_path)
    loaded = load_actor(actor_path, device="cpu")
    assert type(loaded) is DirectOfferActor
    assert isinstance(loaded.actor.encoder, AdaLNGraphEncoder)

    states = _real_states(2).to(next(ppo.actor.parameters()).device)
    ppo.actor.eval()
    loaded.to(states.device)
    with torch.no_grad():
        torch.testing.assert_close(
            loaded.actor(states), ppo.actor(states), atol=1e-5, rtol=0
        )

    training_path = tmp_path / TRAINING_STATE
    ppo.save_training_state(training_path, iteration=5)
    resume = find_resume_checkpoint(tmp_path)
    assert resume.global_conditioning == "adaln"

    resumed = PPO(batch_size=2, network="graph", global_conditioning="adaln")
    assert resumed.load_checkpoint(training_path) == (5, True)
    torch.testing.assert_close(resumed.actor.state_dict(), ppo.actor.state_dict())

    with pytest.raises(ValueError, match="global_conditioning=adaln"):
        PPO(batch_size=2, network="graph", global_conditioning="concat").load_checkpoint(
            training_path
        )
    with pytest.raises(ValueError, match="global_conditioning=adaln"):
        PPO(batch_size=2, network="graph", global_conditioning="concat").init_from(
            training_path
        )

    # CLI run + resume round-trip.
    cli_dir = tmp_path / "cli_run"
    cli_dir.mkdir()
    monkeypatch.chdir(cli_dir)
    monkeypatch.setattr(cli, "NUM_STEPS", 6)
    monkeypatch.setattr(cli, "MINI_BATCH_SIZE", 8)
    monkeypatch.setattr(cli, "BASELINE_CHECKPOINT", None)
    common = [
        "--iterations",
        "1",
        "--batch-size",
        "2",
        "--actor-passes",
        "1",
        "--no-compile",
    ]
    monkeypatch.setattr(
        sys, "argv", ["train", *common, "--global-conditioning", "adaln"]
    )
    cli.main()

    run_dir = cli.CHECKPOINT_ROOT / cli.RUN_TIMESTAMP
    config = json.loads((run_dir / cli.RUN_CONFIG).read_text())
    assert config["global_conditioning"] == "adaln"

    monkeypatch.setattr(sys, "argv", ["train", *common, "--resume", str(run_dir)])
    cli.main()
    config = json.loads((run_dir / cli.RUN_CONFIG).read_text())
    assert config["iterations"] == 2
    assert config["global_conditioning"] == "adaln"
