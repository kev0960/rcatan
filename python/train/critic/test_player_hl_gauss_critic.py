"""Unit tests for `PlayerHLGaussCritic`, HL-Gauss math, and PPO integration."""

from pathlib import Path

import numpy as np
import pytest
import torch
from catan_engine import Engine

from train.__main__ import (
    parse_args,
    resolve_network_settings,
    resolve_training_settings,
)
from train.critic.hl_gauss import (
    HL_GAUSS_NUM_BINS,
    HL_GAUSS_V_MAX,
    HL_GAUSS_V_MIN,
    hl_gauss_loss,
)
from train.critic.player_hl_gauss_critic import (
    CRITIC_GLOBAL_DIM,
    PLAYER_BOARD_SUMMARY_DIM,
    PLAYER_CRITIC_HIDDEN_SIZE,
    PLAYER_CRITIC_WEIGHT_DECAY,
    PlayerHLGaussCritic,
    build_board_topology,
    extract_player_board_summary,
)
from train.ppo import DEVICE, PPO, read_resume_checkpoint
from train.shared.testing import assert_resume_restores_only_the_actor
from train.shared.state_action_layout import (
    MY_GENERIC_PORT,
    MY_RESOURCE_PORTS,
    STATE_LEN,
)


def _sample_engine_states(batch_size: int = 8, steps: int = 40, seed: int = 31) -> torch.Tensor:
    engine = Engine(batch_size=batch_size, seed=seed)
    rng = np.random.default_rng(seed)
    for _ in range(steps):
        masks = engine.get_action_mask()
        actions = [int(rng.choice(np.flatnonzero(masks[i]))) for i in range(batch_size)]
        engine.step(actions)
    states, _, privileged = engine.state_with_privileged()
    return torch.from_numpy(
        np.concatenate([states[:, :STATE_LEN], privileged], axis=-1)
    ).float()


def test_player_board_summary_shapes_and_exact_port_parity():
    full = _sample_engine_states(batch_size=8, steps=45, seed=19)
    node_adj, road_inc = build_board_topology(torch.from_numpy(Engine.road_endpoints()))
    board_p, globals_ = extract_player_board_summary(full, node_adj, road_inc)

    assert board_p.shape == (8, 4, PLAYER_BOARD_SUMMARY_DIM)
    assert globals_.shape == (8, CRITIC_GLOBAL_DIM)
    assert torch.isfinite(board_p).all() and torch.isfinite(globals_).all()

    expected_ports = torch.cat(
        [full[:, MY_RESOURCE_PORTS], full[:, MY_GENERIC_PORT]], dim=-1
    )
    torch.testing.assert_close(board_p[:, 0, :6], expected_ports, atol=1e-6, rtol=0)


@pytest.mark.parametrize("privileged", [True, False])
def test_player_hl_gauss_critic_forward_backward_no_dead_params(privileged: bool):
    full = _sample_engine_states(batch_size=8, steps=40, seed=7)
    x = full if privileged else full[:, :STATE_LEN]
    critic = PlayerHLGaussCritic(
        torch.from_numpy(Engine.road_endpoints()),
        hidden_size=PLAYER_CRITIC_HIDDEN_SIZE,
        privileged=privileged,
    )
    if privileged:
        assert sum(p.numel() for p in critic.parameters()) == 69_651

    logits = critic.logits(x)
    values = critic(x)
    assert logits.shape == (8, HL_GAUSS_NUM_BINS)
    assert values.shape == (8, 1)
    assert torch.isfinite(logits).all() and torch.isfinite(values).all()
    assert (values >= HL_GAUSS_V_MIN).all() and (values <= HL_GAUSS_V_MAX).all()

    returns = torch.linspace(-1.0, 1.2, 8)
    loss = hl_gauss_loss(logits, returns, critic.bin_edges, critic.sigma)
    loss.backward()
    for name, param in critic.named_parameters():
        assert param.grad is not None, f"missing grad on {name}"
        assert torch.isfinite(param.grad).all(), f"non-finite grad on {name}"
        assert param.grad.abs().sum().item() > 0, f"zero grad on {name}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_compiled_player_hl_critic_trains_on_cuda():
    ppo = PPO(
        batch_size=4,
        network="multi_graph",
        critic_network="player_hl",
        actor_layers=1,
        hidden_size=64,
        critic_hidden_size=64,
        actor_passes=1,
        critic_passes=1,
        critic_privileged=True,
        compile=True,
        seed=11,
    )
    assert isinstance(ppo.critic, PlayerHLGaussCritic)
    assert ppo.winner_loss_coef == 0.0
    assert ppo.critic_weight_decay == PLAYER_CRITIC_WEIGHT_DECAY
    assert ppo._critic_logits is not None

    before = {k: v.detach().clone() for k, v in ppo.critic.state_dict().items()}
    ppo.observe(steps=12)
    metrics = ppo.train(mini_batch_size=16, micro_batch_size=8)
    assert np.isfinite(metrics["critic_loss"]) and metrics["critic_loss"] > 0
    assert np.isfinite(metrics["explained_var"])
    assert np.isfinite(metrics["explained_var_mc"])
    assert np.isfinite(metrics["critic_grad_norm"]) and metrics["critic_grad_norm"] > 0

    changed = any(
        not torch.equal(before[k], v) for k, v in ppo.critic.state_dict().items()
    )
    assert changed


def test_player_hl_checkpoint_resume_and_critic_switch(tmp_path: Path):
    def make_ppo(critic_network: str = "player_hl") -> PPO:
        return PPO(
            batch_size=2,
            network="multi_graph",
            critic_network=critic_network,
            actor_layers=1,
            hidden_size=64,
            critic_hidden_size=64,
            actor_passes=1,
            critic_passes=1,
            critic_privileged=True,
            compile=False,
        )

    ckpt = tmp_path / "train_state.pt"
    ppo = make_ppo()
    ppo.observe(steps=4)
    ppo.train(mini_batch_size=8)
    ppo.save_training_state(ckpt, iteration=5)

    res, saved = read_resume_checkpoint(ckpt)
    assert res.critic_network == "player_hl"
    assert res.critic_hidden_size == 64
    assert saved["critic_hl_bins"] == HL_GAUSS_NUM_BINS
    assert saved["critic_hl_bounds"] == [HL_GAUSS_V_MIN, HL_GAUSS_V_MAX]

    # Same architecture restores both actor and critic.
    resumed = make_ppo()
    assert resumed.load_checkpoint(ckpt) == (5, True)
    torch.testing.assert_close(resumed.actor.state_dict(), ppo.actor.state_dict())
    torch.testing.assert_close(resumed.critic.state_dict(), ppo.critic.state_dict())

    # Incompatible bin count restores actor and starts critic fresh.
    bad_bins = tmp_path / "bad_bins.pt"
    saved_bad = dict(saved, critic_hl_bins=21)
    torch.save(saved_bad, bad_bins)
    assert_resume_restores_only_the_actor(ppo, make_ppo(), bad_bins, iteration=5)

    # Resuming a multi_graph critic checkpoint into player_hl keeps actor and resets critic.
    mg_ckpt = tmp_path / "mg_state.pt"
    ppo_mg = make_ppo("multi_graph")
    ppo_mg.observe(steps=4)
    ppo_mg.train(mini_batch_size=8)
    ppo_mg.save_training_state(mg_ckpt, iteration=10)
    assert_resume_restores_only_the_actor(ppo_mg, make_ppo(), mg_ckpt, iteration=10)


def test_player_hl_grad_accumulation_matches_single_batch():
    torch.manual_seed(123)
    full = _sample_engine_states(batch_size=16, steps=20, seed=5).to(DEVICE)
    returns = torch.linspace(-1.0, 1.5, 16, device=DEVICE)
    ep = torch.from_numpy(Engine.road_endpoints())

    c1 = PlayerHLGaussCritic(ep, hidden_size=64, privileged=True).to(DEVICE)
    c2 = PlayerHLGaussCritic(ep, hidden_size=64, privileged=True).to(DEVICE)
    c2.load_state_dict(c1.state_dict())

    loss1 = hl_gauss_loss(c1.logits(full), returns, c1.bin_edges, c1.sigma)
    loss1.backward()

    for start in (0, 8):
        part = hl_gauss_loss(
            c2.logits(full[start : start + 8]),
            returns[start : start + 8],
            c2.bin_edges,
            c2.sigma,
        )
        (0.5 * part).backward()

    for (n, p1), (_, p2) in zip(c1.named_parameters(), c2.named_parameters()):
        assert p1.grad is not None and p2.grad is not None
        torch.testing.assert_close(p1.grad, p2.grad, atol=1e-5, rtol=1e-4, msg=n)


def test_multi_graph_config_resolves_player_hl(monkeypatch):
    cfg_path = Path(__file__).resolve().parents[2] / "configs" / "multi_graph.json"
    monkeypatch.setattr("sys.argv", ["train", "--config", str(cfg_path)])
    args = parse_args()
    resolve_network_settings(args, None)
    resolve_training_settings(args, None)
    assert args.network == "multi_graph"
    assert args.critic_network == "player_hl"
    assert args.critic_hidden_size == 64
    assert args.critic_privileged is True
    assert args.critic_passes == 1
    assert args.critic_weight_decay == 0.01
