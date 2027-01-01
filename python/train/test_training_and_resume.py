"""PPO updates, checkpoints and CLI resume, across actor/critic pairings."""

import csv
import json
import sys

import numpy as np
import pytest
import torch

from train.critic.road_graph_critic import GraphCritic
from train.ppo import (
    PPO,
    TRAINING_STATE,
    WINNER_LOSS_COEF,
    DirectOfferActor,
    ResumeCheckpoint,
    find_resume_checkpoint,
    load_actor,
)
from train.shared.state_action_layout import PRE_TRADE_ALLOWANCE_STATE_LEN, STATE_LEN
from train.shared.testing import real_states
from train.trade_metrics import ROLLOUT_METRICS


@pytest.mark.parametrize(
    "network, head",
    [("graph", "entity-trade-shared"), ("graph", "entity-trade"), ("ff", "entity")],
)
def test_ppo_smoke_and_checkpoint_round_trip(network, head, tmp_path):
    ppo = PPO(batch_size=4, network=network, actor_head=head)
    ppo.observe(30)
    metrics = ppo.train(mini_batch_size=32)
    assert all(torch.isfinite(torch.tensor(v)) for v in metrics.values())

    path = tmp_path / "actor_iter_10.pt"
    ppo.save_actor(path)
    if network == "graph":
        # Checkpoints from 2026-11-03 to 2026-11-05 record global_fusion=False.
        saved = torch.load(path, weights_only=True)
        saved["global_fusion"] = False
        torch.save(saved, path)
    width = 128 if network == "graph" else None
    saved_arch = ResumeCheckpoint(
        path, network, 3, head, STATE_LEN, width, True, True, critic_network=network
    )
    assert find_resume_checkpoint(tmp_path) == saved_arch
    # Trained with direct offers, so it loads ready for the two-step route.
    loaded = load_actor(path, device="cpu")
    assert type(loaded) is DirectOfferActor
    # The wrapper only rewrites ProposeTrade states; compare the actor itself.
    loaded = loaded.actor
    assert type(loaded) is type(ppo.actor)

    states = real_states(2).to(next(ppo.actor.parameters()).device)
    ppo.actor.eval()
    # Same device for both: with TF32 matmuls (see ppo.py), the GPU and the
    # CPU round differently.
    loaded.to(states.device)
    with torch.no_grad():
        torch.testing.assert_close(
            loaded(states), ppo.actor(states), atol=1e-5, rtol=0
        )

    training_path = tmp_path / TRAINING_STATE
    ppo.save_training_state(training_path, iteration=10)
    assert find_resume_checkpoint(tmp_path) == saved_arch._replace(path=training_path)
    resumed = PPO(batch_size=4, network=network, actor_head=head)
    assert resumed.load_checkpoint(training_path) == (10, True)
    torch.testing.assert_close(resumed.actor.state_dict(), ppo.actor.state_dict())
    torch.testing.assert_close(resumed.critic.state_dict(), ppo.critic.state_dict())
    torch.testing.assert_close(
        resumed.actor_optimizer.state_dict(), ppo.actor_optimizer.state_dict()
    )
    torch.testing.assert_close(
        resumed.critic_optimizer.state_dict(), ppo.critic_optimizer.state_dict()
    )


def test_graph_sizes_round_trip(tmp_path, monkeypatch):
    from train import __main__ as cli

    def settings(*flags, resume=None):
        monkeypatch.setattr(sys, "argv", ["train", *flags])
        args = cli.parse_args()
        cli.resolve_network_settings(args, resume)
        return args

    defaults = settings()
    assert (defaults.global_features, defaults.critic_hidden_size) == (199, 128)
    # Training always uses the full state: a shorter one would hide the
    # trade offer the actor has to answer.
    with pytest.raises(SystemExit):
        settings("--global-features", "177")
    args = settings("--critic-hidden-size", "192")
    ppo = PPO(
        batch_size=2,
        state_len=cli.TRAINING_STATE_LENS[args.global_features],
        critic_hidden_size=args.critic_hidden_size,
    )
    actor_path = tmp_path / "actor_iter_3.pt"
    ppo.save_actor(actor_path)
    actor = load_actor(actor_path).actor
    assert actor.encoder.state_len == STATE_LEN
    torch.testing.assert_close(actor.state_dict(), ppo.actor.state_dict())

    ppo.save_training_state(tmp_path / TRAINING_STATE, iteration=3)
    resume = find_resume_checkpoint(tmp_path)
    with pytest.raises(SystemExit, match="cannot resume"):
        settings(resume=resume._replace(state_len=PRE_TRADE_ALLOWANCE_STATE_LEN))
    restored = settings(resume=resume)
    assert (restored.global_features, restored.critic_hidden_size) == (199, 192)
    resumed = PPO(
        batch_size=2,
        state_len=resume.state_len,
        critic_hidden_size=resume.critic_hidden_size,
    )
    assert resumed.load_checkpoint(resume.path) == (3, True)
    torch.testing.assert_close(resumed.critic.state_dict(), ppo.critic.state_dict())
    with pytest.raises(SystemExit, match="--critic-hidden-size"):
        settings("--critic-hidden-size", "128", resume=resume)
    with pytest.raises(
        SystemExit, match="only applies to graph, multi_graph, or player_hl critics"
    ):
        settings("--network", "ff", "--critic-hidden-size", "192")


@pytest.mark.parametrize("flags", [[], ["--network", "ff"]])
def test_cli_resume_continues_the_run(flags, tmp_path, monkeypatch):
    from train import __main__ as cli

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "NUM_STEPS", 6)
    monkeypatch.setattr(cli, "MINI_BATCH_SIZE", 8)
    monkeypatch.setattr(cli, "BASELINE_CHECKPOINT", None)
    common = ["--iterations", "1", "--batch-size", "2", "--actor-passes", "1", "--yes", "--no-compile"]
    monkeypatch.setattr(sys, "argv", ["train", *common, *flags])
    cli.main()

    run_dir = cli.CHECKPOINT_ROOT / cli.RUN_TIMESTAMP
    with (cli.LOG_DIR / f"train-{run_dir.name}.csv").open() as f:
        row = next(csv.DictReader(f))
        assert all(float(row[key]) >= 0 for key in ROLLOUT_METRICS)
    config_path = run_dir / cli.RUN_CONFIG
    config = json.loads(config_path.read_text())
    assert "global_fusion" not in config
    assert "global_conditioning" not in config
    # Simulate resuming a run that predates turn-based discounting.
    assert config.pop("discount_unit") == "turn"
    config_path.write_text(json.dumps(config))
    monkeypatch.setattr(sys, "argv", ["train", *common, "--resume", str(run_dir)])
    cli.main()
    config = json.loads(config_path.read_text())
    assert config["iterations"] == 2
    assert config["discount_unit"] == "turn"
    assert config["resumes"][-1]["changed"]["discount_unit"] == ["decision", "turn"]
    assert config["network"] == (flags[1] if flags else "graph")
    saved = torch.load(run_dir / TRAINING_STATE, weights_only=True)
    assert saved["iteration"] == 2


def test_linear_decay_can_end_before_training(monkeypatch):
    from train import __main__ as cli

    monkeypatch.setattr(sys, "argv", [
        "train", "--iterations", "1500", "--lr-decay", "linear", "--lr-decay-to", "1000",
    ])
    args = cli.parse_args()
    cli.resolve_lr_settings(args, None, 0)
    schedule = cli.lr_schedule(args, None, 0, 1e-4)
    assert cli.scheduled_actor_lr(schedule, 0, 3e-5) == 1e-4
    assert cli.scheduled_actor_lr(schedule, 998, 3e-5) > 3e-5
    for i in (999, 1000, 1499):
        assert cli.scheduled_actor_lr(schedule, i, 3e-5) == pytest.approx(3e-5)


def test_cli_resume_keeps_the_runs_training_settings(tmp_path, monkeypatch):
    """A resume without the flags trains as the run did, not with the
    defaults; a flag given on the resume still wins."""
    from train import __main__ as cli

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "NUM_STEPS", 6)
    monkeypatch.setattr(cli, "BASELINE_CHECKPOINT", None)
    settings = {
        "global_features": 199,
        "critic_hidden_size": 192,
        "batch_size": 3,
        "mini_batch_size": 8,
        "micro_batch_size": 4,
        "max_grad_norm": 1.5,
        "trade_proposal_entropy_coef": 0.002,
        "lr_decay": "linear",
        "lr_decay_to": 1000,
        "actor_passes": 2,
        "critic_passes": 1,
        "gae_lambda": 0.9,
    }
    flags = [f"--{k.replace('_', '-')}={v}" for k, v in settings.items()]
    monkeypatch.setattr(
        sys, "argv", ["train", "--iterations", "1", "--yes", "--no-compile", *flags]
    )
    cli.main()
    run_dir = cli.CHECKPOINT_ROOT / cli.RUN_TIMESTAMP
    config_path = run_dir / cli.RUN_CONFIG

    resume = ["train", "--iterations", "1", "--yes", "--no-compile", "--resume", str(run_dir)]
    monkeypatch.setattr(sys, "argv", resume)
    cli.main()
    config = json.loads(config_path.read_text())
    assert {k: config[k] for k in settings} == settings
    assert config["resumes"][-1]["changed"] == {}

    monkeypatch.setattr(sys, "argv", [*resume, "--actor-passes", "1"])
    cli.main()
    config = json.loads(config_path.read_text())
    assert config["actor_passes"] == 1
    assert config["critic_passes"] == 1
    assert config["batch_size"] == 3
    assert config["resumes"][-1]["changed"] == {"actor_passes": [2, 1]}


def test_gradient_accumulation_matches_one_big_minibatch():
    """micro_batch_size only changes memory use: 4 micro-batches of 8 must give
    the gradient of one 32 minibatch. The optimizer step is replaced with a
    recorder, so the weights stay put and both runs see the same actor."""
    # No clipping, so the recorded gradients are the raw ones.
    ppo = PPO(batch_size=4, network="graph", max_grad_norm=None)
    if next(ppo.actor.parameters()).is_cuda:
        # Even FP32 CUDA matmuls can round a near-zero graph convolution
        # to opposite sides of a ReLU for batches of 8 and 32. Compare the
        # accumulation itself with a double-precision actor in this test.
        ppo.actor.double()
        ppo._actor = lambda states: ppo.actor(states.double()).float()
        ppo._rollout_actor = ppo._actor
    ppo.observe(30)
    buffers = {k: list(v) for k, v in vars(ppo).items() if k.startswith("buf_")}

    def gradients(**kwargs):
        recorded = []
        ppo.actor_optimizer.step = lambda: recorded.append(
            [p.grad.clone() for p in ppo.actor.parameters()]
        )
        ppo.critic_optimizer.step = lambda: None
        for k, v in buffers.items():
            getattr(ppo, k)[:] = v
        torch.manual_seed(0)  # same minibatch order
        metrics = ppo.train(mini_batch_size=32, **kwargs)
        return recorded, metrics

    # Full float32 matmuls: TF32 rounding differs with the batch shape.
    precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        whole, whole_metrics = gradients()
        split, split_metrics = gradients(micro_batch_size=8)
    finally:
        torch.set_float32_matmul_precision(precision)
    assert len(whole) == len(split) > 1
    for a, b in zip(whole, split):
        for ga, gb in zip(a, b):
            torch.testing.assert_close(gb, ga, atol=1e-5, rtol=1e-3)
    for key in ("actor_loss", "critic_loss", "entropy", "approx_kl"):
        assert split_metrics[key] == pytest.approx(whole_metrics[key], abs=1e-5)


def test_gradient_clipping_caps_every_step():
    """With a tiny max_grad_norm every step is clipped: the gradient the
    optimizer sees has exactly that norm, while the logged norm is the one
    from before clipping."""
    ppo = PPO(batch_size=4, network="graph", max_grad_norm=1e-3)
    ppo.observe(30)
    seen = []
    step = ppo.actor_optimizer.step

    def recording_step():
        grads = [p.grad for p in ppo.actor.parameters() if p.grad is not None]
        seen.append(torch.nn.utils.get_total_norm(grads).item())
        step()

    ppo.actor_optimizer.step = recording_step
    metrics = ppo.train(mini_batch_size=32)
    assert seen and all(n == pytest.approx(1e-3, rel=1e-3) for n in seen)
    assert metrics["actor_grad_clipped"] == 1.0
    assert metrics["actor_grad_norm"] > 1e-3
    assert metrics["actor_grad_norm_max"] >= metrics["actor_grad_norm"]
    assert metrics["critic_grad_norm"] > 0


def test_no_clipping_still_logs_the_norm():
    ppo = PPO(batch_size=4, network="graph", max_grad_norm=None)
    ppo.observe(30)
    metrics = ppo.train(mini_batch_size=32)
    assert metrics["actor_grad_norm"] > 0
    assert metrics["actor_grad_clipped"] == 0.0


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
