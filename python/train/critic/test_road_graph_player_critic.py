import numpy as np
import pytest
import torch

from train.critic.build import build_critic
from train.critic.road_graph_player_critic import MultiGraphCritic
from train.ppo import (
    IGNORE_WINNER,
    MULTI_GRAPH_CRITIC_WEIGHT_DECAY,
    PPO,
    WINNER_LABEL_SMOOTHING,
    _CriticWithWinner,
)
from train.shared.player_features import extract_player_features
from train.shared.state_action_layout import (
    CITIES,
    NUM_NODES,
    PRIVILEGED_LEN,
    SETTLEMENTS,
    STATE_LEN,
)
from train.shared.testing import assert_resume_restores_only_the_actor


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

    def new_run() -> PPO:
        return PPO(
            batch_size=2,
            network="multi_graph",
            hidden_size=32,
            critic_hidden_size=32,
            actor_layers=1,
        )

    assert new_run().load_checkpoint(path) == (12, True)

    # Resuming from a v1 MultiGraphCritic checkpoint (has critic_player_hidden_size
    # but lacks critic_version=2) keeps the actor and starts the v2 critic fresh.
    saved = torch.load(path, map_location="cpu", weights_only=True)
    saved_v1 = dict(saved)
    del saved_v1["critic_version"]
    saved_v1["critic"] = {"player_encoder.0.weight": torch.zeros(32, 101)}
    v1_path = tmp_path / "v1_train.pt"
    torch.save(saved_v1, v1_path)
    assert_resume_restores_only_the_actor(ppo, new_run(), v1_path, iteration=12)

    # Even the older AdaLN-normalized MultiGraphBackbone critic starts fresh.
    del saved["critic_player_hidden_size"]
    del saved["critic_version"]
    saved["critic_adaln_norm"] = True
    saved["critic"] = {"backbone.node_in.weight": torch.zeros(32, 30)}
    legacy = tmp_path / "legacy_train.pt"
    torch.save(saved, legacy)
    assert_resume_restores_only_the_actor(ppo, new_run(), legacy, iteration=12)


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
