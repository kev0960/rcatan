import numpy as np
import torch
from catan_engine import Engine

from train.actor.build import build_actor
from train.actor.entity_graph_encoder import (
    AdaLNZero,
    DenseRoadConv,
    build_tile_tables,
    split_multi_graph_state,
)
from train.shared.player_features import extract_player_features
from train.shared.state_action_layout import HAND, OPP_EXPECTED_PROD, STATE_LEN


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


def test_entity_split_aligns_players_and_resources():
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
