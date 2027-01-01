import pytest
import torch
from catan_engine import Engine

from train.actor.build import build_actor
from train.actor.road_graph_actor import GraphActor
from train.shared.state_action_layout import (
    INITIATE_TRADE,
    NUM_ACTIONS,
    NUM_NODES,
    STATE_LEN,
    TRADE_OFFERS,
)
from train.shared.testing import permute_state, real_states, relabel_board


def test_output_shape(endpoints):
    assert GraphActor(endpoints)(real_states(5)).shape == (5, NUM_ACTIONS)


@pytest.mark.parametrize("robber_head", [False, True])
@pytest.mark.parametrize("trade_head", [False, True])
def test_heads_land_at_their_action_indices(
    endpoints, tile_nodes, robber_head, trade_head
):
    actor = GraphActor(
        endpoints,
        tile_nodes=tile_nodes if robber_head else None,
        trade_offers=torch.from_numpy(Engine.trade_offers()) if trade_head else None,
    )
    heads = [(actor.road_head[-1], 3.0), (actor.pooled_head[-1], 4.0)]
    if robber_head:
        heads.append((actor.robber_head[-1], 5.0))
    if trade_head:
        heads.append((actor.trade_head.score, 6.0))
        heads.append((actor.trade_head.response, 7.0))
    with torch.no_grad():
        for head, bias in heads:
            head.weight.zero_()
            head.bias.fill_(bias)
        actor.node_head.weight.zero_()
        actor.node_head.bias.copy_(torch.tensor([1.0, 2.0]))

        logits = actor(real_states(2))

    assert torch.all(logits[:, 0:72] == 3.0)  # BuildRoad
    assert torch.all(logits[:, 72:126] == 1.0)  # BuildStructure(Settlement)
    assert torch.all(logits[:, 126:180] == 2.0)  # BuildStructure(City)
    assert torch.all(logits[:, 180:185] == 4.0)  # DiscardResource
    robber = 5.0 if robber_head else 4.0
    assert torch.all(logits[:, 185:204] == robber)  # MoveRobber(tile 0-18)
    assert logits.shape == (2, NUM_ACTIONS)
    assert torch.all(logits[:, 204:302] == 4.0)  # through InitiateTrade
    assert torch.all(logits[:, 302:622] == (6.0 if trade_head else 4.0))
    assert torch.all(logits[:, 622:624] == (7.0 if trade_head else 4.0))
    assert torch.all(logits[:, 624:] == 4.0)  # partner selection


def test_trade_head_follows_offer_contents_not_indices(endpoints):
    offers = torch.from_numpy(Engine.trade_offers())
    perm = torch.randperm(len(offers))
    actor = GraphActor(endpoints, trade_offers=offers)
    shuffled = GraphActor(endpoints, trade_offers=offers[perm])
    shuffled.load_state_dict(actor.state_dict())
    states = real_states(3)
    with torch.no_grad():
        before = actor(states)
        after = shuffled(states)
    assert before[:, TRADE_OFFERS].std(dim=1).min() > 0
    torch.testing.assert_close(after[:, TRADE_OFFERS], before[:, TRADE_OFFERS][:, perm])
    torch.testing.assert_close(after[:, :302], before[:, :302])
    torch.testing.assert_close(after[:, 622:], before[:, 622:])


@torch.no_grad()
def test_trade_head_shares_pooled_hidden_and_reverses_incoming_offers():
    actor = build_actor("graph")
    states = torch.zeros(2, STATE_LEN)
    states[:, 720:725] = torch.tensor([[0.2, 0.3, 0.1, 0, 0], [0.1, 1, 0, 0, 0]])
    states[0, 2085] = 1  # proposing
    states[1, 2086] = 1  # responding to two brick for one lumber
    states[1, 2088] = 2 / 3
    states[1, 2094] = 1 / 3
    general_inputs = []
    trade_inputs = []
    features = []
    actor.pooled_head[-1].register_forward_pre_hook(
        lambda _, args: general_inputs.append(args[0])
    )
    actor.trade_head.context.register_forward_pre_hook(
        lambda _, args: trade_inputs.append(args[0])
    )
    actor.trade_head.cards.register_forward_pre_hook(
        lambda _, args: features.append(args[0])
    )
    actor(states)
    assert len(general_inputs) == len(trade_inputs) == len(features) == 1
    torch.testing.assert_close(
        trade_inputs[0], torch.cat([general_inputs[0], states[:, 720:725]], dim=1)
    )
    # The first offer gives one brick for one lumber. Counts in the
    # projected hand are divided by ten and clipped like the input hand.
    gives, wants, after = features[0][:, 0].split(5, dim=1)
    torch.testing.assert_close(gives * 3, torch.tensor([[1.0, 0, 0, 0, 0]] * 2))
    torch.testing.assert_close(wants * 3, torch.tensor([[0.0, 1, 0, 0, 0]] * 2))
    torch.testing.assert_close(
        after, torch.tensor([[0.1, 0.4, 0.1, 0, 0], [0, 1, 0, 0, 0]])
    )
    # The responder spends one lumber and gains two brick. Its projected
    # hand uses the same scale and evaluator as a proposal.
    give, receive, after = features[0][1, -1].split(5)
    torch.testing.assert_close(give * 3, torch.tensor([0.0, 1, 0, 0, 0]))
    torch.testing.assert_close(receive * 3, torch.tensor([2.0, 0, 0, 0, 0]))
    torch.testing.assert_close(after, torch.tensor([0.3, 0.9, 0, 0, 0]))


@pytest.mark.parametrize("responding", [False, True])
def test_trade_head_learns_from_masked_exchanges(responding):
    torch.manual_seed(0)
    actor = build_actor("graph")
    assert actor.trade_head is not None and actor.robber_head is not None
    engine = Engine(batch_size=16, seed=0)
    for _ in range(100):
        masks = torch.from_numpy(engine.get_action_mask())
        # A forced rejection has no policy gradient. Wait for a real choice.
        keep = masks[:, 622] if responding else masks[:, TRADE_OFFERS].any(dim=1)
        if keep.any():
            break
        actions = masks.long().argmax(dim=1)
        actions[masks[:, INITIATE_TRADE]] = INITIATE_TRADE
        engine.step(actions.tolist())
    assert keep.any()
    states = torch.from_numpy(engine.state()[0])[keep]
    legal = masks[keep]
    logits = actor(states).masked_fill(~legal, -torch.inf)
    loss = torch.nn.functional.cross_entropy(logits, legal.long().argmax(dim=1))
    loss.backward()
    head = actor.trade_head
    active, inactive = (
        (head.response, head.score) if responding else (head.score, head.response)
    )
    for layer in (actor.pooled_head[0], head.context, head.cards, active):
        grad = layer.weight.grad
        assert torch.isfinite(grad).all() and grad.abs().sum() > 0
    assert inactive.weight.grad.count_nonzero() == 0
    assert actor.pooled_head[-1].weight.grad.count_nonzero() == 0


def test_robber_moves_only_read_their_own_tile(endpoints, tile_nodes):
    """A robber move's logit sees the board only through its tile's six
    corner embeddings (and the globals): perturbing every other node's
    embedding leaves it unchanged."""
    torch.manual_seed(0)
    actor = GraphActor(endpoints, tile_nodes=tile_nodes).eval()
    states = real_states(1)
    tile = 4
    corners = set(tile_nodes[tile].tolist())
    others = [n for n in range(NUM_NODES) if n not in corners]

    original_forward = actor.encoder.forward

    def perturbed(state):
        h, roads, globals_ = original_forward(state)
        h = h.clone()
        h[:, others] += torch.randn_like(h[:, others])
        return h, roads, globals_

    with torch.no_grad():
        before = actor(states)
        actor.encoder.forward = perturbed
        after = actor(states)
    torch.testing.assert_close(after[:, 185 + tile], before[:, 185 + tile])
    assert not torch.allclose(after[:, 185:204], before[:, 185:204])


@pytest.mark.parametrize("robber_head", [False, True])
def test_relabeling_the_board_relabels_the_outputs(
    endpoints, tile_nodes, robber_head
):
    """The network has no notion of node or road ids, only of the graph. So
    relabeling nodes and roads (and swapping which end of a road is listed
    first) must relabel the outputs the same way and change nothing else."""
    node_perm, road_perm, relabeled = relabel_board(endpoints)

    # Tile ids stay; their corners are relabeled with the nodes.
    tiles = tile_nodes if robber_head else None
    tiles_relabeled = node_perm[tile_nodes] if robber_head else None
    actor = GraphActor(endpoints, tile_nodes=tiles).eval()
    actor_relabeled = GraphActor(relabeled, tile_nodes=tiles_relabeled).eval()
    actor_relabeled.load_state_dict(actor.state_dict())

    states = real_states(3)
    states_relabeled = permute_state(states, node_perm, road_perm)

    with torch.no_grad():
        out = actor(states)
        out_relabeled = actor_relabeled(states_relabeled)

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


def test_batching_matches_one_board_at_a_time(endpoints):
    actor = GraphActor(endpoints).eval()
    states = real_states(4)
    with torch.no_grad():
        batched = actor(states)
        single = torch.cat([actor(states[i : i + 1]) for i in range(4)])
    torch.testing.assert_close(batched, single, atol=1e-5, rtol=0)
