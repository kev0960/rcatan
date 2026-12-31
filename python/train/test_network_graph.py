import csv
import json
import sys

import pytest
import torch
from catan_engine import Engine

from train.network_graph import (
    BEFORE_ROLL_STATE_LEN,
    CARD_ESTIMATE_STATE_LEN,
    CITIES,
    GLOBAL_DIM,
    INITIATE_TRADE,
    LEGACY_NUM_ACTIONS,
    LEGACY_STATE_LEN,
    NUM_ACTIONS,
    PRE_TRADE_ALLOWANCE_STATE_LEN,
    PRE_TRADE_NUM_ACTIONS,
    PRE_TRADE_STATE_LEN,
    REJECT_TRADE,
    SELECT_NO_TRADE_PARTNER,
    ROLL_DICE,
    NODE_FEATURES,
    NUM_NODES,
    NUM_ROADS,
    NUM_TILES,
    ROADS,
    SETTLEMENTS,
    STATE_LEN,
    TRADE_OFFERS,
    GraphActor,
    GraphCritic,
    GraphEncoder,
)
from train.ppo import (
    ACTOR_INPUT_SIZE,
    PPO,
    ResumeCheckpoint,
    TRAINING_STATE,
    DirectOfferActor,
    NoTradeActor,
    RollFirstActor,
    build_actor,
    find_resume_checkpoint,
    load_actor,
)
from train.trade_metrics import ROLLOUT_METRICS


@pytest.fixture
def endpoints() -> torch.Tensor:
    return torch.from_numpy(Engine.road_endpoints())


@pytest.fixture
def tile_nodes() -> torch.Tensor:
    return torch.from_numpy(Engine.tile_nodes())


def _real_states(batch_size: int, steps: int = 40) -> torch.Tensor:
    """States from a few random moves into real games, so features are
    realistic (buildings, roads, income)."""
    engine = Engine(batch_size=batch_size, seed=0)
    gen = torch.Generator().manual_seed(0)
    for _ in range(steps):
        masks = torch.from_numpy(engine.get_action_mask())
        actions = torch.multinomial(masks.float(), 1, generator=gen).squeeze(-1)
        engine.step(actions.tolist())
    states, _ = engine.state()
    return torch.from_numpy(states)


def test_state_len_matches_engine():
    assert STATE_LEN == ACTOR_INPUT_SIZE
    assert GLOBAL_DIM == 199
    assert _real_states(1, steps=0).shape == (1, STATE_LEN)


def test_card_estimates_add_up_to_the_public_hand_sizes():
    """The estimate of each opponent's hand ([2016, 2031), expected count /
    10) must add up to its public hand size ([725, 728), total / 20), in the
    same rotated order."""
    states = _real_states(16, steps=300)
    totals = states[:, 725:728] * 20
    estimates = states[:, LEGACY_STATE_LEN:CARD_ESTIMATE_STATE_LEN].view(-1, 3, 5) * 10
    # Both are clipped (20 cards in total, 10 of one resource); skip those.
    unclipped = (totals < 20).all(-1) & (estimates < 10).all(-1).all(-1)
    assert unclipped.sum() > 8
    assert totals.sum() > 0
    torch.testing.assert_close(
        estimates.sum(-1)[unclipped], totals[unclipped], atol=1e-3, rtol=0
    )


def test_legacy_actors_ignore_the_card_estimates(tmp_path, endpoints, tile_nodes):
    """Actors trained on the 2016-float state (230211, 115058, ...) still
    load, and run on the current state by reading only its first 2016 floats.
    They predate RollDice and trades between players too, so they come back
    wrapped in RollFirstActor and NoTradeActor."""
    torch.manual_seed(0)
    actor = GraphActor(
        endpoints,
        tile_nodes=tile_nodes,
        state_len=LEGACY_STATE_LEN,
        num_actions=LEGACY_NUM_ACTIONS,
    )
    path = tmp_path / "legacy.pt"
    torch.save(
        {
            "network": "graph",
            "num_layers": 3,
            "actor_head": "entity-robber",
            "state_len": LEGACY_STATE_LEN,
            "state_dict": actor.state_dict(),
        },
        path,
    )
    loaded = load_actor(path, device="cpu")
    assert isinstance(loaded, NoTradeActor)
    assert isinstance(loaded.actor, RollFirstActor)

    states = _real_states(4)
    noisy = states.clone()
    noisy[:, LEGACY_STATE_LEN:] = torch.rand(4, STATE_LEN - LEGACY_STATE_LEN)
    with torch.no_grad():
        out = loaded(states)
        torch.testing.assert_close(loaded(noisy), out)
        torch.testing.assert_close(
            actor.eval()(states[:, :LEGACY_STATE_LEN]), out[:, :LEGACY_NUM_ACTIONS]
        )


def test_before_roll_state_actors_ignore_the_new_features(
    tmp_path, endpoints, tile_nodes
):
    """Actors trained on the 2033-float state (215919, 222940, ...) still
    load, and read only its first 2033 floats. They predate trades between
    players, so they come back wrapped in NoTradeActor."""
    torch.manual_seed(0)
    actor = GraphActor(
        endpoints,
        tile_nodes=tile_nodes,
        state_len=BEFORE_ROLL_STATE_LEN,
        num_actions=PRE_TRADE_NUM_ACTIONS,
    )
    path = tmp_path / "before_roll.pt"
    torch.save(
        {
            "network": "graph",
            "num_layers": 3,
            "actor_head": "entity-robber",
            "state_len": BEFORE_ROLL_STATE_LEN,
            "num_actions": PRE_TRADE_NUM_ACTIONS,
            "state_dict": actor.state_dict(),
        },
        path,
    )
    loaded = load_actor(path, device="cpu")
    assert isinstance(loaded, NoTradeActor)
    assert isinstance(loaded.actor, GraphActor)

    states = _real_states(4)
    noisy = states.clone()
    noisy[:, BEFORE_ROLL_STATE_LEN:] = torch.rand(
        4, STATE_LEN - BEFORE_ROLL_STATE_LEN
    )
    with torch.no_grad():
        out = loaded(states)
        torch.testing.assert_close(loaded(noisy), out)
        torch.testing.assert_close(
            actor.eval()(states[:, :BEFORE_ROLL_STATE_LEN]),
            out[:, :PRE_TRADE_NUM_ACTIONS],
        )


def test_appended_board_features():
    """The appended features agree with the rest of the state:
    one robber tile, matching the per-node robber flag, and pieces left
    matching the ownership one-hots."""
    states = _real_states(16, steps=300)
    b = states.shape[0]

    robber = states[:, 2066:2085]
    assert torch.all(robber.sum(-1) == 1.0)
    corners = torch.from_numpy(Engine.tile_nodes())[robber.argmax(-1)]  # (B, 6)
    node_flag = states[:, NODE_FEATURES].view(b, NUM_NODES, 22)[..., 15]
    flagged_corner = torch.gather(node_flag, 1, corners)
    # A node is flagged only next to the robber; the desert produces nothing,
    # so a robber there flags no node at all.
    assert torch.all(node_flag.sum(-1) <= (flagged_corner == 1.0).sum(-1))

    pieces = states[:, 2054:2066].view(b, 4, 3)
    roads = states[:, ROADS].view(b, NUM_ROADS, 4).sum(1)
    settlements = states[:, SETTLEMENTS].view(b, NUM_NODES, 4).sum(1)
    cities = states[:, CITIES].view(b, NUM_NODES, 4).sum(1)
    torch.testing.assert_close(pieces[..., 0], (15 - roads) / 15)
    torch.testing.assert_close(pieces[..., 1], (5 - settlements) / 5)
    torch.testing.assert_close(pieces[..., 2], (4 - cities) / 4)
    assert (roads > 2).any()

    assert torch.all((states[:, 2048:2054] >= 0) & (states[:, 2048:2054] <= 1))

    # The exact income, bank and deck values are checked against a separate
    # Python encoder in bench/catanatron/test_encode.py.
    others = states[:, 2033:2048].view(b, 3, 5)
    assert others.sum() > 0
    assert torch.all(others >= 0)
    torch.testing.assert_close(others * 36, (others * 36).round())


def _states_before_the_roll(batch_size: int = 64) -> tuple[torch.Tensor, torch.Tensor]:
    """(states, masks) from random games, keeping only the BeforeRoll ones:
    the turn has started, a dev card is playable, and the dice aren't rolled."""
    engine = Engine(batch_size=batch_size, seed=1)
    gen = torch.Generator().manual_seed(1)
    found_states, found_masks = [], []
    for _ in range(3000):
        states, _ = engine.state()
        masks = torch.from_numpy(engine.get_action_mask())
        before = masks[:, ROLL_DICE]
        if before.any():
            found_states.append(torch.from_numpy(states)[before])
            found_masks.append(masks[before])
        actions = torch.multinomial(masks.float(), 1, generator=gen).squeeze(-1)
        engine.step(actions.tolist())
    return torch.cat(found_states), torch.cat(found_masks)


def test_before_roll_state_features():
    """RollDice is legal exactly in BeforeRoll, which the state flags at
    2031 (with the rest of the phase one-hot zero), and a turn that hasn't
    rolled yet is flagged at 2032."""
    states, masks = _states_before_the_roll()
    assert len(states) > 0
    assert torch.all(states[:, 2031] == 1.0)
    assert torch.all(states[:, 2032] == 1.0)
    assert torch.all(states[:, 1976:1982] == 0.0)
    # The rest of the mask is the playable dev cards, never a VP card.
    others = masks.clone()
    others[:, ROLL_DICE] = False
    assert others.any(-1).all()
    assert not others[:, 285 + 1].any()
    others[:, 285:290] = False
    assert not others.any()

    # Elsewhere RollDice is never legal and 2031 is never set.
    after = _real_states(32, steps=400)
    assert torch.all((after[:, 2031] == 1.0) <= (after[:, 2032] == 1.0))


def test_roll_first_actor_always_rolls_before_the_roll(endpoints, tile_nodes):
    """An actor from before RollDice plays exactly as when the engine rolled
    on its own: it rolls whenever it can, and never plays a dev card first."""
    torch.manual_seed(0)
    legacy = GraphActor(
        endpoints,
        tile_nodes=tile_nodes,
        state_len=CARD_ESTIMATE_STATE_LEN,
        num_actions=LEGACY_NUM_ACTIONS,
    ).eval()
    # Make the dev card logits large, to show RollDice still wins.
    with torch.no_grad():
        legacy.pooled_head[-1].bias[285 - 180 - NUM_TILES : 290 - 180 - NUM_TILES] = 100.0
    actor = NoTradeActor(RollFirstActor(legacy))
    states, masks = _states_before_the_roll()
    with torch.no_grad():
        logits = actor(states)
    assert logits.shape == (len(states), NUM_ACTIONS)
    logits[~masks] = -float("inf")
    assert torch.all(logits.argmax(-1) == ROLL_DICE)


def _states_in_trades(batch_size: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
    """(states, masks) from random games where a trade can be started or an
    offer has to be answered."""
    engine = Engine(batch_size=batch_size, seed=2)
    gen = torch.Generator().manual_seed(2)
    found_states, found_masks = [], []
    for _ in range(400):
        states, _ = engine.state()
        masks = torch.from_numpy(engine.get_action_mask())
        keep = masks[:, INITIATE_TRADE] | masks[:, REJECT_TRADE]
        if keep.any():
            found_states.append(torch.from_numpy(states)[keep])
            found_masks.append(masks[keep])
        actions = torch.multinomial(masks.float(), 1, generator=gen).squeeze(-1)
        engine.step(actions.tolist())
    return torch.cat(found_states), torch.cat(found_masks)


def test_pre_trade_actors_never_trade(tmp_path, endpoints, tile_nodes):
    """Actors trained on the 2085-float state with 301 actions still load,
    read only the first 2085 floats, never start a trade and reject every
    offer."""
    torch.manual_seed(0)
    actor = GraphActor(
        endpoints,
        tile_nodes=tile_nodes,
        state_len=PRE_TRADE_STATE_LEN,
        num_actions=PRE_TRADE_NUM_ACTIONS,
    )
    path = tmp_path / "pre_trade.pt"
    torch.save(
        {
            "network": "graph",
            "num_layers": 3,
            "actor_head": "entity-robber",
            "state_len": PRE_TRADE_STATE_LEN,
            "num_actions": PRE_TRADE_NUM_ACTIONS,
            "state_dict": actor.state_dict(),
        },
        path,
    )
    loaded = load_actor(path, device="cpu")
    assert isinstance(loaded, NoTradeActor)

    states, masks = _states_in_trades()
    answering = masks[:, REJECT_TRADE]
    assert answering.any() and (~answering).any()
    noisy = states.clone()
    noisy[:, PRE_TRADE_STATE_LEN:] = torch.rand(
        len(states), STATE_LEN - PRE_TRADE_STATE_LEN
    )
    with torch.no_grad():
        logits = loaded(states)
        torch.testing.assert_close(loaded(noisy), logits)
        torch.testing.assert_close(
            actor.eval()(states[:, :PRE_TRADE_STATE_LEN]),
            logits[:, :PRE_TRADE_NUM_ACTIONS],
        )
    assert logits.shape == (len(states), NUM_ACTIONS)
    logits[~masks] = -float("inf")
    picked = logits.argmax(-1)
    assert torch.all(picked[answering] == REJECT_TRADE)
    assert torch.all(picked[~answering] < INITIATE_TRADE)
    # Sampling, as in training against it, never trades either.
    probs = torch.softmax(logits, -1)
    assert torch.all(probs[~answering, INITIATE_TRADE] == 0)
    assert torch.all(probs[answering, REJECT_TRADE] == 1)


def test_no_trade_actor_picks_no_partner():
    logits = NoTradeActor(lambda s: torch.zeros(len(s), PRE_TRADE_NUM_ACTIONS))(
        torch.zeros(1, STATE_LEN)
    )
    partners = logits[0, SELECT_NO_TRADE_PARTNER:]
    assert partners.argmax() == 0


def test_current_actors_load_unwrapped(tmp_path, endpoints, tile_nodes):
    actor = GraphActor(endpoints, tile_nodes=tile_nodes)
    path = tmp_path / "current.pt"
    torch.save(
        {
            "network": "graph",
            "num_layers": 3,
            "actor_head": "entity-robber",
            "state_len": STATE_LEN,
            "num_actions": NUM_ACTIONS,
            "state_dict": actor.state_dict(),
        },
        path,
    )
    loaded = load_actor(path, device="cpu")
    assert isinstance(loaded, GraphActor)
    assert loaded(_real_states(2)).shape == (2, NUM_ACTIONS)


def test_output_shapes(endpoints):
    states = _real_states(5)
    assert GraphActor(endpoints)(states).shape == (5, NUM_ACTIONS)
    assert GraphCritic(endpoints)(states).shape == (5, 1)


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

        logits = actor(_real_states(2))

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
    states = _real_states(3)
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


def test_tile_nodes_match_the_board(endpoints, tile_nodes):
    """Each tile is a hexagon: six distinct corners joined in a ring by six
    roads. Every node is a corner of one to three tiles."""
    assert tile_nodes.shape == (NUM_TILES, 6)
    roads = {frozenset(r) for r in endpoints.tolist()}
    for corners in tile_nodes.tolist():
        assert len(set(corners)) == 6
        assert sum(r <= set(corners) for r in roads) == 6
    counts = torch.bincount(tile_nodes.flatten(), minlength=NUM_NODES)
    assert counts.min() >= 1 and counts.max() <= 3


def test_robber_moves_only_read_their_own_tile(endpoints, tile_nodes):
    """A robber move's logit sees the board only through its tile's six
    corner embeddings (and the globals): perturbing every other node's
    embedding leaves it unchanged."""
    torch.manual_seed(0)
    actor = GraphActor(endpoints, tile_nodes=tile_nodes).eval()
    states = _real_states(1)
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


def _permute_state(state, node_perm, road_perm):
    """Relabel nodes and roads: old node n becomes node_perm[n], old road r
    becomes road_perm[r]."""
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


@pytest.mark.parametrize("robber_head", [False, True])
def test_relabeling_the_board_relabels_the_outputs(
    endpoints, tile_nodes, robber_head
):
    """The network has no notion of node or road ids, only of the graph. So
    relabeling nodes and roads (and swapping which end of a road is listed
    first) must relabel the outputs the same way and change nothing else."""
    gen = torch.Generator().manual_seed(1)
    node_perm = torch.randperm(NUM_NODES, generator=gen)
    road_perm = torch.randperm(NUM_ROADS, generator=gen)
    flip = torch.rand(NUM_ROADS, generator=gen) < 0.5

    relabeled = torch.empty_like(endpoints)
    relabeled[road_perm] = node_perm[endpoints]
    relabeled[road_perm[flip]] = relabeled[road_perm[flip]].flip(-1)

    # Tile ids stay; their corners are relabeled with the nodes.
    tiles = tile_nodes if robber_head else None
    tiles_relabeled = node_perm[tile_nodes] if robber_head else None
    actor = GraphActor(endpoints, tile_nodes=tiles).eval()
    actor_relabeled = GraphActor(relabeled, tile_nodes=tiles_relabeled).eval()
    actor_relabeled.load_state_dict(actor.state_dict())
    critic = GraphCritic(endpoints).eval()
    critic_relabeled = GraphCritic(relabeled).eval()
    critic_relabeled.load_state_dict(critic.state_dict())

    states = _real_states(3)
    states_relabeled = _permute_state(states, node_perm, road_perm)

    with torch.no_grad():
        out = actor(states)
        out_relabeled = actor_relabeled(states_relabeled)
        value = critic(states)
        value_relabeled = critic_relabeled(states_relabeled)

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


def test_batching_matches_one_board_at_a_time(endpoints):
    actor = GraphActor(endpoints).eval()
    states = _real_states(4)
    with torch.no_grad():
        batched = actor(states)
        single = torch.cat([actor(states[i : i + 1]) for i in range(4)])
    torch.testing.assert_close(batched, single, atol=1e-5, rtol=0)


def test_messages_travel_one_road_per_convolution(endpoints):
    """Each convolution only passes messages along roads: the second conv's
    input at node 0 can't depend on nodes more than one road away."""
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
    encoder = GraphEncoder(endpoints, num_layers=2)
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

    states = _real_states(2).to(next(ppo.actor.parameters()).device)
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
    with pytest.raises(SystemExit, match="only applies to --network graph"):
        settings("--network", "ff", "--critic-hidden-size", "192")


@pytest.mark.parametrize("width", [0, -4, 193])
def test_critic_width_must_split_into_heads(endpoints, width):
    with pytest.raises(ValueError, match="positive multiple of 4"):
        GraphCritic(endpoints, hidden_size=width)


def test_checkpoints_without_a_head_load_as_entity(tmp_path):
    """Graph checkpoints from before the actor_head setting (230211, 115058,
    ...) don't record one. They load as "entity", with the robber moves in
    the pooled head, and resume as "entity"."""
    ppo = PPO(batch_size=2, network="graph", actor_head="entity")
    assert ppo.actor.robber_head is None
    path = tmp_path / TRAINING_STATE
    ppo.save_training_state(path, iteration=3)
    saved = torch.load(path, weights_only=True)
    del saved["actor_head"]
    torch.save(saved, path)

    assert find_resume_checkpoint(tmp_path).actor_head == "entity"
    assert PPO(batch_size=2, network="graph", actor_head="entity").load_checkpoint(
        path
    ) == (3, True)
    with pytest.raises(ValueError, match="actor_head=entity"):
        PPO(batch_size=2, network="graph").load_checkpoint(path)

    actor_path = tmp_path / "actor.pt"
    ppo.save_actor(actor_path)
    saved = torch.load(actor_path, weights_only=True)
    del saved["actor_head"]
    torch.save(saved, actor_path)
    loaded = load_actor(actor_path, device="cpu").actor
    assert isinstance(loaded, GraphActor) and loaded.robber_head is None


def test_global_fusion_checkpoints_are_rejected(tmp_path):
    """Global fusion was removed; its checkpoints fail with a clear error
    instead of a state-dict mismatch."""
    ppo = PPO(batch_size=1, network="graph")
    actor_path = tmp_path / "actor_iter_10.pt"
    ppo.save_actor(actor_path)
    training_path = tmp_path / TRAINING_STATE
    ppo.save_training_state(training_path, iteration=10)
    for path in (actor_path, training_path):
        saved = torch.load(path, weights_only=True)
        saved["global_fusion"] = True
        torch.save(saved, path)

    with pytest.raises(ValueError, match="global fusion"):
        load_actor(actor_path, device="cpu")
    with pytest.raises(ValueError, match="global fusion"):
        find_resume_checkpoint(tmp_path)
    with pytest.raises(ValueError, match="global fusion"):
        PPO(batch_size=1, network="graph").load_checkpoint(training_path)


def test_adaln_checkpoints_are_rejected_and_concat_still_loads(tmp_path):
    """AdaLN global conditioning was removed; its checkpoints fail with a
    clear error, while checkpoints recording global_conditioning='concat'
    still load."""
    ppo = PPO(batch_size=1, network="graph")
    actor_path = tmp_path / "actor_iter_10.pt"
    ppo.save_actor(actor_path)
    training_path = tmp_path / TRAINING_STATE
    ppo.save_training_state(training_path, iteration=10)

    for path in (actor_path, training_path):
        saved = torch.load(path, weights_only=True)
        saved["global_conditioning"] = "concat"
        torch.save(saved, path)
    load_actor(actor_path, device="cpu")
    find_resume_checkpoint(tmp_path)
    PPO(batch_size=1, network="graph").load_checkpoint(training_path)

    for path in (actor_path, training_path):
        saved = torch.load(path, weights_only=True)
        saved["global_conditioning"] = "adaln"
        torch.save(saved, path)

    with pytest.raises(ValueError, match="AdaLN"):
        load_actor(actor_path, device="cpu")
    with pytest.raises(ValueError, match="AdaLN"):
        find_resume_checkpoint(tmp_path)
    with pytest.raises(ValueError, match="AdaLN"):
        PPO(batch_size=1, network="graph").load_checkpoint(training_path)
    with pytest.raises(ValueError, match="AdaLN"):
        PPO(batch_size=1, network="graph").init_from(training_path)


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


def test_load_actor_rejects_a_different_state_size(tmp_path):
    from train.network_ff import FeedForwardNN

    path = tmp_path / "old.pt"
    torch.save(FeedForwardNN(input_size=1002, output_size=300).state_dict(), path)
    with pytest.raises(ValueError, match="1002-float state"):
        load_actor(path, device="cpu")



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
