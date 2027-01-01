"""Loading saved actors: older state sizes, action spaces and heads."""

import pytest
import torch
from catan_engine import Engine

from train.actor.road_graph_actor import GraphActor
from train.ppo import (
    PPO,
    TRAINING_STATE,
    NoTradeActor,
    RollFirstActor,
    find_resume_checkpoint,
    load_actor,
)
from train.shared.flat_mlp import FeedForwardNN
from train.shared.state_action_layout import (
    BEFORE_ROLL_STATE_LEN,
    CARD_ESTIMATE_STATE_LEN,
    INITIATE_TRADE,
    LEGACY_NUM_ACTIONS,
    LEGACY_STATE_LEN,
    NUM_ACTIONS,
    NUM_TILES,
    PRE_TRADE_NUM_ACTIONS,
    PRE_TRADE_STATE_LEN,
    REJECT_TRADE,
    ROLL_DICE,
    SELECT_NO_TRADE_PARTNER,
    STATE_LEN,
)
from train.shared.testing import real_states, states_before_the_roll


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

    states = real_states(4)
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

    states = real_states(4)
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
    states, masks = states_before_the_roll()
    with torch.no_grad():
        logits = actor(states)
    assert logits.shape == (len(states), NUM_ACTIONS)
    logits[~masks] = -float("inf")
    assert torch.all(logits.argmax(-1) == ROLL_DICE)


def states_in_trades(batch_size: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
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

    states, masks = states_in_trades()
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
    assert loaded(real_states(2)).shape == (2, NUM_ACTIONS)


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


def test_load_actor_rejects_a_different_state_size(tmp_path):
    path = tmp_path / "old.pt"
    torch.save(FeedForwardNN(input_size=1002, output_size=300).state_dict(), path)
    with pytest.raises(ValueError, match="1002-float state"):
        load_actor(path, device="cpu")
