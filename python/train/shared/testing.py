"""Game states, board relabelings and resume checks shared by the network tests."""

from copy import deepcopy

import torch
from catan_engine import Engine

from train.shared.state_action_layout import (
    CITIES,
    NODE_FEATURES,
    NUM_NODES,
    NUM_ROADS,
    ROADS,
    ROLL_DICE,
    SETTLEMENTS,
)


def real_states(batch_size: int, steps: int = 40) -> torch.Tensor:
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


def states_before_the_roll(batch_size: int = 64) -> tuple[torch.Tensor, torch.Tensor]:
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


def permute_state(state, node_perm, road_perm):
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


def relabel_board(endpoints: torch.Tensor):
    """Random new node and road labels, with some roads listed from the other
    end. Returns (node_perm, road_perm, relabeled endpoints)."""
    gen = torch.Generator().manual_seed(1)
    node_perm = torch.randperm(NUM_NODES, generator=gen)
    road_perm = torch.randperm(NUM_ROADS, generator=gen)
    flip = torch.rand(NUM_ROADS, generator=gen) < 0.5

    relabeled = torch.empty_like(endpoints)
    relabeled[road_perm] = node_perm[endpoints]
    relabeled[road_perm[flip]] = relabeled[road_perm[flip]].flip(-1)
    return node_perm, road_perm, relabeled


def assert_resume_restores_only_the_actor(donor, recipient, path, iteration):
    """`recipient` is a new PPO that never loaded anything, and `path` a
    training state of the trained `donor` whose critic doesn't fit it. Loading
    must copy the actor and its optimizer, learning rates included, and leave
    the critic and its optimizer untouched."""
    donor_actor = donor.actor.state_dict()
    donor_adam = donor.actor_optimizer.state_dict()
    critic_before = deepcopy(recipient.critic.state_dict())
    critic_adam_before = deepcopy(recipient.critic_optimizer.state_dict())
    # Otherwise a load that restores nothing, or too much, would pass too.
    assert donor_adam["state"] and not recipient.actor_optimizer.state_dict()["state"]
    assert any(
        not torch.equal(donor_actor[k], v)
        for k, v in recipient.actor.state_dict().items()
    )
    assert donor.critic_optimizer.state_dict() != critic_adam_before

    assert recipient.load_checkpoint(path) == (iteration, False)

    exact = {"rtol": 0, "atol": 0}
    torch.testing.assert_close(recipient.actor.state_dict(), donor_actor, **exact)
    torch.testing.assert_close(
        recipient.actor_optimizer.state_dict(), donor_adam, **exact
    )
    torch.testing.assert_close(recipient.critic.state_dict(), critic_before, **exact)
    assert recipient.critic_optimizer.state_dict() == critic_adam_before
