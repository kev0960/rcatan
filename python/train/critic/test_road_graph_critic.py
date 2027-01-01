import pytest
import torch

from train.critic.road_graph_critic import GraphCritic
from train.shared.testing import permute_state, real_states, relabel_board


def test_output_shape(endpoints):
    assert GraphCritic(endpoints)(real_states(5)).shape == (5, 1)


def test_relabeling_the_board_keeps_the_value(endpoints):
    """The network has no notion of node or road ids, only of the graph, so
    relabeling them must not change the value."""
    node_perm, road_perm, relabeled = relabel_board(endpoints)
    critic = GraphCritic(endpoints).eval()
    critic_relabeled = GraphCritic(relabeled).eval()
    critic_relabeled.load_state_dict(critic.state_dict())

    states = real_states(3)
    with torch.no_grad():
        value = critic(states)
        value_relabeled = critic_relabeled(permute_state(states, node_perm, road_perm))
    torch.testing.assert_close(value_relabeled, value, atol=1e-4, rtol=0)


@pytest.mark.parametrize("width", [0, -4, 193])
def test_critic_width_must_split_into_heads(endpoints, width):
    with pytest.raises(ValueError, match="positive multiple of 4"):
        GraphCritic(endpoints, hidden_size=width)
