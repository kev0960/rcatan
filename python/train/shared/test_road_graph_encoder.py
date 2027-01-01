import torch

from train.shared.road_graph_encoder import GraphEncoder
from train.shared.state_action_layout import NODE_FEATURES, NUM_NODES
from train.shared.testing import real_states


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
    states = real_states(1).requires_grad_()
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
