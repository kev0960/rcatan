import torch

from train.critic.hl_gauss import (
    HL_GAUSS_NUM_BINS,
    HL_GAUSS_SIGMA_RATIO,
    HL_GAUSS_V_MAX,
    HL_GAUSS_V_MIN,
    hl_gauss_loss,
    hl_gauss_targets,
)


def test_hl_gauss_targets_and_loss_properties():
    edges = torch.linspace(HL_GAUSS_V_MIN, HL_GAUSS_V_MAX, HL_GAUSS_NUM_BINS + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    sigma = HL_GAUSS_SIGMA_RATIO * float((HL_GAUSS_V_MAX - HL_GAUSS_V_MIN) / HL_GAUSS_NUM_BINS)

    # Interior values recover expected value closely; extreme values clamp cleanly.
    y = torch.tensor([-1.0, -0.35, 0.0, 0.65, 1.5, -10.0, 10.0])
    probs = hl_gauss_targets(y, edges, sigma)
    assert probs.shape == (7, HL_GAUSS_NUM_BINS)
    assert torch.isfinite(probs).all()
    torch.testing.assert_close(probs.sum(dim=-1), torch.ones(7), atol=1e-5, rtol=0)
    expected = (probs[:5] * centers).sum(dim=-1)
    torch.testing.assert_close(expected, y[:5], atol=0.02, rtol=0)

    logits = torch.randn(7, HL_GAUSS_NUM_BINS, requires_grad=True)
    loss = hl_gauss_loss(logits, y, edges, sigma)
    assert loss.ndim == 0 and torch.isfinite(loss) and loss.item() > 0
    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    assert logits.grad.abs().sum().item() > 0
