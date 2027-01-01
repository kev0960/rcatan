"""HL-Gauss value targets and loss: returns as a distribution over bins.

Used by `player_hl_gauss_critic.py`. The other critics predict a scalar.
"""

import math

import torch
import torch.nn.functional as F

# Why [-1.3, +2.1]? With VP reward shaping (+0.1/VP up to ~8 VP) plus terminal
# win/loss (+1 / -1) and possible Longest Road loss (-0.2), discounted returns
# span roughly [-1.2, +1.8]. Leaving margin on both ends prevents boundary bias.
HL_GAUSS_NUM_BINS = 51
HL_GAUSS_V_MIN = -1.3
HL_GAUSS_V_MAX = 2.1
HL_GAUSS_SIGMA_RATIO = 0.75  # sigma = 0.75 * bin_width (Farebrother et al., ICML 2024)


def hl_gauss_targets(
    returns: torch.Tensor,
    bin_edges: torch.Tensor,
    sigma: float,
) -> torch.Tensor:
    """Project scalar returns onto HL-Gauss categorical bin probabilities.

    Math (Farebrother et al., ICML 2024, "Stop Regressing"):
        Given `K` bins defined by `K + 1` monotonically increasing `bin_edges`
        `[e_0, e_1, ..., e_K]`, clamp `y = returns.clamp(e_0, e_K)`.
        The probability mass in bin `k` is the Gaussian CDF integral:
            cdf(e) = 0.5 * (1 + erf((e - y) / (sqrt(2) * sigma)))
            p_k    = cdf(e_{k+1}) - cdf(e_k)
        Then renormalize `p = p / p.sum(dim=-1, keepdim=True)` so truncated
        tails at `e_0` and `e_K` still sum to exactly 1.

    Args:
        returns: (B,) float32 scalar GAE returns.
        bin_edges: (K + 1,) float32 bin boundaries spanning [v_min, v_max].
        sigma: float Gaussian standard deviation (`HL_GAUSS_SIGMA_RATIO * bin_width`).

    Returns:
        probs: (B, K) float32 soft target distribution summing to 1 along dim=-1.
    """
    edges = bin_edges.to(device=returns.device, dtype=torch.float32)
    y = returns.to(dtype=torch.float32).clamp(edges[0], edges[-1]).unsqueeze(-1)
    cdf = 0.5 * (1.0 + torch.erf((edges.unsqueeze(0) - y) / (math.sqrt(2.0) * sigma)))
    probs = (cdf[:, 1:] - cdf[:, :-1]).clamp_min(0.0)
    return probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)


def hl_gauss_loss(
    value_logits: torch.Tensor,
    returns: torch.Tensor,
    bin_edges: torch.Tensor,
    sigma: float,
) -> torch.Tensor:
    """Cross-entropy loss between predicted bin logits and HL-Gauss targets.

    Args:
        value_logits: (B, K) raw logits from a distributional value head.
        returns: (B,) scalar GAE return targets.
        bin_edges: (K + 1,) bin boundaries.
        sigma: Gaussian smoothing std.

    Returns:
        Scalar mean cross-entropy loss: `-(targets * log_softmax(logits)).sum(-1).mean()`.
    """
    with torch.no_grad():
        targets = hl_gauss_targets(returns, bin_edges, sigma)
    log_probs = F.log_softmax(value_logits.float(), dim=-1)
    return -(targets * log_probs).sum(dim=-1).mean()
