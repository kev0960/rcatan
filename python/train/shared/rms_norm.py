"""RMSNorm that stays in float32 under bf16 autocast and exports to ONNX."""

import torch
from torch import nn


class RMSNorm(nn.Module):
    """RMSNorm implemented with basic ops in float32 under bf16 autocast.

    Avoids both PyTorch 2.9's unfused bf16/float32 `F.rms_norm` warning and
    ONNX opset-17 export failure (since `aten::rms_norm` isn't supported).
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x = x.float()
        return (
            x
            * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            * self.weight
        ).to(orig_dtype)


def make_rms_norm(dim: int, eps: float = 1e-6) -> nn.Module:
    """Return an RMSNorm layer over the last dimension."""
    return RMSNorm(dim, eps=eps)
