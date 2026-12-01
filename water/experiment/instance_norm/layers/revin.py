"""Window-level Reversible Instance Normalization (RevIN) for non-stationary GWL series."""
import torch
from torch import nn


class WindowRevIN(nn.Module):
    """Per-window mean/std normalization without learnable affine parameters.

    Modes:
    - 'gwl': normalize only GWL (last channel) using its 52-week window mean/std,
      preserving meteorological channels in training-period Z-score space so
      multi-year drought/wet meteorological anomalies remain visible.
    - 'all': normalize all 16 channels per window (matching XLinear/iTransformer),
      and denormalize output using the GWL channel's window mean/std.
    """

    def __init__(self, mode="gwl", eps=1e-5):
        super().__init__()
        if mode not in ("gwl", "all"):
            raise ValueError(f"Unsupported RevIN mode: {mode}")
        self.mode = mode
        self.eps = eps

    def normalize(self, x):
        if self.mode == "all":
            mean = x.mean(dim=1, keepdim=True).detach()
            x_centered = x - mean
            std = torch.sqrt(
                torch.var(x_centered, dim=1, keepdim=True, unbiased=False) + self.eps
            ).detach()
            x_norm = x_centered / std
            return x_norm, mean[:, :, -1:], std[:, :, -1:]

        gwl = x[:, :, -1:]
        mean = gwl.mean(dim=1, keepdim=True).detach()
        gwl_centered = gwl - mean
        std = torch.sqrt(
            torch.var(gwl_centered, dim=1, keepdim=True, unbiased=False) + self.eps
        ).detach()
        gwl_norm = gwl_centered / std
        x_norm = torch.cat([x[:, :, :-1], gwl_norm], dim=-1)
        return x_norm, mean, std

    def denormalize(self, y_norm, mean, std):
        return y_norm * std + mean
