"""Hydrological persistence benchmark, implemented locally from its definition.
Paper/source/Git commit: not applicable (no third-party code).
Prediction is the last observed historical GWL repeated for all twelve leads.
"""
from torch import nn

PROVENANCE = {"source": "locally implemented classical persistence", "commit": "not applicable", "adaptation": "none; last historical GWL only"}


class Persistence(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.horizon = configs.pred_len

    def forward(self, x, well_ids=None):
        return x[:, -1:, -1:].expand(-1, self.horizon, -1)
