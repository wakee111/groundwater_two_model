"""HESS 2025 GRU + station one-hot, ported to the unified PyTorch protocol.
Paper: https://doi.org/10.5194/hess-29-841-2025
Source: https://github.com/sivaramakrishnareddyc/GWL-DLMultistationApproaches/blob/2066c71042362247d26a32ef42dd544cf6807241/OHE/Standalone/DL_ERA5_MS_OHE.py
Git commit: 2066c71042362247d26a32ef42dd544cf6807241
Copyright (c) 2025 sivaramakrishnareddyc; MIT (see baseline/LICENSE).

The source concatenates a station one-hot to dynamic inputs at every history
step, then uses one GRU layer, dropout 0.2 and Dense(1). This task adaptation
uses 16 historical variables, 3207 station indicators, 52 steps, and Dense(12).
Hidden size 100 is in the source's 10..100 search range; no search is run.
PyTorch reset-after GRU equations and initialization are used (framework port).
Selecting the 3*hidden weight column is exactly W_ohe @ one_hot(ID), not a
learned low-dimensional embedding. There is no extra projection bottleneck.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F

PROVENANCE = {"paper": "https://doi.org/10.5194/hess-29-841-2025", "repository": "https://github.com/sivaramakrishnareddyc/GWL-DLMultistationApproaches", "commit": "2066c71042362247d26a32ef42dd544cf6807241", "adaptation": "PyTorch reset-after GRU; source input-level one-hot concatenation computed by exact full gate-weight column lookup; 52x16 to 12 direct outputs; no wavelets, clusters or static attributes", "one_hot_dimension": 3207, "fusion": "add station-specific 3H input-gate affine contribution at every time step; full one-hot weight matrix retained", "internal_normalization": "none"}
PROVENANCE["preprocessing_difference"] = "The source MinMax-scales all per-station columns, which can zero constant one-hot columns. This task explicitly retains station one-hot values 0/1 and applies common Z-score only to dynamic variables."


@torch.jit.script
def recurrent_gates(gates: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor):
    hidden = torch.zeros((gates.size(0), weight.size(1)), dtype=gates.dtype, device=gates.device)
    for step in range(gates.size(1)):
        gi = gates[:, step, :].chunk(3, 1)
        gh = F.linear(hidden, weight, bias).chunk(3, 1)
        reset = torch.sigmoid(gi[0]+gh[0])
        update = torch.sigmoid(gi[1]+gh[1])
        candidate = torch.tanh(gi[2]+reset*gh[2])
        hidden = candidate+update*(hidden-candidate)
    return hidden


class GRU_OHE(nn.Module):
    def __init__(self, configs):
        super().__init__()
        if configs.num_layers != 1:
            raise ValueError("The selected original standalone OHE architecture has one layer")
        hidden = configs.hidden_size
        self.hidden_size = hidden
        self.weight_ih = nn.Parameter(torch.empty(3*hidden, configs.enc_in+configs.n_wells))
        self.weight_hh = nn.Parameter(torch.empty(3*hidden, hidden))
        self.bias_ih = nn.Parameter(torch.empty(3*hidden))
        self.bias_hh = nn.Parameter(torch.empty(3*hidden))
        for parameter in self.parameters():
            nn.init.uniform_(parameter, -1/math.sqrt(hidden), 1/math.sqrt(hidden))
        self.dropout = nn.Dropout(configs.dropout)
        self.fc = nn.Linear(hidden, configs.pred_len)

    def forward(self, x, well_ids):
        # Compute the full (uncompressed) one-hot gate contribution once per sample.
        station = F.embedding(well_ids, self.weight_ih[:, x.shape[-1]:].transpose(0, 1))
        gates = F.linear(x, self.weight_ih[:, :x.shape[-1]], self.bias_ih)+station[:, None, :]
        last = recurrent_gates(gates, self.weight_hh, self.bias_hh)
        return self.fc(self.dropout(last)).unsqueeze(-1)
