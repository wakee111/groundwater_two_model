"""Historical-exogenous NHITS, extracted into a plain PyTorch training protocol.
Paper: https://arxiv.org/abs/2201.12886 (AAAI 2023).
Source: https://github.com/Nixtla/neuralforecast/blob/b3682917291b2fa1f75ce7685b7afb18da6b4e27/neuralforecast/models/nhits.py
Git commit: b3682917291b2fa1f75ce7685b7afb18da6b4e27
Copyright 2024 Nixtla; Apache-2.0, see baseline/LICENSE.
Changes: remove BaseModel/Lightning training, keep original block/basis, default
three residual stacks, temporal pooling, hierarchical interpolation and naive
last-level initialization. Use 15 historical exogenous channels, no future or
static channels, scalar MSE and the common externally normalized windows.
The upstream target residual reversal and historical-exogenous order are retained.
"""
from torch import nn
from baseline.layers.nhits import NHITSBlock, _IdentityBasis

PROVENANCE = {"paper": "https://arxiv.org/abs/2201.12886", "repository": "https://github.com/Nixtla/neuralforecast", "commit": "b3682917291b2fa1f75ce7685b7afb18da6b4e27", "adaptation": "extract network from Lightning; retain official historical-exogenous blocks, target residual reversal, naive level, pooling and interpolation; common MSE and split protocol", "historical_exogenous": 15, "future_exogenous": 0, "static_exogenous": 0, "internal_normalization": "identity; common training-only external Z-score"}


class NHITS(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.h = configs.pred_len
        self.blocks = nn.ModuleList()
        for pool, frequency in zip(configs.pool_kernels, configs.freq_downsample):
            basis = _IdentityBasis(configs.seq_len, configs.pred_len, "linear", 1)
            self.blocks.append(NHITSBlock(input_size=configs.seq_len, h=configs.pred_len,
                n_theta=configs.seq_len+max(configs.pred_len//frequency, 1),
                mlp_units=[[configs.mlp_width, configs.mlp_width]]*3, basis=basis,
                futr_input_size=0, hist_input_size=configs.enc_in-1, stat_input_size=0,
                n_pool_kernel_size=pool, pooling_mode="MaxPool1d",
                dropout_prob=configs.dropout, activation="ReLU"))

    def forward(self, x, well_ids=None):
        target = x[:, :, -1].contiguous()
        residuals = target.flip(dims=(-1,))
        forecast = target[:, -1:, None]
        for block in self.blocks:
            backcast, contribution = block(residuals, None, x[:, :, :-1], None)
            residuals = residuals-backcast
            forecast = forecast+contribution
        return forecast
