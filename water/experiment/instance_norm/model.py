"""RevIN-GlobalLSTM: 52-week window instance normalization on top of GlobalLSTM.

Controlled comparison against baseline GlobalLSTM:
- Exact same backbone (1-layer LSTM(16, 128), Dropout(0.3), Linear(128, 12)) and
  exact same 76,300 trainable parameters.
- Pure 16-channel dynamic input (no well_id, no static attributes).
- Supports two RevIN scopes via --model-kwargs '{"norm_mode": "gwl"|"all"}'.
"""
from torch import nn

from layers.revin import WindowRevIN

PROVENANCE = {
    "experiment": "instance_norm",
    "base": "GlobalLSTM (1-layer LSTM 16->128, Dropout 0.3, Linear 128->12)",
    "change": "Per-window RevIN (gwl-only or all-16 channels) around GlobalLSTM",
    "inputs": "16 pure dynamic channels (no well_id, no static features)",
}


class RevINLSTM(nn.Module):
    def __init__(self, config):
        super().__init__()
        norm_mode = getattr(config, "norm_mode", "gwl")
        self.revin = WindowRevIN(mode=norm_mode, eps=1e-5)
        self.lstm = nn.LSTM(
            input_size=config.enc_in,
            hidden_size=config.hidden_size,
            num_layers=config.num_layers,
            batch_first=True,
            dropout=config.dropout if config.num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(config.dropout)
        self.fc = nn.Linear(config.hidden_size, config.pred_len)

    def forward(self, x):
        x_norm, gwl_mean, gwl_std = self.revin.normalize(x)
        out, _ = self.lstm(x_norm)
        pred_norm = self.fc(self.dropout(out[:, -1, :])).unsqueeze(-1)
        return self.revin.denormalize(pred_norm, gwl_mean, gwl_std)


def build_model(config):
    return RevINLSTM(config)
