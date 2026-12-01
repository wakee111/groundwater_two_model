"""Delta-prediction GlobalLSTM: predict 12-week GWL changes relative to origin y_t.

Minimal controlled upgrade over baseline GlobalLSTM:
- Exact same backbone (1-layer LSTM(16, 128), Dropout(0.3), Linear(128, 12)) and
  exact same 76,300 trainable parameters.
- Pure 16-channel dynamic input (no well_id, no static attributes).
- Anchors predictions at last observed standardized GWL y_t = x[:, -1, -1]:
      y_hat[t+1..t+12] = y_t + delta_hat[1..12]
  so the network models groundwater storage change (water-balance increment)
  rather than absolute level, removing multi-year level drift sensitivity.
"""
from torch import nn

PROVENANCE = {
    "experiment": "delta_prediction",
    "base": "GlobalLSTM (1-layer LSTM 16->128, Dropout 0.3, Linear 128->12)",
    "change": "Last-step residual anchor y_hat = x[:, -1, -1:] + fc(dropout(h_T))",
    "inputs": "16 pure dynamic channels (no well_id, no static features)",
}


class DeltaLSTM(nn.Module):
    def __init__(self, config):
        super().__init__()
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
        # x: (B, seq_len=52, enc_in=16); GWL is the last channel (-1).
        last_gwl = x[:, -1:, -1:]  # (B, 1, 1)
        out, _ = self.lstm(x)
        delta = self.fc(self.dropout(out[:, -1, :])).unsqueeze(-1)  # (B, 12, 1)
        return last_gwl + delta


def build_model(config):
    return DeltaLSTM(config)
