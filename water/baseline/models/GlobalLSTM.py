"""New PyTorch implementation of the exact user-specified ESSD-style LSTM.
Reference application: https://doi.org/10.5194/essd-18-77-2026
Source/Git commit: local implementation from this task specification; not
copied from historical experimental code and never loads historical weights.
One global LSTM(16,128), last hidden step, Dropout(0.3), Linear(128,12).
"""
from torch import nn

PROVENANCE = {"paper": "https://doi.org/10.5194/essd-18-77-2026", "source": "new local implementation from exact task specification", "commit": "not applicable", "adaptation": "52x16 historical input; direct 12x1 output; single shared global network", "internal_normalization": "none"}


class GlobalLSTM(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.lstm = nn.LSTM(input_size=16, hidden_size=128, num_layers=1, batch_first=True)
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(128, 12)

    def forward(self, x, well_ids=None):
        out, _ = self.lstm(x)
        out = self.dropout(out[:, -1, :])
        return self.fc(out).unsqueeze(-1)
