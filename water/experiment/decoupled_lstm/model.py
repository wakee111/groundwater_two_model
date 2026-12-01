"""DecoupledRevINLSTM: Stage 3 endogenous/exogenous decoupling on top of RevIN(gwl).

Builds directly on the Stage 0+1 base (`experiment/instance_norm`, `12_gwl`):
- Reuses `WindowRevIN(mode="gwl", eps=1e-5)` so GWL is window-normalized while the
  15 meteorological/land-surface forcing channels stay in training-period Z-score space.
- Anchors prediction at the origin normalized GWL `y_norm[t]` so Dropout never corrupts
  short-term continuity and outputs represent scale-normalized water-balance increments.
- Decouples the 16 pure dynamic channels into two hydrologically distinct pathways:
  1) Branch A (Endogenous GWL memory): full-window linear AR over relative normalized GWL
     plus a lightweight GWL LSTM (hidden=64) over `[gwl_norm, gwl_diff]` to capture
     nonlinear recession dynamics and infer a well dynamical state `z_gwl`.
  2) Branch B (Exogenous meteorological forcing): dedicated 1-layer LSTM (15 -> 128)
     kept structurally ready for Stage 2 adaptive multi-scale lag upgrades.
- Controlled fusion ablation via `--model-kwargs '{"fusion_mode": "add"|"gated"}'`:
  - `add`   (Stage 3a): y_norm[t] + delta_mem + delta_met
  - `gated` (Stage 3b): feature-level state gating `z_met * sigmoid(W_f(z_gwl))` plus
    per-horizon forcing gate `g_h * delta_met`.
"""
import torch
from torch import nn

from experiment.instance_norm.layers.revin import WindowRevIN

PROVENANCE = {
    "experiment": "decoupled_lstm",
    "base": "experiment/instance_norm (12_gwl: WindowRevIN(mode='gwl') + LSTM)",
    "change": (
        "Endogenous GWL memory branch (52w AR + GWL LSTM) decoupled from exogenous "
        "15-channel meteorological LSTM, anchored at origin y_norm[t], with additive "
        "or state-gated fusion"
    ),
    "inputs": "16 pure dynamic channels (no well_id, no static features)",
}


class DecoupledRevINLSTM(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.seq_len = config.seq_len
        self.pred_len = config.pred_len
        self.met_dim = config.enc_in - 1
        self.gwl_hidden = int(getattr(config, "gwl_hidden_size", 64))
        self.met_hidden = int(getattr(config, "hidden_size", 128))
        self.fusion_mode = getattr(config, "fusion_mode", "gated")
        if self.fusion_mode not in ("add", "gated"):
            raise ValueError(f"Unsupported fusion_mode: {self.fusion_mode}")

        self.revin = WindowRevIN(mode="gwl", eps=1e-5)
        self.dropout = nn.Dropout(config.dropout)

        # Branch A: Endogenous GWL memory (linear 52-week seasonal/recession AR + nonlinear LSTM)
        self.gwl_ar = nn.Linear(self.seq_len, self.pred_len)
        self.gwl_lstm = nn.LSTM(
            input_size=2,
            hidden_size=self.gwl_hidden,
            num_layers=1,
            batch_first=True,
        )
        self.gwl_head = nn.Linear(self.gwl_hidden, self.pred_len)

        # Branch B: Exogenous meteorological forcing (15 dynamic channels -> LSTM)
        self.met_lstm = nn.LSTM(
            input_size=self.met_dim,
            hidden_size=self.met_hidden,
            num_layers=config.num_layers,
            batch_first=True,
            dropout=config.dropout if config.num_layers > 1 else 0.0,
        )
        self.met_head = nn.Linear(self.met_hidden, self.pred_len)

        # Optional Stage 3b state-conditioned gating (aquifer state modulates forcing)
        if self.fusion_mode == "gated":
            gate_hidden = int(getattr(config, "gate_hidden_size", 64))
            self.feat_gate = nn.Linear(self.gwl_hidden, self.met_hidden)
            self.horizon_gate = nn.Sequential(
                nn.Dropout(config.dropout),
                nn.Linear(self.gwl_hidden + self.met_hidden, gate_hidden),
                nn.ReLU(),
                nn.Dropout(config.dropout),
                nn.Linear(gate_hidden, self.pred_len),
                nn.Sigmoid(),
            )

    def forward(self, x):
        # x: (B, 52, 16); channels 0..14 are meteorological/land-surface, channel 15 is GWL.
        x_norm, gwl_mean, gwl_std = self.revin.normalize(x)
        met = x_norm[:, :, :-1]        # (B, 52, 15)
        gwl_norm = x_norm[:, :, -1:]   # (B, 52, 1)
        last_gwl_norm = gwl_norm[:, -1:, :]  # (B, 1, 1)

        # Branch A: Endogenous memory
        gwl_rel = (gwl_norm - last_gwl_norm).squeeze(-1)  # (B, 52)
        gwl_diff = torch.zeros_like(gwl_norm)
        gwl_diff[:, 1:, :] = gwl_norm[:, 1:, :] - gwl_norm[:, :-1, :]
        gwl_seq = torch.cat([gwl_norm, gwl_diff], dim=-1)  # (B, 52, 2)
        gwl_out, _ = self.gwl_lstm(gwl_seq)
        z_gwl = gwl_out[:, -1, :]  # (B, gwl_hidden)
        delta_mem = self.gwl_ar(gwl_rel) + self.gwl_head(self.dropout(z_gwl))  # (B, 12)

        # Branch B: Exogenous meteorological forcing
        met_out, _ = self.met_lstm(met)
        z_met = met_out[:, -1, :]  # (B, met_hidden)

        if self.fusion_mode == "add":
            delta_met = self.met_head(self.dropout(z_met))
            delta_norm = delta_mem + delta_met
        else:
            z_met_cond = z_met * torch.sigmoid(self.feat_gate(z_gwl))
            delta_met = self.met_head(self.dropout(z_met_cond))
            g_h = self.horizon_gate(torch.cat([z_gwl, z_met_cond], dim=-1))
            delta_norm = delta_mem + g_h * delta_met

        pred_norm = last_gwl_norm + delta_norm.unsqueeze(-1)  # (B, 12, 1)
        return self.revin.denormalize(pred_norm, gwl_mean, gwl_std)


def build_model(config):
    return DecoupledRevINLSTM(config)
