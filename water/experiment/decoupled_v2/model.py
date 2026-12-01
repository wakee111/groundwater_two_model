"""VarDecoupledRevINLSTM: Stage 3 redesigned variable-decoupled endogenous/exogenous model.

Builds directly on `WindowRevIN` (`experiment/instance_norm/layers/revin.py`) with zero
handcrafted lag/difference feature engineering, targeting the four structural gaps
identified against strong baselines (XLinear / iTransformer / NHITS):
1. Variable-decoupled exogenous encoding: 15 variable-specific 52-week temporal transfer
   kernels (analogous to Pastas per-stress transfer functions) plus 1 coupled 15-channel
   meteorological LSTM token for nonlinear multi-variable climate interactions.
2. Rich endogenous GWL memory: full 52-week linear temporal encoding combined with a
   GWL LSTM (1 -> 64 -> d_model) to capture both exact seasonal phase and nonlinear
   recession state `h_gwl`.
3. Endogenous-guided Cross-Variate Attention + aquifer sensitivity gating: `h_gwl` queries
   the 16 exogenous tokens (selecting which physical drivers matter for this well) and
   modulates overall forcing sensitivity (handling shallow flashy vs deep buffered wells),
   while keeping a clean orthogonal slot for Stage 2 multi-scale lag upgrades.
4. Scale-alignment ablation via `--model-kwargs '{"scale_mode": "scale_split"|"revin_all"}'`:
   - `scale_split`: WindowRevIN(mode="gwl") + log(gwl_std) context; denormalize only
     endogenous increment with gwl_std and add exogenous increment directly in Z-score space.
   - `revin_all`:   WindowRevIN(mode="all") across all 16 channels with unified denorm.
"""
import math

import torch
from torch import nn

from experiment.instance_norm.layers.revin import WindowRevIN

PROVENANCE = {
    "experiment": "decoupled_v2",
    "base": "experiment/instance_norm (WindowRevIN) + LSTM",
    "change": (
        "Variable-decoupled exogenous transfer kernels (15x52->d) + coupled met LSTM "
        "token, endogenous 52w linear + GWL LSTM, endogenous-guided multi-head cross-variate "
        "attention with sensitivity gating, and scale-aligned output reconstruction"
    ),
    "inputs": "16 pure dynamic channels (no well_id, no static features, no handcrafted features)",
}


class CrossVariateAttention(nn.Module):
    """Explicit deterministic multi-head cross-attention: 1 endogenous query -> M exogenous tokens."""

    def __init__(self, d_model, n_heads, dropout=0.2):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)

    def forward(self, query, kv):
        # query: (B, 1, D), kv: (B, M, D)
        bsz, q_len, _ = query.shape
        kv_len = kv.shape[1]

        q = self.q_proj(query).view(bsz, q_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(kv).view(bsz, kv_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv).view(bsz, kv_len, self.n_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # (B, H, 1, M)
        attn = self.attn_drop(torch.softmax(scores, dim=-1))
        out = torch.matmul(attn, v)  # (B, H, 1, head_dim)
        out = out.transpose(1, 2).contiguous().view(bsz, q_len, self.d_model)
        return self.out_proj(out)


class VarDecoupledRevINLSTM(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.seq_len = config.seq_len
        self.pred_len = config.pred_len
        self.met_dim = config.enc_in - 1
        self.d_model = int(getattr(config, "d_model", 128))
        self.gwl_hidden = int(getattr(config, "gwl_hidden_size", 64))
        self.met_hidden = int(getattr(config, "hidden_size", 128))
        self.n_heads = int(getattr(config, "n_heads", 4))
        self.d_ff = int(getattr(config, "d_ff", 256))
        self.scale_mode = getattr(config, "scale_mode", "scale_split")
        if self.scale_mode not in ("scale_split", "revin_all"):
            raise ValueError(f"Unsupported scale_mode: {self.scale_mode}")

        revin_mode = "gwl" if self.scale_mode == "scale_split" else "all"
        self.revin = WindowRevIN(mode=revin_mode, eps=1e-5)
        self.head_drop = nn.Dropout(config.dropout)

        # Branch A: Endogenous GWL memory (full 52w linear + GWL LSTM)
        self.gwl_linear = nn.Linear(self.seq_len, self.d_model)
        self.gwl_lstm = nn.LSTM(
            input_size=1,
            hidden_size=self.gwl_hidden,
            num_layers=1,
            batch_first=True,
        )
        self.gwl_lstm_proj = nn.Linear(self.gwl_hidden, self.d_model)
        if self.scale_mode == "scale_split":
            self.std_proj = nn.Linear(1, self.d_model)
        self.gwl_norm = nn.LayerNorm(self.d_model)
        self.mem_head = nn.Linear(self.d_model, self.pred_len)

        # Branch B: Variable-decoupled exogenous encoders (15 per-variable 52w kernels + 1 coupled LSTM)
        self.var_weight = nn.Parameter(torch.empty(self.met_dim, self.seq_len, self.d_model))
        self.var_bias = nn.Parameter(torch.zeros(self.met_dim, self.d_model))
        nn.init.kaiming_uniform_(self.var_weight, a=math.sqrt(5))

        self.met_lstm = nn.LSTM(
            input_size=self.met_dim,
            hidden_size=self.met_hidden,
            num_layers=config.num_layers,
            batch_first=True,
            dropout=config.dropout if config.num_layers > 1 else 0.0,
        )
        self.met_lstm_proj = (
            nn.Identity()
            if self.met_hidden == self.d_model
            else nn.Linear(self.met_hidden, self.d_model)
        )
        self.exog_norm = nn.LayerNorm(self.d_model)

        # Endogenous-guided cross-variate interaction (H3 core)
        self.q_norm = nn.LayerNorm(self.d_model)
        self.cross_attn = CrossVariateAttention(self.d_model, self.n_heads, dropout=config.dropout)
        self.sensitivity_gate = nn.Linear(self.d_model, self.d_model)
        self.ffn_norm = nn.LayerNorm(self.d_model)
        self.ffn = nn.Sequential(
            nn.Linear(self.d_model, self.d_ff),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(self.d_ff, self.d_model),
            nn.Dropout(config.dropout),
        )
        self.forcing_out_norm = nn.LayerNorm(self.d_model)
        self.met_head = nn.Linear(self.d_model, self.pred_len)

    def forward(self, x):
        # x: (B, 52, 16); channels 0..14 are meteorological/land-surface, channel 15 is GWL.
        x_norm, gwl_mean, gwl_std = self.revin.normalize(x)
        met = x_norm[:, :, :-1]        # (B, 52, 15)
        gwl_norm = x_norm[:, :, -1:]   # (B, 52, 1)
        last_gwl_norm = gwl_norm[:, -1:, :]  # (B, 1, 1)

        # Branch A: Endogenous GWL memory representation
        h_gwl_lin = self.gwl_linear(gwl_norm.squeeze(-1))  # (B, D)
        gwl_out, _ = self.gwl_lstm(gwl_norm)
        h_gwl_seq = self.gwl_lstm_proj(gwl_out[:, -1, :])  # (B, D)
        h_gwl = h_gwl_lin + h_gwl_seq
        if self.scale_mode == "scale_split":
            log_std = torch.log(gwl_std.squeeze(-1).clamp(min=1e-5))  # (B, 1)
            h_gwl = h_gwl + self.std_proj(log_std)
        h_gwl = self.gwl_norm(h_gwl)  # (B, D)

        # Branch B: 15 independent variable tokens + 1 nonlinear coupled-climate LSTM token
        # Deterministic batched GEMM: (15, B, 52) @ (15, 52, D) -> (B, 15, D)
        var_tokens = torch.bmm(met.permute(2, 0, 1), self.var_weight).permute(1, 0, 2) + self.var_bias
        met_out, _ = self.met_lstm(met)
        met_seq_token = self.met_lstm_proj(met_out[:, -1:, :])  # (B, 1, D)
        exog_tokens = self.exog_norm(torch.cat([var_tokens, met_seq_token], dim=1))  # (B, 16, D)

        # Endogenous-guided cross-variate attention + aquifer sensitivity gate + FFN
        q = self.q_norm(h_gwl).unsqueeze(1)  # (B, 1, D)
        h_forcing = self.cross_attn(q, exog_tokens).squeeze(1)  # (B, D)
        h_forcing = h_forcing * torch.sigmoid(self.sensitivity_gate(h_gwl))
        h_forcing = self.forcing_out_norm(h_forcing + self.ffn(self.ffn_norm(h_forcing)))

        # Scale-aligned anchored output
        delta_mem = self.mem_head(self.head_drop(h_gwl)).unsqueeze(-1)       # (B, 12, 1)
        delta_met = self.met_head(self.head_drop(h_forcing)).unsqueeze(-1)   # (B, 12, 1)

        if self.scale_mode == "scale_split":
            y_mem = self.revin.denormalize(last_gwl_norm + delta_mem, gwl_mean, gwl_std)
            return y_mem + delta_met

        return self.revin.denormalize(last_gwl_norm + delta_mem + delta_met, gwl_mean, gwl_std)


def build_model(config):
    return VarDecoupledRevINLSTM(config)
